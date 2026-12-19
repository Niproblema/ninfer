"""Map Mistral 5 Nano Megatron sublayers to text-only NInfer parameters."""

import json
from pathlib import Path

from .model import Model, Parameter
from .sources.logical import bank_source, transpose_source
from .sources.mistral5 import scaled_projection
from .sources.mxfp4 import mxfp4_source
from .sources.safetensors import tensor_source


def blocks(config):
    """Attention starts a block. Only dense FFNs use their own checkpoint index."""
    pattern = config["hybrid_layer_pattern"]
    if not pattern or len(pattern) != config["n_layers"]:
        raise ValueError("Mistral 5 sublayer count differs from pattern")
    i = 0
    while i < len(pattern):
        if pattern[i] not in "M*":
            raise ValueError(f"expected attention at sublayer {i}")
        ffn = pattern[i + 1 : i + 2]
        if ffn not in ("-", "E"):
            ffn = None
        yield i, pattern[i], ffn
        i += 2 if ffn else 1


def text_shapes(cfg):
    """Yield checkpoint prefix, logical shape and representation in execution order."""
    h, v = cfg["dim"], cfg["vocab_size"]
    r = cfg["residual"]["wide_residual"]["num_residuals"]
    g, d, m = cfg["gdp"], cfg["dsa"], cfg["moe"]
    latent, inner = m["expert_latent_dim"], m["expert_hidden_dim"]
    experts = m["num_experts"]
    yield "tok_embeddings.weight", (v, h), "bf16"

    def connection(prefix, kind):
        yield prefix + kind + "_norm.weight", (h,), "bf16"
        for key in (
            "reader.read_logit",
            "writer.discount.retention_logit",
            "writer.write_logit",
        ):
            yield prefix + kind + "_connection." + key, (r,), "bf16"

    for index, attn, ffn in blocks(cfg):
        p = f"layers.{index}."
        yield from connection(p, "attention")
        a = p + "attention."
        if attn == "M":
            q = g["n_qk_heads"] * g["qk_head_dim"]
            out = g["n_v_heads"] * g["v_head_dim"]
            count = g["num_householder"]
            for role, width in (("q", q), ("k", q * count), ("v", out * count)):
                yield a + "w" + role + ".weight", (width, h), "bf16"
                yield (
                    a + role + "_conv1d.weight",
                    (width, g["conv_kernel_size"]),
                    "bf16",
                )
            for role in ("A_log", "dt_bias"):
                yield a + "decay." + role, (g["n_v_heads"],), "bf16"
            yield a + "w_beta.weight", (g["n_v_heads"] * count, h), "bf16"
            yield a + "w_decay.weight", (g["n_v_heads"], h), "bf16"
            yield a + "wo_gate.weight", (out, h), "bf16"
            yield a + "o_norm.weight", (out,), "bf16"
            yield a + "wo.weight", (h, out), "bf16"
        else:
            q = cfg["n_heads"] * cfg["head_dim"]
            kv = cfg["n_kv_heads"] * cfg["head_dim"]
            for role, shape in (
                ("wq", (q, h)),
                ("wk", (kv, h)),
                ("wv", (kv, h)),
                ("wo", (h, q)),
            ):
                yield a + role, shape, "mxfp8"
            a += "indexer."
            yield a + "wq_b", (d["n_heads"] * d["head_dim"], h), "mxfp8"
            yield a + "wk.weight", (d["head_dim"], h), "bf16"
            yield a + "weights_proj.weight", (d["n_heads"], h), "bf16"
            for suffix in ("weight", "bias"):
                yield a + "k_norm." + suffix, (d["head_dim"],), "bf16"
                yield a + "q_input_norm." + suffix, (h,), "bf16"
        if not ffn:
            continue
        if ffn == "-":
            p = f"layers.{index + 1}."
        yield from connection(p, "ffn")
        if ffn == "E":
            yield p + "gate.weight", (experts, h), "bf16"
            yield p + "router_biases", (experts,), "fp32"
            yield p + "shortcut_moe_reader.read_logit", (r,), "bf16"
            yield p + "shortcut_moe_pre_norm.weight", (h,), "bf16"
            yield p + "routed_expert_norm.weight", (latent,), "bf16"
            yield p + "routed_expert_down_proj.weight", (latent, h), "bf16"
            yield p + "routed_expert_up_proj.weight", (h, latent), "bf16"
            yield p + "experts.w1", (experts, inner, latent), "mxfp4"
            yield p + "experts.w2", (experts, latent, inner), "mxfp4"
            prefix, width = p + "shared_experts.", inner * m["num_shared_experts"]
        else:
            prefix, width = p + "ffn.ffn.", cfg["hidden_dim"]
        yield prefix + "w1", (width, h), "mxfp8"
        yield prefix + "w2", (h, width), "mxfp8"
    yield "wide_residual_readout.read_logit", (r,), "bf16"
    yield "norm.weight", (h,), "bf16"
    yield "output.weight", (v, h), "bf16"


def build_model(
    base, *, components=("text",), companions=None, resource_overrides=None
):
    if tuple(components) != ("text",) or companions:
        raise ValueError("Mistral 5 Nano conversion supports text only")
    cfg = json.loads((base.root / "params.json").read_text())
    quant = cfg.get("quantization") or {}
    if (
        cfg.get("layer_naming_convention") != "megatron"
        or cfg.get("ffn_type") != "squared_relu"
        or not (cfg.get("converted") or {}).get("PackMxfp4RoutedExperts")
        or quant.get("qformat_weight") != "fp8_e4m3"
        or (quant.get("block_size_out"), quant.get("block_size_in")) != (1, 32)
        or not quant.get("use_ue8m0_for_qscales")
    ):
        raise ValueError(
            "expected Mistral 5 packed MXFP4 experts and K32 MXFP8 projections"
        )
    overrides = resource_overrides or {}
    if overrides.keys() - {"tekken.json"}:
        raise ValueError("Mistral 5 only accepts the tekken.json resource")
    data = Path(overrides.get("tekken.json", base.root / "tekken.json")).read_bytes()
    tokenizer = json.loads(data)["config"]
    if tokenizer["default_vocab_size"] != cfg["vocab_size"]:
        raise ValueError("Tekken vocabulary differs from text embeddings")
    resource = "resource/text/tekken.json"
    text = {k: v for k, v in cfg.items() if k not in ("vision_encoder", "mtp")}
    text["architectures"] = ["MistralLarge5ForCausalLM"]
    text["model_type"] = "mistral_large5_text"
    model = Model(
        {"text": {"config": text, "resources": {"tekken.json": resource}}},
        resources={resource: data},
        token_count=cfg["vocab_size"],
        special_token_ids=tuple(range(tokenizer["default_num_special_tokens"])),
    )
    consumed = set()
    for key, shape, fmt in text_shapes(cfg):
        if fmt == "mxfp4":
            prefix, role = key.rsplit(".", 1)
            matrices = []
            for i in range(shape[0]):
                name = f"{prefix}.{i}.{role}.weight"
                matrices.append(mxfp4_source(base, name, name + "_scale", shape[1:]))
                consumed.update((name, name + "_scale"))
            source = bank_source(matrices, shape)
        elif fmt == "mxfp8":
            source = scaled_projection(base, key, shape)
            consumed.update((key + ".weight", key + ".qscale_weight"))
        else:
            info = base.describe(key)
            dtype = "F32" if fmt == "fp32" else "BF16"
            if info.shape != shape or info.dtype != dtype:
                raise ValueError(f"{key}: expected {dtype} {shape}")
            source = tensor_source(base, key, shape)
            if key.endswith("_conv1d.weight"):
                # The causal convolution reads contiguous channels at each tap.
                shape = (shape[1], shape[0])
                source = transpose_source(source, (1, 0), shape)
            consumed.add(key)
        inputs = ("input",) if fmt.startswith("mx") else ()
        model.add(
            Parameter(
                "text/" + key.replace(".", "/"),
                shape,
                source,
                inputs=inputs,
                direct_format=fmt,
            )
        )
    extras = sorted(
        k for k in base.weight_map if k.startswith("layers.") and k not in consumed
    )
    if extras:
        raise ValueError(f"unmapped text weights: {extras[:3]}")
    return model
