import json

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.mxfp4 import decode_mxfp4_words
from tools.artifact.codecs.mxfp8 import decode_mxfp8_words
from tools.artifact.reader import Artifact
from tools.convert.__main__ import main
from tools.convert.mistral5 import blocks, build_model, text_shapes
from tools.convert.sources.mistral5 import scaled_projection
from tools.convert.sources.safetensors import SafetensorsSource


def checkpoint(root):
    cfg = {
        "dim": 32,
        "vocab_size": 64,
        "hidden_dim": 64,
        "n_layers": 5,
        "hybrid_layer_pattern": "M-M*E",
        "head_dim": 32,
        "n_heads": 1,
        "n_kv_heads": 1,
        "ffn_type": "squared_relu",
        "layer_naming_convention": "megatron",
        "residual": {"wide_residual": {"num_residuals": 3}},
        "dsa": {"n_heads": 1, "head_dim": 32},
        "gdp": {
            "n_qk_heads": 1,
            "n_v_heads": 1,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "num_householder": 3,
            "conv_kernel_size": 4,
        },
        "moe": {
            "expert_latent_dim": 32,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "num_experts": 2,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
        "quantization": {
            "qformat_weight": "fp8_e4m3",
            "qformat_act": "fp8_e4m3",
            "qscheme_act": "BLOCK",
            "qdynamic_act": True,
            "block_size_in": 32,
            "block_size_out": 1,
            "use_ue8m0_for_qscales": True,
        },
    }
    (root / "params.json").write_text(json.dumps(cfg))
    (root / "tekken.json").write_text(
        json.dumps(
            {"config": {"default_vocab_size": 64, "default_num_special_tokens": 4}}
        )
    )
    tensors = {}
    for name, shape, fmt in text_shapes(cfg):
        if fmt == "mxfp4":
            continue
        if fmt == "mxfp8":
            tensors[name + ".weight"] = torch.full(shape, 1.5, dtype=torch.bfloat16)
            tensors[name + ".qscale_weight"] = torch.full(
                (shape[0], shape[1] // 32), 0.5
            )
        else:
            tensors[name] = torch.ones(
                shape, dtype=torch.bfloat16 if fmt == "bf16" else torch.float32
            )
    for role, width in (("q", 32), ("k", 96), ("v", 96)):
        tensors[f"layers.0.attention.{role}_conv1d.weight"] = (
            torch.arange(width * 4).reshape(width, 4).bfloat16()
        )
    # These corrections would tie after a BF16 round trip.
    tensors["layers.3.router_biases"] = torch.tensor([0.125, 0.12501], dtype=torch.float32)
    for expert in range(2):
        for role, n, k in (("w1", 64, 32), ("w2", 32, 64)):
            key = f"layers.3.experts.{expert}.{role}.weight"
            tensors[key] = torch.full((n, k // 2), 0x21 + expert, dtype=torch.uint8)
            tensors[key + "_scale"] = torch.full(
                (n, k // 32), 126 + expert, dtype=torch.uint8
            )
    file = "consolidated-00001-of-00001.safetensors"
    save_file(tensors, root / file)
    index = root / "consolidated.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, file)}))
    return index


def test_text_import(tmp_path):
    checkpoint(tmp_path)
    out = tmp_path / "text.ninfer"
    main(
        [
            "--model",
            str(tmp_path),
            "--recipe",
            "mistral5_nano",
            "--device",
            "cpu",
            "--out",
            str(out),
        ]
    )
    with Artifact(out) as artifact:
        config = artifact.directory.components["text"]["config"]
        assert config["architectures"] == ["MistralLarge5ForCausalLM"]
        assert config["model_type"] == "mistral_large5_text"
        bindings = artifact.directory.bindings
        for role, width in (("q", 32), ("k", 96), ("v", 96)):
            ref = bindings[f"text/layers/0/attention/{role}_conv1d/weight"]["object"]
            raw = bytearray(artifact.read_object(ref))
            actual = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(4, width)
            assert torch.equal(actual, torch.arange(width * 4).reshape(width, 4).bfloat16().T)
        bias = bindings["text/layers/3/router_biases"]["object"]
        assert artifact.read_object(bias) == torch.tensor(
            [0.125, 0.12501], dtype=torch.float32
        ).numpy().tobytes()
        assert "text/layers/1/ffn/ffn/w1" in bindings
        assert "text/layers/2/attention/w_beta/weight" in bindings
        assert "text/layers/2/ffn_norm/weight" not in bindings
        assert (
            artifact.read_object("resource/text/tekken.json")
            == (tmp_path / "tekken.json").read_bytes()
        )
        for role, n, k in (("w1", 64, 32), ("w2", 32, 64)):
            ref = bindings[f"text/layers/3/experts/{role}"]
            ids = {part["object"] for part in ref["parts"]}
            assert len(ids) == 1
            q, s = decode_mxfp4_words(artifact.read_object(ids.pop()), (2, n, k))
            for expert in range(2):
                assert (q[expert] == 0x21 + expert).all()
                assert (s[expert] == 126 + expert).all()
        ref = bindings["text/layers/3/attention/wq"]["object"]
        q, s = decode_mxfp8_words(artifact.read_object(ref), (32, 32))
        assert (q.view(torch.float8_e4m3fn).float() == 3).all()
        assert (s == 126).all()


@pytest.mark.parametrize(
    "key,value",
    [
        ("qdynamic_act", False),
        ("qdynamic_act", 1),
        ("qdynamic_act", None),
        ("qscheme_act", "TENSOR"),
        ("qformat_act", "fp8_e5m2"),
    ],
)
def test_reject_undeclared_activation_format(tmp_path, key, value):
    checkpoint(tmp_path)
    params = tmp_path / "params.json"
    cfg = json.loads(params.read_text())
    cfg["quantization"][key] = value
    params.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="dynamic block FP8 activations"):
        main(
            [
                "--model",
                str(tmp_path),
                "--recipe",
                "mistral5_nano",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "text.ninfer"),
            ]
        )


def test_reject_incomplete_text(tmp_path):
    index = checkpoint(tmp_path)
    with SafetensorsSource(index) as store:
        with pytest.raises(ValueError, match="text only"):
            build_model(store, components=("text", "vision"))
        del store.weight_map["layers.3.experts.1.w2.weight_scale"]
        with pytest.raises(ValueError, match="missing source tensor"):
            build_model(store)
    with pytest.raises(ValueError, match="expected attention"):
        list(blocks({"hybrid_layer_pattern": "MEE", "n_layers": 3}))


@pytest.mark.parametrize("scale", [0.0, -1.0, 0.75, float("inf"), float("nan")])
def test_bad_projection_scale(tmp_path, scale):
    path = tmp_path / "projection.safetensors"
    save_file(
        {
            "p.weight": torch.ones((1, 32), dtype=torch.bfloat16),
            "p.qscale_weight": torch.tensor([[scale]]),
        },
        path,
    )
    with SafetensorsSource(path) as store:
        source = scaled_projection(store, "p", (1, 32))
        with pytest.raises(ValueError, match="powers of two"):
            source.read_encoded(0, 1)


def test_projection_group_scaling_and_clipping(tmp_path):
    path = tmp_path / "projection.safetensors"
    values = torch.tensor([[1.5, -1.5, 512, -512] * 16], dtype=torch.bfloat16)
    save_file({"p.weight": values, "p.qscale_weight": torch.tensor([[0.5, 2.0]])}, path)
    with SafetensorsSource(path) as store:
        src = scaled_projection(store, "p", (1, 64))
        assert torch.equal(src.rows(0, 1), values)
        words = src.read_encoded(0, 1)
        assert words.scales.tolist() == [[126, 128]]
        assert words.codes.view(torch.float8_e4m3fn).float().tolist() == [
            [3, -3, 448, -448] * 8 + [0.75, -0.75, 256, -256] * 8
        ]
