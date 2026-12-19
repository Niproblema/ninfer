"""Mistral 5 BF16 projections with published per-row K32 power-of-two scales."""

import torch

from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource


def scaled_projection(
    store: SafetensorsSource, prefix: str, shape: tuple[int, int]
) -> LogicalSource:
    n, k = shape
    weight, scale = prefix + ".weight", prefix + ".qscale_weight"
    if k % 32:
        raise ValueError(f"{prefix}: expected complete K32 groups")
    for key, dims, dtype in ((weight, shape, "BF16"), (scale, (n, k // 32), "F32")):
        info = store.describe(key)
        if info.shape != dims or info.dtype != dtype:
            raise ValueError(f"{key}: expected {dtype} {dims}")

    def encoded(first, last):
        if not 0 <= first < last <= n:
            raise ValueError(f"{prefix}: invalid projection row range")
        qscale = store.read_flat(scale, first * (k // 32), last * (k // 32))
        mantissa, exponent = torch.frexp(qscale)
        if not bool(((mantissa == 0.5) & (exponent >= -125) & (exponent <= 128)).all()):
            raise ValueError(f"{scale}: expected positive normal FP32 powers of two")
        rows = store.read_flat(weight, first * k, last * k).reshape(-1, 32)
        normalized = rows.float() / qscale[:, None]
        codes = normalized.clamp(-448, 448).to(torch.float8_e4m3fn)
        return EncodedRows(
            "mxfp8",
            codes.view(torch.uint8).reshape(-1, k),
            (exponent + 126).to(torch.uint8).reshape(-1, k // 32),
        )

    return LogicalSource(
        shape,
        f"{store.path}:{weight}",
        lambda a, b: store.read_flat(weight, a, b),
        encoded,
        encoded_format="mxfp8",
    )
