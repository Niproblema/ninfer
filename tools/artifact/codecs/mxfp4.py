"""MXFP4 packed E2M1 pairs (even K in the low nibble) and UE8M0 K32 scales."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..formats import decode_e2m1_word
from ..layouts import row_group_scale_geometry
from ._tensor_bytes import (
    Payload,
    _exact_uint8_matrix,
    _payload_length,
    _payload_tensor,
)


def validate_mxfp4_scales(scales: torch.Tensor) -> None:
    if bool((scales == 255).any()):
        raise ValueError("MXFP4 scales must be finite UE8M0 words")


def encode_mxfp4(
    code_words: torch.Tensor, scale_words: torch.Tensor, shape: Sequence[int]
) -> bytes:
    g = row_group_scale_geometry("mxfp4", shape)
    codes = _exact_uint8_matrix(
        code_words, (*shape[:-1], shape[-1] // 2), "MXFP4 codes"
    )
    scales = _exact_uint8_matrix(
        scale_words, (*shape[:-1], g.groups_per_row), "MXFP4 scales"
    )
    validate_mxfp4_scales(scales)
    return b"".join(
        (
            memoryview(codes.numpy()).cast("B"),
            bytes(g.scale_plane_offset - g.code_plane_bytes),
            memoryview(scales.numpy()).cast("B"),
        )
    )


def decode_mxfp4_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    g = row_group_scale_geometry("mxfp4", shape)
    if _payload_length(payload) != g.payload_bytes:
        raise ValueError("MXFP4 payload size differs from its geometry")
    raw = _payload_tensor(payload, torch.device("cpu"))
    codes = raw[: g.code_plane_bytes].clone().reshape(*shape[:-1], shape[-1] // 2)
    scales = raw[g.scale_plane_offset :].clone().reshape(*shape[:-1], g.groups_per_row)
    validate_mxfp4_scales(scales)
    return codes, scales


def dequantize_mxfp4(
    payload: Payload, shape: Sequence[int], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reference decode only. Conversion keeps both planes in their original precision."""
    codes, scales = decode_mxfp4_words(payload, shape)
    return expand_mxfp4(codes, scales, dtype)


def expand_mxfp4(
    codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Expand packed rows for logical reads without constructing an artifact."""
    if codes.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 codes and scales must be uint8")
    if codes.shape != (*scales.shape[:-1], scales.shape[-1] * 16):
        raise ValueError("MXFP4 requires 16 packed bytes per scale")
    validate_mxfp4_scales(scales)
    words = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(*scales.shape, 32)
    table = torch.tensor(
        [decode_e2m1_word(i) for i in range(16)],
        dtype=torch.float64,
        device=codes.device,
    )
    values = table[words.long()] * torch.exp2(scales.double() - 127).unsqueeze(-1)
    return values.flatten(-2).to(dtype)
