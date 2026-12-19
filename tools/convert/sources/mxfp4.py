"""Lazy packed MXFP4 matrices with separate row-major UE8M0 scale words."""

from __future__ import annotations

import torch

from tools.artifact.codecs.mxfp4 import expand_mxfp4
from tools.artifact.layouts import row_group_scale_geometry

from .logical import EncodedRows, LogicalSource
from .safetensors import SafetensorsSource


def mxfp4_source(
    store: SafetensorsSource, codes: str, scales: str, shape: tuple[int, int]
) -> LogicalSource:
    n, k = shape
    groups = row_group_scale_geometry("mxfp4", shape).groups_per_row
    for name, width in ((codes, k // 2), (scales, groups)):
        info = store.describe(name)
        if info.shape != (n, width) or info.dtype != "U8":
            raise ValueError(f"{name}: expected MXFP4 U8 plane of shape {(n, width)}")

    def encoded(first: int, last: int) -> EncodedRows:
        if not 0 <= first < last <= n:
            raise ValueError("MXFP4 row range exceeds matrix")
        return EncodedRows(
            "mxfp4",
            store.read_flat(codes, first * (k // 2), last * (k // 2)).reshape(
                -1, k // 2
            ),
            store.read_flat(scales, first * groups, last * groups).reshape(-1, groups),
        )

    def values(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first = begin // k
        words = encoded(first, (end + k - 1) // k)
        decoded = expand_mxfp4(words.codes, words.scales)
        return decoded.flatten()[begin - first * k : end - first * k]

    return LogicalSource(
        shape, f"{store.path}:{codes} (MXFP4)", values, encoded, encoded_format="mxfp4"
    )
