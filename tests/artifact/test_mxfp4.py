import pytest
import torch

from tools.artifact.codecs.mxfp4 import (
    decode_mxfp4_words,
    dequantize_mxfp4,
    encode_mxfp4,
)


def test_all_e2m1_codes_and_ue8m0_boundaries():
    codes = torch.tensor(
        [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 6], dtype=torch.uint8
    )
    scales = torch.tensor([[0, 127, 254]], dtype=torch.uint8)
    payload = encode_mxfp4(codes, scales, (1, 96))
    actual = dequantize_mxfp4(payload, (1, 96), torch.float64)
    levels = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    expected = torch.tensor(
        [[x * 2.0**e for e in (-127, 0, 127) for x in levels * 2]], dtype=torch.float64
    )
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))


def test_invalid_mxfp4_planes():
    q = torch.zeros((1, 16), dtype=torch.uint8)
    s = torch.zeros((1, 1), dtype=torch.uint8)
    with pytest.raises(ValueError, match="divisible"):
        encode_mxfp4(q, s, (1, 16))
    with pytest.raises(TypeError, match="codes"):
        encode_mxfp4(q.float(), s, (1, 32))
    with pytest.raises(ValueError, match="UE8M0"):
        encode_mxfp4(q, s + 255, (1, 32))
    with pytest.raises(ValueError, match="UE8M0"):
        decode_mxfp4_words(bytes(256) + b"\xff", (1, 32))
    with pytest.raises(ValueError, match="size"):
        decode_mxfp4_words(bytes(256), (1, 32))
