from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from tools.artifact.codecs.mxfp4 import decode_mxfp4_words
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter
from tools.convert.methods import MethodInput, PrepareRequest, import_encoded
from tools.convert.recipe import default_layout
from tools.convert.sources.mxfp4 import mxfp4_source
from tools.convert.sources.safetensors import SafetensorsSource


def test_stream_packed_experts_without_requantization(tmp_path):
    shape = (2, 3, 64)
    codes = torch.arange(192, dtype=torch.uint8).reshape(2, 3, 32)
    scales = torch.arange(121, 133, dtype=torch.uint8).reshape(2, 3, 2)
    source_path = tmp_path / "model.safetensors"
    save_file(
        {
            f"{i}.{key}": plane[i]
            for i in range(2)
            for key, plane in (("codes", codes), ("scales", scales))
        },
        source_path,
    )

    def forbid_values(begin, end):
        pytest.fail("encoded import expanded the expert weights")

    path = tmp_path / "experts.ninfer"
    spec = TensorSpec("experts", shape, "mxfp4", default_layout("mxfp4"))
    with SafetensorsSource(source_path) as store:
        sources = [
            mxfp4_source(store, f"{i}.codes", f"{i}.scales", shape[1:])
            for i in range(2)
        ]
        inputs = tuple(
            MethodInput(str(i), replace(src, read_values=forbid_values), ())
            for i, src in enumerate(sources)
        )
        job = import_encoded(
            PrepareRequest(spec, inputs, {}, {}, "cpu", rows_per_chunk=2)
        )
        assert store.bytes_read == 0
        with ArtifactWriter(
            path, [spec], components={"text": {"config": {}}}, bindings={}, uses=[]
        ) as writer:
            job.produce(TensorOutput(writer, spec.id))
        assert store.bytes_read == 204
        # Row boundary between 0x1f (high nibble 1) and 0x20 (low nibble 0).
        assert sources[0].values(63, 67).tolist() == [0.5 / 32, 0, 1 / 16, 0.5 / 16]
        with pytest.raises(ValueError, match="plane"):
            mxfp4_source(store, "0.scales", "0.codes", shape[1:])
    with Artifact(path) as artifact:
        payload = artifact.read_object(spec.id)
    assert payload == codes.numpy().tobytes() + bytes(64) + scales.numpy().tobytes()
    q, s = decode_mxfp4_words(payload, shape)
    assert torch.equal(q, codes) and torch.equal(s, scales)
