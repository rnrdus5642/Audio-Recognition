"""Freeze official Silero 6.3 16k op15 graph for Unity 2022 / Sentis 1.2.

No weights are changed. Then use Unity.Sentis.ONNX.ONNXModelConverter(true)
and ModelWriter.Save, as documented in the package's Silero-VAD.md.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

SOURCE_SHA256 = "59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected official silero_vad 6.3 silero_vad_16k_op15.onnx")
    model = onnx.load(str(args.source))
    dims = {"input": [1, 576], "state": [2, 1, 128], "output": [1, 1], "stateN": [2, 1, 128]}
    for value in list(model.graph.input) + list(model.graph.output):
        if value.name in dims:
            shape = value.type.tensor_type.shape
            shape.ClearField("dim")
            for size in dims[value.name]:
                shape.dim.add().dim_value = size
    for value in list(model.graph.input):
        if value.name == "sr":
            model.graph.input.remove(value)
    model.graph.initializer.append(numpy_helper.from_array(np.array(16000, dtype=np.int64), name="sr"))
    onnx.checker.check_model(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print(f"Prepared {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
