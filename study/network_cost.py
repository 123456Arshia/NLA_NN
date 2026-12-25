"""Running time of a small, untrained U-Net. Only its cost matters here, never its output.

It has no normalisation, input preparation or type conversion beyond float32, so the
time is a slight underestimate of what a trained network of this size would need.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

DEPTH = 5


def build(width: int, dimensions: int) -> tuple[bytes, int]:
    """Two 3x3 convolutions per level on five grids. Returns the model and its parameter count."""
    rng, nodes, weights = np.random.default_rng(0), [], []
    names = iter(f"t{i}" for i in range(1000))

    def add(kind, inputs, **attributes):
        name = next(names)
        nodes.append(helper.make_node(kind, inputs, [name], **attributes))
        return name

    def conv(x, before, after, size=3):
        name = next(names)
        w = rng.standard_normal((after, before) + (size,) * dimensions) / np.sqrt(before * size**dimensions)
        weights.append(numpy_helper.from_array(w.astype(np.float32), name))
        return add("Conv", [x, name], pads=[size // 2] * (2 * dimensions), kernel_shape=[size] * dimensions)

    def block(x, before, after):
        return add("Relu", [conv(add("Relu", [conv(x, before, after)]), after, after)])

    widths = [width * min(2**d, 8) for d in range(DEPTH)]
    weights.append(numpy_helper.from_array(np.array([1, 1] + [2] * dimensions, dtype=np.float32), "scales"))
    x, before, saved = "input", 2, []
    for d, after in enumerate(widths):
        if d:
            x = add("AveragePool", [x], kernel_shape=[2] * dimensions, strides=[2] * dimensions)
        x, before = block(x, before, after), after
        saved.append(x)
    for d in reversed(range(DEPTH - 1)):
        x = add("Concat", [add("Resize", [x, "", "scales"], mode="nearest"), saved[d]], axis=1)
        x, before = block(x, before + widths[d], widths[d]), widths[d]
    nodes.append(helper.make_node("Identity", [conv(x, before, 1, 1)], ["output"]))
    free = ["n", "c"] + [f"s{d}" for d in range(dimensions)]
    graph = helper.make_graph(nodes, "unet", [helper.make_tensor_value_info("input", TensorProto.FLOAT, free)],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT, free)], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    return model.SerializeToString(), int(sum(np.prod(w.dims) for w in weights[:-1]))


def runner(width: int, shape: tuple[int, ...]):
    """A function that maps one load to one guess on this grid, with one thread."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(build(width, len(shape))[0], options, providers=["CPUExecutionProvider"])
    multiple = 2 ** (DEPTH - 1)
    padded = np.zeros((1, 2) + tuple(-(-n // multiple) * multiple for n in shape), dtype=np.float32)
    inside = tuple(slice(0, n) for n in shape)

    def run(b):
        padded[(0, 0) + inside] = b.reshape(shape)
        return session.run(None, {"input": padded})[0][(0, 0) + inside].astype(np.float64).ravel()
    return run
