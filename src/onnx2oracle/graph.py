"""A small builder for the ONNX nodes that onnx2oracle adds around a transformer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CONTRIB = "ai.onnx.contrib"
"""Domain of the onnxruntime-extensions string and tokenizer ops, which Oracle AI Database bundles."""
ML = "ai.onnx.ml"

OPSETS = {"": 18, CONTRIB: 1, ML: 3}
IR_VERSION = 8
"""Oracle 23.26.1 embeds ONNX Runtime 1.20, 23.26.4 embeds 1.26; IR 8 / opset 18 loads in both."""

PREFIX = "o2o/"
"""Every tensor added by onnx2oracle starts with this, so it cannot collide with the transformer's own names."""


def string_tensor(name: str, *values: str) -> onnx.TensorProto:
    return onnx.TensorProto(
        name=name, data_type=TensorProto.STRING, dims=[len(values)], string_data=[value.encode() for value in values]
    )


class GraphBuilder:
    """Accumulates nodes and constants; each call returns the name of the tensor it produced."""

    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []
        self._constants: dict[tuple[Any, ...], str] = {}
        self._counter = 0

    def _fresh(self, hint: str) -> str:
        self._counter += 1
        return f"{PREFIX}{hint}_{self._counter}"

    def op(self, op_type: str, *inputs: str, domain: str = "", outputs: int = 1, index: int = 0, **attrs: Any) -> str:
        """Append a node with *outputs* outputs and return the name of output *index*."""
        return self.multi(op_type, *inputs, domain=domain, outputs=outputs, **attrs)[index]

    def multi(self, op_type: str, *inputs: str, domain: str = "", outputs: int = 1, **attrs: Any) -> list[str]:
        """Append a node and return the names of all its outputs."""
        names = [self._fresh(op_type) for _ in range(outputs)]
        self.nodes.append(helper.make_node(op_type, list(inputs), names, name=names[0], domain=domain or None, **attrs))
        return names

    def _constant(self, key: tuple[Any, ...], tensor: onnx.TensorProto) -> str:
        if key not in self._constants:
            tensor.name = self._fresh("const")
            self.initializers.append(tensor)
            self._constants[key] = tensor.name
        return self._constants[key]

    def ints(self, *values: int) -> str:
        """A 1-D int64 constant."""
        return self._constant(("ints", values), numpy_helper.from_array(np.array(values, dtype=np.int64)))

    def scalar(self, value: int) -> str:
        """A 0-D int64 constant."""
        return self._constant(("scalar", value), numpy_helper.from_array(np.array(value, dtype=np.int64)))

    def array(self, value: np.ndarray) -> str:
        return self._constant((value.dtype.str, value.shape, value.tobytes()), numpy_helper.from_array(value))

    def strings(self, *values: str) -> str:
        """A 1-D string constant."""
        return self._constant(("strings", values), string_tensor("strings", *values))

    def filled(self, shape: str, value: int) -> str:
        """An int64 tensor of the (dynamic) *shape* where every element is *value*."""
        return self.op("ConstantOfShape", shape, value=helper.make_tensor("value", TensorProto.INT64, [1], [value]))

    def length(self, tensor: str) -> str:
        """The length of a 1-D tensor, as a 1-element int64 tensor."""
        return self.op("Shape", tensor)

    def head(self, tensor: str, count: str) -> str:
        """The first *count* elements of a 1-D tensor (*count* is a 1-element int64 tensor)."""
        return self.op("Slice", tensor, self.ints(0), count)

    def concat(self, tensors: Sequence[str]) -> str:
        return tensors[0] if len(tensors) == 1 else self.op("Concat", *tensors, axis=0)


def as_model(
    nodes: Sequence[onnx.NodeProto],
    initializers: Sequence[onnx.TensorProto],
    inputs: Sequence[onnx.ValueInfoProto],
    outputs: Sequence[onnx.ValueInfoProto],
    opsets: dict[str, int] | None = None,
) -> onnx.ModelProto:
    """Assemble a standalone model with the opset and IR versions Oracle accepts."""
    graph = helper.make_graph(list(nodes), "onnx2oracle", list(inputs), list(outputs), list(initializers))
    imports = [helper.make_opsetid(domain, version) for domain, version in {**OPSETS, **(opsets or {})}.items()]
    return helper.make_model(graph, opset_imports=imports, ir_version=IR_VERSION, producer_name="onnx2oracle")
