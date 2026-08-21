"""Load a ``lutnn`` network from a neutral, serializable description.

This decouples the front end from any particular trained-model format: a real
LUT-NN export is adapted to this dict (or JSON) and loaded. The schema mirrors the
dialect one-to-one, so adapting an export is a data-shaping task, not a code change.

Schema::

    {
      "name": "net",                          # optional, default "net"
      "inputs": [2, 2, 2],                     # input signal widths
      "neurons": [                             # topologically ordered
        # a neuron gives EITHER an explicit table ...
        {"inputs": [["in", 0], ["in", 1]], "out_width": 4, "table": [...16...]},
        # ... OR weights, which are materialized into a table via the neuron model:
        {"inputs": [["in", 1], ["in", 2]], "out_width": 4,
         "weights": [1, -1], "in_bits": 2}
      ],
      "outputs": [["lut", 2]]                  # references to inputs / neurons
    }

References are ``["in", i]`` (network input i) or ``["lut", j]`` (neuron j).
"""

from __future__ import annotations

import json
from typing import Any

from xdsl.dialects.builtin import ModuleOp

from lutc_phase2.network import NeuronDef, Ref, build_network, neuron_def

__all__ = ["load_network", "load_network_json"]


def _ref(pair: Any) -> Ref:
    kind, idx = pair
    if kind not in ("in", "lut"):
        raise ValueError(f"bad reference kind {kind!r}; expected 'in' or 'lut'")
    return (kind, int(idx))


def load_network(spec: dict[str, Any]) -> ModuleOp:
    """Build and verify a lutnn network from a description dict."""
    inputs = [int(w) for w in spec["inputs"]]
    neurons: list[NeuronDef] = []
    for k, nd in enumerate(spec["neurons"]):
        refs = [_ref(p) for p in nd["inputs"]]
        out_width = int(nd["out_width"])
        if "table" in nd:
            neurons.append(
                NeuronDef(inputs=refs, table=[int(v) for v in nd["table"]], out_width=out_width)
            )
        elif "weights" in nd:
            neurons.append(
                neuron_def(
                    tuple(nd["weights"]), refs, in_bits=int(nd["in_bits"]), out_width=out_width
                )
            )
        else:
            raise ValueError(f"neuron {k} needs either 'table' or 'weights'")
    outputs = [_ref(p) for p in spec["outputs"]]
    return build_network(inputs, neurons, outputs, name=spec.get("name", "net"))


def load_network_json(text: str) -> ModuleOp:
    """Load from a JSON string in the same schema."""
    return load_network(json.loads(text))
