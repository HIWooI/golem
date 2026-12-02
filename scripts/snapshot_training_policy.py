#!/usr/bin/env python3
"""Pair an official runner export with its exact checkpoint before copying it."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("export", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    blob = a.export.read_bytes()
    model = onnx.load_model_from_string(blob)
    values = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    actor = state["actor_state_dict"]
    for name, value in actor.items():
        if name.startswith("mlp.") or name == "obs_normalizer._mean":
            np.testing.assert_array_equal(values[name], value.cpu().numpy())
    divisor = values[next(n.input[1] for n in model.graph.node if n.op_type == "Div")]
    np.testing.assert_allclose(divisor, actor["obs_normalizer._std"].numpy() + 0.01, rtol=1e-7)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(blob)
    report = {
        "checkpoint": str(a.checkpoint),
        "iteration": state["iter"],
        "checkpoint_sha256": hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(blob).hexdigest(),
        "official_export_weights_and_normalizer_verified": True,
        "env_state": state.get("infos", {}).get("env_state"),
    }
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
