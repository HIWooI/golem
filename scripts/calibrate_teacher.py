#!/usr/bin/env python3
"""Explicit command preprocessing folded into a teacher ONNX normalizer.

This is controller calibration, not learned improvement. PPO still receives
the original desired velocity and is evaluated against that same velocity.
Training checkpoint export remains the official Microduck runner's job.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("teacher", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--forward-gain", type=float, default=2.0)
    p.add_argument("--yaw-gain", type=float, default=2.0)
    a = p.parse_args()
    if min(a.forward_gain, a.yaw_gain) <= 0:
        raise ValueError("Command gains must be positive")
    model = onnx.load(a.teacher)
    assert [n.op_type for n in model.graph.node[:2]] == ["Sub", "Div"]
    mean_name = model.graph.node[0].input[1]
    divisor_name = model.graph.node[1].input[1]
    arrays = {t.name: numpy_helper.to_array(t).copy() for t in model.graph.initializer}
    gain = np.ones(61, np.float32)
    gain[48], gain[50] = a.forward_gain, a.yaw_gain
    assert arrays[mean_name].shape[-1] == 61
    for t in model.graph.initializer:
        if t.name in (mean_name, divisor_name):
            t.CopyFrom(numpy_helper.from_array(arrays[t.name] / gain, name=t.name))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(model)
    onnx.save(model, a.out)
    before = ort.InferenceSession(str(a.teacher))
    after = ort.InferenceSession(str(a.out))
    rng = np.random.default_rng(41)
    probes = (
        rng.normal(size=(50, 61)).astype(np.float32) * arrays[divisor_name] + arrays[mean_name]
    ) / gain
    errors = []
    for x in probes:
        expected = before.run(None, {before.get_inputs()[0].name: (x * gain)[None]})[0]
        actual = after.run(None, {after.get_inputs()[0].name: x[None]})[0]
        errors.append(float(np.max(np.abs(actual - expected))))
    assert max(errors) < 1e-5
    report = {
        "source_teacher_sha256": hashlib.sha256(a.teacher.read_bytes()).hexdigest(),
        "calibrated_teacher_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
        "forward_gain": a.forward_gain,
        "lateral_gain": 1.0,
        "yaw_gain": a.yaw_gain,
        "equivalence_max_error": max(errors),
        "method": "F_calibrated(obs) = F_original(obs with command vx and yaw scaled)",
        "learned_improvement": False,
        "evaluation_targets_unchanged": True,
    }
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
