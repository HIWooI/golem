from __future__ import annotations

import json

import pytest

from golem.headless_eval import _command_at, evaluate_policy, motion_response


def test_command_schedule_covers_all_required_phases() -> None:
    duration = 30.0
    assert _command_at(0.0, duration)[3] == "stand"
    assert _command_at(3.0, duration)[3] == "forward"
    assert _command_at(12.0, duration)[3] == "turn_left"
    assert _command_at(18.0, duration)[3] == "turn_right"
    assert _command_at(24.0, duration)[3] == "stand"


def test_stationary_robot_cannot_pass_walking_even_with_perfect_stability():
    samples = [
        {"phase": phase, "velocity": [0, 0, 0]} for phase in ["forward", "turn_left", "turn_right"]
    ]
    assert not motion_response(samples)["pass"]


def test_geometry_preview_cannot_be_mislabeled_as_walking_evaluation(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"physics_ready": False}))
    with pytest.raises(ValueError, match="not physics-ready"):
        evaluate_policy(
            scene_path=tmp_path / "scene.xml",
            policy_path=tmp_path / "policy.onnx",
            upstream_root=tmp_path,
            output_path=tmp_path / "result.json",
            duration_s=30,
            use_bam=True,
        )


def test_motion_gate_requires_both_turn_directions_and_forward_progress():
    samples = [
        {"phase": "forward", "velocity": [0.12, 0, 0]},
        {"phase": "turn_left", "velocity": [0, 0, 0.4]},
        {"phase": "turn_right", "velocity": [0, 0, -0.4]},
    ]
    assert motion_response(samples)["pass"]
    samples[-1]["velocity"][-1] = 0.4
    assert not motion_response(samples)["pass"]
    assert not motion_response(samples[:2])["pass"]
