#!/usr/bin/env python3
"""Check every saved trajectory pose for the three CAD pairs repaired in r3.

This complements the all-pair sampled audit. It is not continuous collision
detection and does not replace the all-pair audit for unknown interference.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from golem.clearance import hardware_solid, intersection
from golem.embodiment import frame, to_solid

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("rock_torso_1", 66), ("rock_head_0", 37), ("rock_torso_1", 73)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embodiment", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    model = mujoco.MjModel.from_xml_path(
        str(ROOT / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml")
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 1)
    mujoco.mj_forward(model, data)
    home = data.qpos.copy()
    pairs = []
    for name, geom in PAIRS:
        mesh = np.load(a.embodiment / "indexed_meshes" / f"{name}.npz")
        body = model.body(str(mesh["link"])).id
        shell = to_solid(trimesh.Trimesh(mesh["vertices"], mesh["faces"], process=False))
        core_body = int(model.geom_bodyid[geom])
        core = hardware_solid(model, data, geom)
        pairs.append((name, geom, body, shell, core_body, core))
    saved = np.load(a.trajectory)
    qpos = saved["qpos"].reshape(-1, model.nq)
    maximum = [0.0] * len(pairs)
    worst_index = [None] * len(pairs)
    failed_poses = set()
    threshold_mm3 = 1e-6
    for index, pose in enumerate(qpos):
        data.qpos[:] = pose
        data.qpos[:7] = home[:7]
        mujoco.mj_forward(model, data)
        for i, (_, _, body, shell, core_body, core) in enumerate(pairs):
            # Transform the hardware into the shell frame to preserve precision.
            relative = np.linalg.inv(frame(data, body)) @ frame(data, core_body)
            volume = max(0.0, intersection(shell, core.transform(relative[:3])).volume() * 1e9)
            if volume > maximum[i]:
                maximum[i], worst_index[i] = volume, index
            if volume > threshold_mm3:
                failed_poses.add(index)
        if index % 1000 == 0:
            print(index, maximum, flush=True)
    result = {
        "method": "actual CAD Boolean intersection for repaired pairs at every saved pose",
        "trajectory_sha256": hashlib.sha256(a.trajectory.read_bytes()).hexdigest(),
        "embodiment_robot_sha256": hashlib.sha256(
            (a.embodiment / "robot.xml").read_bytes()
        ).hexdigest(),
        "poses": len(qpos),
        "pairs": [
            {"shell": name, "hardware_geom": geom, "hardware_link": model.body(core_body).name,
             "maximum_overlap_mm3": maximum[i], "worst_flat_index": worst_index[i]}
            for i, (name, geom, _, _, core_body, _) in enumerate(pairs)
        ],
        "threshold_mm3": threshold_mm3,
        "success_count": len(qpos) - len(failed_poses),
        "failed_flat_indices": sorted(failed_poses),
        "maximum_observed_overlap_mm3": max(maximum),
        "limit": "Only the three repaired pairs; finite saved time samples, not continuous motion or physical metrology.",
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
