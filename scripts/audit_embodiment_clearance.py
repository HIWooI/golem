#!/usr/bin/env python3
"""Independent, static geometry audit on coupled joint configurations.

Intersections use closed shell solids and the original CAD triangle surfaces.
This is a finite geometry audit, never a dynamic walking result.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from golem.clearance import hardware_solid, intersection
from golem.embodiment import frame, geom_world, retained_hardware, to_solid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/characters/stone_golem/embodiment"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--hardware", choices=("actual", "convex"), default="actual")
    parser.add_argument("--threshold-mm3", type=float, default=1.0)
    parser.add_argument("--random-poses", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--embodiment", type=Path, default=OUT)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/characters/stone_golem_embodiment.json"
    )
    args = parser.parse_args()
    if not np.isfinite(args.threshold_mm3) or args.threshold_mm3 < 0:
        parser.error("--threshold-mm3 must be finite and nonnegative")
    threshold_m3 = args.threshold_mm3 * 1e-9
    spec = json.loads(args.config.read_text())
    model = mujoco.MjModel.from_xml_path(
        str(ROOT / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml")
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 1)
    mujoco.mj_forward(model, data)
    home = data.qpos.copy()
    retained = retained_hardware(model, spec["remove_stock_shells"])
    cores = {}
    for geom in retained:
        body = int(model.geom_bodyid[geom])
        if args.hardware == "actual":
            solid = hardware_solid(model, data, geom)
        else:
            inv = np.linalg.inv(frame(data, body))
            pts = trimesh.transform_points(geom_world(model, data, geom), inv)
            solid = to_solid(trimesh.convex.convex_hull(pts))
        cores[geom] = (body, solid)
    shells = {}
    for file in sorted((args.embodiment / "indexed_meshes").glob("*.npz")):
        item = np.load(file)
        body = model.body(str(item["link"])).id
        mesh = trimesh.Trimesh(item["vertices"], item["faces"], process=False)
        shells[file.stem] = (body, to_solid(mesh))
    poses = [("stand", home.copy())]
    for seed in range(args.seed_start, args.seed_start + args.random_poses):
        rng = np.random.default_rng(seed)
        pose = home.copy()
        for joint, delta in spec["operating_offsets_rad"].items():
            j = model.joint(joint).id
            i = model.jnt_qposadr[j]
            pose[i] = np.clip(pose[i] + rng.uniform(-delta, delta), *model.jnt_range[j])
        poses.append((str(seed), pose))
    trajectory_info = None
    if args.trajectory:
        saved = np.load(args.trajectory)
        candidates = saved["qpos"].reshape(-1, model.nq).copy()
        candidates[:, :7] = home[:7]  # remove global pose; preserve relative joint geometry
        scale = np.array(
            [
                spec["operating_offsets_rad"].get(model.joint(i).name, 1.0)
                for i in range(1, model.njnt)
            ]
        )
        features = (candidates[:, 7:] - home[7:]) / scale
        # Farthest-point samples cover extremes and varied poses, not just easy frames.
        distance = np.sum(features**2, axis=1)
        selected = []
        for _ in range(min(args.samples, len(candidates))):
            i = int(np.argmax(distance))
            if distance[i] < 1e-12:
                break
            selected.append(i)
            distance = np.minimum(distance, np.sum((features - features[i]) ** 2, axis=1))
        poses = [(f"trajectory_{i}", candidates[i]) for i in selected]
        trajectory_info = {
            "path": str(args.trajectory),
            "candidate_frames": len(candidates),
            "selection": "farthest point in normalized joint-angle space",
            "sample_indices": selected,
            "fraction_inside_original_joint_envelope": float(
                (np.abs(features) <= 1).all(axis=1).mean()
            ),
            "max_abs_normalized_joint_offset": np.max(np.abs(features), axis=0).tolist(),
        }
    reports = []
    for label, pose in poses:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        hw = {
            geom: (body, solid.transform(frame(data, body)[:3]))
            for geom, (body, solid) in cores.items()
        }
        shell_world = {
            name: (body, solid.transform(frame(data, body)[:3]))
            for name, (body, solid) in shells.items()
        }
        hits = []
        maximum_hardware_volume = 0.0
        for name, (body, shell) in shell_world.items():
            for geom, (core_body, core) in hw.items():
                overlap = intersection(shell, core)
                volume = overlap.volume()
                maximum_hardware_volume = max(maximum_hardware_volume, volume)
                if volume > threshold_m3:
                    local = overlap.transform(np.linalg.inv(frame(data, body))[:3])
                    hits.append(
                        {
                            "shell": name,
                            "hardware_link": model.body(core_body).name,
                            "hardware_geom": int(geom),
                            "volume_mm3": volume * 1e9,
                            "bounds_in_shell_link_m": list(local.bounding_box()),
                        }
                    )
        shell_hits = []
        maximum_shell_volume = 0.0
        names = list(shell_world)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                if shell_world[a][0] == shell_world[b][0]:
                    continue
                volume = intersection(shell_world[a][1], shell_world[b][1]).volume()
                maximum_shell_volume = max(maximum_shell_volume, volume)
                if volume > threshold_m3:
                    shell_hits.append({"a": a, "b": b, "volume_mm3": volume * 1e9})
        reports.append(
            {
                "pose": label,
                "hardware_intersections": hits,
                "cross_link_shell_intersections": shell_hits,
                "maximum_hardware_overlap_mm3": maximum_hardware_volume * 1e9,
                "maximum_cross_link_overlap_mm3": maximum_shell_volume * 1e9,
                "pass": not hits and not shell_hits,
            }
        )
        print(label, len(hits), len(shell_hits), flush=True)
    result = {
        "schema_version": 2,
        "method": f"boolean intersection against {args.hardware} CAD triangle geometry",
        "hardware_representation": args.hardware,
        "hardware_geoms_checked": len(cores),
        "cad_meshes_validated_watertight": args.hardware == "actual",
        "embodiment_robot_sha256": hashlib.sha256(
            (args.embodiment / "robot.xml").read_bytes()
        ).hexdigest(),
        "threshold_mm3": args.threshold_mm3,
        "poses": len(poses),
        "success_count": sum(r["pass"] for r in reports),
        "maximum_observed_overlap_mm3": max(
            (
                max(r["maximum_hardware_overlap_mm3"], r["maximum_cross_link_overlap_mm3"])
                for r in reports
            ),
            default=0.0,
        ),
        "operating_offsets_rad": spec["operating_offsets_rad"],
        "reports": reports,
        "full_joint_limits_verified": False,
        "dynamic_walking_verified": False,
        "trajectory": trajectory_info,
        "limits": "Finite poses of supplied CAD, not physical metrology. Touching surfaces and manufacturing clearance need separate checks. Convex mode is conservative. Does not certify all configurations, fastening, cables, or wall thickness.",
    }
    output = args.output or args.embodiment / "clearance_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
