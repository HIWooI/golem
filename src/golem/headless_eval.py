from __future__ import annotations

import importlib.util
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


def _load_inference_module(upstream_root: Path):
    source = upstream_root / "scripts" / "infer_policy.py"
    if not source.exists():
        raise FileNotFoundError(source)
    spec = importlib.util.spec_from_file_location("microduck_infer_policy", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _command_at(time_s: float, duration_s: float) -> tuple[float, float, float, str]:
    phase = time_s / duration_s
    if phase < 0.1:
        return 0.0, 0.0, 0.0, "stand"
    if phase < 0.4:
        return 0.15, 0.0, 0.0, "forward"
    if phase < 0.6:
        return 0.0, 0.0, 0.5, "turn_left"
    if phase < 0.8:
        return 0.0, 0.0, -0.5, "turn_right"
    return 0.0, 0.0, 0.0, "stand"


def motion_response(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Reject standing still even if the reference controller also stands still.

    Minimum useful response for the fixed 0.15 m/s, +/-0.5 rad/s protocol:
    0.05 m/s forward and 0.1 rad/s in each requested turning direction.
    These are absolute gates, independent of relative baseline RMSE.
    """
    thresholds = {"forward": (0, 1, 0.05), "turn_left": (2, 1, 0.1), "turn_right": (2, -1, 0.1)}
    phases = {}
    for phase, (axis, sign, minimum) in thresholds.items():
        rows = [row for row in samples if row["phase"] == phase]
        speed = float(np.mean([row["velocity"][axis] for row in rows])) if rows else 0.0
        phases[phase] = {
            "mean_velocity": speed,
            "minimum_signed_velocity": minimum,
            "pass": bool(rows and math.isfinite(speed) and sign * speed >= minimum),
        }
    return {"phases": phases, "pass": all(row["pass"] for row in phases.values())}


def evaluate_policy(
    *,
    scene_path: Path,
    policy_path: Path,
    upstream_root: Path,
    output_path: Path,
    duration_s: float,
    use_bam: bool,
    seed: int | None = None,
    video_path: Path | None = None,
    control_delay_steps: int = 0,
    joint_velocity_delay_steps: int = 0,
    trajectory_path: Path | None = None,
) -> dict[str, Any]:
    if control_delay_steps < 0 or joint_velocity_delay_steps < 0:
        raise ValueError("Delays must be non-negative control steps")
    manifest_path = scene_path.parent / "manifest.json"
    if (
        manifest_path.exists()
        and json.loads(manifest_path.read_text()).get("physics_ready") is False
    ):
        raise ValueError(
            "Geometry prototype is not physics-ready: validate collision geometry before walking evaluation"
        )
    import mujoco

    infer = _load_inference_module(upstream_root)
    if use_bam:
        bam_model = infer.load_bam_model(infer.BAM_KP_FW, 7.4, None)
        model, data, bam_ctrl, _ = infer.load_mujoco_with_bam(
            str(scene_path.resolve()), bam_model, 0.005, 0.1, infer.BAM_VIN_MIN
        )
    else:
        model = mujoco.MjModel.from_xml_path(str(scene_path.resolve()))
        model.opt.timestep = 0.005
        data = mujoco.MjData(model)
        bam_ctrl = None

    policy = infer.PolicyInference(
        model,
        data,
        bam_ctrl=bam_ctrl,
        walking_onnx_path=str(policy_path.resolve()),
        action_scale=1.0,
        use_projected_gravity=True,
        new_cmd_obs=True,
        delay_min_lag=control_delay_steps,
        delay_max_lag=control_delay_steps,
    )

    freejoint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    qpos_adr = int(model.jnt_qposadr[freejoint_id])
    qvel_adr = int(model.jnt_dofadr[freejoint_id])
    rng = np.random.default_rng(seed) if seed is not None else None
    initial_yaw_rad = float(rng.uniform(-math.radians(2), math.radians(2))) if rng else 0.0
    data.qpos[qpos_adr : qpos_adr + 7] = [
        0.0,
        0.0,
        0.125,
        math.cos(initial_yaw_rad / 2.0),
        0.0,
        0.0,
        math.sin(initial_yaw_rad / 2.0),
    ]
    joint_noise = (
        rng.uniform(-math.radians(0.5), math.radians(0.5), len(policy.joint_qpos_indices))
        if rng
        else np.zeros(len(policy.joint_qpos_indices))
    )
    for index, joint_qpos in enumerate(policy.joint_qpos_indices):
        data.qpos[joint_qpos] = policy.default_pose[index] + joint_noise[index]
    initial_qvel = np.zeros(6, dtype=float)
    if rng:
        initial_qvel[:3] = rng.uniform(-0.02, 0.02, 3)
        initial_qvel[3:] = rng.uniform(-0.05, 0.05, 3)
        data.qvel[qvel_adr : qvel_adr + 6] = initial_qvel
    if bam_ctrl is not None:
        bam_ctrl.reset(data.qpos)
    policy.set_position_targets(policy.default_pose)
    mujoco.mj_forward(model, data)

    raw_joint_velocity = policy.get_joint_vel
    velocity_history = deque(
        [raw_joint_velocity().copy() for _ in range(joint_velocity_delay_steps + 1)],
        maxlen=joint_velocity_delay_steps + 1,
    )
    if joint_velocity_delay_steps:
        policy.get_joint_vel = lambda: velocity_history[0].copy()

    observation = policy.get_observations()
    if observation.shape != (61,):
        raise RuntimeError(f"expected 61 observations, got {observation.shape}")

    trunk_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    shell_geoms = {
        geom_id
        for geom_id in range(model.ngeom)
        if (
            (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith("golem_")
            and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").endswith(
                "_collision"
            )
        )
    }

    decimation = 4
    control_dt = decimation * model.opt.timestep
    control_steps = math.ceil(duration_s / control_dt)
    renderer = None
    video_writer = None
    render_every = 2
    scene_manifest = scene_path.parent / "manifest.json"
    canonical_skin = scene_manifest.exists() and "CAD-constrained" in json.loads(
        scene_manifest.read_text()
    ).get("conversion", "")
    video_label = (
        "GOLEM CAD shell / Microduck / MuJoCo BAM"
        if canonical_skin
        else "GOLEM procedural physics proxy"
    )
    if scene_manifest.exists() and "actual Tripo" in json.loads(scene_manifest.read_text()).get(
        "conversion", ""
    ):
        video_label = "GOLEM shaped shell / Microduck / MuJoCo BAM"
    if video_path is not None:
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        camera.trackbodyid = trunk_id
        camera.distance = 0.5
        camera.azimuth = 135
        camera.elevation = -15
        video_writer = imageio.get_writer(
            video_path,
            fps=25,
            codec="libx264",
            quality=8,
            macro_block_size=16,
        )
    samples: list[dict[str, Any]] = []
    recorded_poses = []
    forbidden_contacts = 0
    shell_contact_counts: dict[str, int] = {}
    first_fall_s: float | None = None
    nan_detected = False
    active_command: tuple[float, float, float] | None = None
    saturation_run_steps = 0
    max_saturation_run_steps = 0

    limited = np.flatnonzero(model.actuator_forcelimited)
    force_limits = (
        np.maximum(
            np.abs(model.actuator_forcerange[limited, 0]), model.actuator_forcerange[limited, 1]
        )
        if len(limited)
        else np.empty(0)
    )

    for control_step in range(control_steps):
        time_s = control_step * control_dt
        cmd_x, cmd_y, cmd_yaw, phase = _command_at(time_s, duration_s)
        command = (cmd_x, cmd_y, cmd_yaw)
        if command != active_command:
            policy.set_vel_cmd(*command)
            active_command = command
        velocity_history.append(raw_joint_velocity())
        action = policy.infer()
        if not np.all(np.isfinite(action)):
            nan_detected = True
            break
        policy.apply_action(action)
        for _ in range(decimation):
            if bam_ctrl is not None:
                bam_ctrl.update()
            mujoco.mj_step(model, data)

        saturated = bool(len(limited) and np.any(np.abs(data.ctrl[limited]) >= 0.98 * force_limits))
        saturation_run_steps = saturation_run_steps + 1 if saturated else 0
        max_saturation_run_steps = max(max_saturation_run_steps, saturation_run_steps)

        quaternion = data.xquat[trunk_id]
        rotation = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(rotation, quaternion)
        upright = float(rotation.reshape(3, 3)[2, 2])
        trunk_z = float(data.xpos[trunk_id, 2])
        if first_fall_s is None and (trunk_z < 0.065 or upright < 0.45):
            first_fall_s = float(time_s)

        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            if (
                contact.geom1 in shell_geoms
                and contact.geom2 == floor_id
                or contact.geom2 in shell_geoms
                and contact.geom1 == floor_id
            ):
                forbidden_contacts += 1
                shell_id = contact.geom1 if contact.geom1 in shell_geoms else contact.geom2
                shell_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, shell_id)
                shell_contact_counts[shell_name] = shell_contact_counts.get(shell_name, 0) + 1

        yaw = math.atan2(
            2.0 * (quaternion[0] * quaternion[3] + quaternion[1] * quaternion[2]),
            1.0 - 2.0 * (quaternion[2] ** 2 + quaternion[3] ** 2),
        )
        world_vx, world_vy = data.qvel[qvel_adr : qvel_adr + 2]
        body_vx = math.cos(yaw) * world_vx + math.sin(yaw) * world_vy
        body_vy = -math.sin(yaw) * world_vx + math.cos(yaw) * world_vy
        samples.append(
            {
                "time_s": float(time_s),
                "phase": phase,
                "command": [cmd_x, cmd_y, cmd_yaw],
                "velocity": [float(body_vx), float(body_vy), float(data.qvel[qvel_adr + 5])],
                "trunk_z_m": trunk_z,
                "upright_cos": upright,
            }
        )
        if trajectory_path is not None and control_step % 2 == 0:
            recorded_poses.append(data.qpos.copy())
        if renderer is not None and video_writer is not None and control_step % render_every == 0:
            from PIL import Image, ImageDraw

            renderer.update_scene(data, camera=camera)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((12, 12, 440, 78), fill=(10, 18, 26))
            draw.text((22, 20), video_label, fill=(255, 255, 255))
            draw.text(
                (22, 39),
                f"{phase}  cmd=({cmd_x:+.2f}, {cmd_y:+.2f}, {cmd_yaw:+.2f})",
                fill=(126, 226, 255),
            )
            draw.text(
                (22, 58),
                f"measured vx={body_vx:+.3f} m/s  wz={data.qvel[qvel_adr + 5]:+.3f} rad/s",
                fill=(255, 214, 140),
            )
            video_writer.append_data(np.asarray(frame))

    if video_writer is not None:
        video_writer.close()
    if renderer is not None:
        renderer.close()
    if trajectory_path is not None:
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        phase_indices = {"stand": 0, "forward": 1, "turn_left": 2, "turn_right": 3}
        np.savez_compressed(
            trajectory_path,
            qpos=np.asarray(recorded_poses)[:, None, :],
            velocity=np.asarray([row["velocity"] for row in samples])[:, None, :],
            command=np.asarray([row["command"] for row in samples]),
            phase=np.asarray([phase_indices[row["phase"]] for row in samples]),
            dt=control_dt,
            qpos_stride=2,
            env_origins=np.zeros((1, 3)),
        )

    commands = np.asarray([sample["command"] for sample in samples], dtype=float)
    velocities = np.asarray([sample["velocity"] for sample in samples], dtype=float)
    rmse = (
        np.sqrt(np.mean((velocities - commands) ** 2, axis=0)).tolist()
        if len(samples)
        else [math.nan, math.nan, math.nan]
    )
    stability_pass = bool(
        not nan_detected
        and first_fall_s is None
        and forbidden_contacts == 0
        and max_saturation_run_steps * control_dt <= 0.5
    )
    motion = motion_response(samples)
    result = {
        "schema_version": 2,
        "scene": str(scene_path.resolve()),
        "policy": str(policy_path.resolve()),
        "actuator_model": "BAM M6 XL330" if use_bam else "legacy XML position actuator",
        "control_delay_steps": control_delay_steps,
        "joint_velocity_delay_steps": joint_velocity_delay_steps,
        "duration_requested_s": duration_s,
        "duration_completed_s": samples[-1]["time_s"] if samples else 0.0,
        "evaluation_seed": seed,
        "initial_perturbation": {
            "yaw_rad": initial_yaw_rad,
            "joint_noise_rad": joint_noise.tolist(),
            "base_qvel": initial_qvel.tolist(),
        },
        "observation_shape": list(observation.shape),
        "action_shape": [14],
        "velocity_rmse": {"x_m_s": rmse[0], "y_m_s": rmse[1], "yaw_rad_s": rmse[2]},
        "first_fall_s": first_fall_s,
        "forbidden_shell_floor_contact_steps": forbidden_contacts,
        "shell_contact_counts": shell_contact_counts,
        "max_actuator_saturation_s": max_saturation_run_steps * control_dt,
        "actuator_saturation_limit_s": 0.5,
        "nan_detected": nan_detected,
        "smoke_pass": stability_pass,
        "motion_response": motion,
        "walking_pass": stability_pass and motion["pass"],
        "samples": samples,
        "boundary": (
            "single deterministic rollout; does not satisfy the 20-trial simulation_verified gate"
        ),
        "video": str(video_path.resolve()) if video_path else None,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def evaluate_battery(
    *,
    scene_path: Path,
    policy_path: Path,
    upstream_root: Path,
    output_path: Path,
    duration_s: float,
    use_bam: bool,
    trials: int,
    seed_start: int,
    baseline_path: Path | None = None,
    control_delay_steps: int = 0,
    joint_velocity_delay_steps: int = 0,
) -> dict[str, Any]:
    if trials < 1:
        raise ValueError("trials must be at least 1")
    trial_dir = output_path.parent / f"{output_path.stem}_trials"
    trial_results = []
    for trial_index in range(trials):
        seed = seed_start + trial_index
        trial_results.append(
            evaluate_policy(
                scene_path=scene_path,
                policy_path=policy_path,
                upstream_root=upstream_root,
                output_path=trial_dir / f"trial_{trial_index:02d}.json",
                duration_s=duration_s,
                use_bam=use_bam,
                seed=seed,
                control_delay_steps=control_delay_steps,
                joint_velocity_delay_steps=joint_velocity_delay_steps,
            )
        )

    successes = sum(result["walking_pass"] for result in trial_results)
    rmse = np.asarray(
        [
            [
                result["velocity_rmse"]["x_m_s"],
                result["velocity_rmse"]["y_m_s"],
                result["velocity_rmse"]["yaw_rad_s"],
            ]
            for result in trial_results
        ],
        dtype=float,
    )
    mean_rmse = {
        "x_m_s": float(rmse[:, 0].mean()),
        "y_m_s": float(rmse[:, 1].mean()),
        "yaw_rad_s": float(rmse[:, 2].mean()),
    }
    baseline_comparison = None
    speed_gate_pass = None
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_rmse = baseline["mean_velocity_rmse"]
        ratios = {
            key: mean_rmse[key] / baseline_rmse[key] if baseline_rmse[key] > 1e-12 else math.inf
            for key in mean_rmse
        }
        speed_gate_pass = all(ratio <= 1.25 for ratio in ratios.values())
        baseline_comparison = {
            "baseline_file": str(baseline_path.resolve()),
            "rmse_ratio": ratios,
            "limit_ratio": 1.25,
            "pass": speed_gate_pass,
        }

    success_gate_pass = trials == 20 and successes >= 18
    aggregate = {
        "schema_version": 2,
        "scene": str(scene_path.resolve()),
        "policy": str(policy_path.resolve()),
        "actuator_model": "BAM M6 XL330" if use_bam else "legacy XML position actuator",
        "trial_count": trials,
        "duration_per_trial_s": duration_s,
        "seed_start": seed_start,
        "success_count": int(successes),
        "stability_success_count": sum(result["smoke_pass"] for result in trial_results),
        "motion_success_count": sum(result["motion_response"]["pass"] for result in trial_results),
        "success_rate": float(successes / trials),
        "completion_gate": "18/20" if trials == 20 else "informational",
        "success_gate_pass": success_gate_pass,
        "speed_gate_pass": speed_gate_pass,
        "completion_gate_pass": bool(
            success_gate_pass and (speed_gate_pass is None or speed_gate_pass)
        ),
        "mean_velocity_rmse": mean_rmse,
        "baseline_comparison": baseline_comparison,
        "evaluation_protocol": {
            "command_schedule_fraction": {
                "stand_start": [0.0, 0.1],
                "forward_0.15_m_s": [0.1, 0.4],
                "turn_left_0.5_rad_s": [0.4, 0.6],
                "turn_right_0.5_rad_s": [0.6, 0.8],
                "stand_end": [0.8, 1.0],
            },
            "initial_randomization": {
                "yaw_deg": [-2.0, 2.0],
                "joint_position_deg": [-0.5, 0.5],
                "base_linear_velocity_m_s": [-0.02, 0.02],
                "base_angular_velocity_rad_s": [-0.05, 0.05],
            },
            "failure_thresholds": {
                "minimum_forward_mean_m_s": 0.05,
                "minimum_signed_turn_mean_rad_s": 0.1,
                "trunk_height_below_m": 0.065,
                "upright_cos_below": 0.45,
                "continuous_actuator_saturation_over_s": 0.5,
                "forbidden_shell_floor_contacts": 0,
                "nan_allowed": False,
            },
        },
        "failures": [
            {
                "trial_index": index,
                "seed": result["evaluation_seed"],
                "first_fall_s": result["first_fall_s"],
                "forbidden_shell_floor_contact_steps": result[
                    "forbidden_shell_floor_contact_steps"
                ],
                "max_actuator_saturation_s": result["max_actuator_saturation_s"],
                "nan_detected": result["nan_detected"],
                "motion_response": result["motion_response"],
            }
            for index, result in enumerate(trial_results)
            if not result["walking_pass"]
        ],
        "trial_files": [
            str((trial_dir / f"trial_{index:02d}.json").resolve()) for index in range(trials)
        ],
        "boundary": (
            "small randomized initial-state robustness battery; fabrication and hardware "
            "verification remain separate"
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    return aggregate
