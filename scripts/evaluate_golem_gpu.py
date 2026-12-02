#!/usr/bin/env python3
"""Fixed 30-second command sequence, no automatic respawns, 20 held-out envs."""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from train_golem import (
    ManagerBasedRlEnv,
    MicroduckOnPolicyRunner,
    MicroduckRlCfg,
    RslRlVecEnvWrapper,
    configure_torch_backends,
    make_cfg,
    shell_contact,
    warm_start,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asset", type=Path)
    p.add_argument("--teacher", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--num-envs", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_torch_backends()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    cfg = make_cfg(args.asset, args.num_envs, evaluation=True)
    cfg.seed = args.seed
    cfg.terminations = {}  # record falls; never let auto-respawn hide them
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.125, 0.125),
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (-0.035, 0.035),
    }
    cfg.events["reset_base"].params["velocity_range"] = {
        k: (-0.02, 0.02) for k in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.00872665, 0.00872665)
    cfg.events["reset_robot_joints"].params["velocity_range"] = (0.0, 0.0)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    agent = copy.deepcopy(MicroduckRlCfg)
    agent.logger = "tensorboard"
    agent.upload_model = False
    wrapped = RslRlVecEnvWrapper(env)
    runner = MicroduckOnPolicyRunner(wrapped, asdict(agent), None, "cuda:0")
    if args.checkpoint:
        runner.load(str(args.checkpoint))
    else:
        warm_start(runner.alg.get_policy(), args.teacher)
    actor = runner.get_inference_policy()
    obs = wrapped.get_observations()
    robot = env.scene["robot"]
    initial_joint_error = (robot.data.joint_pos - robot.data.default_joint_pos).abs().max().item()
    assert initial_joint_error < 0.009, f"Evaluation did not start at HOME: {initial_joint_error}"
    command = env.command_manager.get_term("twist")
    n = args.num_envs
    dt = env.step_dt
    failed = torch.zeros(n, dtype=torch.bool, device=env.device)
    shell_hit = failed.clone()
    velocities, poses, commands, phases, heights, tilts = [], [], [], [], [], []
    first_failure = np.full(n, np.nan)
    with torch.inference_mode():
        for step in range(round(30 / dt)):
            t = step * dt
            phase = 0 if t < 3 else 1 if t < 12 else 2 if t < 18 else 3 if t < 24 else 4
            cmd = (
                [0.15, 0.0, 0.0]
                if phase == 1
                else [0.0, 0.0, 0.5]
                if phase == 2
                else [0.0, 0.0, -0.5]
                if phase == 3
                else [0.0, 0.0, 0.0]
            )
            command.is_standing_env[:] = False
            command.vel_command_b[:] = torch.tensor(cmd, device=env.device)
            command.vel_command_w[:] = command.vel_command_b
            command.time_left[:] = 1000.0
            obs["actor"][:, -13:-10] = command.vel_command_b
            obs, _, _, _ = wrapped.step(actor(obs))
            z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
            upright = -robot.data.projected_gravity_b[:, 2]
            v = torch.stack(
                (
                    robot.data.root_link_lin_vel_b[:, 0],
                    robot.data.root_link_lin_vel_b[:, 1],
                    robot.data.root_link_ang_vel_b[:, 2],
                ),
                dim=-1,
            )
            bad = (z < 0.065) | (upright < 0.45) | ~torch.isfinite(v).all(dim=-1)
            hit = shell_contact(env) if args.asset else torch.zeros_like(bad)
            new_bad = ((bad | hit) & ~failed).cpu().numpy()
            first_failure[new_bad] = t
            failed |= bad | hit
            shell_hit |= hit
            velocities.append(v.cpu().numpy())
            heights.append(z.cpu().numpy())
            tilts.append(upright.cpu().numpy())
            commands.append(cmd)
            phases.append(phase)
            if step % 2 == 0:
                poses.append(env.sim.data.qpos.cpu().numpy().copy())
            if step % 250 == 0:
                print(f"EVAL_PROGRESS {t:.1f}s failed={int(failed.sum())}/{n}", flush=True)
    v = np.asarray(velocities)
    phases = np.asarray(phases)
    forward = v[phases == 1, :, 0].mean(axis=0)
    left = v[phases == 2, :, 2].mean(axis=0)
    right = v[phases == 3, :, 2].mean(axis=0)
    success = ~failed.cpu().numpy() & (forward >= 0.05) & (left >= 0.1) & (right <= -0.1)
    report = {
        "engine": "MuJoCo Warp, matched training model",
        "seed": args.seed,
        "checkpoint": str(args.checkpoint),
        "asset": str(args.asset),
        "num_trials": n,
        "duration_s": 30,
        "dt": dt,
        "no_auto_resets": True,
        "protocol_version": 2,
        "initial_joint_error_max_rad": initial_joint_error,
        "imu_misalignment_deg": 0,
        "actuator_delay_ms": 20,
        "joint_velocity_delay_ms": 20,
        "evaluation_scope": "motion_and_contact_gate; not the full G1 acceptance battery",
        "gates_not_measured": [
            "continuous motor saturation",
            "stock-relative velocity RMSE",
            "shell self-interference",
        ],
        "stability_passes": int((~failed).sum()),
        "walking_passes": int(success.sum()),
        "pass": bool(success.sum() >= 0.9 * n),
        "trials": [
            {
                "index": i,
                "forward_m_s": float(forward[i]),
                "left_rad_s": float(left[i]),
                "right_rad_s": float(right[i]),
                "first_failure_s": None if np.isnan(first_failure[i]) else float(first_failure[i]),
                "shell_contact": bool(shell_hit[i]),
                "pass": bool(success[i]),
            }
            for i in range(n)
        ],
        "limitations": "Simulation only; shell self-contact, hardware transfer and fabrication unverified. CPU BAM evaluation is a separate transfer check.",
    }
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.out / "trajectory.npz",
        velocity=v,
        command=commands,
        phase=phases,
        qpos=np.asarray(poses),
        height=heights,
        upright=tilts,
        dt=dt,
        qpos_stride=2,
        env_origins=env.scene.env_origins.cpu().numpy(),
    )
    print("GOLEM_EVAL", json.dumps(report), flush=True)
    env.close()


if __name__ == "__main__":
    main()
