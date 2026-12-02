#!/usr/bin/env python3
"""Bounded PPO adaptation using the pinned official Microduck/mjlab recipe.

Run inside third_party/microduck_rl's Linux/CUDA environment. No cloud logging
or publishing. ONNX warm start imports weights AND normalization, then checks
parity. Checkpoints/exports use the official mjlab runner.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("WANDB_MODE", "offline")

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from onnx import numpy_helper
from tensordict import TensorDict


def load_spec(path):
    spec = mujoco.MjSpec.from_file(str(path))
    for geom in spec.geoms:
        if geom.name in ("left_foot_collision", "right_foot_collision"):
            geom.condim = 3
            geom.priority = 1
            geom.friction = [1.0, 0.005, 0.0001]
    return spec


def shell_contact(env):
    found = env.scene["shell_ground"].data.found
    return found.reshape(env.num_envs, -1).any(dim=1)


def shell_contact_cost(env):
    return shell_contact(env).float()


def directional_motion(env):
    """Bounded reward for measured motion in the requested direction.

    Exact zero commands earn zero here. Overspeed cannot increase this bonus;
    the existing Gaussian tracking terms still penalize overshoot.
    """
    cmd = env.command_manager.get_command("twist")
    robot = env.scene["robot"]
    v = torch.nan_to_num(robot.data.root_link_lin_vel_b[:, :2])
    w = torch.nan_to_num(robot.data.root_link_ang_vel_b[:, 2])
    linear = cmd[:, :2].norm(dim=-1) > 0.08
    angular = cmd[:, 2].abs() > 0.15
    lin_score = (
        (v * cmd[:, :2]).sum(dim=-1) / cmd[:, :2].square().sum(dim=-1).clamp_min(0.0064)
    ).clamp(-1, 1)
    yaw_score = (w * cmd[:, 2] / cmd[:, 2].square().clamp_min(0.0225)).clamp(-1, 1)
    return (lin_score * linear + yaw_score * angular) / (
        linear.float() + angular.float()
    ).clamp_min(1)


class StartStopCommand(VelocityCommandCommandOnly):
    """Half the training envs must initiate gait after three seconds at rest."""

    def _update_command(self):
        super()._update_command()
        selected = torch.arange(self.num_envs, device=self.device) % 2 == 0
        t = self._env.episode_length_buf * self._env.step_dt
        forward = (t >= 3) & (t < 12)
        left = (t >= 12) & (t < 18)
        right = (t >= 18) & (t < 24)
        desired = torch.zeros_like(self.vel_command_b)
        desired[:, 0] = forward.float() * 0.15
        desired[:, 2] = left.float() * 0.5 - right.float() * 0.5
        self.vel_command_b[selected] = desired[selected]
        self.vel_command_w[selected] = desired[selected]
        self.is_standing_env[selected] = ~(forward | left | right)[selected]
        self.is_world_env[selected] = False


@dataclass(kw_only=True)
class StartStopCfg(VelocityCommandCommandOnlyCfg):
    def build(self, env):
        return StartStopCommand(self, env)


def make_cfg(asset, num_envs, *, evaluation=False, profile="adapt"):
    cfg = make_microduck_velocity_env_cfg()
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = 31.0 if evaluation else 20.0
    cfg.sim.nconmax = 160
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30
    if asset is not None:
        manifest = json.loads((asset.parent / "manifest.json").read_text())
        if not manifest["physics_ready"]:
            raise ValueError("Refusing a visual-only asset")
        robot = copy.deepcopy(cfg.scene.entities["robot"])
        robot.spec_fn = partial(load_spec, asset)
        # CollisionCfg defaults would overwrite the cavity-aware mask assignment.
        robot.collisions = ()
        cfg.scene.entities["robot"] = robot
        cfg.scene.sensors += (
            ContactSensorCfg(
                name="shell_ground",
                primary=ContactMatch(mode="geom", pattern="golem_.*_collision", entity="robot"),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found",),
                reduce="none",
                num_slots=1,
            ),
        )
        cfg.rewards["shell_contact"] = RewardTermCfg(func=shell_contact_cost, weight=-2.0)
        cfg.terminations["shell_contact"] = TerminationTermCfg(func=shell_contact)
    # Keep the official motor, delays, noise, DR, NaN guard, and gait rewards.
    # Adaptation focuses on locomotion with a small head/body command envelope.
    for name in ("standing_envs", "head_pose_range", "body_pose_range", "action_rate_weight"):
        cfg.curriculum.pop(name, None)
    cmd = cfg.commands["twist"]
    cmd.rel_standing_envs = 0.20
    cmd.rel_turn_in_place_envs = 0.30
    cmd.ranges.lin_vel_x = (-0.25, 0.25)
    cmd.ranges.lin_vel_y = (-0.05, 0.05)
    cmd.ranges.ang_vel_z = (-0.7, 0.7)
    cmd.resampling_time_range = (3.0, 6.0)
    cfg.rewards["action_rate_l2"].weight = -0.2
    cfg.rewards["track_linear_velocity"].params["std"] = 0.15
    cfg.rewards["track_angular_velocity"].params["std"] = 0.35
    if profile in ("motion", "startstop"):
        cfg.rewards["directional_motion"] = RewardTermCfg(func=directional_motion, weight=1.0)
        cfg.rewards["track_linear_velocity"].weight = 4.0
        cfg.rewards["track_angular_velocity"].weight = 3.0
        cfg.rewards["pose"].weight = 0.3
        cfg.rewards["action_rate_l2"].weight = -0.08
        for name in ("base_ang_vel", "projected_gravity"):
            cfg.observations["actor"].terms[name].params["max_angle_deg"] = 2.0
    if profile == "startstop" and not evaluation:
        cfg.commands["twist"] = StartStopCfg(**vars(cfg.commands["twist"]))
        cfg.events.pop("push_robot", None)
        cfg.episode_length_s = 30.0
    if evaluation:
        cfg.curriculum = {}
        cfg.events = {
            k: v
            for k, v in cfg.events.items()
            if k
            in (
                "reset_base",
                "reset_robot_joints",
                "reset_action_history",
                "expand_bam_friction_fields",
            )
        }
        for group in cfg.observations.values():
            group.enable_corruption = False
        # IMU misalignment is implemented inside the observation function,
        # independently of enable_corruption. Nominal eval must disable it too.
        for name in ("base_ang_vel", "projected_gravity"):
            term = cfg.observations["actor"].terms[name]
            term.params["max_angle_deg"] = 0.0
            term.delay_min_lag = term.delay_max_lag = 0
        cmd.resampling_time_range = (1000.0, 1000.0)
        for name in ("head_pose", "body_pose"):
            cfg.commands[name].ranges = tuple((0.0, 0.0) for _ in cfg.commands[name].ranges)
            cfg.commands[name].resampling_time_range = (1000.0, 1000.0)
        for act in cfg.scene.entities["robot"].articulation.actuators:
            act.vin_range = (7.4, 7.4)
            act.vin_drop_gain_range = (0.1, 0.1)
            act.delay_min_lag = act.delay_max_lag = 4  # 20 ms, matched CPU diagnostic
    return cfg


def warm_start(actor, path):
    # TF32 can shift this network by ~6e-3 on Blackwell; compare in FP32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = onnx.load(path)
    tensors = {x.name: numpy_helper.to_array(x).copy() for x in model.graph.initializer}
    expected = ["Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm"]
    assert [n.op_type for n in model.graph.node] == expected
    weights = {
        k.removeprefix("mlp."): torch.from_numpy(v)
        for k, v in tensors.items()
        if k.startswith("mlp.")
    }
    actor.mlp.load_state_dict(weights, strict=True)
    norm = actor.obs_normalizer
    divisor = tensors[next(n.input[1] for n in model.graph.node if n.op_type == "Div")]
    with torch.no_grad():
        norm._mean.copy_(torch.from_numpy(tensors["obs_normalizer._mean"]))
        norm._std.copy_(torch.from_numpy(divisor) - norm.eps)
        norm._var.copy_(norm._std.square())
        norm.count.fill_(1_000_000_000)
    norm.until = 0  # preserve the deployed observation contract during adaptation
    # Probe one-sigma observations in every channel. Unit-valued raw inputs in
    # near-constant command slots are hundreds of sigmas outside deployment.
    probes = (
        np.random.default_rng(42).normal(size=(20, 61)).astype(np.float32) * divisor
        + tensors["obs_normalizer._mean"]
    ).astype(np.float32)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    truth = np.concatenate(
        [session.run(None, {session.get_inputs()[0].name: p[None]})[0] for p in probes]
    )
    device = next(actor.parameters()).device
    with torch.no_grad():
        actual = (
            actor(TensorDict({"actor": torch.from_numpy(probes).to(device)}, [20])).cpu().numpy()
        )
    err = float(np.max(np.abs(truth - actual)))
    assert err < 1e-5, err
    return err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=["adapt", "motion", "startstop"], default="adapt")
    parser.add_argument("--exploration-std", type=float)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--desired-kl", type=float, default=0.005)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_torch_backends()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = make_cfg(args.asset, args.num_envs, profile=args.profile)
    cfg.seed = args.seed
    agent = copy.deepcopy(MicroduckRlCfg)
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.save_interval = 50
    agent.algorithm.learning_rate = args.learning_rate
    agent.algorithm.desired_kl = args.desired_kl
    agent.algorithm.entropy_coef = 0.001
    agent.actor.distribution_cfg["init_std"] = 0.12
    agent.seed = args.seed
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MicroduckOnPolicyRunner(wrapped, asdict(agent), str(args.out), "cuda:0")
    actor = runner.alg.get_policy()
    assert actor.obs_dim == 61 and wrapped.num_actions == 14
    if args.checkpoint:
        runner.load(str(args.checkpoint))
        parity = None
    else:
        parity = warm_start(actor, args.teacher)
    actor.obs_normalizer.until = 0
    if args.exploration_std is not None:
        if not 0 < args.exploration_std <= 0.5:
            raise ValueError("Exploration std must be in (0, 0.5]")
        with torch.no_grad():
            actor.distribution.std_param.fill_(args.exploration_std)
    metadata = {
        "asset": str(args.asset),
        "teacher": str(args.teacher),
        "teacher_sha256": hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
        "checkpoint": str(args.checkpoint),
        "teacher_parity_max_error": parity,
        "num_envs": args.num_envs,
        "requested_iterations": args.iterations,
        "start_iteration": runner.current_learning_iteration,
        "seed": args.seed,
        "profile": args.profile,
        "exploration_std_override": args.exploration_std,
        "configured_learning_rate": args.learning_rate,
        "desired_kl": args.desired_kl,
        "training_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "unassisted_start_stop_fraction": 0.5 if args.profile == "startstop" else 0.0,
        "training_pushes_enabled": "push_robot" in cfg.events,
        "asset_sha256": hashlib.sha256(args.asset.read_bytes()).hexdigest() if args.asset else None,
        "actor_obs_dim": actor.obs_dim,
        "dt": cfg.sim.mujoco.timestep,
        "decimation": cfg.decimation,
        "engine": "MuJoCo Warp / official Microduck BAM M6 / mjlab PPO",
        "actor_normalizer_frozen": True,
        "fabrication_verified": False,
    }
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("GOLEM_RUN", json.dumps(metadata), flush=True)
    runner.save(str(args.out / "initial.pt"))
    runner.learn(
        num_learning_iterations=args.iterations, init_at_random_ep_len=args.profile != "startstop"
    )
    runner.save(str(args.out / "final.pt"))
    runner.export_policy_to_onnx(str(args.out), "policy.onnx")
    # Official exporter must reproduce the learned actor, including normalization.
    obs = wrapped.get_observations()
    exported = ort.InferenceSession(
        str(args.out / "policy.onnx"), providers=["CPUExecutionProvider"]
    )
    with torch.no_grad():
        expected = actor(obs).cpu().numpy()
    actual = np.concatenate(
        [
            exported.run(None, {exported.get_inputs()[0].name: row[None]})[0]
            for row in obs["actor"].cpu().numpy()
        ]
    )
    error = float(np.max(np.abs(expected - actual)))
    assert error < 1e-4, error
    metadata.update(
        completed_iterations=runner.current_learning_iteration,
        completed_updates=args.iterations,
        environment_transitions=args.num_envs * args.iterations * agent.num_steps_per_env,
        common_step_counter=env.common_step_counter,
        export_max_error=error,
        completed=True,
    )
    (args.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("GOLEM_COMPLETE", json.dumps(metadata), flush=True)
    env.close()


if __name__ == "__main__":
    main()
