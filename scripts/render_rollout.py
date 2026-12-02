#!/usr/bin/env python3
"""Render recorded GPU states; never synthesize a walking animation."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trajectory", type=Path)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--index", type=int, default=0, help="Use trial 0 by default, not a hand-picked success"
    )
    p.add_argument("--label", default="GOLEM / recorded MuJoCo Warp rollout")
    a = p.parse_args()
    saved = np.load(a.trajectory)
    stride = int(saved["qpos_stride"])
    dt = float(saved["dt"])
    fps = round(1 / (dt * stride))
    model = mujoco.MjModel.from_xml_path(str(a.scene.resolve()))
    data = mujoco.MjData(model)
    assert saved["qpos"].shape[-1] == model.nq
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("trunk_base").id
    camera.distance = 0.72
    camera.azimuth = 135
    camera.elevation = -14
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        mujoco.Renderer(model, height=480, width=640) as renderer,
        imageio.get_writer(
            a.out, fps=fps, codec="libx264", quality=8, macro_block_size=16
        ) as writer,
    ):
        for i, states in enumerate(saved["qpos"]):
            data.qpos[:] = states[a.index]
            data.qpos[:3] -= saved["env_origins"][a.index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=option)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 640, 73), fill=(13, 27, 40))
            t = i * stride * dt
            cmd = saved["command"][i * stride]
            velocity = saved["velocity"][i * stride, a.index]
            draw.text((12, 9), a.label, fill="white")
            draw.text(
                (12, 28),
                f"Trial {a.index} | {t:05.2f}s | command vx={cmd[0]:+.2f}  yaw={cmd[2]:+.2f}",
                fill=(126, 226, 255),
            )
            draw.text(
                (12, 47),
                f"MEASURED vx={velocity[0]:+.3f} m/s  yaw={velocity[2]:+.3f} rad/s",
                fill=(255, 214, 140),
            )
            writer.append_data(np.asarray(frame))
    a.out.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": str(a.trajectory),
                "trial_index": a.index,
                "fps": fps,
                "frames": len(saved["qpos"]),
                "duration_s": len(saved["qpos"]) / fps,
                "type": "recorded physics-state replay, not generated animation",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
