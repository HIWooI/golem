#!/usr/bin/env python3
"""Static geometry and mechanism views. These are not walking rollouts."""

import argparse
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SCENES = [
    ROOT / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml",
    ROOT / "artifacts/characters/stone_golem/embodiment/scene.xml",
]


def render(path, flat=False, transparent=False, azimuth=135):
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 1)
    mujoco.mj_forward(model, data)
    for index in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, index) or ""
        if flat and name != "groundplane":
            model.mat_texid[index] = -1
            model.mat_rgba[index] = [0.64, 0.67, 0.7, 1]
        if transparent and name.startswith("rock_"):
            model.mat_rgba[index, 3] = 0.2
    with mujoco.Renderer(model, 480, 640) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.025, 0, 0.177]
        camera.distance = 0.66
        camera.azimuth = azimuth
        camera.elevation = -10
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0
        renderer.update_scene(data, camera=camera, scene_option=option)
        return Image.fromarray(renderer.render())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=SCENES[1])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    SCENES[1] = args.scene
    args.output_dir.mkdir(parents=True, exist_ok=True)
    canvas = Image.new("RGB", (1280, 960))
    for row in range(2):
        for col, path in enumerate(SCENES):
            picture = render(path, flat=bool(row))
            title = "Original Microduck" if col == 0 else "Golem geometry on Microduck joints"
            title += " / no texture" if row else " / geometry prototype"
            draw = ImageDraw.Draw(picture)
            draw.rectangle((0, 0, 640, 42), fill=(15, 25, 35))
            draw.text((15, 12), title, fill="white")
            canvas.paste(picture, (640 * col, 480 * row))
    canvas.save(args.output_dir / "embodiment_shape_comparison.png")
    xray = Image.new("RGB", (1280, 480))
    for col, azimuth in enumerate([135, 45]):
        picture = render(SCENES[1], transparent=True, azimuth=azimuth)
        draw = ImageDraw.Draw(picture)
        draw.rectangle((0, 0, 640, 42), fill=(15, 25, 35))
        draw.text((15, 12), "Internal mechanism / translucent character shell", fill="white")
        xray.paste(picture, (col * 640, 0))
    xray.save(args.output_dir / "embodiment_mechanism.png")
