#!/usr/bin/env python3
"""Render original CAD contact and the local relief at the same recorded pose."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw

from golem.clearance import hardware_solid, intersection
from golem.embodiment import frame, from_solid, to_solid

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out", type=Path, default=ROOT / "outputs/20261202_revision/clearance_detail.png"
    )
    p.add_argument(
        "--audit", type=Path, default=ROOT / "outputs/20261202_revision/exact_before_512.json"
    )
    p.add_argument(
        "--trajectory", type=Path, default=ROOT / "outputs/20261202/final_gpu_after/trajectory.npz"
    )
    p.add_argument("--before", default="embodiment")
    p.add_argument("--after", default="embodiment_r1")
    p.add_argument("--part", default="rock_torso_1")
    p.add_argument("--geom", type=int, default=66)
    p.add_argument("--label", default="Right hip + torso")
    a = p.parse_args()
    folder = a.out.parent / a.out.stem
    folder.mkdir(parents=True, exist_ok=True)
    audit = json.loads(a.audit.read_text())
    worst = max(
        audit["reports"],
        key=lambda r: max(
            [
                h["volume_mm3"]
                for h in r["hardware_intersections"]
                if h["shell"] == a.part and h["hardware_geom"] == a.geom
            ]
            or [0]
        ),
    )
    index = int(worst["pose"].split("_")[1])
    model = mujoco.MjModel.from_xml_path(
        str(ROOT / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml")
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 1)
    home = data.qpos.copy()
    data.qpos[:] = np.load(a.trajectory)["qpos"].reshape(-1, model.nq)[index]
    data.qpos[:7] = home[:7]
    mujoco.mj_forward(model, data)
    core_body = int(model.geom_bodyid[a.geom])
    core = hardware_solid(model, data, a.geom).transform(frame(data, core_body)[:3])
    cores = []
    for name in [a.before, a.after]:
        item = np.load(
            ROOT / f"artifacts/characters/stone_golem/{name}/indexed_meshes/{a.part}.npz"
        )
        body = model.body(str(item["link"])).id
        solid = to_solid(trimesh.Trimesh(item["vertices"], item["faces"], process=False))
        cores.append(solid.transform(frame(data, body)[:3]))
    overlap = intersection(cores[0], core)
    target = np.asarray(overlap.bounding_box()).reshape(2, 3).mean(axis=0)
    from_solid(core).export(folder / "actual_hip.stl")
    from_solid(overlap).export(folder / "intersection.stl")
    pages = []
    for i, shell in enumerate(cores):
        from_solid(shell).export(folder / f"torso_{i}.stl")
        xml = ET.fromstring(
            '<mujoco><visual><global offwidth="640" offheight="480"/><headlight ambient=".6 .6 .6" diffuse=".6 .6 .6" specular="0 0 0"/></visual><asset/><worldbody/></mujoco>'
        )
        for name, file, color in [
            ("hip", "actual_hip.stl", ".65 .69 .72 .22"),
            ("torso", f"torso_{i}.stl", ".05 .65 .7 .15"),
        ]:
            ET.SubElement(xml.find("asset"), "mesh", name=name, file=str((folder / file).resolve()))
            ET.SubElement(
                xml.find("worldbody"),
                "geom",
                type="mesh",
                mesh=name,
                rgba=color,
                contype="0",
                conaffinity="0",
            )
        if i == 0:
            ET.SubElement(
                xml.find("asset"),
                "mesh",
                name="overlap",
                file=str((folder / "intersection.stl").resolve()),
            )
            ET.SubElement(
                xml.find("worldbody"),
                "geom",
                type="mesh",
                mesh="overlap",
                rgba="1 .05 .02 1",
                contype="0",
                conaffinity="0",
            )
        m = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = target
        camera.distance = 0.095
        camera.azimuth = 45
        camera.elevation = -15
        with mujoco.Renderer(m, height=480, width=640) as renderer:
            renderer.update_scene(d, camera=camera)
            im = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(im)
        draw.rectangle((0, 0, 640, 67), fill=(13, 27, 40))
        draw.text(
            (15, 12),
            "BEFORE / original CAD surface" if i == 0 else "AFTER / local internal relief",
            fill="white",
        )
        volume = intersection(shell, core).volume() * 1e9
        draw.text(
            (15, 36),
            f"{a.label} | overlap {volume:.4f} mm3 | same recorded pose",
            fill=(126, 226, 255),
        )
        marker = (255, 85, 60) if i == 0 else (70, 220, 150)
        draw.ellipse((294, 214, 346, 266), outline=marker, width=2)
        draw.line((110, 110, 294, 224), fill=marker, width=2)
        draw.text(
            (16, 89), "Measured overlap" if i == 0 else "Relieved at same location", fill=marker
        )
        pages.append(im)
    output = Image.new("RGB", (1280, 480))
    output.paste(pages[0], (0, 0))
    output.paste(pages[1], (640, 0))
    output.save(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
