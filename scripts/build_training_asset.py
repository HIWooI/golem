#!/usr/bin/env python3
"""Build conservative exterior contacts for flat-ground locomotion.

Each connected shell component has an enclosing convex hull. Hull interiors
are NOT a model of the motor cavity: shell-hardware/self contact stays outside
this approximation and must be audited on the original hollow meshes. This
asset is for rigidly mounted shells in simulation, not fabrication approval.
"""

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/characters/stone_golem/embodiment"
OUT = ROOT / "artifacts/characters/stone_golem/simulation"


def main():
    global SOURCE, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    SOURCE, OUT = args.source.resolve(), args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SOURCE / "assets", OUT / "assets", dirs_exist_ok=True)
    tree = ET.parse(SOURCE / "robot.xml")
    root = tree.getroot()
    # Environment bit 1, hardware bit 2, shells bit 4, self-only hardware bit 8.
    # Preserve stock self-contact while excluding shell-hardware hull interiors.
    original = mujoco.MjModel.from_xml_path(str(SOURCE / "robot.xml"))
    original_geoms = []
    for body in root.findall(".//body"):
        body_id = original.body(body.get("name")).id
        start = int(original.body_geomadr[body_id])
        geoms = body.findall("geom")
        assert len(geoms) == original.body_geomnum[body_id]
        original_geoms.extend((start + offset, geom) for offset, geom in enumerate(geoms))
    assert len(original_geoms) == original.ngeom
    for i, geom in original_geoms:
        ct, ca = int(original.geom_contype[i]), int(original.geom_conaffinity[i])
        if ct == ca == 1:
            geom.set("contype", "2")
            geom.set("conaffinity", "3")
        elif ct == ca == 2:
            geom.set("contype", "8")
            geom.set("conaffinity", "8")
        elif ct or ca:
            raise ValueError(f"Unexpected stock collision mask: {ct}, {ca}")
    asset = root.find("asset")
    records = []
    for file in sorted((SOURCE / "indexed_meshes").glob("*.npz")):
        item = np.load(file)
        mesh = trimesh.Trimesh(item["vertices"], item["faces"], process=False)
        body = root.find(f".//body[@name='{item['link']!s}']")
        for i, component in enumerate(mesh.split(only_watertight=False)):
            hull = component.convex_hull
            name = f"golem_{file.stem}_{i}_collision"
            hull.export(OUT / "assets" / f"{name}.stl")
            ET.SubElement(asset, "mesh", name=name, file=f"{name}.stl")
            ET.SubElement(
                body,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                contype="4",
                conaffinity="1",
                group="3",
                density="0",
                condim="3",
                friction="0.8 0.005 0.0001",
                rgba="0.8 0.35 0.05 0.3",
            )
            records.append(
                {
                    "name": name,
                    "link": str(item["link"]),
                    "shell_volume_m3": float(component.volume),
                    "hull_volume_m3": float(hull.volume),
                    "vertices": len(hull.vertices),
                }
            )
    ET.indent(tree, space="  ")
    tree.write(OUT / "robot.xml", encoding="utf-8", xml_declaration=True)
    scene = ET.parse(SOURCE / "scene.xml")
    scene.write(OUT / "scene.xml", encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(OUT / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 1)
    mujoco.mj_forward(model, data)
    shell_ids = [model.geom(r["name"]).id for r in records]
    floor_id = model.geom("floor").id
    contacts = [
        float(c.dist)
        for c in data.contact
        if floor_id in c.geom and any(g in shell_ids for g in c.geom)
    ]
    if contacts:
        raise RuntimeError(f"Shell touches the floor at rest: {contacts}")
    report = json.loads((SOURCE / "manifest.json").read_text())
    assert model.nu == report["actuator_count"] == 14
    assert abs(model.body_mass.sum() - report["prototype_mass_kg"]) < 1e-8
    report.update(
        {
            "physics_ready": True,
            "physics_scope": "flat-ground rigid-shell simulation with conservative exterior contacts",
            "shell_self_collision_simulated": False,
            "fabrication_ready": False,
            "walking_verified": False,
            "collision_approximation": "one convex exterior hull per connected component; cavities excluded from self-contact",
            "source_robot_sha256": hashlib.sha256((SOURCE / "robot.xml").read_bytes()).hexdigest(),
            "collision_hulls": records,
            "rest_shell_ground_contacts": len(contacts),
        }
    )
    report["limitations"] = [s for s in report["limitations"] if "visual/mass only" not in s]
    report["limitations"].extend(
        [
            "Hull interiors fill cavities and are used only against the environment, never against enclosed motors.",
            "Shell-shell and shell-hardware interference must be checked on original meshes along recorded trajectories.",
            "Connected shell pieces are assumed rigidly mounted; brackets and fasteners remain unbuilt.",
        ]
    )
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "out": str(OUT),
                "hulls": len(records),
                "mass_kg": float(model.body_mass.sum()),
                "rest_contacts": contacts,
            }
        )
    )


if __name__ == "__main__":
    main()
