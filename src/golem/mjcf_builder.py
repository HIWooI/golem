from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .mesh_pipeline import load_character


def _vector(values: list[float]) -> str:
    return " ".join(f"{float(value):.9g}" for value in values)


def primitive_inertia(
    shape: str, half_size: list[float], mass: float
) -> tuple[float, float, float]:
    x, y, z = (float(v) for v in half_size)
    if shape == "ellipsoid":
        return (
            mass * (y * y + z * z) / 5.0,
            mass * (x * x + z * z) / 5.0,
            mass * (x * x + y * y) / 5.0,
        )
    if shape == "box":
        return (
            mass * (y * y + z * z) / 3.0,
            mass * (x * x + z * z) / 3.0,
            mass * (x * x + y * y) / 3.0,
        )
    raise ValueError(shape)


def build_mjcf(config_path: Path, upstream_root: Path, artifact_root: Path) -> Path:
    character = load_character(config_path)
    model_dir = (upstream_root / "src" / "mjlab_microduck" / "robot" / "microduck").resolve()
    source_robot = model_dir / "robot_allcollisions.xml"
    source_scene = model_dir / "scene.xml"
    if not source_robot.exists() or not source_scene.exists():
        raise FileNotFoundError(f"Microduck MJCF not found under {model_dir}")

    physics_dir = artifact_root / "characters" / character["id"] / "physics"
    physics_dir.mkdir(parents=True, exist_ok=True)
    robot_path = physics_dir / "robot.xml"
    scene_path = physics_dir / "scene.xml"

    tree = ET.parse(source_robot)
    root = tree.getroot()
    root.set("model", f"golem_{character['id']}")
    compiler = root.find("compiler")
    if compiler is None:
        raise ValueError("upstream robot MJCF has no compiler element")
    meshdir = compiler.get("meshdir", "")
    compiler.set("meshdir", str((model_dir / meshdir).resolve()))

    part_records: list[dict[str, Any]] = []
    for part in character["parts"]:
        parent = root.find(f".//body[@name='{part['link']}']")
        if parent is None:
            raise ValueError(f"link {part['link']!r} not found in upstream MJCF")
        mass = float(part["mass_kg"])
        inertia = primitive_inertia(part["shape"], part["size_m"], mass)
        body_name = f"golem_{character['id']}_{part['name']}"
        body = ET.SubElement(parent, "body", name=body_name, pos=_vector(part["pos_m"]))
        ET.SubElement(
            body,
            "inertial",
            pos="0 0 0",
            mass=f"{mass:.9g}",
            diaginertia=_vector(list(inertia)),
        )
        geom_common = {
            "type": part["shape"],
            "size": _vector(part["size_m"]),
            "mass": "0",
        }
        rgba = _vector(part.get("rgba", [0.55, 0.55, 0.58, 1.0]))
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_visual",
            rgba=rgba,
            contype="0",
            conaffinity="0",
            group="2",
            **geom_common,
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{body_name}_collision",
            rgba="0.9 0.2 0.2 0.25",
            # Dedicated bit: collide with the floor, not fixed internal robot parts.
            contype="4",
            conaffinity="0",
            group="3",
            **geom_common,
        )
        part_records.append(
            {
                "part": part["name"],
                "link": part["link"],
                "body": body_name,
                "mass_kg": mass,
                "diagonal_inertia_kg_m2": list(inertia),
                "collision": f"{body_name}_collision",
            }
        )

    ET.indent(tree, space="  ")
    tree.write(robot_path, encoding="utf-8", xml_declaration=True)

    scene_tree = ET.parse(source_scene)
    include = scene_tree.getroot().find("include")
    if include is None:
        raise ValueError("upstream scene MJCF has no include")
    include.set("file", str(robot_path.resolve()))
    floor = scene_tree.getroot().find(".//geom[@name='floor']")
    if floor is None:
        raise ValueError("upstream scene MJCF has no named floor geom")
    floor.set("contype", "1")
    floor.set("conaffinity", "5")
    ET.indent(scene_tree, space="  ")
    scene_tree.write(scene_path, encoding="utf-8", xml_declaration=True)

    metadata = {
        "schema_version": 1,
        "character_id": character["id"],
        "upstream_robot": str(source_robot),
        "robot_xml": str(robot_path.resolve()),
        "scene_xml": str(scene_path.resolve()),
        "collision_model": "primitive envelopes on a dedicated floor-only contact bit",
        "mass_model": "conservative additive mass; replacement-shell subtraction pending measurement",
        "parts": part_records,
    }
    (physics_dir / "model_manifest.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return scene_path


def validate_scene(scene_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    import mujoco

    scene_path = scene_path.resolve()
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)

    masses_ok = bool(np.all(np.isfinite(model.body_mass)) and np.all(model.body_mass >= 0.0))
    inertia_ok = bool(np.all(np.isfinite(model.body_inertia)) and np.all(model.body_inertia >= 0.0))
    shell_geom_ids: list[int] = []
    shell_names: list[str] = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name.startswith("golem_") and name.endswith("_collision"):
            shell_geom_ids.append(geom_id)
            shell_names.append(name)

    stand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if stand_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, stand_id)
    mujoco.mj_forward(model, data)

    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    initial_shell_contacts: list[dict[str, Any]] = []
    for idx in range(data.ncon):
        contact = data.contact[idx]
        if contact.geom1 in shell_geom_ids or contact.geom2 in shell_geom_ids:
            other = contact.geom2 if contact.geom1 in shell_geom_ids else contact.geom1
            initial_shell_contacts.append(
                {
                    "shell": mujoco.mj_id2name(
                        model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        contact.geom1 if contact.geom1 in shell_geom_ids else contact.geom2,
                    ),
                    "other": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other),
                    "is_floor": other == floor_id,
                    "distance_m": float(contact.dist),
                }
            )

    result = {
        "scene": str(scene_path),
        "loaded": True,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "total_mass_kg": float(np.sum(model.body_mass)),
        "masses_finite_nonnegative": masses_ok,
        "inertias_finite_nonnegative": inertia_ok,
        "shell_collision_geoms": shell_names,
        "stand_keyframe_found": stand_id >= 0,
        "initial_shell_contacts": initial_shell_contacts,
        "valid": bool(
            masses_ok
            and inertia_ok
            and shell_geom_ids
            and stand_id >= 0
            and not initial_shell_contacts
        ),
        "boundary": "MJCF load/static check only; policy rollout and fabrication checks are separate",
    }
    if output_path is None:
        output_path = scene_path.parent / "validation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
