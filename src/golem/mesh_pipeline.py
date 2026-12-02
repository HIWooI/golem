from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def load_character(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("id") or not data.get("parts"):
        raise ValueError(f"character config requires id and parts: {path}")
    for part in data["parts"]:
        if part.get("shape") not in {"ellipsoid", "box"}:
            raise ValueError(f"unsupported primitive {part.get('shape')!r}")
        if len(part.get("size_m", [])) != 3 or len(part.get("pos_m", [])) != 3:
            raise ValueError(f"part {part.get('name')} needs 3D size_m and pos_m")
        if float(part.get("mass_kg", 0.0)) <= 0:
            raise ValueError(f"part {part.get('name')} needs positive mass_kg")
    return data


def primitive_mesh(part: dict[str, Any], *, apply_position: bool) -> trimesh.Trimesh:
    size = np.asarray(part["size_m"], dtype=float)
    if part["shape"] == "ellipsoid":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.apply_scale(size)
    else:
        mesh = trimesh.creation.box(extents=2.0 * size)
    if apply_position:
        mesh.apply_translation(np.asarray(part["pos_m"], dtype=float))
    rgba = np.asarray(part.get("rgba", [0.55, 0.55, 0.58, 1.0]), dtype=float)
    color = np.clip(rgba * 255.0, 0, 255).astype(np.uint8)
    mesh.visual.vertex_colors = np.tile(color, (len(mesh.vertices), 1))
    return mesh


def generate_placeholder(config_path: Path, artifact_root: Path) -> Path:
    """Generate deterministic geometry for pipeline testing, never as a Tripo claim."""

    character = load_character(config_path)
    root = artifact_root / "characters" / character["id"]
    generation = root / "generation"
    fabrication = root / "fabrication"
    generation.mkdir(parents=True, exist_ok=True)
    fabrication.mkdir(parents=True, exist_ok=True)

    scene = trimesh.Scene()
    files: list[dict[str, Any]] = []
    total_mass = 0.0
    for part in character["parts"]:
        world_mesh = primitive_mesh(part, apply_position=True)
        scene.add_geometry(world_mesh, node_name=part["name"], geom_name=part["name"])

        # STL is conventionally interpreted as millimetres by slicers.
        printable = primitive_mesh(part, apply_position=False)
        printable.apply_scale(1000.0)
        stl_path = fabrication / f"{part['name']}_envelope_mm.stl"
        printable.export(stl_path)
        total_mass += float(part["mass_kg"])
        files.append(
            {
                "part": part["name"],
                "path": str(stl_path.resolve()),
                "units": "mm",
                "watertight": bool(printable.is_watertight),
                "role": "clearance_and_slicer_envelope",
            }
        )

    glb_path = generation / "procedural_placeholder.glb"
    glb_path.write_bytes(scene.export(file_type="glb"))
    manifest = {
        "schema_version": 1,
        "character_id": character["id"],
        "state": "generated",
        "source": "procedural_placeholder",
        "tripo_generated": False,
        "visual_model": str(glb_path.resolve()),
        "fabrication_files": files,
        "mass_model": "conservative_additive_shell_mass",
        "estimated_added_mass_kg": total_mass,
        "limitations": [
            "Primitive envelopes are not character geometry.",
            "Fasteners, openings, wall thickness, and robot-specific clearances are not modeled.",
            "Files are not fabrication_ready until verified against a physical Microduck.",
        ],
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest_path
