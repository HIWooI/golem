"""Transfer a character appearance onto actual, mechanically constrained CAD shells.

This deliberately narrow template preserves the stock motor housings, limbs,
inner shell surfaces and mounting interfaces. It is not arbitrary robot design.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image


def _vec(values) -> str:
    return " ".join(f"{float(x):.12g}" for x in np.asarray(values).ravel())


def _rotation(quat: str | None) -> np.ndarray:
    return trimesh.transformations.quaternion_matrix(np.fromstring(quat or "1 0 0 0", sep=" "))[
        :3, :3
    ]


def _shift(mass: float, center: np.ndarray) -> np.ndarray:
    return mass * (np.dot(center, center) * np.eye(3) - np.outer(center, center))


def replace_solid_inertia(body: ET.Element, geom: ET.Element, old, new, density: float):
    """Subtract the old shell and add the new shell, rather than double its mass."""
    inertial = body.find("inertial")
    mass = float(inertial.get("mass"))
    center = np.fromstring(inertial.get("pos", "0 0 0"), sep=" ")
    full = np.fromstring(inertial.get("fullinertia"), sep=" ")
    inertia = np.array(
        [[full[0], full[3], full[4]], [full[3], full[1], full[5]], [full[4], full[5], full[2]]]
    )
    rotation = _rotation(geom.get("quat"))
    translation = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
    origin_inertia = inertia + _shift(mass, center)
    first_moment = mass * center
    initial_mass = mass
    for mesh, sign in ((old, -1), (new, 1)):
        shell_mass = density * mesh.volume
        shell_center = rotation @ mesh.center_mass + translation
        shell_inertia = density * rotation @ mesh.moment_inertia @ rotation.T
        mass += sign * shell_mass
        first_moment += sign * shell_mass * shell_center
        origin_inertia += sign * (shell_inertia + _shift(shell_mass, shell_center))
    center = first_moment / mass
    inertia = origin_inertia - _shift(mass, center)
    assert mass > 0 and np.linalg.eigvalsh(inertia).min() > 0
    inertial.set("mass", f"{mass:.12g}")
    inertial.set("pos", _vec(center))
    inertial.set(
        "fullinertia",
        _vec(
            [
                inertia[0, 0],
                inertia[1, 1],
                inertia[2, 2],
                inertia[0, 1],
                inertia[0, 2],
                inertia[1, 2],
            ]
        ),
    )
    return mass - initial_mass


def _vertex_normals(mesh):
    result = np.zeros_like(mesh.vertices)
    for corner in range(3):
        np.add.at(result, mesh.faces[:, corner], mesh.face_normals * mesh.area_faces[:, None])
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)


def surface_transfer(cad, source):
    """Bake a continuous spherical atlas instead of interpolating unrelated UV islands."""
    query = cad.vertices[:, [1, 2, 0]].copy()
    query[:, 0] *= -1
    query = 2 * (query - query.min(0)) / np.maximum(np.ptp(query, axis=0), 1e-9) - 1
    query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-9)
    uv = np.column_stack(
        (
            np.arctan2(query[:, 2], query[:, 0]) / (2 * np.pi) + 0.5,
            1 - np.arccos(np.clip(query[:, 1], -1, 1)) / np.pi,
        )
    )
    candidate = 2 * (source.vertices - source.bounds[0]) / np.maximum(source.extents, 1e-9) - 1
    candidate /= np.maximum(np.linalg.norm(candidate, axis=1, keepdims=True), 1e-9)
    material = source.visual.material
    texture = getattr(material, "baseColorTexture", None)
    if texture is None:
        texture = material.image
    pixels = np.asarray(texture.convert("RGB"))
    source_uv = np.asarray(source.visual.uv)
    source_colors = pixels[
        np.clip(
            ((1 - source_uv[:, 1]) * (pixels.shape[0] - 1)).astype(int), 0, pixels.shape[0] - 1
        ),
        np.clip((source_uv[:, 0] * (pixels.shape[1] - 1)).astype(int), 0, pixels.shape[1] - 1),
    ]
    width, height = 512, 256
    u, v = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
    phi, theta = (u.ravel() - 0.5) * 2 * np.pi, v.ravel() * np.pi
    directions = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi))
    ).astype(np.float32)
    candidate = candidate.astype(np.float32)
    nearest = np.concatenate(
        [
            (directions[i : i + 512] @ candidate.T).argmax(axis=1)
            for i in range(0, len(directions), 512)
        ]
    )
    atlas = Image.fromarray(source_colors[nearest].reshape(height, width, 3))
    return uv, atlas


def deform_exterior(mesh, spec, max_relief):
    """Only move a bounded, outward-facing CAD patch, keeping all other vertices exact."""
    axis, sign = spec["axis"], spec["sign"]
    signed = sign * mesh.vertices[:, axis]
    normal = sign * _vertex_normals(mesh)[:, axis]
    lower = spec["protected_below_m"]
    weight = np.clip((signed - lower) / max(signed.max() - lower, 1e-6), 0, 1)
    weight *= np.clip((normal - 0.8) / 0.2, 0, 1)
    # Rounded, shallow patches, rather than modifying the rim or mounting plane.
    xyz = mesh.vertices
    pattern = 0.45 + 0.25 * np.cos(xyz[:, (axis + 1) % 3] * 310)
    pattern += 0.25 * np.cos(xyz[:, (axis + 2) % 3] * 270)
    delta = max_relief * weight * np.clip(pattern, 0, 1)
    result = mesh.copy()
    # Tiny CAD fillets must not fold when a neighboring outer vertex moves.
    # Freeze any offending face (and iterate for adjacent faces) instead of
    # accepting a visually plausible but geometrically inverted replacement.
    for _ in range(100):
        result.vertices = mesh.vertices.copy()
        result.vertices[:, axis] += sign * delta
        alignment = np.einsum("ij,ij->i", mesh.face_normals, result.face_normals)
        bad = alignment < 0.1
        if not bad.any():
            break
        delta[np.unique(mesh.faces[bad])] = 0
    else:
        raise ValueError("CAD patch cannot be displaced without folding")
    protected = delta == 0
    assert np.array_equal(result.vertices[protected], mesh.vertices[protected])
    assert result.is_watertight and result.volume >= mesh.volume
    assert np.all(np.einsum("ij,ij->i", mesh.face_normals, result.face_normals) > 0)
    return result, {
        "protected_vertices": int(protected.sum()),
        "changed_vertices": int((~protected).sum()),
        "protected_vertices_identical": True,
        "max_displacement_m": float(delta.max()),
        "watertight": bool(result.is_watertight),
    }


def _write_obj(path, mesh, uv):
    corner_uv = uv[mesh.faces].copy()
    seam = np.ptp(corner_uv[:, :, 0], axis=1) > 0.5
    for index in np.flatnonzero(seam):
        corner_uv[index, corner_uv[index, :, 0] < 0.5, 0] += 1
    with path.open("w") as stream:
        for vertex in mesh.vertices:
            stream.write("v " + _vec(vertex) + "\n")
        for point in corner_uv.reshape(-1, 2):
            stream.write("vt " + _vec(point) + "\n")
        for face_index, face in enumerate(mesh.faces + 1):
            stream.write(
                "f " + " ".join(f"{i}/{face_index * 3 + j + 1}" for j, i in enumerate(face)) + "\n"
            )


def build_canonical_skin(config: Path, upstream: Path, destination: Path) -> Path:
    spec = json.loads(config.read_text())
    project = Path(__file__).resolve().parents[2]
    source_file = project / spec["source_model"]
    scene = trimesh.load_scene(source_file, process=False)
    source_parts = {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        source_parts[geometry] = scene.geometry[geometry].copy()
        source_parts[geometry].apply_transform(transform)
    model_dir = upstream / "src/mjlab_microduck/robot/microduck"
    tree = ET.parse(model_dir / "robot_groundcontact.xml")
    robot = tree.getroot()
    robot.set("model", spec["id"])
    assets = destination / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    robot.find("compiler").set("meshdir", "assets")
    robot.find("compiler").set("texturedir", "assets")
    asset = robot.find("asset")
    for element in asset.findall("mesh"):
        source = model_dir / "assets" / element.get("file")
        shutil.copy2(source, assets / source.name)
    records = []
    for part in spec["shells"]:
        name = part["cad_mesh"]
        original = trimesh.load(model_dir / "assets" / f"{name}.stl", force="mesh")
        replacement, check = deform_exterior(original, part, spec["max_relief_m"])
        uv, texture = surface_transfer(original, source_parts[part["source_part"]])
        _write_obj(assets / f"{name}_skin.obj", replacement, uv)
        texture.save(assets / f"{name}_skin.png")
        mesh_asset = next(
            x for x in asset.findall("mesh") if x.get("name", Path(x.get("file")).stem) == name
        )
        mesh_asset.set("name", name)
        mesh_asset.set("file", f"{name}_skin.obj")
        ET.SubElement(asset, "texture", name=f"skin_{name}", type="2d", file=f"{name}_skin.png")
        material = asset.find(f"material[@name='{name}_material']")
        material.set("texture", f"skin_{name}")
        material.set("rgba", "1 1 1 1")
        material.set("texuniform", "false")
        material.set("specular", "0.15")
        target_body = next(
            b for b in robot.findall(".//body") if b.find(f"geom[@mesh='{name}']") is not None
        )
        visual = target_body.find(f"geom[@mesh='{name}'][@class='visual']")
        delta_mass = replace_solid_inertia(
            target_body, visual, original, replacement, spec["density_kg_m3"]
        )
        collision = target_body.find(f"geom[@mesh='{name}'][@class='collision']")
        if collision is None:
            collision = copy.deepcopy(visual)
            collision.set("class", "collision")
            target_body.append(collision)
        collision.set("name", f"golem_cad_{name}_collision")
        record = {
            "cad_mesh": name,
            "source_part": part["source_part"],
            "link": target_body.get("name"),
            "delta_mass_kg": delta_mass,
            "original_volume_m3": float(original.volume),
            "replacement_volume_m3": float(replacement.volume),
            **check,
        }
        records.append(record)
        fabrication = destination / "fabrication"
        fabrication.mkdir(exist_ok=True)
        printable = replacement.copy()
        printable.apply_scale(1000)
        printable.export(fabrication / f"{name}_replacement_mm.stl")
    # Preserve the camera opening and all electronics; color is the only change here.
    for name in ["face_part_material", "bottom_head_shell_material", "jaw_material"]:
        material = asset.find(f"material[@name='{name}']")
        if material is not None:
            material.set("rgba", "0.25 0.30 0.29 1")
    ET.indent(tree, space="  ")
    tree.write(destination / "robot.xml", encoding="utf-8", xml_declaration=True)
    scene_tree = ET.parse(model_dir / "scene.xml")
    scene_tree.getroot().find("include").set("file", "robot.xml")
    ET.indent(scene_tree, space="  ")
    scene_tree.write(destination / "scene.xml", encoding="utf-8", xml_declaration=True)
    # Pack a clean original alongside it for simulator A/B comparison.
    shutil.copy2(model_dir / "robot_groundcontact.xml", destination / "stock_robot.xml")
    stock_scene = copy.deepcopy(scene_tree)
    stock_scene.getroot().find("include").set("file", "stock_robot.xml")
    stock_scene.write(destination / "stock_scene.xml", encoding="utf-8", xml_declaration=True)
    manifest = {
        "schema_version": 1,
        "character_id": spec["id"],
        "conversion": "CAD-constrained exterior relief and character texture transfer",
        "source_model": str(source_file),
        "source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
        "scene": str((destination / "scene.xml").resolve()),
        "density_kg_m3": spec["density_kg_m3"],
        "density_measured": False,
        "mass_model": "stock body inertia minus old CAD shell plus replacement shell",
        "parts": records,
        "motor_count": 14,
        "preserved": [
            "motor housings",
            "legs",
            "feet",
            "joint axes and limits",
            "inner cavities and protected CAD interfaces",
            "sensor openings",
        ],
        "discarded": "generated decorative legs, feet, joints and freeform body proportions",
        "manual_mapping": True,
        "fabrication_ready": False,
        "limitations": [
            "This is a constrained Microduck template, not arbitrary mechanical design.",
            "Part mapping and protected CAD patches are authored for this template.",
            "Print-fit, wall thickness tolerance and measured material mass remain unverified.",
        ],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return destination / "scene.xml"
