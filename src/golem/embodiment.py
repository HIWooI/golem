"""Fit actual character geometry around the Microduck mechanism.

This produces a reviewable, hollow geometry prototype, not certified fabrication.
Character part geometry is retained; hardware and sampled motion volumes are cut
from it. Mounting adapters and full coupled-motion clearance remain separate gates.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import manifold3d
import mujoco
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from golem.canonical_skin import _rotation, _shift, _vec


def to_solid(mesh):
    return manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
        )
    )


def from_solid(solid):
    raw = solid.to_mesh()
    # Manifold preserves separate topological vertices at coincident seams.
    # Trimesh's default welding can join those seams into non-manifold edges.
    return trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)


def apply_local_reliefs(solid, part_name, reliefs):
    """Remove only CAD-audited pockets in the named shell's rigid-link frame."""
    for relief in reliefs:
        if relief["part"] != part_name:
            continue
        size = np.asarray(relief["size_m"], dtype=float)
        center = np.asarray(relief["center_m"], dtype=float)
        if size.shape != (3,) or center.shape != (3,) or np.any(size <= 0):
            raise ValueError("Relief box requires three positive sizes and a 3D center")
        box = trimesh.creation.box(extents=size)
        box.apply_translation(center)
        solid = solid - to_solid(box)
    return solid


def hollow_surface(source, thickness):
    """Keep the source outer surface; offset inward and close open boundary edges."""
    mesh = trimesh.Trimesh(source.vertices.copy(), source.faces.copy(), process=True)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    removed = 0
    for _ in range(20):
        edges, counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
        bad = edges[counts > 2]
        if not len(bad):
            break
        keep = np.ones(len(mesh.faces), bool)
        for a, b in bad:
            faces = np.flatnonzero((mesh.faces == a).any(1) & (mesh.faces == b).any(1))
            keep[faces[2:]] = False
        removed += int((~keep).sum())
        mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_normals(mesh, multibody=True)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    count = len(vertices)
    _, indices, repeats = np.unique(
        mesh.edges_sorted, axis=0, return_index=True, return_counts=True
    )
    edges = mesh.edges[indices[repeats == 1]]
    side = np.array(
        [[b, a, a + count] for a, b in edges] + [[b, a + count, b + count] for a, b in edges],
        dtype=np.int64,
    ).reshape(-1, 3)
    shell = trimesh.Trimesh(
        np.vstack([vertices, vertices - mesh.vertex_normals * thickness]),
        np.vstack([faces, faces[:, ::-1] + count, side]),
        process=False,
    )
    solid = to_solid(shell)
    convex_repair = False
    if solid.status() != manifold3d.Error.NoError:
        # Damaged small eye details can have pinched, non-manifold boundaries.
        # Record a local convex repair rather than pretending the source was valid.
        hull = mesh.convex_hull
        if hull.extents.max() > 0.05:
            raise ValueError(f"Cannot close major character surface: {solid.status()}")
        inner = hull.copy()
        inner.vertices = hull.vertices - hull.vertex_normals * thickness
        solid = to_solid(hull) - to_solid(inner)
        convex_repair = True
    shell = from_solid(solid)
    assert shell.is_watertight and shell.volume > 0
    return solid, {
        "nonmanifold_faces_removed": removed,
        "nominal_wall_m": thickness,
        "minimum_wall_certified": False,
        "boundary_edges_closed": len(edges),
        "small_detail_convex_repair": convex_repair,
    }


def frame(data, body):
    transform = np.eye(4)
    transform[:3, :3] = data.xmat[body].reshape(3, 3)
    transform[:3, 3] = data.xpos[body]
    return transform


def geom_world(model, data, geom):
    index = model.geom_dataid[geom]
    vertices = model.mesh_vert[
        model.mesh_vertadr[index] : model.mesh_vertadr[index] + model.mesh_vertnum[index]
    ]
    return vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def retained_hardware(model, removed):
    return [
        i
        for i in range(model.ngeom)
        if model.geom_group[i] == 2
        and model.geom_dataid[i] >= 0
        and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[i]) not in removed
    ]


def keepout_boxes(model, data, group, retained, offsets, clearance):
    """Conservative per-link boxes across independent +/- joint offsets, in target frame."""
    target = model.body(group["link"]).id
    mujoco.mj_resetDataKeyframe(model, data, 1)
    home = data.qpos.copy()
    poses = [home.copy()]
    for name, delta in offsets.items():
        joint = model.joint(name).id
        for sign in [-1, 1]:
            pose = home.copy()
            index = model.jnt_qposadr[joint]
            pose[index] = np.clip(pose[index] + sign * delta, *model.jnt_range[joint])
            poses.append(pose)
    bounds = {}
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        inv = np.linalg.inv(frame(data, target))
        for geom in retained:
            points = trimesh.transform_points(geom_world(model, data, geom), inv)
            body = int(model.geom_bodyid[geom])
            low, high = points.min(0), points.max(0)
            if body in bounds:
                low = np.minimum(low, bounds[body][0])
                high = np.maximum(high, bounds[body][1])
            bounds[body] = (low, high)
    data.qpos[:] = home
    mujoco.mj_forward(model, data)
    boxes = []
    for body, (low, high) in bounds.items():
        box = trimesh.creation.box(extents=high - low + 2 * clearance)
        box.apply_translation((low + high) / 2)
        boxes.append((body, box))
    return boxes, len(poses)


def sample_face_colors(source):
    material = source.visual.material
    texture = getattr(material, "baseColorTexture", None)
    if texture is None:
        texture = material.image
    pixels = np.asarray(texture.convert("RGB"))
    uv = np.asarray(source.visual.uv)[source.faces].mean(1)
    x = np.clip(np.rint(uv[:, 0] * (pixels.shape[1] - 1)).astype(int), 0, pixels.shape[1] - 1)
    y = np.clip(np.rint((1 - uv[:, 1]) * (pixels.shape[0] - 1)).astype(int), 0, pixels.shape[0] - 1)
    return pixels[y, x]


def write_colored_obj(path, mesh, colors):
    """A texel per face avoids interpolating between unrelated source UV islands."""
    width = 256
    height = int(np.ceil(len(mesh.faces) / width))
    atlas = np.full((height * width, 3), 60, np.uint8)
    atlas[: len(colors)] = colors
    Image.fromarray(atlas.reshape(height, width, 3)).save(path.with_suffix(".png"))
    with path.open("w") as stream:
        for vertex in mesh.vertices:
            stream.write("v " + _vec(vertex) + "\n")
        for i in range(len(mesh.faces)):
            stream.write(
                f"vt {(i % width + 0.5) / width:.9f} {1 - (i // width + 0.5) / height:.9f}\n"
            )
        for i, face in enumerate(mesh.faces + 1):
            stream.write("f " + " ".join(f"{v}/{i + 1}" for v in face) + "\n")


def update_inertia(body, additions):
    inertial = body.find("inertial")
    mass = float(inertial.get("mass"))
    center = np.fromstring(inertial.get("pos"), sep=" ")
    full = np.fromstring(inertial.get("fullinertia"), sep=" ")
    tensor = np.array(
        [[full[0], full[3], full[4]], [full[3], full[1], full[5]], [full[4], full[5], full[2]]]
    ) + _shift(mass, center)
    first = mass * center
    for mesh, density in additions:
        extra = mesh.volume * density
        mass += extra
        first += extra * mesh.center_mass
        tensor += density * mesh.moment_inertia + _shift(extra, mesh.center_mass)
    center = first / mass
    tensor -= _shift(mass, center)
    if mass <= 0 or np.linalg.eigvalsh(tensor).min() <= 0:
        raise ValueError("Invalid replacement inertia")
    inertial.set("mass", f"{mass:.12g}")
    inertial.set("pos", _vec(center))
    inertial.set(
        "fullinertia",
        _vec([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[0, 1], tensor[0, 2], tensor[1, 2]]),
    )


def build_embodiment(config: Path, destination: Path, root: Path):
    spec = json.loads(config.read_text())
    source_path = root / spec["source_model"]
    source_scene = trimesh.load_scene(source_path, process=False)
    sources = {}
    for node in source_scene.graph.nodes_geometry:
        transform, name = source_scene.graph[node]
        mesh = source_scene.geometry[name].copy()
        mesh.apply_transform(transform)
        # Tripo: +X forward, +Y up. Robot: +X forward, +Z up.
        mesh.apply_transform([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        sources[int(name.rsplit("_", 1)[1])] = mesh
    stock = root / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck"
    model = mujoco.MjModel.from_xml_path(str(stock / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 1)
    mujoco.mj_forward(model, data)
    tree = ET.parse(stock / "robot_groundcontact.xml")
    robot = tree.getroot()
    robot.set("model", spec["id"])
    robot.find("compiler").set("meshdir", "assets")
    robot.find("compiler").set("texturedir", "assets")
    assets = destination / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    fabrication = destination / "fabrication"
    fabrication.mkdir(exist_ok=True)
    indexed_meshes = destination / "indexed_meshes"
    indexed_meshes.mkdir(exist_ok=True)
    for item in robot.find("asset").findall("mesh"):
        shutil.copy2(stock / "assets" / item.get("file"), assets / item.get("file"))
    changes = {}
    removed_mass = 0
    for body in robot.findall(".//body"):
        for geom in list(body.findall("geom")):
            if geom.get("mesh") not in spec["remove_stock_shells"]:
                continue
            if geom.get("class") == "visual":
                old = trimesh.load(stock / "assets" / f"{geom.get('mesh')}.stl", force="mesh")
                t = np.eye(4)
                t[:3, :3] = _rotation(geom.get("quat"))
                t[:3, 3] = np.fromstring(geom.get("pos"), sep=" ")
                old.apply_transform(t)
                changes.setdefault(body.get("name"), []).append((old, -spec["density_kg_m3"]))
                removed_mass += old.volume * spec["density_kg_m3"]
            body.remove(geom)
    retained = retained_hardware(model, spec["remove_stock_shells"])
    preview = trimesh.Scene()
    # Keep the complete real mechanism visible in the export.
    for geom in retained:
        mid = model.geom_dataid[geom]
        mesh = trimesh.Trimesh(
            geom_world(model, data, geom),
            model.mesh_face[
                model.mesh_faceadr[mid] : model.mesh_faceadr[mid] + model.mesh_facenum[mid]
            ],
            process=False,
        )
        mesh.visual.face_colors = np.array([150, 158, 165, 255], np.uint8)
        preview.add_geometry(mesh, node_name=f"core_{geom}")
    records = []
    all_shells = []
    for group in spec["groups"]:
        pieces = [sources[i].copy() for i in group["parts"]]
        low = np.min([p.bounds[0] for p in pieces], axis=0)
        high = np.max([p.bounds[1] for p in pieces], axis=0)
        scale = np.asarray(group["size_xyz_m"]) / (high - low)
        center = np.asarray(group["center_world_m"])
        body_id = model.body(group["link"]).id
        to_world = frame(data, body_id)
        to_local = np.linalg.inv(to_world)
        boxes, pose_count = keepout_boxes(
            model,
            data,
            group,
            retained,
            spec["operating_offsets_rad"],
            spec["clearance_m"],
        )
        repairs = []
        volume_before = 0
        volume_after = 0
        group_meshes = []
        exports = []
        for part, source in zip(group["parts"], pieces):
            source.vertices = (source.vertices - (low + high) / 2) * scale + center
            source.apply_transform(to_local)
            solid, repair = hollow_surface(source, spec["wall_m"])
            repairs.append(repair)
            volume_before += solid.volume()
            for _, box in boxes:
                if np.all(box.bounds[1] >= source.bounds[0]) and np.all(
                    box.bounds[0] <= source.bounds[1]
                ):
                    solid = solid - to_solid(box)
            solid = apply_local_reliefs(
                solid, f"{group['name']}_{part}", spec.get("local_relief_boxes", [])
            )
            # Leave the stock sole as the ground contact, not the decorative toe.
            if "foot" in group["name"]:
                box = trimesh.creation.box([1, 1, 1])
                box.apply_translation([0, 0, spec.get("foot_bottom_world_m", 0.006) - 0.5])
                box.apply_transform(to_local)
                solid = solid - to_solid(box)
            if group["name"] == "rock_head":
                aperture = trimesh.creation.cylinder(radius=0.010, height=0.3, sections=32)
                aperture.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [1, 0, 0]))
                aperture.apply_translation([0.07, 0.0018, 0.248])
                aperture.apply_transform(to_local)
                solid = solid - to_solid(aperture)
            solid = solid.simplify(1e-5)
            fragments = solid.decompose()
            kept = [piece for piece in fragments if piece.volume() >= 5e-9]
            discarded_fragment_mm3 = sum(
                abs(piece.volume()) * 1e9 for piece in fragments if piece.volume() < 5e-9
            )
            solid = manifold3d.Manifold()
            for piece in kept:
                solid = solid + piece
            shell = from_solid(solid)
            if len(shell.faces) == 0:
                records.append(
                    {
                        "group": group["name"],
                        "part": part,
                        "rejected": "entire part intersects hardware keepout",
                    }
                )
                continue
            assert shell.is_watertight and shell.volume > 0
            volume_after += shell.volume
            distances, nearest = cKDTree(source.triangles_center).query(shell.triangles_center)
            colors = sample_face_colors(source)[nearest]
            colors[distances > spec["wall_m"] * 2] = [57, 62, 62]
            name = f"{group['name']}_{part}"
            write_colored_obj(assets / f"{name}.obj", shell, colors)
            asset = robot.find("asset")
            ET.SubElement(asset, "mesh", name=name, file=f"{name}.obj")
            ET.SubElement(asset, "texture", name=f"{name}_texture", type="2d", file=f"{name}.png")
            ET.SubElement(
                asset,
                "material",
                name=f"{name}_material",
                texture=f"{name}_texture",
                rgba="1 1 1 1",
                specular=".1",
                texuniform="false",
            )
            body = robot.find(f".//body[@name='{group['link']}']")
            ET.SubElement(
                body,
                "geom",
                name=name,
                type="mesh",
                mesh=name,
                material=f"{name}_material",
                contype="0",
                conaffinity="0",
                group="2",
            )
            # Collision decomposition is a separate gate; do not use the hollow shell's
            # convex hull, which would fill its motor cavity and falsify physics.
            changes.setdefault(group["link"], []).append((shell, spec["density_kg_m3"]))
            printable = shell.copy()
            printable.apply_scale(1000)
            printable.export(fabrication / f"{name}_mm.stl")
            reloaded = trimesh.load(fabrication / f"{name}_mm.stl", force="mesh")
            np.savez_compressed(
                indexed_meshes / f"{name}.npz",
                vertices=shell.vertices,
                faces=shell.faces,
                link=group["link"],
            )
            exports.append(
                {
                    "name": name,
                    "stl_roundtrip_watertight": bool(reloaded.is_watertight),
                    "indexed_mesh_watertight": bool(shell.is_watertight),
                    "components": len(solid.decompose()),
                    "discarded_fragment_mm3": discarded_fragment_mm3,
                }
            )
            shell.visual.face_colors = colors
            world = shell.copy()
            world.apply_transform(to_world)
            preview.add_geometry(world, node_name=name)
            all_shells.append(world)
            group_meshes.append(shell)
        if group_meshes:
            combined = trimesh.util.concatenate(group_meshes)
            records.append(
                {
                    "group": group["name"],
                    "link": group["link"],
                    "source_parts": group["parts"],
                    "envelope_xyz_m": group["size_xyz_m"],
                    "mass_kg": volume_after * spec["density_kg_m3"],
                    "hollow_volume_before_cuts_m3": volume_before,
                    "hollow_volume_after_cuts_m3": volume_after,
                    "removed_fraction": 1 - volume_after / volume_before,
                    "watertight": True,
                    "independent_pose_samples": pose_count,
                    "keepout_boxes": len(boxes),
                    "components": len(combined.split(only_watertight=False)),
                    "repairs": repairs,
                    "export_checks": exports,
                }
            )
        print(group["name"], volume_after * spec["density_kg_m3"], flush=True)
    for name, items in changes.items():
        update_inertia(robot.find(f".//body[@name='{name}']"), items)
    ET.indent(tree, space="  ")
    tree.write(destination / "robot.xml", encoding="utf-8", xml_declaration=True)
    scene = ET.parse(stock / "scene.xml")
    scene.getroot().find("include").set("file", "robot.xml")
    scene.write(destination / "scene.xml", encoding="utf-8", xml_declaration=True)
    preview.export(destination / "stone_golem_assembled.glb")
    shell_mesh = trimesh.util.concatenate(all_shells)
    shell_mesh.export(destination / "exterior.glb")
    compiled = mujoco.MjModel.from_xml_path(str(destination / "scene.xml"))
    report = {
        "schema_version": 1,
        "conversion": "actual Tripo surface geometry fitted to Microduck links",
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "manual_mapping": True,
        "stock_mass_kg": float(model.body_mass.sum()),
        "prototype_mass_kg": float(compiled.body_mass.sum()),
        "old_shell_mass_removed_kg": removed_mass,
        "groups": records,
        "shape_bounds_world_m": shell_mesh.bounds.tolist(),
        "stock_actuator_count": int(model.nu),
        "actuator_count": int(compiled.nu),
        "nominal_wall_m": spec["wall_m"],
        "density_kg_m3": spec["density_kg_m3"],
        "local_relief_boxes": spec.get("local_relief_boxes", []),
        "same_link_detail_overlap_not_deducted_from_mass": True,
        "geometry_prototype": True,
        "fabrication_ready": False,
        "physics_ready": False,
        "walking_verified": False,
        "limitations": [
            "Independent joint offsets are a sampled, restricted operating envelope, not full coupled joint limits.",
            "Disconnected shell islands need mounting adapters and bridges; actual fastening not designed yet.",
            "Wall thickness is an inward normal offset; minimum thickness and self-intersection need certification.",
            "New shells are visual/mass only in this preview MJCF until convex collision decomposition is validated.",
            "Material density and old-shell mass are estimates, not measured.",
            "Camera aperture exists, but optical field of view and sensor remounting are not verified.",
        ],
    }
    comparison = {}
    for name, item in [("stock", model), ("character", compiled)]:
        state = mujoco.MjData(item)
        mujoco.mj_resetDataKeyframe(item, state, 1)
        mujoco.mj_forward(item, state)
        points = np.vstack([geom_world(item, state, i) for i in retained_hardware(item, [])])
        bounds = np.array([points.min(0), points.max(0)])
        comparison[name] = {
            "bounds_m": bounds.tolist(),
            "extent_xyz_m": np.ptp(bounds, axis=0).tolist(),
            "mass_kg": float(item.body_mass.sum()),
            "actuators": int(item.nu),
        }
    comparison["height_increase_m"] = (
        comparison["character"]["extent_xyz_m"][2] - comparison["stock"]["extent_xyz_m"][2]
    )
    comparison["mass_increase_kg"] = (
        comparison["character"]["mass_kg"] - comparison["stock"]["mass_kg"]
    )
    (destination / "shape_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    (destination / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
