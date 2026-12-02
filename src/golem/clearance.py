"""CAD triangle solids used for clearance checks, without convexifying cavities."""

import manifold3d
import mujoco
import numpy as np
import trimesh

from .embodiment import frame, geom_world, to_solid


def hardware_solid(model, data, geom):
    """Return the original mesh in its rigid body's frame; fail on invalid CAD."""
    mesh_id = int(model.geom_dataid[geom])
    if mesh_id < 0 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError("Expected a CAD mesh geom")
    vertices = trimesh.transform_points(
        geom_world(model, data, geom), np.linalg.inv(frame(data, int(model.geom_bodyid[geom])))
    )
    start = model.mesh_faceadr[mesh_id]
    faces = model.mesh_face[start : start + model.mesh_facenum[mesh_id]]
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError(f"Invalid original CAD solid at geom {geom}")
    solid = to_solid(mesh)
    if solid.status() != manifold3d.Error.NoError:
        raise ValueError(f"Invalid manifold CAD at geom {geom}: {solid.status()}")
    return solid


def intersection(a, b):
    """Broad-phase rejection only; all reported volumes use actual triangles."""
    aa = np.asarray(a.bounding_box()).reshape(2, 3)
    bb = np.asarray(b.bounding_box()).reshape(2, 3)
    if np.any(aa[0] >= bb[1]) or np.any(bb[0] >= aa[1]):
        return manifold3d.Manifold()
    return a ^ b
