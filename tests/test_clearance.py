import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh

from golem.clearance import hardware_solid, intersection
from golem.embodiment import apply_local_reliefs, frame, to_solid


def test_original_cad_keeps_cavity_and_body_frame(tmp_path):
    # A convex hull would falsely flag a component inside the CAD's open bore.
    ring = trimesh.creation.annulus(r_min=0.01, r_max=0.02, height=0.01)
    file = tmp_path / "ring.stl"
    ring.export(file)
    root = ET.fromstring(
        '<mujoco><asset/><worldbody><body name="core" pos="1 2 3" quat=".70710678 0 0 .70710678"/></worldbody></mujoco>'
    )
    ET.SubElement(root.find("asset"), "mesh", name="cad", file=str(file))
    ET.SubElement(root.find("worldbody/body"), "geom", type="mesh", mesh="cad")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    core = hardware_solid(model, data, 0)
    probe = to_solid(trimesh.creation.box(extents=[0.005] * 3))
    assert abs(intersection(core, probe).volume()) < 1e-12
    assert intersection(to_solid(ring.convex_hull), probe).volume() > 1e-9
    np.testing.assert_allclose(core.bounding_box(), ring.bounds.ravel(), atol=1e-8)
    world = core.transform(frame(data, model.body("core").id)[:3])
    assert abs(world.volume() - core.volume()) < 1e-12


def test_local_relief_is_scoped_and_keeps_closed_shell():
    outer = to_solid(trimesh.creation.box(extents=[0.04] * 3))
    inner = to_solid(trimesh.creation.box(extents=[0.03] * 3))
    shell = outer - inner
    relief = [{"part": "torso", "size_m": [0.01, 0.01, 0.01], "center_m": [0.02, 0, 0]}]
    unchanged = apply_local_reliefs(shell, "head", relief)
    fixed = apply_local_reliefs(shell, "torso", relief)
    assert unchanged.volume() == shell.volume()
    assert 0 < fixed.volume() < shell.volume()
    assert str(fixed.status()) == "Error.NoError"
