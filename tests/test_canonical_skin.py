"""Mechanical invariants of the supported CAD-shell transformation."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

from golem.canonical_skin import deform_exterior, replace_solid_inertia

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck"


def test_identical_replacement_does_not_double_count_mass():
    body = ET.fromstring(
        '<body><inertial mass="1" pos=".02 .01 .03" '
        'fullinertia=".01 .02 .03 .001 .002 .003"/></body>'
    )
    geom = ET.fromstring('<geom pos=".05 .02 .01" quat=".9238795 0 0 .3826834"/>')
    before = dict(body.find("inertial").attrib)
    shell = trimesh.creation.box(extents=[0.02, 0.03, 0.04])
    delta = replace_solid_inertia(body, geom, shell, shell.copy(), 1240.0)
    assert abs(delta) < 1e-12
    for key, value in before.items():
        np.testing.assert_allclose(
            np.fromstring(body.find("inertial").get(key), sep=" "),
            np.fromstring(value, sep=" "),
            atol=1e-12,
        )


@pytest.mark.parametrize("index", [0, 1, 2])
def test_cad_mounts_and_inner_surface_do_not_move(index):
    if not CAD.exists():
        pytest.skip("Pinned Microduck CAD is not installed")
    config = json.loads((ROOT / "configs/characters/stone_golem_cad.json").read_text())
    part = config["shells"][index]
    original = trimesh.load(CAD / "assets" / f"{part['cad_mesh']}.stl", force="mesh")
    replacement, report = deform_exterior(original, part, config["max_relief_m"])
    protected = part["sign"] * original.vertices[:, part["axis"]] <= part["protected_below_m"]
    np.testing.assert_array_equal(original.vertices[protected], replacement.vertices[protected])
    np.testing.assert_array_equal(original.faces, replacement.faces)
    delta = (replacement.vertices - original.vertices) * part["sign"]
    assert delta[:, part["axis"]].min() >= 0
    assert np.linalg.norm(delta, axis=1).max() <= config["max_relief_m"]
    assert replacement.is_watertight and replacement.volume >= original.volume
    assert report["changed_vertices"] > 0


def test_generated_robot_preserves_every_joint_and_body_transform():
    generated = ROOT / "artifacts/characters/stone_golem/canonical/robot.xml"
    if not generated.exists():
        pytest.skip("Build canonical-skin first")
    original = ET.parse(CAD / "robot_groundcontact.xml").getroot()
    replacement = ET.parse(generated).getroot()
    for tag in ["joint", "freejoint", "body", "actuator"]:
        before = [element.attrib for element in original.iter(tag)]
        after = [element.attrib for element in replacement.iter(tag)]
        assert before == after
    assert ET.tostring(original.find("actuator")) == ET.tostring(replacement.find("actuator"))
