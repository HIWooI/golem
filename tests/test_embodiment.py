"""Tests that distinguish geometry conversion from cosmetic recoloring."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import trimesh

pytest.importorskip("manifold3d")
from golem.embodiment import from_solid, hollow_surface, to_solid

ROOT = Path(__file__).resolve().parents[1]


def test_hollow_surface_keeps_outer_shape_and_removes_solid_interior():
    original = trimesh.creation.icosphere(subdivisions=2, radius=0.03)
    solid, report = hollow_surface(original, 0.0012)
    shell = from_solid(solid)
    assert shell.is_watertight and shell.is_winding_consistent
    np.testing.assert_allclose(shell.bounds, original.bounds, atol=1e-8)
    assert 0 < shell.volume < original.volume * 0.2
    assert not report["small_detail_convex_repair"]
    # Boolean intersection proves the center is empty without a ray-cast dependency.
    center = trimesh.creation.box([0.005, 0.005, 0.005])
    assert (solid ^ to_solid(center)).volume() == 0


def test_hardware_cutout_removes_intersecting_material():
    source = trimesh.creation.icosphere(subdivisions=2, radius=0.03)
    shell, _ = hollow_surface(source, 0.0012)
    keepout = trimesh.creation.box([0.02, 0.02, 0.08])
    cut = shell - to_solid(keepout)
    assert cut.volume() < shell.volume()
    assert (cut ^ to_solid(keepout)).volume() < 1e-12
    assert from_solid(cut).is_watertight


@pytest.mark.parametrize("version", ["embodiment", "embodiment_r3"])
def test_built_character_has_new_envelope_but_unchanged_joint_structure(version):
    folder = ROOT / "artifacts/characters/stone_golem" / version
    if not (folder / "manifest.json").exists():
        pytest.skip("Build character embodiment first")
    report = json.loads((folder / "manifest.json").read_text())
    stock = ROOT / "third_party/microduck_rl/src/mjlab_microduck/robot/microduck"
    original = ET.parse(stock / "robot_groundcontact.xml").getroot()
    result = ET.parse(folder / "robot.xml").getroot()
    for tag in ["body", "joint", "freejoint"]:
        assert [x.attrib for x in original.iter(tag)] == [x.attrib for x in result.iter(tag)]
    assert ET.tostring(original.find("actuator")) == ET.tostring(result.find("actuator"))
    assert report["actuator_count"] == 14
    low, high = np.array(report["shape_bounds_world_m"])
    assert high[2] > 0.32  # Stock top is about 0.274m: recoloring cannot pass this.
    assert high[1] - low[1] > 0.14
    assert not report["physics_ready"]
    assert not report["fabrication_ready"]


@pytest.mark.parametrize("version", ["embodiment", "embodiment_r3"])
def test_exported_fabrication_meshes_reopen_without_boundary_edges(version):
    folder = ROOT / "artifacts/characters/stone_golem" / version / "fabrication"
    files = sorted(folder.glob("*.stl"))
    if not files:
        pytest.skip("Build character embodiment first")
    assert len(files) == 13
    for path in files:
        mesh = trimesh.load(path, force="mesh")
        assert mesh.is_watertight, path.name
        assert mesh.is_winding_consistent, path.name
        assert mesh.volume > 0, path.name
