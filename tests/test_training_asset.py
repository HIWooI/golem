"""Check the scope of the exterior hull approximation, not just XML loading."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "artifacts/characters/stone_golem/simulation"


def collides(model, i, j):
    return bool(
        model.geom_contype[i] & model.geom_conaffinity[j]
        or model.geom_contype[j] & model.geom_conaffinity[i]
    )


@pytest.mark.parametrize(
    "folder", [FOLDER, *(FOLDER.with_name(f"simulation_r{i}") for i in (1, 2, 3))]
)
def test_exterior_hulls_contact_floor_but_do_not_fill_motor_cavity(folder):
    if not (folder / "scene.xml").exists():
        pytest.skip("Build the simulation asset first")
    model = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    manifest = json.loads((folder / "manifest.json").read_text())
    floor = model.geom("floor").id
    shells = [model.geom(x["name"]).id for x in manifest["collision_hulls"]]
    assert len(shells) >= 13
    for shell in shells:
        assert collides(model, shell, floor)
        for other in range(model.ngeom):
            if other != floor:
                assert not collides(model, shell, other)
    assert not manifest["shell_self_collision_simulated"]
    assert not manifest["fabrication_ready"]
    assert model.nu == 14
    np.testing.assert_allclose(model.body_mass.sum(), manifest["prototype_mass_kg"])


@pytest.mark.parametrize(
    "folder", [FOLDER, *(FOLDER.with_name(f"simulation_r{i}") for i in (1, 2, 3))]
)
def test_stock_pairwise_contact_masks_are_preserved(folder):
    if not (folder / "robot.xml").exists():
        pytest.skip("Build the simulation asset first")
    source_folder = folder.name.replace("simulation", "embodiment")
    source = mujoco.MjModel.from_xml_path(str(folder.parent / source_folder / "robot.xml"))
    target = mujoco.MjModel.from_xml_path(str(folder / "robot.xml"))

    # New hull geoms interleave with old geoms. Match the old geoms by body,
    # mesh, local pose and occurrence order (CAD geoms often have no name).
    def signature(model, i):
        mesh_id = model.geom_dataid[i]
        mesh = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        return (
            int(model.geom_bodyid[i]),
            mesh,
            tuple(np.round(model.geom_pos[i], 8)),
            tuple(np.round(model.geom_quat[i], 8)),
        )

    index = {}
    for i in range(target.ngeom):
        index.setdefault(signature(target, i), []).append(i)
    matches = []
    for i in range(source.ngeom):
        matches.append(index[signature(source, i)].pop(0))
    for i in range(source.ngeom):
        for j in range(i):
            assert collides(source, i, j) == collides(target, matches[i], matches[j])
