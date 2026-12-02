from __future__ import annotations

import math
from pathlib import Path

from golem.mjcf_builder import build_mjcf, primitive_inertia, validate_scene

ROOT = Path(__file__).resolve().parents[1]


def test_ellipsoid_inertia() -> None:
    actual = primitive_inertia("ellipsoid", [1.0, 2.0, 3.0], 5.0)
    assert actual == (13.0, 10.0, 5.0)


def test_box_inertia() -> None:
    actual = primitive_inertia("box", [1.0, 2.0, 3.0], 3.0)
    assert actual == (13.0, 10.0, 5.0)


def test_build_and_load_stone_golem(tmp_path: Path) -> None:
    upstream = ROOT / "third_party" / "microduck_rl"
    if not upstream.exists():
        return
    scene = build_mjcf(ROOT / "configs" / "characters" / "stone_golem.json", upstream, tmp_path)
    result = validate_scene(scene)
    assert result["valid"] is True
    assert result["nu"] == 14
    assert len(result["shell_collision_geoms"]) == 2
    assert math.isfinite(result["total_mass_kg"])
