import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/fetch_release_artifacts.py"
spec = importlib.util.spec_from_file_location("fetch_release", SCRIPT)
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def make_archive(path, entries):
    manifest = {"files": [
        {"path": name, "sha256": hashlib.sha256(blob).hexdigest()}
        for name, blob in entries.items()
    ]}
    with zipfile.ZipFile(path, "w") as archive:
        for name, blob in entries.items():
            archive.writestr("GOLEM/" + name, blob)
        archive.writestr("GOLEM/BUNDLE_MANIFEST.json", json.dumps(manifest))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_restore_verifies_and_does_not_overwrite_source(tmp_path):
    archive = tmp_path / "release.zip"
    digest = make_archive(archive, {"artifacts/model.txt": b"model", "src/app.py": b"new"})
    destination = tmp_path / "project"
    (destination / "src").mkdir(parents=True)
    (destination / "src/app.py").write_bytes(b"local source")
    assert fetch.install_archive(archive, destination, digest) == 1
    assert (destination / "src/app.py").read_bytes() == b"local source"
    assert fetch.install_archive(archive, destination, digest) == 0


def test_rejects_corruption_and_path_traversal(tmp_path):
    archive = tmp_path / "release.zip"
    digest = make_archive(archive, {"artifacts/model.txt": b"model", "../escape": b"bad"})
    with pytest.raises(ValueError, match="Release SHA-256"):
        fetch.install_archive(archive, tmp_path / "dest", "0" * 64)
    with pytest.raises(ValueError, match="Unsafe archive path"):
        fetch.install_archive(archive, tmp_path / "dest", digest)
    assert not (tmp_path / "dest/artifacts/model.txt").exists()


def test_conflicts_are_detected_before_any_writes(tmp_path):
    archive = tmp_path / "release.zip"
    digest = make_archive(archive, {"outputs/new.txt": b"new", "artifacts/model.txt": b"model"})
    destination = tmp_path / "project"
    (destination / "artifacts").mkdir(parents=True)
    (destination / "artifacts/model.txt").write_bytes(b"user edit")
    with pytest.raises(ValueError, match="Different existing file"):
        fetch.install_archive(archive, destination, digest)
    assert not (destination / "outputs/new.txt").exists()
    assert fetch.install_archive(archive, destination, digest, force=True) == 2
