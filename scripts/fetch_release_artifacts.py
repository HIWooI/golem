#!/usr/bin/env python3
"""Verify and restore recorded assets without replacing repository source."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RESTORE_ROOTS = {"artifacts", "outputs", "output"}


def install_archive(archive_path, destination, expected_sha256, *, force=False):
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Release SHA-256 does not match the pinned manifest")
    destination = destination.resolve()
    pending = []
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("GOLEM/BUNDLE_MANIFEST.json"))
        members = archive.namelist()
        expected = {"GOLEM/" + row["path"] for row in manifest["files"]}
        expected.add("GOLEM/BUNDLE_MANIFEST.json")
        if len(set(members)) != len(members) or set(members) != expected:
            raise ValueError("Archive members do not match its file manifest")
        for row in manifest["files"]:
            relative = PurePosixPath(row["path"])
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Unsafe archive path")
            info = archive.getinfo("GOLEM/" + row["path"])
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Symlink archive members are not accepted")
            payload = archive.read(info)
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("Archive member SHA-256 does not match")
            if relative.parts[0] not in RESTORE_ROOTS:
                continue
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination) or target.is_symlink():
                raise ValueError("Destination escapes project root or is a symlink")
            if target.exists():
                if not target.is_file():
                    raise ValueError("Destination is not a regular file")
                if target.read_bytes() == payload:
                    continue
                if not force:
                    raise ValueError(f"Different existing file: {relative}; use --force explicitly")
            pending.append((target, payload, (info.external_attr >> 16) & 0o777))
        # Validate every file before any writes, including overwrite conflicts.
        for target, payload, mode in pending:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            os.chmod(target, mode or 0o644)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded release ZIP")
    parser.add_argument("--destination", type=Path, default=ROOT)
    parser.add_argument("--force", action="store_true", help="Replace different recorded artifacts")
    args = parser.parse_args()
    release = json.loads((ROOT / "docs/release_manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix="golem-release-") as folder:
        archive_path = args.archive
        if archive_path is None:
            archive_path = Path(folder) / "release.zip"
            # System curl uses the platform certificate setup on macOS, where
            # standalone Python builds can lack their own CA bundle.
            curl = shutil.which("curl")
            if curl:
                subprocess.run(
                    [curl, "--fail", "--location", "--silent", "--show-error",
                     "--retry", "2", "--connect-timeout", "30", "--max-time", "300",
                     "--proto", "=https", "--proto-redir", "=https",
                     "--output", str(archive_path), "--url", release["url"]],
                    check=True,
                )
            else:
                request = urllib.request.Request(
                    release["url"], headers={"User-Agent": "GOLEM-reproduce"}
                )
                with (
                    urllib.request.urlopen(request, timeout=60) as response,
                    archive_path.open("wb") as stream,
                ):
                    shutil.copyfileobj(response, stream)
        count = install_archive(
            archive_path, args.destination, release["sha256"], force=args.force
        )
    print(f"Verified release; restored {count} artifact files into {args.destination}")


if __name__ == "__main__":
    main()
