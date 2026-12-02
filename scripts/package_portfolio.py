#!/usr/bin/env python3
"""Create a reproducible, explicitly selected portfolio bundle with hashes."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".json", ".md", ".py", ".sh", ".xml", ".toml", ".txt", ".log"}
SECRET = re.compile(
    rb"(?:tcli_[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{30,}"
    rb"|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----)"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("selection", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "output/GOLEM_portfolio_bundle.zip")
    args = p.parse_args()
    spec = json.loads(args.selection.read_text())
    files = {}
    modes = {}
    for item in spec["entries"]:
        source = ROOT / item["source"]
        target = Path(item.get("target", item["source"]))
        if not source.exists():
            raise FileNotFoundError(source)
        children = sorted(source.rglob("*")) if source.is_dir() else [source]
        for f in children:
            if not f.is_file() or f.is_symlink():
                continue
            if "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            if any(part in {".env", ".git", ".tripo", ".ssh", ".venv"} for part in f.parts):
                raise ValueError("Private environment path in selected files")
            name = target / f.relative_to(source) if source.is_dir() else target
            if name.is_absolute() or ".." in name.parts or name.as_posix() in files:
                raise ValueError(f"Invalid or duplicate bundle path: {name}")
            blob = f.read_bytes()
            if SECRET.search(blob):
                raise ValueError(f"Credential-like material found in {name}; no value displayed")
            if f.suffix in TEXT_SUFFIXES:
                # Preserve measurements; make host-specific provenance paths portable.
                blob = blob.replace(str(ROOT).encode(), b"$PROJECT_ROOT")
                blob = blob.replace(b"/workspace/golem", b"$GPU_WORKSPACE")
            files[name.as_posix()] = blob
            modes[name.as_posix()] = 0o755 if f.stat().st_mode & 0o111 else 0o644
    manifest = {
        "date": "2026-12-02",
        "scope": spec["scope"],
        "path_normalization": "Only project/GPU absolute prefixes replaced; measured values unchanged.",
        "externally_submitted": False,
        "files": [
            {"path": k, "bytes": len(v), "sha256": hashlib.sha256(v).hexdigest(),
             "mode": oct(modes[k])}
            for k, v in sorted(files.items())
        ],
    }
    files["BUNDLE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, blob in sorted(files.items()):
            info = zipfile.ZipInfo(f"GOLEM/{name}")
            info.create_system = 3
            info.external_attr = (0o100000 | modes.get(name, 0o644)) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, blob)
    with zipfile.ZipFile(args.out) as archive:
        assert archive.testzip() is None
        for item in manifest["files"]:
            assert (
                hashlib.sha256(archive.read("GOLEM/" + item["path"])).hexdigest() == item["sha256"]
            )
    print(
        json.dumps(
            {"archive": str(args.out), "files": len(files), "bytes": args.out.stat().st_size}
        )
    )


if __name__ == "__main__":
    main()
