#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT_DIR/artifacts/policies/baseline"
BASE="https://huggingface.co/pollen-robotics/microduck-policies/resolve/1b56c396825c052a4e26e95cf2b8d8298af9e9b4"

mkdir -p "$DEST"
curl --fail --location "$BASE/manifest.json" --output "$DEST/manifest.json"
curl --fail --location "$BASE/velstand.onnx" --output "$DEST/velstand.onnx"
curl --fail --location "$BASE/alpha_walking.onnx" --output "$DEST/alpha_walking.onnx"

test "$(wc -c < "$DEST/velstand.onnx" | tr -d ' ')" -gt 100000
test "$(wc -c < "$DEST/alpha_walking.onnx" | tr -d ' ')" -gt 100000
echo "Official policies saved to $DEST"

