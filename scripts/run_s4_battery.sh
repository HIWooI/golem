#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GOLEM="$ROOT_DIR/.venv-bam/bin/golem"
POLICY="$ROOT_DIR/artifacts/policies/baseline/velstand.onnx"
UPSTREAM_SCENE="$ROOT_DIR/third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml"
BASELINE="$ROOT_DIR/outputs/baseline_battery.json"

test -x "$GOLEM"
test -f "$POLICY"

"$GOLEM" evaluate-battery "$UPSTREAM_SCENE" \
  --policy "$POLICY" --bam --output "$BASELINE" \
  --duration 30 --trials 20 --seed-start 1000

for character in cat_mascot space_bot stone_golem; do
  "$GOLEM" evaluate-battery \
    "$ROOT_DIR/artifacts/characters/$character/physics/scene.xml" \
    --policy "$POLICY" --bam \
    --output "$ROOT_DIR/artifacts/characters/$character/physics/evaluation_battery.json" \
    --duration 30 --trials 20 --seed-start 1000 --baseline "$BASELINE"
done

echo "S4 BAM batteries completed."
