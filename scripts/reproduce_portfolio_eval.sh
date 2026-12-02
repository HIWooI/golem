#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
GOLEM="$ROOT_DIR/.venv-bam/bin/golem"
OUT="$ROOT_DIR/outputs/reproduced_portfolio_r3"
SCENE="artifacts/characters/stone_golem/simulation_r3/scene.xml"
POLICY="artifacts/policies/golem_r3_20261202"
mkdir -p "$OUT"

"$GOLEM" evaluate-battery \
  third_party/microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml \
  --policy "$POLICY/calibrated_teacher.onnx" --bam \
  --duration 30 --trials 20 --seed-start 5000 --output "$OUT/stock.json"

"$GOLEM" evaluate-battery "$SCENE" \
  --policy artifacts/policies/baseline/velstand.onnx --bam \
  --duration 30 --trials 20 --seed-start 5000 --output "$OUT/original.json"

for ITEM in calibrated_teacher policy; do
  "$GOLEM" evaluate-battery "$SCENE" --policy "$POLICY/$ITEM.onnx" --bam \
    --duration 30 --trials 20 --seed-start 5000 --baseline "$OUT/stock.json" \
    --output "$OUT/${ITEM}_regression.json"
  "$GOLEM" evaluate-battery "$SCENE" --policy "$POLICY/$ITEM.onnx" --bam \
    --duration 30 --trials 20 --seed-start 9000 \
    --output "$OUT/${ITEM}_replication.json"
done
