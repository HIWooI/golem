#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT_DIR/third_party/microduck_rl"
RUN_NAME="golem-s1-smoke"

cd "$UPSTREAM"
export WANDB_MODE=offline
uv run train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 64 \
  --agent.max_iterations 5 \
  --agent.run-name "$RUN_NAME"

CHECKPOINT="$(find logs -type f -name 'model_*.pt' -print | sort | tail -1)"
test -n "$CHECKPOINT"
uv run train Mjlab-Velocity-Flat-MicroDuck \
  --env.scene.num-envs 64 \
  --agent.max_iterations 7 \
  --agent.run-name "${RUN_NAME}-resume" \
  --agent.load-checkpoint "$CHECKPOINT" \
  --agent.resume True

echo "S1 smoke and resume completed from $CHECKPOINT"
