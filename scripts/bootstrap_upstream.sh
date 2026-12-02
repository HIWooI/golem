#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="$ROOT_DIR/third_party"
RL_COMMIT="cb70b792312d559a4da09064d92009079671815f"
ROBOT_COMMIT="a9ec4b2079ef8ee7904014089c885bb07d57d63c"
BAM_COMMIT="62bd8ce12154340be97e06f7f41a0ca8f116d967"

mkdir -p "$THIRD_PARTY"

clone_and_pin() {
  local url="$1"
  local destination="$2"
  local commit="$3"
  if [[ ! -d "$destination/.git" ]]; then
    git clone --filter=blob:none "$url" "$destination"
  fi
  git -C "$destination" fetch --depth 1 origin "$commit"
  git -C "$destination" checkout --detach "$commit"
  test "$(git -C "$destination" rev-parse HEAD)" = "$commit"
}

clone_and_pin https://github.com/pollen-robotics/microduck_rl.git \
  "$THIRD_PARTY/microduck_rl" "$RL_COMMIT"
clone_and_pin https://github.com/pollen-robotics/microduck.git \
  "$THIRD_PARTY/microduck" "$ROBOT_COMMIT"
clone_and_pin https://github.com/Rhoban/bam.git \
  "$THIRD_PARTY/bam" "$BAM_COMMIT"

echo "Pinned Microduck and BAM sources are ready under $THIRD_PARTY"
