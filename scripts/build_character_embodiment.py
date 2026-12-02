#!/usr/bin/env python3
import json
from pathlib import Path

from golem.embodiment import build_embodiment

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    result = build_embodiment(
        ROOT / "configs/characters/stone_golem_embodiment.json",
        ROOT / "artifacts/characters/stone_golem/embodiment",
        ROOT,
    )
    print(json.dumps(result, indent=2))
