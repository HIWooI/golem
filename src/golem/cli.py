from __future__ import annotations

import argparse
import json
from pathlib import Path

from .canonical_skin import build_canonical_skin
from .headless_eval import evaluate_battery, evaluate_policy
from .mesh_pipeline import generate_placeholder
from .mjcf_builder import build_mjcf, validate_scene
from .tripo_client import TripoClient, run_generation_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"
DEFAULT_UPSTREAM = PROJECT_ROOT / "third_party" / "microduck_rl"


def _print_json(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="golem")
    subparsers = parser.add_subparsers(dest="command", required=True)

    tripo = subparsers.add_parser("tripo")
    tripo_sub = tripo.add_subparsers(dest="tripo_command", required=True)
    tripo_sub.add_parser("balance")
    generation = tripo_sub.add_parser("generate")
    generation.add_argument("--image", type=Path, required=True)
    generation.add_argument("--character-id", required=True)
    generation.add_argument("--segment", action="store_true")
    generation.add_argument("--decimate", action="store_true")
    generation.add_argument("--face-limit", type=int, default=10_000)
    generation.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)

    placeholder = subparsers.add_parser("placeholder")
    placeholder.add_argument("config", type=Path)
    placeholder.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)

    skin = subparsers.add_parser("canonical-skin")
    skin.add_argument("config", type=Path)
    skin.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    skin.add_argument("--output", type=Path, required=True)

    embody = subparsers.add_parser("embody")
    embody.add_argument("config", type=Path)
    embody.add_argument("--output", type=Path, required=True)

    mjcf = subparsers.add_parser("build-mjcf")
    mjcf.add_argument("config", type=Path)
    mjcf.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    mjcf.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)

    validate = subparsers.add_parser("validate")
    validate.add_argument("scene", type=Path)
    validate.add_argument("--output", type=Path)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("scene", type=Path)
    evaluate.add_argument("--policy", type=Path, required=True)
    evaluate.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--duration", type=float, default=13.0)
    evaluate.add_argument("--seed", type=int)
    evaluate.add_argument("--video", type=Path)
    actuator = evaluate.add_mutually_exclusive_group(required=True)
    actuator.add_argument("--bam", action="store_true")
    actuator.add_argument("--no-bam", action="store_true")

    battery = subparsers.add_parser("evaluate-battery")
    battery.add_argument("scene", type=Path)
    battery.add_argument("--policy", type=Path, required=True)
    battery.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    battery.add_argument("--output", type=Path, required=True)
    battery.add_argument("--duration", type=float, default=30.0)
    battery.add_argument("--trials", type=int, default=20)
    battery.add_argument("--seed-start", type=int, default=1000)
    battery.add_argument("--baseline", type=Path)
    battery_actuator = battery.add_mutually_exclusive_group(required=True)
    battery_actuator.add_argument("--bam", action="store_true")
    battery_actuator.add_argument("--no-bam", action="store_true")

    args = parser.parse_args()
    if args.command == "tripo" and args.tripo_command == "balance":
        with TripoClient() as client:
            _print_json(client.balance())
    elif args.command == "tripo":
        path = run_generation_pipeline(
            image=args.image,
            character_id=args.character_id,
            artifact_root=args.artifact_root,
            segment=args.segment,
            decimate=args.decimate,
            face_limit=args.face_limit,
        )
        print(path)
    elif args.command == "placeholder":
        print(generate_placeholder(args.config, args.artifact_root))
    elif args.command == "canonical-skin":
        print(build_canonical_skin(args.config, args.upstream, args.output))
    elif args.command == "embody":
        from .embodiment import build_embodiment

        _print_json(build_embodiment(args.config, args.output, PROJECT_ROOT))
    elif args.command == "build-mjcf":
        print(build_mjcf(args.config, args.upstream, args.artifact_root))
    elif args.command == "validate":
        _print_json(validate_scene(args.scene, args.output))
    elif args.command == "evaluate":
        output = args.output or args.scene.parent / (
            "evaluation_bam.json" if args.bam else "evaluation_no_bam.json"
        )
        result = evaluate_policy(
            scene_path=args.scene,
            policy_path=args.policy,
            upstream_root=args.upstream,
            output_path=output,
            duration_s=args.duration,
            use_bam=args.bam,
            seed=args.seed,
            video_path=args.video,
        )
        summary = {key: value for key, value in result.items() if key != "samples"}
        summary["samples_recorded"] = len(result["samples"])
        summary["result_file"] = str(output.resolve())
        _print_json(summary)
    elif args.command == "evaluate-battery":
        result = evaluate_battery(
            scene_path=args.scene,
            policy_path=args.policy,
            upstream_root=args.upstream,
            output_path=args.output,
            duration_s=args.duration,
            use_bam=args.bam,
            trials=args.trials,
            seed_start=args.seed_start,
            baseline_path=args.baseline,
        )
        _print_json(result)


if __name__ == "__main__":
    main()
