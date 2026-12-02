# GOLEM

**Character geometry → mechanical clearance → robot policy adaptation.**

GOLEM fits a generated Stone Golem character to the real Microduck mechanism,
checks interference against the original part CAD, rebuilds mass/inertia and
contact geometry, and adapts a walking policy. The current result is a
**simulation research prototype**, with one manually mapped character.

이미지에서 생성한 캐릭터를 실제 로봇의 기구 제약에 맞추고, 간섭 수정과 보행 학습까지 연결한 프로젝트입니다. 실물 제작·보행은 아직 검증하지 않았습니다.

[Project brief (PDF)](docs/GOLEM_portfolio_r3.pdf) ·
[한국어 case study](docs/PORTFOLIO.md) ·
[Reproduction bundle](https://github.com/HIWooI/golem/releases/tag/v0.1.0-r3) ·
[Licensing](THIRD_PARTY_NOTICES.md)

![Original Microduck and fitted character, with and without textures](docs/media/shape_comparison.png)

*Microduck mechanism: Pollen Robotics. Character surfaces: Tripo generation and
GOLEM processing. Robot model adaptations: CC BY-NC-SA 4.0; see
[model licensing](LICENSE-MODELS.md).*

## What was built

- **Geometry conversion:** fit actual generated head, torso, feet and shin
  surfaces to the retained 14 motor/joint axes; hollow the shells and recompute
  mass/inertia. Estimated final mass: **810.494g**; mounting hardware is excluded.
- **Actual CAD clearance:** replace conservative hardware hull checks with
  Boolean intersections against the original triangle meshes of **65 parts**.
  Repair the right hip, right upper leg and neck regions with local cuts.
- **Policy integration:** preserve the official actor/normalizer, diagnose
  command calibration, run staged PPO adaptation, and verify ONNX export.
- **Evidence:** fixed-command CPU/GPU evaluations, failed-version records,
  reproducible checkpoints, actual physics-state replay and file hashes.

The retained robot, base policy and PPO algorithm are upstream work. GOLEM's
contribution is the geometry/clearance/adaptation/evaluation integration.
Implementation and experimentation used AI coding assistance.

## Measured r3 results

| Test | Result | Scope |
| --- | ---: | --- |
| CPU BAM regression, seeds 5000–5019 | **20/20** | 30s motion + stability protocol |
| CPU BAM additional replication, seeds 9000–9019 | **20/20** | Same protocol, separately fixed new seeds |
| MuJoCo Warp GPU, seed 20261205 | **20/20** | Auxiliary motion/contact test with different delays |
| All-part CAD audit, final CPU trajectory | **750/750**, max overlap **0mm³** | Saved trial-0 poses |
| All-part CAD audit, final GPU trajectory | **1,024/1,024**, max overlap **0mm³** | Samples covering joint-space variation |
| Three repaired CAD pairs, every saved GPU pose | **15,000/15,000**, max overlap **0mm³** | Those three pairs only |

The CPU command sequence is 3s stand → 9s forward at 0.15m/s → 6s left at
0.5rad/s → 6s right at −0.5rad/s → 6s stand. Minimum measured motion and
fall/contact/NaN/continuous-saturation checks are applied. CPU mean forward
speed is **0.149m/s**. The final geometry readaptation used **256 environments ×
50 PPO updates**, after a separate 64×5 smoke run. The engine is
**MuJoCo Warp / mjlab / RSL-RL / BAM M6 XL330**; these are not Isaac/PhysX results.

**Calibration is separate from learning.** The original policy scored 0/20 on
the GOLEM start/stop test. Forward/yaw input calibration already enabled 20/20;
PPO maintained that success rate. Against calibration alone, CPU x/y/yaw RMSE
changed by **+1.5% / −4.4% / +3.4%**: tracking did not improve on every axis.
Left/right response asymmetry remains. The stock-relative RMSE condition for
full G1 acceptance was not met. CPU and GPU results are not pooled.

[Detailed protocol and repair history](docs/REVISION_CLEARANCE_R3.md) ·
[Machine-readable final verification](docs/results/r3_verification.json)

[![Recorded CPU and GPU rollout preview](docs/media/video_preview.png)](https://github.com/HIWooI/golem/releases/download/v0.1.0-r3/after_training_gpu.mp4)

[GPU video — trial 0](https://github.com/HIWooI/golem/releases/download/v0.1.0-r3/after_training_gpu.mp4) ·
[CPU video — trial 0](https://github.com/HIWooI/golem/releases/download/v0.1.0-r3/after_training_cpu.mp4)

Both are 30s, 25fps replays of recorded physics states. No successful trial was
selected to replace the fixed first trial.

## Clearance repair

![Actual CAD overlap and local internal relief at the same recorded pose](docs/media/clearance_repair.png)

A previous model passed the legacy 1mm³ threshold but still had a **0.596mm³**
overlap. That residual was repaired and retrained rather than reported as zero.
The r3 reporting threshold is 1e-6mm³ and raw maximum overlap is retained.
Finite poses do not prove continuous-motion or full-joint-limit clearance.

## Reproduce the recorded experiment

The Git repository contains source, configuration, documentation and compact
results. The release contains the exact models, policies/checkpoints, raw
trials, trajectories, videos and licensing notices. No Tripo key or paid
API generation is needed to evaluate the included model.

```bash
git clone https://github.com/HIWooI/golem.git
cd golem
python3 scripts/fetch_release_artifacts.py
bash scripts/bootstrap_upstream.sh
python3.12 -m venv .venv-bam
.venv-bam/bin/python -m pip install -e '.[geometry,dev]' -e 'third_party/bam[mujoco]'
bash scripts/reproduce_portfolio_eval.sh
```

The artifact downloader verifies the release SHA-256 and member hashes, and
restores only `artifacts/`, `outputs/`, and `output/` without replacing source
or documentation. Existing different files require an explicit `--force`.
Upstream commits are pinned in [LOCKS.md](third_party/LOCKS.md).

```bash
.venv-bam/bin/python scripts/audit_embodiment_clearance.py \
  --embodiment artifacts/characters/stone_golem/embodiment_r3 \
  --config configs/characters/stone_golem_clearance_r3.json \
  --trajectory outputs/20261202_revision/r3_final/gpu_trained/trajectory.npz \
  --samples 1024 --threshold-mm3 0.000001 \
  --output outputs/reproduced_clearance.json
.venv-bam/bin/python -m pytest -q
```

See the [case study](docs/PORTFOLIO.md) for GPU training/evaluation commands.
The full development workspace passed 33 tests. A release-only checkout skips
historical generated fixtures that were intentionally not bundled; those are
not final-r3 failures. PDF regeneration uses ReportLab and macOS fonts.

## Repository map

| Path | Contents |
| --- | --- |
| `src/golem/` | Geometry conversion, CAD clearance, physics/evaluation, Tripo adapter |
| `scripts/` | Build, train, evaluate, audit, render and reproduce |
| `configs/characters/stone_golem_clearance_r3.json` | Final mappings and four measured relief boxes |
| `docs/` | Case study, protocol, historical failures, brief and compact results |
| `third_party_licenses/` | Upstream code, model and policy notices |
| Release bundle | Exact assets, checkpoints and full measured evidence |

## Boundaries and licensing

- One manually mapped character; not a complete arbitrary-image-to-robot product.
- Flat-ground simulation only. Full joint ranges, minimum wall thickness,
  connected mounting pieces, fasteners, cables, sensors, printing tolerances,
  measured mass and physical walking remain unverified.
- **Original GOLEM code: no general license selected.** Public hosting does not
  make it Apache-licensed or grant general reuse rights; see [LICENSE](LICENSE).
- **Microduck code/MJCF/base policies: Apache-2.0. Microduck 3D models and their
  adaptations: CC BY-NC-SA 4.0.** These upstream terms remain applicable; see
  [notices](THIRD_PARTY_NOTICES.md) and [model scope](LICENSE-MODELS.md).

Historical results remain available: [pre-revision failures](docs/HISTORY_20261202_PRE_REVISION.md),
[r1](docs/REVISION_CLEARANCE_R1.md), [r2](docs/REVISION_CLEARANCE_R2.md).
