# GOLEM r3 — CAD clearance repair and walking adaptation

Simulation research prototype, 2026-12-02. One generated Stone Golem character
fitted to the pinned Microduck mechanism; manual part mapping. Original code
has no general license selected. This is not a fabricated/hardware-validated
robot or a complete arbitrary-image-to-robot product.

## Recorded results

- CPU BAM: 20/20 regression trials and 20/20 separately fixed replication trials.
- GPU MuJoCo Warp: 20/20 auxiliary trials with different delay settings.
- Actual 65-part CAD audit: CPU 750/750 and GPU 1,024/1,024 sampled poses, max
  overlap 0mm³. Three repaired pairs: 15,000/15,000 saved GPU poses, max 0mm³.
- Final readaptation: 256 environments × 50 PPO updates after a 64×5 smoke run.
- CPU forward mean 0.149m/s for a 0.15m/s target.

Command calibration alone already enabled 20/20 walking; do not attribute that
entire gain to PPO. Against calibration alone, x/y/yaw RMSE changed by
+1.5% / −4.4% / +3.4%. Full stock-relative G1 acceptance remains unmet.
Geometry sampling does not certify continuous motion, full joint limits,
mounting, print tolerances or physical walking. Isaac/PhysX was not used.

## Download

- `GOLEM_portfolio_r3_bundle.zip`: exact assets, checkpoints, raw trials,
  trajectories, CAD audits, code snapshot and licensing notices.
- `GOLEM_portfolio_r3.pdf`: two-page project brief.
- `after_training_cpu.mp4` and `after_training_gpu.mp4`: 30s recorded physics
  replays of trial 0, without selecting a favorable replacement trial.
- `SHA256SUMS.txt`: asset checksums.

The repository's `scripts/fetch_release_artifacts.py` validates the bundle and
restores the data directories. It does not overwrite source or docs. The bundle
was tested locally through this path; tests of historical unbundled fixtures
are intentionally skipped. Workspace checks passed 33 tests and Ruff.

## Licensing and provenance

Original GOLEM code: no general license selected. Third-party grants remain
applicable: Microduck code/MJCF/base policies and their indicated derivatives
retain Apache-2.0; Microduck 3D model material and adaptations retain
**CC BY-NC-SA 4.0**. The latter requires attribution, noncommercial use,
modification notices and share-alike distribution. See the repository's
`LICENSE`, `LICENSE-MODELS.md` and `THIRD_PARTY_NOTICES.md` and the copies included
in the ZIP. Tripo-generated character provenance is separately identified.

This release adds the missing explicit model-license notices from the earlier
local portfolio bundle. Evaluated XML/ONNX and mesh bytes have not been changed;
modification notices sit alongside them so measurement hashes remain valid.
Experiment JSON fields about external submission describe their prepublication
snapshot; this GitHub release records the later public distribution.
