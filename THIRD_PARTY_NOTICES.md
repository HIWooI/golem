# Third-party notices and changes

GOLEM combines existing robot hardware descriptions and a pretrained policy
with project-specific character geometry processing, clearance diagnosis and
adaptation/evaluation tooling. No upstream author endorses this project.

| Component | Pinned source / scope | Terms |
| --- | --- | --- |
| Pollen Robotics Microduck | `a9ec4b2079ef8ee7904014089c885bb07d57d63c`; robot/runtime reference | [Apache-2.0 copy](third_party_licenses/microduck_APACHE_2_0.txt) |
| Pollen Robotics microduck_rl | `cb70b792312d559a4da09064d92009079671815f`; training recipe, MJCF/configuration | [Apache-2.0 copy](third_party_licenses/microduck_rl_APACHE_2_0.txt) |
| Microduck STL model files | Retained CAD meshes and their conversions/adaptations; see [scope](LICENSE-MODELS.md) | [CC BY-NC-SA 4.0](third_party_licenses/CC_BY_NC_SA_4_0.txt) |
| Pollen Robotics microduck-policies | Hugging Face revision `1b56c396825c052a4e26e95cf2b8d8298af9e9b4`; `velstand.onnx`, `alpha_walking.onnx` | Apache-2.0; [pinned model card](third_party_licenses/microduck_policy_model_card.md) |
| Rhoban BAM | `62bd8ce12154340be97e06f7f41a0ca8f116d967`; M6 XL330 actuator model | [Apache-2.0 copy](third_party_licenses/bam_APACHE_2_0.txt) |
| Tripo | Generated Stone Golem character surfaces, not an upstream robot design | [API service/output terms](https://developers.tripo3d.ai/en/terms) |

Sources: [Microduck](https://github.com/pollen-robotics/microduck),
[microduck_rl](https://github.com/pollen-robotics/microduck_rl),
[official policies](https://huggingface.co/pollen-robotics/microduck-policies),
[BAM](https://github.com/Rhoban/bam).

## Modification record

- **MJCF:** retained the pinned 14-actuator kinematics, removed selected stock
  covers, added character surfaces, recomputed mass/inertia and added exterior
  contact hulls. The source/modified hashes and exact collision scope are recorded
  in model manifests. These XML derivatives retain Apache-2.0.
- **Meshes:** fitted/hollowed the character surfaces and made four local relief
  cuts; retained CAD components were copied or converted for inspection.
  Microduck model material and adaptations retain CC BY-NC-SA 4.0.
- **Policies:** imported the original `velstand.onnx` actor/normalizer, applied
  explicit forward/yaw input calibration, and performed staged PPO adaptation.
  Final ONNX/PT files and lineage are in the release. These policy derivatives
  retain the Apache-2.0 attribution of the official base policy.
- **Training/evaluation:** integrated the official mjlab/RSL-RL/BAM workflow with
  start/stop commands, controlled adaptation, actual-motion gates, and CAD audits.
  Algorithm and hardware inventions are not attributed to GOLEM.

Evaluated binary/XML files retain their measured bytes and hashes. Adjacent
`GOLEM_MODIFICATIONS.md` files carry the derivative/attribution notices in the
release. Retain these notices with redistributed files.

The original GOLEM code has **no selected general license**. This statement does
not restrict rights in Apache-2.0 or CC-licensed upstream material. Dependencies
installed by the setup scripts retain their own licenses; their checkouts are
not vendored in the Git repository. License checks were made on 2026-12-02.
