# Model and media licensing

The source-code license status at the repository root does **not** override the
licenses of third-party models. Do not interpret this project as an
Apache-licensed commercial robot asset pack.

## Microduck CAD and its adaptations

Copyright Pollen Robotics. Original source:
[Microduck RL](https://github.com/pollen-robotics/microduck_rl).

The retained Microduck STL geometry, copies or conversions of it, and the
Microduck-derived model components in the GOLEM assembly are provided under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Attribution, noncommercial use, indication of changes, and share-alike terms
apply. The full legal text is in
[third_party_licenses/CC_BY_NC_SA_4_0.txt](third_party_licenses/CC_BY_NC_SA_4_0.txt).

Relevant release paths include the retained Microduck parts under
`artifacts/characters/stone_golem/{embodiment_r3,simulation_r3}/assets/`,
converted geometry within `stone_golem_assembled.glb`, and any corresponding
Microduck-derived portions in the model previews and simulation recordings.
The GOLEM modifications to these licensed model components are distributed
under the same CC BY-NC-SA 4.0 terms. No additional restriction from the root
notice is imposed on rights granted by that license.

Changes by this project include removal/replacement of selected stock covers,
conversion into review assemblies, modified scene/contact configuration, and
addition of character surfaces with hollowing, fitted envelopes and local
clearance reliefs. The retained motor/joint structure comes from Microduck;
Pollen Robotics has not endorsed this project.

The pinned September upstream README already states a separate noncommercial,
share-alike license for 3D files. The upstream's later explicit scope/version
clarification was checked on 2026-12-02 at commit
`96a6d9b4b4947d7d96ab5957dfef2029bbb77a73` and is preserved in
[microduck_rl_LICENSE_MODELS.md](third_party_licenses/microduck_rl_LICENSE_MODELS.md).
The pinned simulation dependency was not upgraded during this check.

## Robot descriptions and policies

Upstream MJCF XML/configuration and official policy weights are separate from
the STL license. Their Apache-2.0 notices are preserved in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The modified MJCF and
fine-tuned policy artifacts retain that upstream attribution and license.
Changes to the evaluated artifacts are described here and in the adjacent
release notices so the checked XML/ONNX bytes and their recorded hashes remain
unchanged.

## Generated character material

Stone Golem character surfaces were generated through Tripo from the project's
reference image, then fitted and processed by GOLEM. They are AI-generated;
this project makes no claim of exclusive ownership over AI-generated features
or third-party material. Tripo output terms are distinct from Microduck's
licenses: [Tripo API terms](https://developers.tripo3d.ai/en/terms).
No blanket Apache license or commercial-use assurance is offered for the
complete assembled character. Original material for which no separate license
has been selected remains subject to the root notice; that reservation does
not restrict the Microduck rights granted above.

The source image/generated character, per-part mappings, density assumptions,
geometry processing and exact policy lineage are recorded in the release.
Screenshots/videos show the resulting composite and credit both the Microduck
mechanism and the generated character. Full fabrication and physical walking
remain unverified.
