# 추가 학습 이전 기록

이 문서는 과거 실행 기록을 보존한다. 여기의 현재/진행 중 표현, 819g 질량, 보행 판정은 당시 상태이며 최신 결과는 루트 EXECUTION_STATUS.md를 따른다.

## 현재 작업 대상 — 실제 골렘 형상으로 재설계

사용자 지적에 따라, 원본 CAD에 색상/0.6mm 요철만 입힌 `canonical/` 결과를 캐릭터 형상 변환으로 보지 않는다. 새 후보는 `artifacts/characters/stone_golem/embodiment/`다.

- 실제 Tripo 머리·부리·몸통·발·정강이 파트를 6개 링크 그룹으로 맞췄다. 골격과 14개 모터·관절 축/한계는 유지했다. 부위 매핑과 치수는 수동 설정이다.
- 머리 200×160×140mm, 몸통 120×130×102mm. 동일 자세의 기체 전체 형상 높이는 약 27.2cm→34.5cm로 바뀐다. 텍스처 없는 비교 화면에서도 형태 차이를 확인했다.
- 명목 1.2mm 안쪽 오프셋으로 중공화하고, 기존 머리 상/하부·얼굴·좌/우 몸통 커버를 제거했다. 남긴 모터/전자부품과 샘플 관절 움직임에 1.5mm 여유를 둔 영역을 잘라냈다. 손상된 작은 눈 파트 1개는 볼록 형상으로 보정했고, 5mm³ 미만 불량 조각을 제거했다.
- 13 STL을 mm 단위로 내보내고 다시 읽어 모두 watertight임을 확인했다. 발·정강이 파일에는 분리된 조각이 남으므로 브래킷/연결부 설계가 필요하다. 최소 벽 두께와 프린터 공차는 인증하지 않았다.
- 별도 검사에서 기본 자세+미사용 시드 2000..2031의 복합 관절 자세 총 **33/33**이 외장-부품 볼록 포락체 및 서로 다른 링크의 외장 간 겹침 1mm³ 이하 조건을 만족했다. 검사 범위는 config의 제한된 관절 오프셋이며 전체 관절 한계·모든 조합의 증명이 아니다.
- 추정 질량 약 **737g→819g (+82g)**. 제거 외장 질량을 차감하고 새 중공 메시의 질량·관성을 반영했다. 밀도 1,240kg/m³ 가정, 같은 링크 장식의 겹침은 미차감, 체결물 미포함이므로 실측과 다르다.
- `physics_ready=false`, `fabrication_ready=false`, `walking_verified=false`. 신규 외장의 충돌 분해와 실제 체결, 카메라 시야, 출력·보행 검증이 남았다. 이를 무시한 물리 평가/학습 실행은 코드가 거절한다.
- 코드 검사 및 회귀 테스트 **18 passed**. 현 단계는 형상·조립 검토 프로토타입이며, 이전 모델의 보행/자세 유지 결과를 새 모델에 적용하지 않는다.

실행/검토 파일:

- 설정: `configs/characters/stone_golem_embodiment.json`
- 변환: `src/golem/embodiment.py`, `golem embody`
- 비교 화면: `outputs/embodiment_shape_comparison.png`
- 내부 구조: `outputs/embodiment_mechanism.png`
- 조립 GLB: `artifacts/characters/stone_golem/embodiment/stone_golem_assembled.glb`
- 검사: `embodiment/manifest.json`, `embodiment/clearance_audit.json`, `embodiment/shape_comparison.json`

## 중요 정정 — 실제 이동을 검사한 결과

이전의 “20/20 보행 통과” 주장은 철회한다. 종전 평가기는 전도/접촉/포화와 원본 대비 RMSE만 검사하여 **원본과 수정 기체가 모두 제자리인 경우도 통과**시켰다. `schema_version=2`에서는 평균 전진 ≥0.05m/s, 좌회전 ≥0.1rad/s, 우회전 ≤−0.1rad/s를 추가했다. 같은 30초×20시드로 재실행한 결과:

| 모델 | 자세 유지 | 전진·양방향 회전 | 최종 보행 판정 |
| --- | ---: | ---: | --- |
| 원본 CAD | 20/20 | 0/20 | 실패 |
| CAD 외장 | 20/20 | 0/20 | 실패 |

시드 1000에서 0.15m/s 전진 명령의 실제 평균은 원본 0.000628m/s, CAD 외장 0.000583m/s였다. 기존 RMSE 비교만으로 성공이라고 볼 수 없다. 명령을 1.5×/2× 키운 추가 진단에서도 정지→출발이 안정적으로 성립하지 않았다 (`outputs/command_response_summary.json`). 모터/정책/시뮬레이터 차이의 정확한 원인은 아직 분리하지 못했다. CAD 외장 문제로만 결론 내리지 않는다.

## 현재 판정

| 단계 | 상태 | 실제로 끝난 것 | 아직 필요한 것 |
| --- | --- | --- | --- |
| S0 자원·범위 | 진행 중 | 독립 저장소와 Python 3.12 BAM 환경 구성, 공식 upstream/정책 commit 고정, Tripo CLI 인증·API 연결, GPU·CUDA·Isaac 설치 확인 | Isaac 학습 시험, 실물·출력 경로 확인 |
| S1 원본 기준선 | 진행 중 | 공식 `velstand.onnx`와 BAM M6로 원본 평가: 자세 유지 20/20, 실제 이동 0/20 | GPU에서 64 env × 5 iteration 학습, 체크포인트 저장·재개, 새 체크포인트 ONNX export |
| S2 캐릭터 생성 | 진행 중 (실제 자산 1/3) | Stone Golem 실제 Tripo 생성→semantic segment→decimate→download 완료; 15파트 GLB·미리보기·검사 기록 확보; 세 절차적 placeholder 보존 | 나머지 두 실제 캐릭터, 부위 매핑 자동화; 최종 면 수 21,477로 10,000 목표 미충족 |
| S3 제작 외장 | 실제 형상 프로토타입 | 실제 골렘 6개 링크 그룹·13 STL, 제한된 33자세 간섭 검사 통과 | 체결 브래킷, 분리 조각 연결, 전체 범위/벽 두께/센서 시야·출력 검증 |
| S4 물리 모델 | 새 형상 물성 초안 | 새 외장 질량·관성 및 14관절 모델 로딩 | 신규 외장 충돌 분해, 유효한 물리 평가, 실측 질량 검증 |
| S5 Isaac 학습 | 실행 준비, 약관 확인 대기 | 독립 Isaac 환경·teacher 초기화 PPO 스크립트, GPU에 모델 전송 | NVIDIA 약관 승인, smoke, 기준선 A/B, 학습·재개·ONNX·평가 |

2026-09-30 사용자 명시적 승인 후 Stone Golem의 실제 Tripo v3.1 생성→semantic segment v2→10k 목표 decimate 체인을 실행했다. 세 서버 task 모두 `success`, 실제 비용은 30+40+30=100 credits이며 완료 후 잔액은 `24900`, frozen은 `0`이다. 경량화 조회 중 CLI 네트워크 오류(exit 7)가 있었지만 기존 task ID를 재조회해 완료와 다운로드(exit 0)를 확인했고 중복 제출은 하지 않았다.

최종 전달 GLB는 `artifacts/characters/stone_golem/generation/stone_golem.glb`다. 단계별 원본은 `generation/tripo-out/` 아래에 보존했다. 최종 15개 메시, 21,477 triangles, 2,718,512 bytes를 검사했다. 10,000은 요청한 목표이며 실제 면 수는 이를 초과한다. 미리보기는 기준 이미지의 주요 형태·재질을 유지했다. 실행·과금·검증 기록은 `outputs/tripo_stone_golem_result.json`과 `TRIPO_GENERATION_PLAN.md`, 생성 manifest는 `artifacts/characters/stone_golem/generation/tripo_manifest.json`에 있다. 기존 `physics/` 결과는 절차적 proxy 기록이다. 새 `canonical/` 결과는 실제 Microduck CAD 외장에 Tripo 색상·재질을 옮기고 얕은 표면 변형을 적용한 별도 모델이다. 자유형 Tripo 몸체를 기계 골격으로 쓰지는 않는다.

## 이전 CAD 표면 변경 실험 — 형상 목표 미충족

- 입력: 실제 생성한 Stone Golem GLB. 머리/몸통 파트는 설정 파일에서 수동 지정한다.
- 유지: 14 XL330 모터, 원본 몸체/관절 위치·축·한계, 다리·발, 센서 개구부, 외장 안쪽과 보호된 체결 부위.
- 변형: `top_head_shell`, `left_shell`, `right_shell`의 바깥 패치만 최대 0.6mm 이내 돌출; 면 뒤집힘·watertight 검사 통과.
- 질량: 원본 0.73724318kg → 0.739291187326kg, **+2.048g**. 밀도 1,240kg/m³ 가정으로 구형 외장 질량/관성을 빼고 새 외장을 추가한다. 실측값은 아니다.
- 물리: 원본/외장 모두 자세 유지 20/20, **보행 0/20**. x/y/yaw RMSE 비율 **0.999968 / 0.997881 / 0.999888**.
- 아티팩트: `artifacts/characters/stone_golem/canonical/{scene.xml,robot.xml,manifest.json,evaluation_battery.json,fabrication/}`.
- 비교 이미지: `outputs/cad_skin_comparison.png`; 13초 명령 응답 진단 영상: `outputs/stone_golem_cad_response_diagnostic.mp4` (명령·실제 속도 표시).
- 테스트: 관절/몸체 구조 동일, 보호 부위 좌표 불변, 외향 변형 한계, 동일 외장 교체 시 질량 중복 없음, 정지 로봇의 보행 통과를 막는 회귀 검사 포함 총 **13 passed**.

`fabrication_ready=false`: 실제 출력 공차, 슬라이서, 전체 관절 움직임에서의 배선·센서·하우징 간섭과 실물 장착은 미검증이다. 형태 재설계는 얕은 CAD 표면 변형에 한정된다. 자동으로 임의 형상의 로봇을 설계하는 기능은 아니다.

## Isaac 실행 경로

GPU의 `/workspace/golem`을 생성하고 전용 모델·스크립트·로그 경로로 사용한다. 기존 다른 프로젝트 환경은 수정하지 않는다. 확인된 장비는 RTX PRO 6000 Blackwell Server Edition, 97,887MiB VRAM이며 기존 `/workspace/mhc/env/bin/python`에 Isaac Sim 5.1.0.0 / Isaac Lab 0.47.2 / Torch 2.7.0+cu128이 있다.

공식 Microduck 학습은 MuJoCo Warp/mjlab이므로 `scripts/isaac_microduck.py`에 별도 PhysX 환경을 구현했다. ONNX normalizer와 actor 가중치를 옮겨 61D→14D 계약/50Hz를 유지하고, 원본 ONNX 출력과 수치 비교를 실행 전 조건으로 둔다. XL330 전기 파라미터는 가져오되 마찰은 명시적 근사다. PhysX 통과만으로 BAM/실물 전이를 주장하지 않는다. 현재 self-collision은 비활성화되어 별도 간섭 검사가 필요하다. GPU CUDA에서 원본 ONNX와 Torch actor를 20개 입력으로 비교했고 최대 출력 오차 `3.5762786865234375e-07`로 통과했다 (`outputs/isaac_teacher_parity.json`). 이 검사는 Isaac 물리 실행과는 별도다.

첫 64환경×5회 실행은 NVIDIA Omniverse 약관 입력에서 종료됐다. 비대화형 약관 수락 설정은 자동 승인 검토가 사용자 동의 부족으로 차단했고, 별도 승인을 요청한 상태다. **학습이 시작됐거나 체크포인트가 생성됐다고 판정하지 않는다.** 로그: `/workspace/golem/outputs/isaac_smoke.log`.

## 고정된 기준선

| 항목 | 값 |
| --- | --- |
| Microduck RL | `cb70b792312d559a4da09064d92009079671815f` |
| Microduck runtime/CAD | `a9ec4b2079ef8ee7904014089c885bb07d57d63c` |
| Official policies | `1b56c396825c052a4e26e95cf2b8d8298af9e9b4` |
| BAM | `62bd8ce12154340be97e06f7f41a0ca8f116d967` |
| `velstand.onnx` SHA-256 | `1c659be55da94bc5753b707de5c6a3e7c49931e05ca3b6991615cef1a8ba9a45` |
| `alpha_walking.onnx` SHA-256 | `e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c` |
| Stone Golem reference SHA-256 | `0700ff64b5cb9e02493741ffea4bd85fd7732590907e5b884207a3355885a1d8` |

## S4 정적 검증 결과

| 모델 | 전체 질량 | 시작 자세 외장 접촉 | MJCF 판정 |
| --- | ---: | ---: | --- |
| `cat_mascot` | 0.80824318 kg | 0 | 정적 검증 통과 |
| `space_bot` | 0.82224318 kg | 0 | 정적 검증 통과 |
| `stone_golem` | 0.82224318 kg | 0 | 정적 검증 통과 |

외장 질량은 기존 껍질을 제거하지 않고 더한 보수적 추정이다. 실측 replacement mass가 없으므로 제작 모델의 최종 질량으로 사용하지 않는다.

## 과거 BAM M6 고정 평가 결과 — 보행 성공 판정 무효

공식 `velstand.onnx`, 61D observation/14D action, 50 Hz 제어를 사용했다. 각 모델에 같은 평가 시드 `1000..1019`를 적용하고, 매 시험은 30초 동안 정지·직진·좌회전·우회전·정지를 수행한다. 초기 yaw, 관절각, 기저 속도에 작은 난수를 넣었다. 전도, 외장-바닥 접촉, NaN, 0.5초 초과 연속 토크 포화가 없을 때 성공으로 판정한다.

| 모델 | 성공 | 원본 대비 RMSE 비율 x / y / yaw | 판정 |
| --- | ---: | ---: | --- |
| 원본 Microduck | 20/20 | 1.000 / 1.000 / 1.000 | 기준선 통과 |
| `cat_mascot` | 20/20 | 1.000 / 0.979 / 1.000 | proxy 통과 |
| `space_bot` | 20/20 | 1.000 / 0.985 / 1.000 | proxy 통과 |
| `stone_golem` | 20/20 | 1.000 / 0.979 / 1.000 | proxy 통과 |

위 표는 이동 여부를 검사하지 않은 구 평가기 결과다. 상대 오차와 자세 유지 조건만 만족했으며 보행 성공 근거로 사용할 수 없다. 세 절차적 외형은 새 이동 기준으로 아직 재평가하지 않았다. 결과 파일은 `outputs/baseline_battery.json`과 `artifacts/characters/<id>/physics/evaluation_battery.json`에 있다. 절차적 primitive 외형과 보수적 additive mass를 사용한 결과이므로 실제 Tripo 메시나 제작 외장의 검증으로 확대 해석하지 않는다.

구 평가기의 13초 기록은 `outputs/stone_golem_bam_demo.mp4`다. 성공 보행 증거로 사용하지 않는다. H.264, 640×480, 25 fps, 325 frames, 정확히 13.000초이며 SHA-256은 `8959a602b3c1855d0ae952a386e736da5ef118549bf87cee1af780b1173513dd`다.

## 과거 no-BAM wiring 시험

모든 rollout은 공식 `velstand.onnx`와 61D observation/14D action 계약을 사용했다. macOS의 XML position actuator로 실행한 `--no-bam` 결과이며, 학습에 사용된 BAM M6 actuator가 아니므로 성능 판정에 쓰지 않는다.

| 모델 | 최초 전도 | 외장-바닥 접촉 step | 판정 |
| --- | ---: | ---: | --- |
| 원본 Microduck | 4.64 s | 해당 없음 | no-BAM 실패 |
| `cat_mascot` | 1.54 s | 134 | no-BAM 실패 |
| `space_bot` | 1.84 s | 198 | no-BAM 실패 |
| `stone_golem` | 2.82 s | 67 | no-BAM 실패 |

원본도 실패했으므로 이 시험만으로 외장 때문에 정책이 실패했다고 결론내리지 않는다. BAM 평가가 다음 판정 단계다.

## 검증 명령

```bash
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/pytest -q
```

현재 CAD 구현 테스트: pytest `13 passed`. 기존 절차적 검증 기록은 아래에 보존한다.

재현 명령:

```bash
./scripts/run_s4_battery.sh
```

## 즉시 이어갈 명령

09/30 GPU 인증과 전송을 확인했다. SSH 재사용 만료를 줄이려면 사용자가 `ssh -o ControlPersist=2h gpu`로 인증한다. 전송은 이 서버의 파일 속성 제한 때문에 `rsync -r --no-times --no-perms`를 사용한다.

약관 동의가 완료된 환경에서 다음의 짧은 실행부터 검증한다. 아직 성공한 실행 명령으로 간주하지 않는다.

```bash
cd /workspace/golem
/workspace/mhc/env/bin/python scripts/isaac_microduck.py \
  --asset assets/canonical/robot.xml --teacher policies/velstand.onnx \
  --out outputs/isaac_smoke --mode smoke --num-envs 64 --iterations 5 \
  --headless --device cuda:0
```

Tripo는 이전에 승인된 `default` CLI 로그인으로 사용할 수 있다. 2026-09-30 이번 체인 완료 후 사용 가능 잔액은 `24900`, frozen은 `0` credits다. 이번에 제공된 키는 무료 점검 프로세스에만 전달했고 파일이나 로그인 설정에 저장하지 않았다. 무료 재확인 명령은 다음과 같다.

```bash
npx tripo-cli@latest doctor
npx tripo-cli@latest balance --json
```

이번 실행안, 실제 비용과 결과는 `TRIPO_GENERATION_PLAN.md`에 기록했다. 키 원문은 저장소나 이 문서에 기록하지 않는다.
