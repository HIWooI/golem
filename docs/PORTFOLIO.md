# GOLEM — 캐릭터 형상을 로봇의 실제 제약에 맞추기

**시뮬레이션 연구 프로토타입.** 이미지로 생성한 골렘의 실제 표면을 Microduck의 모터 구조에 맞추고, CAD 간섭 수정·질량/관성 계산·정책 적응·고정 조건 검증을 연결했다. 임의 이미지를 제작 가능한 로봇으로 자동 완성하는 제품이나 실물 보행 완료 사례는 아니다.

## 구현과 발견

생성형 3D 메시에는 모터 공간·관절 축·체결부가 없다. 원본 Microduck의 14개 모터·관절 축은 유지하면서 머리·몸통·발·정강이 형상을 재구성했다. 텍스처 없는 비교에서도 실루엣이 달라진다. 중공화와 내부 여유 공간 처리, 커버 교체에 따른 질량·관성 계산, 외부 바닥 접촉 모델을 구현했다. 최종 추정 질량 810.494g, 밀도 1,240kg/m³, 체결물 미포함이다.

보수적인 부품 볼록 외곽만으로는 실제 간섭을 확정할 수 없어 65개 원본 CAD 삼각형 메시로 검사했다. 고관절·목의 실제 겹침을 제거한 뒤 재학습했고, 다음 GPU 검사에서 기존 1mm³ 기준 아래의 잔여 간섭도 발견했다. 최대 0.596mm³를 통과 처리하지 않고 오른쪽 상부 다리와 목 부위를 다시 절삭했다. 전체 외형을 유지하며 약 0.156g을 제거했다. 13개 STL은 watertight이나 일부 분리 조각의 체결은 남았다.

원래 정책의 정지→출발 실패를 분리 진단해 전진/yaw 입력 보정을 적용했다. 명령 보정만으로도 보행이 시작되었으므로 0→20 성공률을 PPO 단독 성과로 주장하지 않는다. 수정 형상마다 actor·정규화를 보존한 PPO를 재실행하고, 보정 전용 정책과 비교했다. 실제 엔진은 MuJoCo Warp / mjlab / RSL-RL / BAM M6이며 Isaac/PhysX는 사용하지 않았다.

## 최종 측정 결과

| CPU 30초 × 20시드, 5000~5019 | 원래 정책 | 입력 보정만 | PPO 이후 |
| --- | ---: | ---: | ---: |
| 이동·안정성 통과 | 0/20 | 20/20 | 20/20 |
| 전진 평균 (m/s) | 0.000294 | 0.128243 | 0.149227 |
| 좌회전 평균 (rad/s) | 0.004666 | 0.252438 | 0.221538 |
| 우회전 평균 (rad/s) | -0.009964 | -0.498558 | -0.607647 |

추가 CPU 시드 9000~9019에서도 보정 정책과 학습 정책 각각 20/20, GPU seed 20261205 보조 시험도 각각 20/20이다. 모든 CPU 배터리에서 넘어짐·금지 외장 접촉·NaN·연속 모터 포화 실패는 없었다. GPU와 CPU의 지연 설정과 측정 범위가 다르므로 합산 성공률로 제시하지 않는다.

PPO 이후 보정 정책 대비 CPU x/y/yaw RMSE 변화는 각각 **+1.5% / -4.4% / +3.4%**다(낮을수록 좋음). 보행은 유지됐지만 정확도 전체가 개선된 것은 아니다. 보행 시작은 명령 보정 효과와 분리해 해석한다. 좌우 회전 응답 차이와 속도 흔들림이 남아 있다. 원본 대비 상대 RMSE 기준은 미달해 전체 G1 완료로 보지 않는다.

실제 CAD 검사: 최종 CPU **750/750**, GPU **1,024/1,024** 표본에서 최대 겹침 체적 **0mm³**. 수정한 3쌍은 GPU **15,000개 전체 저장 자세**에서도 0mm³다. 별도 무작위 257/257 및 이전 실패 GPU 1,024/1,024 자세도 0mm³. 보고 기준 1e-6mm³이며 연속 시간·전체 관절 범위·실물 공차의 증명은 아니다.

r3 최종 학습은 256환경×50회, 307,200 전이. 실행 검사 64×5는 별도 7,680 전이다. 체크포인트와 공식 ONNX 정규화/가중치 일치를 확인했고 출력 최대 오차는 7.75e-07다.

## 재현과 자료

[최종 2쪽 PDF](GOLEM_portfolio_r3.pdf), [실행 현황](../EXECUTION_STATUS.md), [수정 이력·시험 기준](REVISION_CLEARANCE_R3.md)을 함께 본다. 비교 이미지는 `outputs/20261202_revision/r3/`, 실제 CAD 수정 이미지는 `outputs/20261202_revision/{clearance_detail,neck_clearance_detail,r3_residual_clearance}.png`다.

CPU와 GPU 영상은 `outputs/20261202_revision/r3_final/after_training_{cpu,gpu}.mp4`. 두 영상 모두 각 평가의 첫 번째 시험을 재생한다. 원시 trial JSON, NPZ 궤적, 간섭 보고서, 정책 및 checkpoint와 SHA-256 검증을 포함한다. 성공 장면을 선별하거나 애니메이션으로 대체하지 않는다.

```bash
python3 scripts/fetch_release_artifacts.py
bash scripts/bootstrap_upstream.sh
python3.12 -m venv .venv-bam
.venv-bam/bin/python -m pip install -e '.[geometry,dev]' -e 'third_party/bam[mujoco]'
bash scripts/reproduce_portfolio_eval.sh
```

CPU 고정 회귀 시드는 5000~5019다. 이 시드는 이전 수정에서도 사용했으므로 미관측 시드라고 부르지 않는다. r3 최종 정책 평가 전에 추가 지정한 9000~9019를 별도로 보고한다. GPU 보조 시드는 20261205이며 20ms 지연을 사용한다. 시험은 30초, 전진 목표 0.15m/s와 회전 ±0.5rad/s다. 상세 실패 기준과 모든 단계별 이력은 수정 문서에 있다.

GPU 환경은 `third_party/microduck_rl`에서 `uv sync --frozen`으로 구성한다. 동봉한 실행 검사 후 ONNX로 최종 50회 단계를 재현하려면:

```bash
third_party/microduck_rl/.venv/bin/python scripts/train_golem.py \
  --asset artifacts/characters/stone_golem/simulation_r3/robot.xml \
  --teacher artifacts/policies/golem_r3_20261202/warmstart.onnx \
  --out outputs/reproduced_r3_training --num-envs 256 --iterations 50 \
  --profile startstop --exploration-std 0.02 --learning-rate 0.000003 --desired-kl 0.001
third_party/microduck_rl/.venv/bin/python scripts/evaluate_golem_gpu.py \
  --asset artifacts/characters/stone_golem/simulation_r3/robot.xml \
  --teacher artifacts/policies/golem_r3_20261202/warmstart.onnx \
  --checkpoint artifacts/policies/golem_r3_20261202/final.pt \
  --num-envs 20 --seed 20261205 --out outputs/reproduced_r3_gpu
.venv-bam/bin/python scripts/audit_repaired_pairs.py \
  --embodiment artifacts/characters/stone_golem/embodiment_r3 \
  --trajectory outputs/20261202_revision/r3_final/gpu_trained/trajectory.npz \
  --output outputs/reproduced_repaired_pairs.json
```

실행 검사 자체를 다시 할 때는 r2 정책에서 64환경×5회로 시작한다. 설정은 최종 단계와 같고 그 ONNX가 이후 50회 단계의 입력이다. ONNX 초기화는 actor와 정규화를 가져오며 critic/optimizer는 새로 시작한다. GPU/패키지 차이로 비트 단위 재현은 보장하지 않는다. 고정 upstream commit은 `third_party/LOCKS.md`, 실행 환경 패키지 목록은 `outputs/20261202/`에 보존했다.

## 기여와 남은 작업

프로젝트 기여는 캐릭터 부위 매핑, 기계 제약을 반영한 형상 처리, 실제 CAD 간섭 진단·수정, 동역학 모델 구성, 공식 정책 적응 및 평가 도구 통합이다. Microduck 골격·원래 정책·PPO 알고리즘을 새로 개발했다고 주장하지 않는다. AI 코딩 도구의 도움으로 구현·실험했으며 제출자는 본인의 담당 범위와 재현 방법을 설명할 수 있어야 한다.

지원 범위는 수동 매핑한 Stone Golem 1종이다. 제한된 표본의 간섭 없음은 전체 관절 범위의 안전 여유를 증명하지 않는다. 연속 동작·벽 두께·브래킷·분리 조각 연결·케이블·센서 시야·출력 공차·실측 질량·실물 보행이 남았다. 다음 단계는 회전 추종과 좌우 비대칭을 개선하고, 체결 가능한 CAD와 실측 부품으로 물리 모델을 검증하는 것이다.

기반 자료: [Pollen Robotics Microduck](https://github.com/pollen-robotics/microduck), [microduck_rl](https://github.com/pollen-robotics/microduck_rl), [Rhoban BAM](https://github.com/Rhoban/bam), mjlab, RSL-RL, Tripo. upstream 라이선스 사본과 파일별 SHA-256을 공유 ZIP에 포함한다. GitHub 배포 이력은 릴리스에서 관리한다. 기관·대회 제출 여부와는 별개다.

## 공개 자료의 이용 조건

자체 코드는 라이선스 미지정이다. Microduck 코드·MJCF·기본 정책의 Apache-2.0과 3D 모델의 CC BY-NC-SA 4.0을 구분한다. 상업용 모델 이용허락으로 해석하지 않는다. [원문과 적용 범위](../THIRD_PARTY_NOTICES.md)를 확인한다.
