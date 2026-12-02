# GOLEM r3 portfolio evidence bundle

이 묶음은 캐릭터 형상 변환, 실제 CAD 간섭 수정 및 보행 정책 적응의 코드·모델·측정 자료다. 완성된 실물 로봇이 아니라 시뮬레이션 연구 프로토타입이다.

먼저 [2쪽 PDF](output/pdf/GOLEM_portfolio_r3.pdf), [프로젝트 설명](docs/PORTFOLIO.md), [수정·시험 기록](docs/REVISION_CLEARANCE_R3.md)을 확인한다. 최신 수치는 [실행 현황](EXECUTION_STATUS.md)과 `outputs/20261202_revision/r3_final/verification.json`에 있다. r0~r2 결과는 실패와 수정 이력이며 현재 결과와 구분한다.

`outputs/20261202_revision/r3_final/after_training_cpu.mp4`와 `after_training_gpu.mp4`는 각각 trial 0의 실제 물리 궤적을 재생한 30초 영상이다. 제어 입력 보정과 PPO 효과를 분리해 비교한다. CPU와 GPU 시험 범위는 같지 않으며, 전체 G1·제작·실물 보행 완료를 주장하지 않는다.

## 재현

```bash
bash scripts/bootstrap_upstream.sh
python3.12 -m venv .venv-bam
.venv-bam/bin/python -m pip install -e '.[geometry,dev]' -e 'third_party/bam[mujoco]'
bash scripts/reproduce_portfolio_eval.sh
```

GPU 실행과 형상 재생성 명령은 `docs/PORTFOLIO.md`와 `PROJECT_README.md`에 있다. 네트워크 연결은 고정 upstream/의존성 설치에 필요하며 Tripo 키나 유료 생성 호출은 필요하지 않다. Python/패키지 고정 기록은 `outputs/20261202/`에 있다. PDF 재생성은 ReportLab과 macOS AppleGothic/Arial 폰트를 사용한다.

묶음에는 최종 r3 모델과 이전 정책 이력/간섭 근거가 포함된다. r0~r2의 전체 모델은 용량을 줄이기 위해 제외했으며 해당 모델 전용 테스트는 건너뛴다. 필요한 경우 각 config로 다시 만들 수 있다. 원본 생성 메시, 고정 upstream commit 및 라이선스 사본을 포함한다. `BUNDLE_MANIFEST.json`은 파일별 SHA-256과 경로 정규화를 기록한다. 인증 정보와 로컬 가상환경은 제외했다. 묶음을 만드는 과정에서 외부 게시·자동 업로드는 하지 않았다.

제출자는 실제 담당 범위와 AI 도구 활용을 설명하고 재현할 수 있어야 한다. 이 묶음의 생성은 외부 제출이나 공개 게시를 의미하지 않는다.

## 라이선스

자체 코드의 일반 이용허락은 미지정이다. Microduck 코드·MJCF·기본 정책은 Apache-2.0, 3D 모델과 그 변형은 CC BY-NC-SA 4.0이다. 이 둘을 혼동하지 않도록 `LICENSE`, `LICENSE-MODELS.md`, `THIRD_PARTY_NOTICES.md`와 `third_party_licenses/`를 동봉했다. 모델의 비영리·출처 표시·변경 표시·동일조건 공유 요구는 유지된다. 기존 실험 JSON의 외부 제출 상태는 실험 당시의 기록이며 이후 공개 이력은 GitHub 릴리스를 따른다.
