# EarthLoop 다기종 확장 진행상황

**최종 갱신**: 2026-12-06 (v0.3.1, 코드 변경 없음 · 점검 결과 §0 추가)
**상태**: 1~4단계 + 가성비 작업 1~9 + 0.3.1(플래너 구간 확장, 안전 위반 0, 3세대 모델, `docs/performance.md`) 완료 — 장비 추상화, 도저(3 use case), 롤러(2 use case) 모두 CLI 파이프라인(수집→압축→전송→데이터셋→학습→검증→배포→자율주행)과 웹 UI에서 동작. 굴착기 동작은 리팩터링 전과 수치까지 동일. 기본 모델 `dz_v3_dag2`(교사 대비 85 %), `rl_v3_bc`(54 %), 검증 게이트 전부 PASS. use case별 목적함수·완료조건·게이트·패턴은 전부 `machines/<kind>.json`에 선언. 10번(공유 현장 협업)과 아이작심 애드인은 보류.

---

## 0. 저장소·환경 점검 (2026-12-06)

- 동기화: 로컬 main이 origin/main보다 3커밋 뒤처져 있어 fast-forward pull 완료. 현재 HEAD `9781ab9`(2026-11-08), 로컬 전용 커밋 없음.
- 프로젝트 개요: 하드웨어 없이 센서·장비·토양·트럭을 모사해 수집→압축→전송→데이터셋→학습→검증→배포→자율주행 폐루프를 돌리는 토공 장비 시뮬레이터. 의존성은 numpy·flask·matplotlib뿐(NumPy 트랜스포머 자체 구현). 굴착기(cut_load) 위에 도저 3 UC, 롤러 2 UC를 키트 구조로 확장한 상태.
- 굴착기 기준선(v0.2, 변경 없음): 기본 모델 `sp_ft` 교사 대비 93 %(미학습 지형 21개, 3 suite). 상차는 하이브리드 플래너 88 %(정책 단독 22 %). 추론 p99 약 1.5 ms(예산 10 ms).
- 기능 테스트 `PYTHONPATH=. python tools/test_all.py` (Windows 11, 시스템 Python): **12/15 PASS, 3 FAIL**.
  - PASS: config 3, teacher 6 UC, terrain 2, web api 1.
  - FAIL: pipeline dozer / excavator / roller 3건 모두 validate 단계에서 `OSError: [WinError 123]`.
  - 원인: `earthloop/pipeline/validate.py:130`이 `path.split("/")[-1]`로 모델 이름을 뽑는데, Windows 경로는 `\` 구분이라 전체 경로가 이름이 되어 `models/C:\...validate.json`을 만들려다 실패. `os.path.basename`으로 바꾸면 해결될 것으로 보임(미수정). 11-08의 15/15 PASS는 Linux/macOS 경로 기준.
- 로컬 작업공간: `.venv` 없음(시스템 Python에 의존성 설치되어 있음). `runs/`는 git 미추적이며 10-21 굴착기 실행 산출물 + `runs/dozer`, `runs/roller` 존재.
- 이전 로컬 요약본은 `progress_local_1021.md`(미추적, 굴착기 단일 기종 시점)로 남겨 둠.
- 학습 전략 데이터셋: 새로 clone한 상태에서는 전략이 지정한 데이터셋(ds_div 등)이 없어 웹 학습이 `Dataset not found`로 실패함(`runs/`는 git 제외). 각 전략 프리셋에 `data` 레시피(에피소드·시간·수집 설정·DAgger 모델·데이터셋 설정)를 추가하고, `strategy.build_dataset()`으로 생성. 학습 탭 **Dataset** 버튼은 이제 선택한 전략의 데이터셋을 만든다(이미 있으면 유지, 진행 막대 표시). 일괄 생성은 `PYTHONPATH=. python tools/make_datasets.py [--machine KIND] [--only NAME]`. README 설치 절차에 "Datasets for the learning strategies" 절 추가.
  - 굴착기 5종 생성 실측: 약 18분(데이터셋당 3~5분), 결과 합계 15 MB(개당 2.5~4.4 MB), 생성 중 임시 데이터 최대 약 145 MB(완료 후 삭제).
  - 원래 수집 설정은 기록이 없어 전략 설명을 근거로 재구성함. README 표 수치와 똑같이 재현되지는 않음. 도저·롤러 DAgger 레시피는 동봉 모델(dz_v3_dag2, rl_v3_bc)로 운전.

---

## 1. 구조 (현재)

```
config.json                  공통 설정 (site, link, model, train, validate, ui, dagger)
machines/<kind>.json         장비별 설정 — 깊은 병합으로 config.json 위에 덮임
earthloop/machines/          MachineKit 인터페이스(base.py) + excavator / dozer / roller 키트
earthloop/sim/               machine.py·operator.py(굴착기), vehicle.py(궤도 차량 공통), dozer.py, roller.py
earthloop/plan.py            CutPlan(부채꼴) · StripPlan(스트립 절토/성토) · CompactionPlan(다짐)
earthloop/slam.py            LiDAR SLAM + 계획 비종속 잔차 필드 (토큰 격자는 plan이 소유)
earthloop/terrain.py         DEM + 다짐 층(compaction) + 블레이드/드럼 풋프린트, 더미·트렌치 생성
```

장비 선택: `--machine KIND` > `EARTHLOOP_MACHINE` > `config.json machine.kind`. 웹 상단 **Machine** 셀렉터로 런타임 전환(엔진이 설정 재로드·장면 재생성). use case는 `--set plan.task=…` 또는 plan 탭 **Task**.

작업공간 분리: `runs/`(굴착기), `runs/dozer/`, `runs/roller/`.

지반: `simulation.terrain.relief`(파장·진폭 옥타브, 이전엔 코드 상수)와 `simulation.terrain.source`(실측 DEM .npy/.npz/.asc — grid_m 리샘플·현장 중심 정렬, 경사·기복·변동 무시, 계획·토질 무작위화 유지)를 설정으로 노출.

### 장비에 닿는 유일한 통로 = `MachineKit`

| 키트 메서드 | 역할 | 굴착기 | 도저 | 롤러 |
|---|---|---|---|---|
| `build_plan` | 작업 영역·목표면 | CutPlan 부채꼴 | StripPlan (cut_carry / spread_fill / backfill) | CompactionPlan (static / vibratory) |
| `prepare_terrain` | 시나리오 지형 | 중간착수 선절토 | 더미(평정 사다리꼴)·트렌치, 선행 레인 | 선행 레인 다짐 |
| `build_sim` | 시뮬레이터 | ExcavatorSim | DozerSim (블레이드 절삭·운반·살포, 설계면 보호 양방향) | RollerSim (패스당 포화 다짐, 정적/진동 상한 분리, CMV) |
| `build_objective` | 목적 맵 | SlamPipeline | SlamPipeline (본체 추종) | CompactionPipeline (드럼 CMV → IC 맵) |
| `build_operator` | 교사 | ScriptedOperator | DozerOperator (reverse/approach/load/push/carry/spread/dump) | RollerOperator (align/forward/backward/shift, 진폭 제어) |
| `sensor_rig` | 센서·상태추정 | IMU×3·로터리 | IMU×2·실린더·트랙 엔코더 | IMU·드럼 가속도·엔코더 |
| `derive` | 파생 관측 | tip_r, payload 역산… | 레인 횡편차, 날 높이, 하중 역산… | CMV, 맵 부족량, 패스 수… |
| `hybrid` | 플래너 구간 | 상차 + 정지 복구 | 후진·정렬 + 정지 복구 | 레인 변경 + 정지 복구 |
| `safety` | 지오펜스·과부하 | 버킷 끝 반경·방위 | 본체 직사각 + 사토/더미 구역 | 본체 직사각 |
| `pose_payload`/`telemetry` | 3D·HUD | 암 3세그먼트 | 차체+블레이드 | 차체+드럼 |

교사는 세 기종 모두 **상태 래치 없이 매 스텝 관측에서 단계를 재추론**(DAgger 전제). 후진 중 여부는 속도 부호로 읽는다.

---

## 2. use case 선언 (목적함수 · 완료 상태 · 게이트)

`machines/<kind>.json → machine.use_cases[]` 한 블록이 use case 하나를 정의한다. 키트 코드에는 물리와 교사만 있고, UC 추가·변경은 json 편집으로 끝난다.

```json
{"key": "spread_fill",
 "objective": {"direction": "fill", "metric": "rmse_m", "tolerance": 0.05, "horizon_s": 3.0, "advantage_beta": 1.0},
 "done":      {"conformance_min": 0.9, "overcut_cells_max": 10, "spilled_max_m3": 2.0},
 "gates":     {"surface_rmse_reduction_min": 0.03}}
```

| 블록 | 소비처 | 뜻 |
|---|---|---|
| `objective.direction` | `plan.direction` → `ResidualField.objective()` | 잔차 부호(cut +1 / fill·compact −1). 코드의 과업명 분기 제거 |
| `objective.metric`, `horizon_s`, `advantage_beta`, `weight_*`, `aux_loss_weight` | `dataset.build`, `train.run` | 라벨 = 지표의 지평 내 감소량, 샘플 가중, 보조 손실 (공통 기본값은 `config.json dataset.objective`) |
| `objective.tolerance` | `ResidualField.bind(plan)` | 정합률·과굴착 공차 (롤러는 다짐 단위) |
| `done` | `plan.completion()` | HUD `task` 행, plan 탭 기준 막대, acquire 로그, 게이트 `task_completion`, autorun JSON |
| `gates` | `validate.run` | 해당 UC의 게이트 덮어쓰기 |

정적 다짐 UC는 시뮬레이터가 진동 회로를 잠근다(`sim.vib_enabled`) — 정책이 과업을 관측하지 않아도 기계 제어 쪽에서 강제.

| 기종 | use case | 완료 조건 |
|---|---|---|
| 굴착기 | cut_load | 정합률 ≥ 0.9, 과굴착 ≤ 12셀, 적재/절토 ≥ 0.8, 흘림 ≤ 0.5 m³ |
| 도저 | cut_carry | 정합률 ≥ 0.9, 과굴착 ≤ 10셀, 흘림 ≤ 1 m³ |
| 도저 | spread_fill | 정합률 ≥ 0.9, 과성토 ≤ 10셀, 흘림 ≤ 2 m³ |
| 도저 | backfill | 정합률 ≥ 0.9, 과성토 ≤ 10셀, 흘림 ≤ 2 m³ |
| 롤러 | compact_static / compact_vibratory | 다짐 정합률 ≥ 0.9 (±0.03), 과다짐 ≤ 10셀 |

정합률·과굴착은 공통 `ResidualField.objective()`가 계획 `direction`(절토 +1 / 성토·다짐 −1)에 따라 부호를 뒤집어 계산한다.

---

## 3. 검증 결과

### 3-1. 굴착기 회귀 (리팩터링 전후 동일 확인)

`autorun --seconds 40`(sp_ft): 잔차 0.450→0.4134 m, 정합률 6.4 %, 절토 0.875 m³, 상차 0.561 m³ — **리팩터링 전과 모든 필드 동일**. `acquire 1×30 s` → 1500 샘플, `dataset` → 50 윈도, dres 평균 0.31 mm — **동일**. 마지막 롤러 변경 후에도 재확인함.

### 3-2. 교사 (토대 진실, 300 s, seed 0)

| 기종·과업 | 잔차 RMSE | 정합률 | 과굴착/과다짐 | 비고 |
|---|---|---|---|---|
| 도저 cut_carry | 0.300→0.243 m (−18.5 %) | 22 % | 0 | 9사이클, 사토 반출 34.6 m³ |
| 도저 spread_fill | 0.300→0.255 m (−14.9 %) | 11 % | 8 | 더미 16.8 m³ → 스트립 |
| 도저 backfill | 0.800→0.624 m (−22.0 %) | 30 % | 4 | 트렌치 0.8 m |
| 롤러 compact_vibratory | 0.283→0.214 (−24.3 %) | 42 % | 0 | 진폭 제어로 과다짐 0 |
| 롤러 compact_static | 0.283→0.245 (−13.3 %) | 12 % | 0 | 정적은 사양 이상 다짐 불가 |

(잔차 단위: 도저 m, 롤러 상대 다짐도. 40 m³ 규모 작업이라 300 s로는 미완료.)

### 3-3. 1세대 모델 (BC, 교사 8에피소드×150 s 시나리오 무작위, 60 epoch)

| 기종 | 데이터셋 | 학습 | 검증 게이트 | autorun 150 s |
|---|---|---|---|---|
| 도저 dz_bc_v1 | 2,807 윈도 (20ch→4ch) | MAE 0.143, R² 0.71, 103 s | 잔차 감소 14.2 % PASS, 안전 위반 3 FAIL, dres R² FAIL | −6.4 %, 정합률 6.8 %, 흘림 8.0 m³, 달성률 36 % |
| 롤러 rl_bc_v1 | 2,847 윈도 (17ch→3ch) | MAE 0.157, R² 0.61, 64 s | 잔차 감소 5.5 % PASS, 안전 위반 1 FAIL | −9.2 %, 정합률 7.5 %, 과다짐 0, 달성률 54 % |

### 3-3b. 동일 프로토콜 비교 (미학습 지형 201–203, 150 s, 잔차 감소율 평균)

| 기종·과업 | 교사 | BC | BC + DAgger 1 | 동봉 |
|---|---|---|---|---|
| 도저 cut_carry | 18.3 % | 11.9 % | 9.8 % | dz_dag1 |
| 도저 spread_fill | 15.5 % | 0.0 % | 4.1 % | |
| 도저 backfill | 19.4 % | 6.0 % | 5.9 % | |
| 롤러 compact_vibratory | 13.2 % | 7.3 % | 7.9 % | rl_dag1 |
| 롤러 compact_static | 11.3 % | 6.1 % | 7.3 % | |

굴착기 초기와 같은 양상(BC 단독 = 교사의 1/3~2/3). DAgger 1라운드는 성토 과업을 0에서 떼어 놓았지만, 굴착기에서 93 %까지 간 "2라운드 + 다양화 미세조정"은 아직 안 함. 도저 정책은 스트립 밖으로 측면 흘림(150 s당 8~15 m³)이 있어 `spilled_max_m3` 완료 기준에 걸린다. 검증 게이트: `rl_dag1` 전부 PASS, `dz_dag1` 안전 위반(지오펜스 3건) FAIL → `--force` 배포.

### 3-4. UI 캡처 (`docs/images/`)

`machine_select.png`, `dozer_1_plan.png`, `dozer_2_cut_carry_teacher.png`, `dozer_3_spread_fill_teacher.png`, `dozer_4_backfill_teacher.png`, `dozer_5_autorun.png`, `roller_1_plan.png`, `roller_2_vibratory_teacher.png`, `roller_3_static_teacher.png`, `roller_5_autorun.png`. 헤드리스 크로미움으로 찍었고 콘솔 오류 0. 기종 전환(굴착기→도저→롤러→굴착기) 자동 검사 통과.

---

### 3-5. 기능 테스트 (`tools/test_all.py`, 15/15 PASS)

config 3 / teacher 6 UC / terrain 2 (relief, DEM npz·asc) / pipeline 3 기종(임시 작업공간에서 수집→…→자율주행) / web API(기종 전환·과업 변경·계획 적용·수집 잡). 로그 `runs/test_all.log`.

### 3-6. UC별 성능 리포트 (`tools/uc_report.py`, `runs/<kind>/reports/`)

`uc_<task>.csv/.png`(잔차·정합률·달성률 시간축, 교사 vs 모델), `summary.png`, `train_<model>.png`. 시간축에서 드러난 것 두 가지:
- **도저 cut_carry 정책은 첫 20 s에 한 패스로 교사보다 빨리 깎은 뒤 130 s 동안 진전이 없다** — 다음 패스를 시작하지 못하고 후진/정렬 플래너와 주고받기만 한다. 교사는 느리지만 계속 수렴. 성토 과업 정책은 첫 패스부터 약함(더미 적재 구간 미학습).
- **롤러 교사도 지형 201에서 60 s 이후 잔차가 멈춘다**(0.245). 레인 변경(SHIFT) 뒤 다음 레인 진입이 안 되는 것으로 보임 — 조사 필요(§6).

### 3-7. 영상·클로즈업

v3 모델 자율주행 영상(웹 화면, 4×): `docs/videos/{dozer_cut_carry,dozer_backfill,roller_vibratory}.{mp4,gif}` — README Highlights 아래 "Autonomous runs"에 삽입.

`tools/record.py`에 `REC_MACHINE`/`REC_TASK`와 `teacher` 모드 추가. `runs/videos/`에 도저 cut_carry(교사·자율 dz_dag1), 도저 backfill(교사), 롤러 진동(교사·자율 rl_dag1) 5편(webm + mp4, 메타데이터 제거). 3D 뷰에 **follow** 토글(이동 장비를 카메라가 따라감) 추가. 롤러 드럼이 수직으로 그려지던 뷰어 버그 수정(실린더 축 = 차량 횡축이라 추가 회전 불필요), 블레이드를 강철색으로 분리. 클로즈업 `docs/images/dozer_6_blade_down.png`(절삭 중 −0.26 m, 적재 1.31 m³), `dozer_7_blade_up_reverse.png`(후진 중 +0.12 m), `roller_6_drum.png`.

## 4. 구현 중 잡은 문제

| 문제 | 원인 | 조치 |
|---|---|---|
| 도저 저항 1986 kN 폭주 | 하중 항력을 매 스텝 누적 | 항력을 하한으로만 적용 |
| 후진 시 제자리 회전 | 후진 방위를 +180°로 계산 | 전 단계 전방 유지, 횡편차 보정만 부호 반전 |
| 스트립 셀 1/4만 집계 | 반셀 오프셋 샘플을 격자에 스냅하며 중복 제거 | 반셀 간격 오버샘플 후 unique |
| 성토 레인 재료 고갈 후 빈 패스 반복 | 교사가 레인별 더미 잔량을 모름 | `plan.source_left()`로 고갈 레인 후순위 |
| 더미 밑에서 블레이드 못 내림 | 둥근 더미가 바이트보다 높음 | 평정 사다리꼴, 길이 8 m, 최대 바이트 0.3 m |
| 롤러 과다짐 729셀 | 목표 넘긴 셀에도 진동 | 정적 상한 1.0 / 진동 상한 1.12 분리, 교사 진폭 제어 |
| 롤러 드럼이 수직으로 그려짐 | 실린더 축(Y)에 X축 90° 회전을 덧씌움 | 회전 제거, 구름은 Y축 스핀 |
| 성토 잔차 기둥이 전부 적갈색 | 뷰어가 음수 잔차를 과굴착으로 칠함 | 페이로드에 `direction` 추가, `work = direction×잔차`로 착색 |

---

## 5. 유지한 설계 원칙

- 관측은 장비가 알 수 있는 값만(토대 진실은 평가·표시 전용).
- 기하로 풀리는 구간(상차·후진·레인 변경)은 플래너, 저항이 변하는 구간은 학습.
- 목적 맵(SLAM/IC)과 토대 진실 분리, `objective_slam` vs `objective_truth`.
- 장면은 `Scene.build` 한 곳, 장비 분기는 키트 한 곳.
- `model.py`, `train.py`, `dataset.py`, `deploy.py`, `compress.py`, `transfer.py`, `policy.py`는 기종 코드 없음 (train은 미러 증강 채널만 설정으로 이동).

---

### 3-8. v0.3.0 UC별 결과 (지형 201, 150 s, 교사 / 동봉 모델)

| UC | 잔차 감소 (교사 / dag1 동봉 / dag2) | 연료 ℓ/m³ (교사 / dag1 / dag2) |
|---|---|---|
| 도저 cut_carry | 17.7 / 19.3 / 23.6 % | 0.066 / 0.067 / 0.059 |
| 도저 spread_fill | 15.6 / 2.7 / 5.6 % | 0.092 / 0.486 / 0.267 |
| 도저 backfill | 18.3 / 3.8 / 16.1 % | 0.125 / 0.542 / 0.117 |
| 롤러 compact_vibratory | 24.2 / — / 7.7 % | 0.036 / — / 0.101 |
| 롤러 compact_static | 11.4 / — / 7.5 % | 0.084 / — / 0.118 |

전략표(3 suite 평균)는 절토 suite 비중이 커서 dag1이 1위(91 %)지만, 성토 과업은 dag2가 훨씬 낫다(backfill 16 vs 4 %). 두 모델이 보완적 — 다음 라운드는 과업별 가중 평가나 과업 조건부 미세조정이 답. 남은 약점: 도저 성토 살포(더미 적재 구간), 롤러 전반(교사 단계 패턴의 1/3, 안전 위반 3건), 도저 지오펜스 이탈 3건.

### 3-9. v0.3.1 — 플래너 구간 확장·3세대 모델 (2026-11-08)

검증 게이트의 안전 위반(도저 3건·롤러 2건) 원인: 정책이 레인 시작선을 지나 계속 후진하는데, 플래너는 끝단에서의 복귀 구간만 맡고 있었음. 도저는 시작 위치(몸체 = 시작선 −2.6 m)가 지오펜스 위반선(−7 m)과 4 m 거리라 제동거리(2.6 m/s, 1.2 m/s² → 2.8 m)만으로도 이탈.

- `DozerHybrid`/`RollerHybrid`: "시작선 뒤에서 아직 후진 중"도 복귀 구간으로 편입, 인계는 시작 창 안에서 후진이 멈춘 뒤(`speed > −0.2`)에만.
- `DozerSafety`: 지오펜스 하한 = 시작선 − 블레이드 오프셋 − 레인 변경 후퇴 5 m − 1.5 m(기동 영역) − 3 m 여유. 교사 자신의 후퇴 구간이 펜스 안에 들어오도록.
- 결과: 두 기종 모두 게이트 10/10 PASS, 위반 0. 잔차 감소율도 에피소드 조기 종료가 없어져 도저 9.5→18.4 %, 롤러 3.0→7.6 %.
- 전략표에 과업별 suite 추가(`task:<key>`, 지형 201–203) + `strategies.png` 차트. v3 재학습(무작위 시나리오 10 에피소드 BC + DAgger 2라운드):

| 기종 | 1위 | 2위 | 3위 | 비고 |
|---|---|---|---|---|
| 도저 | `dz_v3_dag2` **85 %** (cut_carry 28.5 vs 교사 17.5) | dag1 72 % | bc 69 % | spread_fill 전 모델 2~6 % (교사 15.5) — 남은 약점. 3 suite 기준 90 %(v2 dag1 91 %와 동급) |
| 롤러 | `rl_v3_bc` **54 %** | dag2 42 % | dag1 30 % | DAgger가 오히려 악화: 교사의 회전 판단이 정책이 못 보는 진실 다짐맵 기준이라 재라벨 데이터가 관측과 불일치. v2 dag2 34 % → 54 % |

기본 모델 `dz_v3_dag2` / `rl_v3_bc`, 전략 프리셋·`.gitignore` 화이트리스트 v3로 교체. UC별 그래프(시간 곡선·학습 곡선·요약)는 `docs/images/perf/`, 표와 해석은 `docs/performance.md`. 설치 점검 `scripts/check.sh`, `scripts\windows\5_check.bat`. 기능 테스트 15/15, 굴착기 회귀 동일.

## 6. 남은 일

**1~9번 진행 상황 (2026-11-08)**

| # | 항목 | 상태 | 비고 |
|---|---|---|---|
| 1 | 재료 프리셋 + FEE | ✅ | `materials/{sand,silt,mixed,clay,gravel}.json`, `earthloop/soil.py`(McKyes N계수, β 최소화), `simulation.soil.material`·`resistance_model`. 굴착기는 `legacy` 고정 → 회귀 동일. 도저 저항 40→122 kN(모래→점토) |
| 2 | 연료·시간 지표 | ✅ | 모든 sim에 `energy_kj/fuel_l/work_s`(`machine.engine`), 완료 기준 `fuel_max_l·fuel_l_per_m3_max·s_per_m3_max`, 데이터셋 라벨 `objective.cost`(fuel/time weight), HUD·리포트·vs_models 열 |
| 3 | 교사 패턴 설정화 | ✅ | `use_cases[].pattern`: 굴착기 band/stroke/load, 도저 lane_order(sequential/centre_out/alternate)·prefer_downhill·load_full_ratio, 롤러 stages(정적→고진폭→저진폭→정적)·lane_done_share·max_passes_per_lane·진동 차단 |
| 4 | 지반 백엔드 프로토콜 | ✅ | `TerrainBackend`(Protocol) + `simulation.terrain.backend` |
| 5 | 도저·롤러 재학습 | ✅ | v2: 도저 `dz_v2_dag1` 91 %(3 suite), 롤러 `rl_v2_dag2` 34 %. v3(0.3.1, 플래너 구간 포함): 도저 `dz_v3_dag2` 85 %(6 suite), 롤러 `rl_v3_bc` 54 % — §3-9 |
| 6 | 롤러 교사 정지 | ✅ | 원인: 레인 완료 판정이 셀 전부(공차 0.02)라 가장자리 셀 때문에 한 레인에 143 s. 90 % 규칙 + 레인당 패스 상한 → 진동 24→44 %, 정적 13→25 % |
| 7 | Proctor 다짐 | ✅ | 함수비-최적함수비 편차로 패스당 이득·도달 밀도 상한 감소, CMV 강성·진폭 종속. 점토 최적 64 %→과습 0 % 효율로 수렴 20→13 % |
| 8 | 전략 비교표 | ✅ | `tools/strategies_table.py` → `runs/<kind>/models/strategies.{json,md,png}`(과업별 suite 포함), 학습 탭 순위에 연결. 기본 모델 dz_v3_dag2 / rl_v3_bc |
| 9 | 블레이드 둔덕·갱신 0.5 s | ✅ | 적재량 비례 반타원체, `ui.scene_refresh_ms` |

도저 교사 추가 수정: 후진 복귀 중 전진 시 조향 부호, 레인 변경 시 후퇴 거리(횡편차 비례), 성토 과업에서 잔량 남은 채 끝 넘어가면 시작점까지 복귀, 시작 레인 = 패턴 첫 레인. 세 과업·두 seed 모두 18~23 %.

10번(공유 현장 협업 토공)은 보류.

- **아이작심 애드인 구조 (TODO, 보류)**: 지반은 `TerrainBackend` 프로토콜(`lower/raise_/compact/footprint/elevation_at/compaction_at`)의 두 번째 구현으로 붙인다 — 입자 지반을 높이 배열로 투영해 돌려주고, 장비 포즈·명령을 스트림으로 내보냄. `simulation.terrain.backend: "isaac"` 선택, 기본 `heightfield` 경로는 불변. 목적 맵·토큰·파이프라인·UI는 손대지 않음. 선행: 4번(프로토콜 선언).

(UC별 작업 패턴·실무 근거·미구현 항목은 `docs/uc_excavator.md`, `docs/uc_dozer.md`, `docs/uc_roller.md`에 영문으로 정리.)

- **도저 자율주행 영상(웹 장면, seed=train.seed)에서 dz_dag1은 215 s 동안 절토 0 m³** — 스트립 앞에서 블레이드를 올린 채 전후진만 반복(후진 플래너↔정책 인계 루프). CLI autorun(seed+5)·지형 201에서는 첫 패스를 수행했으니 시작 자세 분포 문제로 보임. 다음 라운드의 1순위.
- 롤러 교사 레인 변경 후 정지(지형 201, 60 s 이후) 원인 조사. 도저 정책의 '한 패스 후 정지' — 후진 플래너 인계 조건(`DozerHybrid.drive`, 빈 블레이드 + 스트립 끝)과 정책의 재진입 학습 데이터 부족.

- 도저 spread_fill 전용 데이터·미세조정(살포 구간 교사 에피소드 가중, 또는 과업 조건부 모델 선택). 전략표의 `task:spread_fill` 열이 지표.
- 롤러: DAgger 대신 정책이 보는 IC 맵 기준으로 교사 회전 판단을 바꾸거나(관측 일치), 회전을 플래너로 넘기고 속도만 학습.
- 도저 정책의 측면 흘림(8~15 m³, 지오펜스 이탈은 0.3.1에서 해결): 교사에 흘림 회피 동작이 없음(블레이드 과적재 시 측면 유출) → 교사 `load_full` 하향 또는 흘림 패널티를 `advantage` 가중에 반영(`objective.metric`을 `remaining_m3`로 바꿔 실험 가능).
- 롤러 IC 맵 vs 진실 오차 ~0.1(CMV 잡음) — 맵 평활 또는 패스 수 가중.
- 세 기종이 같은 스트립을 순서대로(절토→살포→다짐) 작업하는 공유 현장 시나리오.
- Windows 배치는 `3_run.bat dozer` 형태로 기종 인자 지원 추가했으나 cmd.exe에서 미실행.
- Windows에서 validate 모델 이름 추출 버그(§0) 수정 후 test_all 15/15 재확인.
- 커밋은 사용자 요청 시.
