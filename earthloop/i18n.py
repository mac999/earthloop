"""Korean/English UI string table.

The web UI fetches the whole table from ``/api/i18n`` and switches language
on the client; the CLI uses ``t(key, lang)``.
"""
from __future__ import annotations

STRINGS: dict[str, dict[str, str]] = {
    # ---------------------------------------------------------------- common
    "app.title": {"ko": "EarthLoop 토공 폐루프 시뮬레이터", "en": "EarthLoop Earthwork Closed-Loop Simulator"},
    "app.subtitle": {"ko": "토공 장비 폐루프 학습·검증 — 수집 · 학습 · 현장 자동실행", "en": "Earthwork closed-loop learning — acquire · train · field autonomy"},
    "common.on": {"ko": "켜짐", "en": "On"},
    "common.off": {"ko": "꺼짐", "en": "Off"},
    "common.start": {"ko": "시작", "en": "Start"},
    "common.stop": {"ko": "정지", "en": "Stop"},
    "common.reset": {"ko": "초기화", "en": "Reset"},
    "common.apply": {"ko": "적용", "en": "Apply"},
    "common.run": {"ko": "실행", "en": "Run"},
    "common.none": {"ko": "없음", "en": "None"},
    "common.value": {"ko": "값", "en": "Value"},
    "common.unit": {"ko": "단위", "en": "Unit"},
    "common.property": {"ko": "항목", "en": "Property"},
    "common.loading": {"ko": "불러오는 중", "en": "Loading"},
    "common.ready": {"ko": "준비됨", "en": "Ready"},
    "common.lang": {"ko": "언어", "en": "Language"},
    "machine.select": {"ko": "장비", "en": "Machine"},
    "machine.excavator": {"ko": "굴착기", "en": "Excavator"},
    "machine.dozer": {"ko": "도저", "en": "Dozer"},
    "machine.roller": {"ko": "롤러", "en": "Roller"},

    # ---------------------------------------------------------------- modes
    "mode.monitor": {"ko": "모니터링", "en": "Monitor"},
    "mode.plan": {"ko": "토공계획", "en": "Earthwork Plan"},
    "mode.train": {"ko": "학습", "en": "Training"},
    "mode.deploy": {"ko": "현장모델전송", "en": "Model Deploy"},
    "mode.autorun": {"ko": "현장장비자동실행", "en": "Field Autorun"},

    # ---------------------------------------------------------------- panels
    "panel.channels": {"ko": "텔레메트리 채널", "en": "Telemetry Channels"},
    "panel.models": {"ko": "학습 모델", "en": "Models"},
    "panel.viewport": {"ko": "3차원 관제 화면", "en": "3D Control View"},
    "panel.inspector": {"ko": "속성", "en": "Inspector"},
    "panel.status": {"ko": "상태창", "en": "Status"},

    # ------------------------------------------------------------ simulation
    "sim.play": {"ko": "가상 데이터 재생", "en": "Virtual Data Play"},
    "sim.playing": {"ko": "재생 중", "en": "Playing"},
    "sim.paused": {"ko": "일시정지", "en": "Paused"},
    "sim.speed": {"ko": "배속", "en": "Speed"},
    "sim.episode": {"ko": "에피소드", "en": "Episode"},
    "sim.simtime": {"ko": "시뮬레이션 시각", "en": "Sim Time"},
    "sim.source": {"ko": "데이터 소스", "en": "Source"},
    "sim.source.virtual": {"ko": "가상 생성기 (ROS 2 없음)", "en": "Virtual generator (no ROS 2)"},

    # ---------------------------------------------------------------- channels
    "ch.group.imu": {"ko": "IMU (붐·암·버킷)", "en": "IMU (boom/arm/bucket)"},
    "ch.group.rotary": {"ko": "선회 로터리 엔코더", "en": "Swing Rotary Encoder"},
    "ch.group.lidar": {"ko": "라이다 (좌·우)", "en": "LiDAR (left/right)"},
    "ch.group.gnss": {"ko": "RTK GNSS (전·후)", "en": "RTK GNSS (front/rear)"},
    "ch.group.hydraulic": {"ko": "유압 압력", "en": "Hydraulic Pressure"},
    "ch.group.can": {"ko": "CAN J1939 (조이스틱 지령 = 라벨)", "en": "CAN J1939 (joystick = labels)"},
    "ch.group.derived": {"ko": "추정 상태", "en": "Estimated State"},
    "ch.group.slam": {"ko": "라이다 SLAM (목적 함수)", "en": "LiDAR SLAM (objective)"},
    "ch.group.truck": {"ko": "덤프트럭 (상차 목표)", "en": "Dump Truck (loading target)"},
    "ch.group.cylinder": {"ko": "실린더 위치", "en": "Cylinder Position"},
    "ch.group.encoder": {"ko": "트랙 엔코더", "en": "Track Encoders"},
    "ch.group.drum": {"ko": "드럼 (가속도·진동)", "en": "Drum (accel/vibration)"},

    # --------------------------------------------------------------- truck loading
    "truck.title": {"ko": "상차", "en": "Loading"},
    "truck.load": {"ko": "적재량", "en": "Payload"},
    "truck.fill": {"ko": "적재율", "en": "Fill"},
    "truck.filled": {"ko": "채운 대수", "en": "Trucks filled"},
    "truck.spill": {"ko": "베드 밖 흘림", "en": "Spilled"},
    "truck.accuracy": {"ko": "상차 명중률", "en": "Load accuracy"},
    "truck.bearing": {"ko": "상대 방위", "en": "Relative bearing"},
    "truck.range": {"ko": "거리", "en": "Range"},
    "view.truck": {"ko": "덤프트럭", "en": "truck"},

    # --------------------------------------------------------- surface-matching objective
    "surf.title": {"ko": "계획면 정합", "en": "Plan surface matching"},
    "surf.rmse": {"ko": "잔차 RMSE", "en": "Residual RMSE"},
    "surf.conformance": {"ko": "공차 내 정합률", "en": "Conformance"},
    "surf.remaining": {"ko": "남은 작업량", "en": "Remaining work"},
    "surf.overcut": {"ko": "과굴착 셀", "en": "Overcut cells"},
    "surf.coverage": {"ko": "계획면 관측률", "en": "Plan coverage"},
    "surf.slam_err": {"ko": "SLAM−진실 차", "en": "SLAM vs truth"},
    "surf.dres_pred": {"ko": "예측 잔차감소", "en": "Predicted gain"},
    "surf.map_coverage": {"ko": "맵 커버리지", "en": "Map coverage"},
    "surf.scan": {"ko": "스캔 점수", "en": "Scan points"},
    "surf.drift": {"ko": "포즈 드리프트", "en": "Pose drift"},
    "view.residual": {"ko": "잔차", "en": "residual"},
    "view.slam": {"ko": "SLAM 맵", "en": "slam map"},

    # ------------------------------------------------------- pipeline stages
    "stage.acquire": {"ko": "1 수집", "en": "1 Acquire"},
    "stage.compress": {"ko": "2 압축", "en": "2 Compress"},
    "stage.transfer": {"ko": "3 전송", "en": "3 Transfer"},
    "stage.dataset": {"ko": "4 데이터셋", "en": "4 Dataset"},
    "stage.train": {"ko": "5 학습", "en": "5 Train"},
    "stage.validate": {"ko": "6 검증", "en": "6 Validate"},
    "stage.deploy": {"ko": "7 현장전송", "en": "7 Deploy"},
    "stage.pipeline": {"ko": "▶ 전체", "en": "▶ All"},
    "stage.rollback": {"ko": "롤백", "en": "Rollback"},
    "pipeline.counts": {"ko": "원본 / 번들 / 수신", "en": "raw / bundle / rx"},

    # ---------------------------------------------------------------- plan
    "plan.sector_center": {"ko": "섹터 중심각", "en": "Sector center"},
    "plan.sector_span": {"ko": "섹터 범위각", "en": "Sector span"},
    "plan.radius_inner": {"ko": "안쪽 반경", "en": "Inner radius"},
    "plan.radius_outer": {"ko": "바깥 반경", "en": "Outer radius"},
    "plan.depth": {"ko": "지반면 아래 절토 깊이", "en": "Cut depth below surface"},
    "plan.lift": {"ko": "1회 절토 두께", "en": "Lift thickness"},
    "plan.passes": {"ko": "절토 패스 수", "en": "Passes"},
    "plan.volume": {"ko": "계획 토량", "en": "Planned volume"},
    "plan.apply": {"ko": "계획 반영", "en": "Apply plan"},
    "plan.task": {"ko": "작업 유형", "en": "Task"},
    "plan.heading": {"ko": "스트립 방위", "en": "Strip heading"},
    "plan.length": {"ko": "스트립 길이", "en": "Strip length"},
    "plan.width": {"ko": "스트립 폭", "en": "Strip width"},
    "plan.cut": {"ko": "절토 깊이", "en": "Cut depth"},
    "plan.fill": {"ko": "성토 높이", "en": "Fill height"},
    "plan.target_compaction": {"ko": "목표 다짐도", "en": "Target compaction"},

    # ---------------------------------------------------------------- training
    "train.dataset": {"ko": "학습 데이터셋", "en": "Dataset"},
    "train.windows": {"ko": "윈도 수", "en": "Windows"},
    "train.epochs": {"ko": "에포크", "en": "Epochs"},
    "train.loss": {"ko": "손실", "en": "Loss"},
    "train.val_mae": {"ko": "검증 MAE", "en": "Val MAE"},
    "train.val_r2": {"ko": "검증 R²", "en": "Val R²"},
    "train.start": {"ko": "학습 시작", "en": "Start training"},
    "train.strategy": {"ko": "학습 전략", "en": "Learning strategy"},
    "train.strategy_rank": {"ko": "교사 대비 성능 순 (미학습 지형 21개 평균, 클릭해 선택)", "en": "Ranked by % of teacher (21 unseen terrains, click to select)"},
    "train.dataset_name": {"ko": "데이터셋", "en": "Dataset"},
    "train.vs_teacher": {"ko": "교사 대비 표준/다양화/강변형", "en": "vs teacher std/div/hard"},
    "train.progress": {"ko": "학습 진행", "en": "Training"},
    "train.curve": {"ko": "학습 곡선", "en": "Learning curve"},
    "train.loss": {"ko": "손실", "en": "loss"},
    "train.elapsed": {"ko": "소요 시간", "en": "Elapsed"},

    # ---------------------------------------------------------------- deploy
    "deploy.gate": {"ko": "검증 게이트", "en": "Validation gate"},
    "deploy.pass": {"ko": "통과", "en": "PASS"},
    "deploy.fail": {"ko": "미달", "en": "FAIL"},
    "deploy.send": {"ko": "현장 전송", "en": "Send to field"},
    "deploy.active": {"ko": "현장 적용 모델", "en": "Active field model"},
    "deploy.rollback": {"ko": "롤백", "en": "Rollback"},

    # ---------------------------------------------------------------- autorun
    "auto.mode": {"ko": "제어 모드", "en": "Control mode"},
    "auto.manual": {"ko": "수동 (조이스틱)", "en": "Manual (joystick)"},
    "auto.autonomous": {"ko": "자동 (모델)", "en": "Autonomous (model)"},
    "auto.switch": {"ko": "모드 전환", "en": "Switch"},
    "auto.estop": {"ko": "비상정지", "en": "E-STOP"},
    "auto.deadman": {"ko": "데드맨", "en": "Deadman"},
    "auto.progress": {"ko": "절토 진행률", "en": "Cut progress"},
    "auto.latency": {"ko": "추론 지연", "en": "Inference latency"},

    # ---------------------------------------------------------------- link
    "link.bundle": {"ko": "번들", "en": "Bundle"},
    "link.uplink": {"ko": "업링크", "en": "Uplink"},
    "link.buffered": {"ko": "버퍼 대기", "en": "Buffered"},
    "link.online": {"ko": "연결됨", "en": "Online"},
    "link.offline": {"ko": "끊김 (저장 후 전송)", "en": "Offline (store & forward)"},
    "link.volume": {"ko": "일일 데이터량", "en": "Daily volume"},

    # ---------------------------------------------------------------- log
    "log.info": {"ko": "정보", "en": "INFO"},
    "log.warn": {"ko": "경고", "en": "WARN"},
    "log.error": {"ko": "오류", "en": "ERROR"},
    "log.clear": {"ko": "지우기", "en": "Clear"},
}


def t(key: str, lang: str = "ko") -> str:
    entry = STRINGS.get(key)
    if not entry:
        return key
    return entry.get(lang) or entry.get("ko") or key


def table(lang: str | None = None) -> dict:
    """Return a flat dict for ``lang``, or the full multilingual table if ``lang`` is None."""
    if lang is None:
        return STRINGS
    return {k: t(k, lang) for k in STRINGS}
