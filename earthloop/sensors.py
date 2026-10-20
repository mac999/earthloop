"""Sensor rig and state estimator.

Mirrors the sensor layout of the real machine:

    IMU        x 3  bucket, arm, boom                    -> absolute pitch w.r.t. gravity
    Rotary     x 1  upper-structure swing axis           -> swing angle
    LiDAR      x 2  cab roof, left and right             -> terrain point cloud
    GNSS       x 2  cab roof, front and rear (RTK)       -> position + baseline heading
    Hydraulic  x 6  boom/arm/bucket head and rod, pump   -> load
    CAN        x 1  J1939, joystick commands             -> labels (actions)

Sensors run at different rates (IMU 200 Hz, CAN 100 Hz, LiDAR 10 Hz), so they
are resampled onto a common timebase. ``SensorRig.sample`` holds the latest
value per channel (zero-order hold) and emits one record per resample tick.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import (
    D2R,
    LinkGeometry,
    absolute_link_angles,
    forward_kinematics,
    heading_from_dual_antenna,
    joints_from_absolute,
    lever_arm_correct,
)


@dataclass
class Channel:
    id: str
    group: str
    label_ko: str
    label_en: str
    unit: str
    rate_hz: float
    kind: str = "scalar"          # scalar | vector | cloud
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "group": self.group, "unit": self.unit,
            "rate_hz": self.rate_hz, "kind": self.kind,
            "label": {"ko": self.label_ko, "en": self.label_en},
            "meta": self.meta,
        }


class SensorRig:
    def __init__(self, cfg, terrain, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.terrain = terrain
        self.rng = rng or np.random.default_rng(1234)
        self.geo = LinkGeometry.from_config(cfg)
        self.calib = cfg.section("calibration")
        self.sync = cfg.section("sync")
        self._bias = {}
        self._last = {}
        self._last_t = {}
        self._prev_est: np.ndarray | None = None
        self._prev_est_t: float = 0.0
        self._prev_rates: np.ndarray = np.zeros(4)
        self.channels: list[Channel] = []
        self._build_channels()

    # ------------------------------------------------------- channel setup
    def _build_channels(self) -> None:
        c = self.cfg
        ko_link = {"boom": "붐", "arm": "암", "bucket": "버킷"}
        for s in c.get("sensors.imu", []):
            link = s["link"]
            self.channels.append(Channel(
                id=f"{s['id']}.pitch", group="imu",
                label_ko=f"{ko_link.get(link, link)} IMU 절대각",
                label_en=f"{link} IMU absolute pitch",
                unit="deg", rate_hz=float(s["rate_hz"]),
                meta={"link": link, "noise_deg": s["noise_deg"],
                      "bias_drift_deg_min": s["bias_drift_deg_min"],
                      "mount_offset_deg": self.calib.get("imu_to_link_offset_deg", {}).get(s["id"], 0.0)},
            ))
            self._bias[f"{s['id']}.pitch"] = 0.0

        rot = c.section("sensors.rotary")
        if rot:
            self.channels.append(Channel(
                id=f"{rot['id']}.angle", group="rotary",
                label_ko="본체 선회각", label_en="Swing angle",
                unit="deg", rate_hz=float(rot["rate_hz"]),
                meta={"resolution_deg": rot.get("resolution_deg")},
            ))

        for s in c.get("sensors.lidar", []):
            self.channels.append(Channel(
                id=f"{s['id']}.points", group="lidar",
                label_ko=f"라이다 {'좌' if 'left' in s['id'] else '우'} 점군",
                label_en=f"LiDAR {'left' if 'left' in s['id'] else 'right'} cloud",
                unit="pts/frame", rate_hz=float(s["rate_hz"]), kind="cloud",
                meta={"mount": s["mount"], "channels": s["channels"],
                      "range_m": s["range_m"],
                      "extrinsic_rpy_deg": self.calib.get("lidar_extrinsic_rpy_deg", {}).get(s["id"])},
            ))

        for s in c.get("sensors.gnss", []):
            self.channels.append(Channel(
                id=f"{s['id']}.enu", group="gnss",
                label_ko=f"RTK GNSS {'전' if 'front' in s['id'] else '후'}",
                label_en=f"RTK GNSS {'front' if 'front' in s['id'] else 'rear'}",
                unit="m (ENU)", rate_hz=float(s["rate_hz"]), kind="vector",
                meta={"mount": s["mount"], "mode": s["mode"],
                      "sigma_h_m": s["sigma_h_m"], "sigma_v_m": s["sigma_v_m"]},
            ))
        self.channels.append(Channel(
            id="gnss.heading", group="gnss",
            label_ko="기선 방위각 (듀얼 안테나)", label_en="Baseline heading (dual antenna)",
            unit="deg", rate_hz=10.0,
            meta={"baseline_m": self.calib.get("gnss_baseline_m"),
                  "sigma_deg": self.calib.get("heading_sigma_deg")},
        ))

        ko_p = {"p_boom_head": "붐 헤드압", "p_boom_rod": "붐 로드압",
                "p_arm_head": "암 헤드압", "p_arm_rod": "암 로드압",
                "p_bkt_head": "버킷 헤드압", "p_pump": "펌프 토출압"}
        for s in c.get("sensors.hydraulic", []):
            self.channels.append(Channel(
                id=s["id"], group="hydraulic",
                label_ko=ko_p.get(s["id"], s["id"]), label_en=s["id"],
                unit="bar", rate_hz=float(s["rate_hz"]),
                meta={"range_bar": s["range_bar"], "noise_bar": s["noise_bar"]},
            ))

        can = c.section("sensors.can")
        ko_can = {"joy_left_x": "좌 조이스틱 X (선회)", "joy_left_y": "좌 조이스틱 Y (암)",
                  "joy_right_x": "우 조이스틱 X (버킷)", "joy_right_y": "우 조이스틱 Y (붐)",
                  "engine_rpm": "엔진 회전수", "pilot_pressure": "파일럿 압력"}
        en_can = {"joy_left_x": "Left joystick X (swing)", "joy_left_y": "Left joystick Y (arm)",
                  "joy_right_x": "Right joystick X (bucket)", "joy_right_y": "Right joystick Y (boom)",
                  "engine_rpm": "Engine RPM", "pilot_pressure": "Pilot pressure"}
        unit_can = {"engine_rpm": "rpm", "pilot_pressure": "bar"}
        for ch in can.get("channels", []):
            self.channels.append(Channel(
                id=f"can.{ch}", group="can",
                label_ko=ko_can.get(ch, ch), label_en=en_can.get(ch, ch),
                unit=unit_can.get(ch, "-1..1"), rate_hz=float(can.get("rate_hz", 100)),
                meta={"is_label": ch.startswith("joy_"), "bus": "J1939"},
            ))

        derived = [
            ("est.swing_deg", "선회각 (추정)", "Swing (est.)", "deg"),
            ("est.boom_deg", "붐 관절각 (추정)", "Boom joint (est.)", "deg"),
            ("est.arm_deg", "암 관절각 (추정)", "Arm joint (est.)", "deg"),
            ("est.bucket_deg", "버킷 관절각 (추정)", "Bucket joint (est.)", "deg"),
            ("est.swing_rate", "선회 각속도", "Swing rate", "deg/s"),
            ("est.boom_rate", "붐 각속도", "Boom rate", "deg/s"),
            ("est.arm_rate", "암 각속도", "Arm rate", "deg/s"),
            ("est.bucket_rate", "버킷 각속도", "Bucket rate", "deg/s"),
            ("est.tip_x", "버킷 끝 X", "Bucket tip X", "m"),
            ("est.tip_y", "버킷 끝 Y", "Bucket tip Y", "m"),
            ("est.tip_z", "버킷 끝 Z", "Bucket tip Z", "m"),
            ("est.depth_to_target", "계획면까지 깊이", "Depth to plan", "m"),
            ("est.soil_resistance", "굴착 저항", "Soil resistance", "kN"),
            ("est.bucket_fill", "버킷 적재량", "Bucket fill", "m3"),
            ("est.swing_rel_deg", "계획 섹터 기준 선회각", "Swing rel. to plan", "deg"),
            ("est.tip_r", "버킷 끝 반경", "Bucket tip radius", "m"),
            ("est.tip_z_rel_ground", "지반면 대비 버킷 높이", "Tip vs ground", "m"),
            ("est.tip_z_rel_plan", "계획면 대비 버킷 높이", "Tip vs plan surface", "m"),
            ("est.reach_ratio", "도달 반경 비율", "Reach ratio", "0..1"),
            ("est.dig_resistance_kn", "굴착 저항 (유압 역산)", "Dig resistance (from hydraulics)", "kN"),
            ("est.payload_m3", "적재량 (붐 압력 역산)", "Payload (from boom pressure)", "m3"),
            ("prev.joy_left_x", "직전 지령 좌X (선회)", "Prev cmd L-X (swing)", "-1..1"),
            ("prev.joy_left_y", "직전 지령 좌Y (암)", "Prev cmd L-Y (arm)", "-1..1"),
            ("prev.joy_right_x", "직전 지령 우X (버킷)", "Prev cmd R-X (bucket)", "-1..1"),
            ("prev.joy_right_y", "직전 지령 우Y (붐)", "Prev cmd R-Y (boom)", "-1..1"),
        ]
        for cid, ko, en, unit in derived:
            self.channels.append(Channel(
                id=cid, group="derived", label_ko=ko, label_en=en,
                unit=unit, rate_hz=float(self.sync.get("resample_hz", 50)),
                meta={"source": "state_estimator"},
            ))

        # Channels derived from LiDAR SLAM; these form the objective (plan residual)
        scan_hz = float((c.get("sensors.lidar", [{}])[0] or {}).get("rate_hz", 10))
        slam_ch = [
            ("slam.residual_rmse_m", "계획면 잔차 RMSE", "Plan residual RMSE", "m",
             "Difference between the SLAM ground surface and the plan. The model's objective is to reduce this"),
            ("slam.residual_mae_m", "계획면 잔차 MAE", "Plan residual MAE", "m", ""),
            ("slam.conformance", "공차 내 정합률", "Conformance", "0..1",
             "Fraction of plan cells within tolerance"),
            ("slam.remaining_m3", "남은 절토량", "Remaining cut", "m3", ""),
            ("slam.plan_coverage", "계획면 관측률", "Plan coverage", "0..1", ""),
            ("slam.map_coverage", "맵 커버리지", "Map coverage", "0..1", ""),
            ("slam.points_per_scan", "스캔당 유효 점수", "Points per scan", "pts", ""),
            ("slam.pose_drift_m", "포즈 드리프트", "Pose drift", "m", ""),
        ]
        truck_ch = [
            ("truck.bearing_rel_deg", "트럭 상대 방위", "Truck bearing (rel.)", "deg",
             "Relative to swing. Must be driven to 0 to load the truck"),
            ("truck.range_m", "트럭 거리", "Truck range", "m", ""),
            ("truck.tip_to_bed_m", "버킷-베드 수평거리", "Tip to bed", "m", ""),
            ("truck.tip_above_rim_m", "버킷-측벽 높이차", "Tip above rim", "m", ""),
            ("truck.over_bed", "베드 위 여부", "Over bed", "0/1", ""),
            ("truck.fill_ratio", "트럭 적재율", "Truck fill", "0..1", ""),
            ("truck.loads", "상차 횟수", "Loads", "count", ""),
        ]
        for cid, ko, en, unit, note in truck_ch:
            self.channels.append(Channel(
                id=cid, group="truck", label_ko=ko, label_en=en, unit=unit,
                rate_hz=float(self.sync.get("resample_hz", 50)),
                meta={"source": "truck", "note": note} if note else {"source": "truck"},
            ))

        for cid, ko, en, unit, note in slam_ch:
            self.channels.append(Channel(
                id=cid, group="slam", label_ko=ko, label_en=en, unit=unit,
                rate_hz=scan_hz, meta={"source": "slam", "note": note} if note
                else {"source": "slam"},
            ))

    def channel_index(self) -> dict:
        return {c.id: c for c in self.channels}

    # ------------------------------------------------------------ sampling
    def sample(self, state, action, t: float, target_z: float | None = None) -> dict:
        """Build sensor observations from the true state (with per-rate zero-order hold)."""
        out: dict = {}
        js = state.joints
        truth_abs = absolute_link_angles(js)

        # --- IMU -----------------------------------------------------------
        for s in self.cfg.get("sensors.imu", []):
            cid = f"{s['id']}.pitch"
            if self._due(cid, t, float(s["rate_hz"])):
                drift = float(s["bias_drift_deg_min"]) / 60.0
                self._bias[cid] += self.rng.normal(0.0, drift * 0.1)
                self._bias[cid] = float(np.clip(self._bias[cid], -1.5, 1.5))
                offset = self.calib.get("imu_to_link_offset_deg", {}).get(s["id"], 0.0)
                v = truth_abs[s["link"]] + offset + self._bias[cid] \
                    + self.rng.normal(0.0, float(s["noise_deg"]))
                self._last[cid] = float(((v + 180.0) % 360.0) - 180.0)   # IMU reads wrap to +/-180 deg
            out[cid] = self._last.get(cid, truth_abs[s["link"]])

        # --- rotary --------------------------------------------------------
        rot = self.cfg.section("sensors.rotary")
        if rot:
            cid = f"{rot['id']}.angle"
            if self._due(cid, t, float(rot["rate_hz"])):
                res = float(rot.get("resolution_deg", 0.02))
                v = js.swing + self.rng.normal(0.0, float(rot.get("noise_deg", 0.03)))
                self._last[cid] = float(round(v / res) * res)
            out[cid] = self._last.get(cid, js.swing)

        # --- GNSS (dual antenna) --------------------------------------------
        heading_truth = 0.0        # tracks are fixed; only the upper structure swings
        base = float(self.calib.get("gnss_baseline_m", 2.4))
        lever = self.calib.get("gnss_lever_arm_m", {})
        h = heading_truth * D2R
        front_truth = np.array([base / 2 * math.cos(h), base / 2 * math.sin(h), float(lever.get("z", 3.0))])
        rear_truth = np.array([-base / 2 * math.cos(h), -base / 2 * math.sin(h), float(lever.get("z", 3.0))])
        for s, truth in zip(self.cfg.get("sensors.gnss", []), (front_truth, rear_truth)):
            cid = f"{s['id']}.enu"
            if self._due(cid, t, float(s["rate_hz"])):
                n = np.array([
                    self.rng.normal(0, float(s["sigma_h_m"])),
                    self.rng.normal(0, float(s["sigma_h_m"])),
                    self.rng.normal(0, float(s["sigma_v_m"])),
                ])
                self._last[cid] = (truth + n).tolist()
            out[cid] = self._last.get(cid, truth.tolist())
        if self._due("gnss.heading", t, 10.0):
            f = np.array(out[f"{self.cfg.get('sensors.gnss')[0]['id']}.enu"])[:2]
            r = np.array(out[f"{self.cfg.get('sensors.gnss')[1]['id']}.enu"])[:2]
            self._last["gnss.heading"] = heading_from_dual_antenna(f, r)
        out["gnss.heading"] = self._last.get("gnss.heading", 0.0)

        # --- LiDAR -----------------------------------------------------------
        for s in self.cfg.get("sensors.lidar", []):
            cid = f"{s['id']}.points"
            if self._due(cid, t, float(s["rate_hz"])):
                self._last[cid] = int(s["points_per_frame"] * float(self.rng.uniform(0.88, 1.0)))
            out[cid] = self._last.get(cid, int(s["points_per_frame"]))

        # --- hydraulics -------------------------------------------------------
        pressures = state.pressures_bar or {}
        for s in self.cfg.get("sensors.hydraulic", []):
            cid = s["id"]
            if self._due(cid, t, float(s["rate_hz"])):
                self._last[cid] = float(pressures.get(cid, 0.0))
            out[cid] = self._last.get(cid, 0.0)

        # --- CAN (labels) -----------------------------------------------------
        a = np.asarray(action, float).reshape(4)
        can_vals = {
            "joy_left_x": float(a[0]), "joy_left_y": float(a[1]),
            "joy_right_x": float(a[2]), "joy_right_y": float(a[3]),
            "engine_rpm": float(state.engine_rpm),
            "pilot_pressure": float(state.pilot_pressure_bar),
        }
        can_rate = float(self.cfg.get("sensors.can.rate_hz", 100))
        for ch, v in can_vals.items():
            cid = f"can.{ch}"
            if self._due(cid, t, can_rate):
                self._last[cid] = v
            out[cid] = self._last.get(cid, v)

        # --- state estimator (sensors -> joint angles) ------------------------
        est = self.estimate(out, target_z, t=t)
        out.update({f"est.{k}": v for k, v in est.items()})
        out["t"] = float(t)
        return out

    def estimate(self, obs: dict, target_z: float | None = None, t: float | None = None) -> dict:
        """Recover joint angles and bucket tip position from IMU pitch, rotary and RTK.

        Rates come from numerically differentiating the joint angles (on the real
        machine this is where gyro rates would be blended in with a complementary filter).
        """
        ids = {s["link"]: s["id"] for s in self.cfg.get("sensors.imu", [])}
        off = self.calib.get("imu_to_link_offset_deg", {})
        boom_abs = obs.get(f"{ids['boom']}.pitch", 0.0) - off.get(ids["boom"], 0.0)
        arm_abs = obs.get(f"{ids['arm']}.pitch", 0.0) - off.get(ids["arm"], 0.0)
        bkt_abs = obs.get(f"{ids['bucket']}.pitch", 0.0) - off.get(ids["bucket"], 0.0)
        rot = self.cfg.section("sensors.rotary")
        swing = obs.get(f"{rot['id']}.angle", 0.0) if rot else 0.0

        # Unwrap the IMU readings relative to the boom
        def _near(ref, v):
            return v + 360.0 * round((ref - v) / 360.0)
        arm_abs = _near(boom_abs, arm_abs) if abs(arm_abs - boom_abs) > 180 else arm_abs
        bkt_abs = _near(arm_abs, bkt_abs) if abs(bkt_abs - arm_abs) > 180 else bkt_abs
        js = joints_from_absolute(boom_abs, arm_abs, bkt_abs, swing)
        fk = forward_kinematics(self.geo, js)
        tip = fk["tip"]
        off_tip = self.calib.get("bucket_tip_offset_m", {})
        tip = tip + np.array([float(off_tip.get("x", 0.0)) * math.cos(swing * D2R),
                              float(off_tip.get("x", 0.0)) * math.sin(swing * D2R),
                              float(off_tip.get("z", 0.0))])
        ground = self.terrain.elevation_at(float(tip[0]), float(tip[1]))
        depth = float(tip[2] - (target_z if target_z is not None else ground))

        cur = np.array([js.swing, js.boom, js.arm, js.bucket], float)
        rates = np.zeros(4)
        if t is not None and self._prev_est is not None and t > self._prev_est_t:
            dt = t - self._prev_est_t
            d = cur - self._prev_est
            d[0] = ((d[0] + 180.0) % 360.0) - 180.0       # wrap the swing delta
            rates = d / dt
            # Light low-pass so differentiated sensor noise does not spike
            rates = 0.65 * self._prev_rates + 0.35 * rates
        if t is not None:
            self._prev_est = cur
            self._prev_est_t = t
            self._prev_rates = rates

        return {
            "swing_deg": js.swing, "boom_deg": js.boom,
            "arm_deg": js.arm, "bucket_deg": js.bucket,
            "swing_rate": float(rates[0]), "boom_rate": float(rates[1]),
            "arm_rate": float(rates[2]), "bucket_rate": float(rates[3]),
            "tip_x": float(tip[0]), "tip_y": float(tip[1]), "tip_z": float(tip[2]),
            "depth_to_target": depth,
            "soil_resistance": 0.0, "bucket_fill": 0.0,     # overwritten with true values below
        }

    # -------------------------------------------------------------- helpers
    def _due(self, cid: str, t: float, rate_hz: float) -> bool:
        if rate_hz <= 0:
            return True
        period = 1.0 / rate_hz
        last = self._last_t.get(cid)
        if last is None or t - last >= period - 1e-9:
            self._last_t[cid] = t
            return True
        return False

    # ------------------------------------------------------ data volume
    def daily_volume(self) -> dict:
        """Estimate daily data volume from the sensor setup (cross-check against config)."""
        bps = 0.0
        for s in self.cfg.get("sensors.imu", []):
            bps += float(s["rate_hz"]) * 9 * 4        # accel3 + gyro3 + quat/eul3, float32
        rot = self.cfg.section("sensors.rotary")
        if rot:
            bps += float(rot["rate_hz"]) * 4
        for s in self.cfg.get("sensors.lidar", []):
            bps += float(s["rate_hz"]) * float(s["points_per_frame"]) * 16   # xyzi float32
        for s in self.cfg.get("sensors.gnss", []):
            bps += float(s["rate_hz"]) * 48
        for s in self.cfg.get("sensors.hydraulic", []):
            bps += float(s["rate_hz"]) * 4
        can = self.cfg.section("sensors.can")
        bps += float(can.get("rate_hz", 100)) * len(can.get("channels", [])) * 4

        raw_gb_day = bps * 86400 / (1024 ** 3)
        ratio = float(self.cfg.get("compression.expected_ratio", 3.4))
        return {
            "bytes_per_s": round(bps, 1),
            "raw_gb_per_day": round(raw_gb_day, 1),
            "compressed_gb_per_day": round(raw_gb_day / ratio, 1),
            "config_raw_gb_per_day": self.cfg.get("storage.raw_gb_per_day"),
            "config_compressed_gb_per_day": self.cfg.get("storage.compressed_gb_per_day"),
            "ratio": ratio,
        }
