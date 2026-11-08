"""Sensor rig and state estimator (machine-independent part).

Every machine carries the same site-level sensors:

    LiDAR      x 2  roof, left and right                 -> terrain point cloud
    GNSS       x 2  roof, front and rear (RTK)           -> position + baseline heading
    Hydraulic  x n  cylinder and pump pressures          -> load
    CAN        x 1  J1939, joystick commands             -> labels (actions)

Machine-specific sensors (link IMUs and swing encoder on the excavator, blade
and drum sensors on the others) and the state estimator that turns them into
joint angles are added by the subclass each machine kit provides.

Sensors run at different rates (IMU 200 Hz, CAN 100 Hz, LiDAR 10 Hz), so they
are resampled onto a common timebase. ``sample`` holds the latest value per
channel (zero-order hold) and emits one record per resample tick.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import D2R, heading_from_dual_antenna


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
        self.calib = cfg.section("calibration")
        self.sync = cfg.section("sync")
        self._bias: dict = {}
        self._last: dict = {}
        self._last_t: dict = {}
        can = cfg.section("sensors.can")
        self.joy_ids = [c for c in can.get("channels", []) if str(c).startswith("joy_")]
        self.n_act = len(self.joy_ids)
        self.channels: list[Channel] = []
        self._build_channels()

    # ------------------------------------------------------- channel setup
    def _build_channels(self) -> None:
        self._machine_channels()
        self._common_channels()
        rate = float(self.sync.get("resample_hz", 50))
        for cid, ko, en, unit in self._derived_channels():
            self.channels.append(Channel(
                id=cid, group="derived", label_ko=ko, label_en=en,
                unit=unit, rate_hz=rate, meta={"source": "state_estimator"}))
        self._extra_channels()
        self._objective_channels()

    def _machine_channels(self) -> None:
        """Machine-specific sensors (subclass)."""

    def _derived_channels(self) -> list[tuple]:
        """(id, label_ko, label_en, unit) rows produced by ``estimate`` and ``derive``."""
        return []

    def _extra_channels(self) -> None:
        """Channels of site objects the machine works with (subclass)."""

    def _common_channels(self) -> None:
        c = self.cfg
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

        labels = c.get("sensors.hydraulic_labels", {}) or {}
        for s in c.get("sensors.hydraulic", []):
            lb = labels.get(s["id"], {})
            self.channels.append(Channel(
                id=s["id"], group="hydraulic",
                label_ko=lb.get("ko", s["id"]), label_en=lb.get("en", s["id"]),
                unit="bar", rate_hz=float(s["rate_hz"]),
                meta={"range_bar": s["range_bar"], "noise_bar": s["noise_bar"]},
            ))

        can = c.section("sensors.can")
        labels = can.get("labels", {}) or {}
        unit_can = {"engine_rpm": "rpm", "pilot_pressure": "bar"}
        for ch in can.get("channels", []):
            lb = labels.get(ch, {})
            self.channels.append(Channel(
                id=f"can.{ch}", group="can",
                label_ko=lb.get("ko", ch), label_en=lb.get("en", ch),
                unit=unit_can.get(ch, "-1..1"), rate_hz=float(can.get("rate_hz", 100)),
                meta={"is_label": ch.startswith("joy_"), "bus": "J1939"},
            ))

    def _objective_channels(self) -> None:
        """Channels derived from the objective map (LiDAR SLAM or compaction map)."""
        c = self.cfg
        scan_hz = float((c.get("sensors.lidar", [{}])[0] or {}).get("rate_hz", 10))
        rows = [
            ("slam.residual_rmse_m", "계획면 잔차 RMSE", "Plan residual RMSE", "m",
             "Difference between the mapped surface and the plan. The model's objective is to reduce this"),
            ("slam.residual_mae_m", "계획면 잔차 MAE", "Plan residual MAE", "m", ""),
            ("slam.conformance", "공차 내 정합률", "Conformance", "0..1",
             "Fraction of plan cells within tolerance"),
            ("slam.remaining_m3", "남은 작업량", "Remaining work", "m3", ""),
            ("slam.plan_coverage", "계획면 관측률", "Plan coverage", "0..1", ""),
            ("slam.map_coverage", "맵 커버리지", "Map coverage", "0..1", ""),
            ("slam.points_per_scan", "스캔당 유효 점수", "Points per scan", "pts", ""),
            ("slam.pose_drift_m", "포즈 드리프트", "Pose drift", "m", ""),
        ]
        for cid, ko, en, unit, note in rows:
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
        self._sample_machine(out, state, t)
        self._sample_common(out, state, action, t)
        est = self.estimate(out, target_z, t=t)
        out.update({f"est.{k}": v for k, v in est.items()})
        out["t"] = float(t)
        return out

    def _sample_machine(self, out: dict, state, t: float) -> None:
        """Machine-specific sensors (subclass)."""

    def estimate(self, obs: dict, target_z: float | None = None, t: float | None = None) -> dict:
        """State estimator: sensors -> machine state (subclass)."""
        return {}

    def _sample_common(self, out: dict, state, action, t: float) -> None:
        # --- GNSS (dual antenna) on the undercarriage frame ---------------------
        hdg = float(getattr(state, "body_heading_deg", 0.0))
        bx, by = (float(v) for v in getattr(state, "body_xy", (0.0, 0.0)))
        base = float(self.calib.get("gnss_baseline_m", 2.4))
        lever = self.calib.get("gnss_lever_arm_m", {})
        h = hdg * D2R
        z = float(lever.get("z", 3.0))
        front_truth = np.array([bx + base / 2 * math.cos(h), by + base / 2 * math.sin(h), z])
        rear_truth = np.array([bx - base / 2 * math.cos(h), by - base / 2 * math.sin(h), z])
        gnss = self.cfg.get("sensors.gnss", [])
        for s, truth in zip(gnss, (front_truth, rear_truth)):
            cid = f"{s['id']}.enu"
            if self._due(cid, t, float(s["rate_hz"])):
                n = np.array([
                    self.rng.normal(0, float(s["sigma_h_m"])),
                    self.rng.normal(0, float(s["sigma_h_m"])),
                    self.rng.normal(0, float(s["sigma_v_m"])),
                ])
                self._last[cid] = (truth + n).tolist()
            out[cid] = self._last.get(cid, truth.tolist())
        if len(gnss) >= 2 and self._due("gnss.heading", t, 10.0):
            f = np.array(out[f"{gnss[0]['id']}.enu"])[:2]
            r = np.array(out[f"{gnss[1]['id']}.enu"])[:2]
            self._last["gnss.heading"] = heading_from_dual_antenna(f, r)
        out["gnss.heading"] = self._last.get("gnss.heading", hdg)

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
        a = np.asarray(action, float).reshape(-1)
        can_vals = {cid: float(a[k]) for k, cid in enumerate(self.joy_ids)}
        can_vals["engine_rpm"] = float(state.engine_rpm)
        can_vals["pilot_pressure"] = float(state.pilot_pressure_bar)
        can_rate = float(self.cfg.get("sensors.can.rate_hz", 100))
        for ch in self.cfg.get("sensors.can.channels", []):
            cid = f"can.{ch}"
            v = can_vals.get(ch, 0.0)
            if self._due(cid, t, can_rate):
                self._last[cid] = v
            out[cid] = self._last.get(cid, v)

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
        for s in self.cfg.get("sensors.encoder", []):
            bps += float(s["rate_hz"]) * 4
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
