"""Roller kit: wheeled vibratory roller compacting a strip plan.

The objective map is an intelligent-compaction (IC) map: the drum accelerometer's
CMV, georeferenced with RTK, accumulated per cell. Residual = measured compaction
minus target, so the same two-stream policy and the same gates apply, with
over-compaction taking the place of overcut.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..plan import CompactionPlan
from ..sensors import Channel, SensorRig
from ..sim.roller import PassPattern, RollerOperator, RollerSim
from ..slam import PoseTracker, ResidualField, SlamMap
from .base import Hybrid, MachineKit, SafetyAdapter


# ═══════════════════════════════════════════════════════════ IC map
class CompactionMap(SlamMap):
    """SlamMap storing compaction (0..1) instead of elevation; unknown cells read as 0."""
    fallback = 0.0

    def payload(self, lod_m: float = 0.5, terrain=None) -> dict:
        step = max(1, int(round(lod_m / self.grid_m)))
        sub = self.z[::step, ::step]
        nx, ny = sub.shape
        if terrain is not None:
            zt = terrain.z[::step, ::step]
            z = np.where(np.isnan(sub), -99.0, zt)
        else:
            z = np.nan_to_num(sub, nan=-99.0)
        conf = np.nan_to_num(sub, nan=0.0) * 8.0          # colour by compaction in the viewer
        return {
            "nx": int(nx), "ny": int(ny), "step_m": float(self.grid_m * step),
            "origin": [float(-(self.z.shape[0] - 1) / 2.0 * self.grid_m),
                       float(-(self.z.shape[1] - 1) / 2.0 * self.grid_m)],
            "z": [round(float(v), 3) for v in z.ravel()],
            "conf": [round(float(v), 2) for v in conf.ravel()],
        }


class CompactionPipeline:
    """Drum measurements -> pose -> IC map -> residual tokens (same interface as SlamPipeline)."""

    def __init__(self, cfg, terrain, plan, sim, rng=None):
        self.cfg = cfg
        self.terrain = terrain
        self.plan = plan
        self.sim = sim
        self.rng = rng or np.random.default_rng(17)
        self.tracker = PoseTracker(cfg, self.rng)
        ex = cfg.section("site.extent_m")
        self.map = CompactionMap(cfg, float(ex.get("x", 60)), float(ex.get("y", 60)))
        self.field = ResidualField(cfg).bind(plan)
        self.scan_hz = float(cfg.get("slam.ic_rate_hz", 10))
        self._next_scan = 0.0
        self.last = {"points": 0, "cells": 0, "scan_t": -1.0, "n_raw": 0}
        self.scanner = None

    def step(self, t: float, dt: float, heading_deg: float, body_xy=(0.0, 0.0)) -> dict | None:
        if t < self._next_scan:
            return None
        self._next_scan = t + 1.0 / max(self.scan_hz, 1e-3)
        st = self.sim.state
        # One reading per drum-width sample, georeferenced with the (drifting) pose estimate
        n = max(3, int(round(self.sim.drum_w / self.map.grid_m)))
        offs = np.linspace(-self.sim.drum_w / 2.0, self.sim.drum_w / 2.0, n)
        h = math.radians(heading_deg)
        dx, dy = float(st.drum_world[0]), float(st.drum_world[1])
        xs = dx - offs * math.sin(h)
        ys = dy + offs * math.cos(h)
        comp = np.clip((st.cmv - 10.0) / 40.0, 0.0, 1.3)
        pts = np.stack([xs, ys, np.full(n, comp)], 1)
        pose = self.tracker.update(t, dt, body_xy, heading_deg, n)
        pts[:, :2] = pts[:, :2] + pose.drift_xy
        cells = self.map.integrate(pts, t, pose_sigma=pose.match_rmse_m) if abs(st.speed) > 0.05 else 0
        self.last = {"points": int(n), "cells": cells, "scan_t": t, "n_raw": n}
        return self.last

    def residual(self) -> dict:
        return self.field.sample(self.map, self.plan, self.terrain)

    def objective_slam(self) -> dict:
        def known(X, Y):
            ix, iy = self.map._idx(X, Y)
            return ~np.isnan(self.map.z[ix, iy])
        return self.field.objective(lambda X, Y: self.map.elevation_at(X, Y, 0.0),
                                    self.plan, self.terrain, known_at=known)

    def objective_truth(self) -> dict:
        T = self.terrain

        def truth(X, Y):
            nx, ny = T.compaction.shape
            ix = np.clip(np.round(np.asarray(X) / T.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
            iy = np.clip(np.round(np.asarray(Y) / T.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
            return T.compaction[ix, iy]
        return self.field.objective(truth, self.plan, self.terrain)

    def info(self) -> dict:
        st = self.map.stats()
        p = self.tracker.state
        return {
            **st,
            "last_points": self.last.get("points", 0),
            "last_cells": self.last.get("cells", 0),
            "pose_drift_m": round(float(np.linalg.norm(p.drift_xy)), 4),
            "pose_heading_drift_deg": round(float(p.drift_heading), 4),
            "match_rmse_m": round(float(p.match_rmse_m), 4),
            "scan_matched": bool(p.corrected),
            "scan_hz": self.scan_hz,
        }


# ═══════════════════════════════════════════════════════════ sensor rig
class RollerRig(SensorRig):
    """Body IMU, drum accelerometer (CMV), vibration sensor, wheel encoder."""

    def __init__(self, cfg, terrain, rng=None):
        self._prev_xy = None
        self._prev_t = 0.0
        self._prev_hdg = 0.0
        self._gnss_speed = 0.0
        self._yaw_rate = 0.0
        super().__init__(cfg, terrain, rng)

    def _machine_channels(self) -> None:
        c = self.cfg
        for s in c.get("sensors.imu", []):
            self.channels.append(Channel(
                id=f"{s['id']}.pitch", group="imu", label_ko="차체 IMU 피치", label_en="body IMU pitch",
                unit="deg", rate_hz=float(s["rate_hz"]),
                meta={"link": s["link"], "noise_deg": s["noise_deg"], "bias_drift_deg_min": s["bias_drift_deg_min"]}))
            self._bias[f"{s['id']}.pitch"] = 0.0
        d = c.section("sensors.drum")
        if d:
            self.channels.append(Channel(id="drum.cmv", group="drum", label_ko="다짐도 측정값 (CMV)",
                                         label_en="Compaction meter value (CMV)", unit="", rate_hz=float(d.get("rate_hz", 100)),
                                         meta={"source": "drum accelerometer"}))
            self.channels.append(Channel(id="drum.vib_freq", group="drum", label_ko="진동 주파수", label_en="Vibration frequency",
                                         unit="Hz", rate_hz=float(d.get("rate_hz", 100))))
            self.channels.append(Channel(id="drum.vib_amp", group="drum", label_ko="진동 진폭", label_en="Vibration amplitude",
                                         unit="0..1", rate_hz=float(d.get("rate_hz", 100))))
        for s in c.get("sensors.encoder", []):
            self.channels.append(Channel(
                id=f"{s['id']}.speed", group="encoder", label_ko="구동륜 속도", label_en="Drive wheel speed",
                unit="m/s", rate_hz=float(s["rate_hz"]), meta={"noise_pct": s.get("noise_pct", 1.0)}))

    def _derived_channels(self) -> list[tuple]:
        return [
            ("est.speed", "지상 속도 (추정)", "Ground speed (est.)", "m/s"),
            ("est.yaw_rate", "요 각속도", "Yaw rate", "deg/s"),
            ("est.pitch_deg", "차체 피치", "Body pitch", "deg"),
            ("est.heading_deg", "방위각 (추정)", "Heading (est.)", "deg"),
            ("est.slip", "구동륜 슬립", "Wheel slip", "0..1"),
            ("est.vib_amp", "진동 진폭", "Vibration amplitude", "0..1"),
            ("est.vib_freq_hz", "진동 주파수", "Vibration frequency", "Hz"),
            ("est.cmv", "CMV", "CMV", ""),
            ("est.compaction_est", "다짐도 (CMV 역산)", "Compaction (from CMV)", "0..1"),
            ("est.soil_resistance", "구름 저항", "Rolling resistance", "kN"),
            ("est.drum_compaction", "드럼 아래 다짐도", "Compaction under drum", "0..1"),
            ("est.lateral_m", "레인 중심 횡편차", "Lateral offset to lane", "m"),
            ("est.heading_err_deg", "레인 방위 편차", "Heading error to lane", "deg"),
            ("est.along_ratio", "스트립 진행 위치", "Position along strip", "0..1"),
            ("est.map_deficit_here", "현재 셀 다짐 부족 (맵)", "Deficit under drum (map)", "0..1"),
            ("est.stage_amp", "패스 패턴 진폭 지시", "Pass-pattern amplitude", "0..1"),
            ("est.passes_here", "현재 셀 패스 수 (맵)", "Passes on this cell (map)", "count"),
            ("prev.joy_left_x", "직전 지령 좌X (조향)", "Prev cmd L-X (steer)", "-1..1"),
            ("prev.joy_left_y", "직전 지령 좌Y (주행)", "Prev cmd L-Y (travel)", "-1..1"),
            ("prev.joy_right_x", "직전 지령 우X (진동)", "Prev cmd R-X (vibration)", "-1..1"),
        ]

    def _sample_machine(self, out: dict, state, t: float) -> None:
        for s in self.cfg.get("sensors.imu", []):
            cid = f"{s['id']}.pitch"
            if self._due(cid, t, float(s["rate_hz"])):
                drift = float(s["bias_drift_deg_min"]) / 60.0
                self._bias[cid] += self.rng.normal(0.0, drift * 0.1)
                self._bias[cid] = float(np.clip(self._bias[cid], -1.5, 1.5))
                self._last[cid] = state.pitch_deg + self._bias[cid] + self.rng.normal(0.0, float(s["noise_deg"]))
            out[cid] = self._last.get(cid, state.pitch_deg)
        d = self.cfg.section("sensors.drum")
        if d:
            rate = float(d.get("rate_hz", 100))
            for cid, v in (("drum.cmv", state.cmv), ("drum.vib_freq", state.vib_freq_hz), ("drum.vib_amp", state.vib_amp)):
                if self._due(cid, t, rate):
                    self._last[cid] = v
                out[cid] = self._last.get(cid, v)
        wheel = state.speed / max(1e-6, 1.0 - state.slip) if state.speed > 0 else state.speed
        for s in self.cfg.get("sensors.encoder", []):
            cid = f"{s['id']}.speed"
            if self._due(cid, t, float(s["rate_hz"])):
                self._last[cid] = wheel * (1.0 + self.rng.normal(0.0, float(s.get("noise_pct", 1.0)) / 100.0))
            out[cid] = self._last.get(cid, wheel)

    def estimate(self, obs: dict, target_z: float | None = None, t: float | None = None) -> dict:
        gnss = self.cfg.get("sensors.gnss", [])
        f = np.array(obs[f"{gnss[0]['id']}.enu"], float)
        r = np.array(obs[f"{gnss[1]['id']}.enu"], float)
        xy = 0.5 * (f[:2] + r[:2])
        hdg = float(obs.get("gnss.heading", 0.0))
        h = math.radians(hdg)
        speed, yaw_rate = self._gnss_speed, self._yaw_rate
        if t is not None and self._prev_xy is not None and t > self._prev_t:
            dt = t - self._prev_t
            d = xy - self._prev_xy
            along = float(d[0] * math.cos(h) + d[1] * math.sin(h)) / dt
            speed = 0.6 * self._gnss_speed + 0.4 * along
            yaw_rate = 0.6 * self._yaw_rate + 0.4 * (((hdg - self._prev_hdg + 180.0) % 360.0) - 180.0) / dt
        if t is not None:
            self._prev_xy, self._prev_t, self._prev_hdg = xy, t, hdg
            self._gnss_speed, self._yaw_rate = speed, yaw_rate
        ids = [s["id"] for s in self.cfg.get("sensors.imu", [])]
        pitch = float(obs.get(f"{ids[0]}.pitch", 0.0)) if ids else 0.0
        enc = [obs.get(f"{s['id']}.speed", 0.0) for s in self.cfg.get("sensors.encoder", [])]
        wheel = float(np.mean(enc)) if enc else speed
        slip = float(np.clip((wheel - speed) / wheel, 0.0, 1.0)) if wheel > 0.1 else 0.0
        cmv = float(obs.get("drum.cmv", 10.0))
        return {
            "speed": speed, "yaw_rate": yaw_rate, "pitch_deg": pitch, "heading_deg": hdg, "slip": slip,
            "vib_amp": float(obs.get("drum.vib_amp", 0.0)), "vib_freq_hz": float(obs.get("drum.vib_freq", 0.0)),
            "cmv": cmv, "compaction_est": float(np.clip((cmv - 10.0) / 40.0, 0.0, 1.3)),
            "soil_resistance": 0.0, "drum_compaction": 0.0,
        }


# ═══════════════════════════════════════════════════════════ derived observation
def inject_derived(obs: dict, state, plan, icm, obj: dict, prev_action=None,
                   drum_off: float = 1.3, target=None, stage_amp: float = 0.0) -> dict:
    cmd = np.asarray(prev_action if prev_action is not None else state.cmd[:3], float).reshape(-1)
    u, v = (float(a) for a in plan.to_local(state.x, state.y))
    lane_v = plan.lane_v(plan.lane_of(target[0], target[1])) if target else 0.0
    lo, hi = plan.u_range
    dx, dy = float(state.drum_world[0]), float(state.drum_world[1])
    here = float(icm.map.elevation_at(dx, dy, 0.0))
    obs.update({
        "est.soil_resistance": state.soil_resistance_kn,        # ground truth, display only
        "est.drum_compaction": state.drum_comp,                  # ground truth, display only
        "est.lateral_m": lane_v - v,
        "est.heading_err_deg": ((plan.heading_deg - state.heading_deg + 180.0) % 360.0) - 180.0,
        "est.along_ratio": (u + drum_off - lo) / max(hi - lo, 1e-6),
        "est.map_deficit_here": float(plan.target_compaction - here),
        "est.stage_amp": float(stage_amp),
        "est.passes_here": float(icm.map.confidence_at(dx, dy)) / 3.0,
        "prev.joy_left_x": float(cmd[0]), "prev.joy_left_y": float(cmd[1]),
        "prev.joy_right_x": float(cmd[2]) if len(cmd) > 2 else 0.0,
        "slam.residual_rmse_m": float(obj.get("rmse_m", 0.0)),
        "slam.residual_mae_m": float(obj.get("mae_m", 0.0)),
        "slam.conformance": float(obj.get("conformance", 0.0)),
        "slam.remaining_m3": float(obj.get("remaining_m3", 0.0)),
        "slam.plan_coverage": float(obj.get("coverage", 0.0)),
        "slam.map_coverage": float(icm.map.coverage()),
        "slam.points_per_scan": float(icm.last.get("points", 0)),
        "slam.pose_drift_m": float(np.linalg.norm(icm.tracker.state.drift_xy)),
    })
    return obs


# ═══════════════════════════════════════════════════════════ deployment helpers
class RollerHybrid(Hybrid):
    """Planner for the lane change (geometry only); the policy rolls the passes."""

    def __init__(self, cfg, plan, sim, stall: bool = True, passes: PassPattern | None = None):
        self.plan = plan
        self.sim = sim
        self.passes = passes or PassPattern(plan)
        self.enabled = bool(cfg.get("deploy.hybrid_return", True))
        # The pass pattern (stage amplitude) is planner business; the policy learns speed and steering
        self.amp_leg = bool(cfg.get("deploy.hybrid_amplitude", True))
        self.vib_cutoff = float((getattr(plan, "pattern", {}) or {}).get("vibration_off_below_deficit", 0.02))
        self.edge_margin = float(cfg.get("deploy.hybrid_edge_margin_m", 0.8))
        self.stall_on = stall and bool(cfg.get("deploy.stall_recovery", True))
        self.window_s = float(cfg.get("deploy.stall_window_s", 20.0))
        self.min_progress = float(cfg.get("deploy.stall_min_progress_m3", 0.05))
        self.active = False
        self.leg = "pass"
        self.stall_count = 0
        self._t0 = None
        self._dug0 = 0.0

    def drive(self, st, t: float, target, objective, terrain):
        if not self.enabled:
            return None
        pl = self.plan
        u, v = (float(a) for a in pl.to_local(st.x, st.y))
        drum_u = u + self.sim.drum_off
        lo, hi = pl.u_range
        herr = ((pl.heading_deg - st.heading_deg + 180.0) % 360.0) - 180.0
        lane = pl.lane_of(target[0], target[1]) if target else pl.lane_of(st.x, st.y)
        lane_v = pl.lane_v(lane)
        self.passes.update(lane, st.speed)
        off_lane = abs(lane_v - v) > 1.3 or abs(herr) > 25.0 or abs(v) > pl.width_m / 2.0 + self.edge_margin
        behind = drum_u < lo - 3.0                                  # backed out past the turning area
        if self.stall_on and not self.active:
            if self._t0 is None:
                self._t0, self._dug0 = t, st.dug_volume_m3
            elif t - self._t0 >= self.window_s:
                if st.dug_volume_m3 - self._dug0 < self.min_progress:
                    self.active = True
                    self.stall_count += 1
                self._t0, self._dug0 = t, st.dug_volume_m3
        if not self.active and (off_lane or behind):
            self.active = True
        if self.active:
            if abs(lane_v - v) < 0.5 and abs(herr) < 8.0 and lo - 2.5 <= drum_u < lo + 1.0 and st.speed > -0.2:
                self.active = False
                self._t0, self._dug0 = t, st.dug_volume_m3
                self.leg = "pass"
                return None
            self.leg = "shift"
            a = np.zeros(3)
            if drum_u > lo - 2.0:
                a[1] = -0.5
                a[0] = float(np.clip(herr / 15.0 - (lane_v - v) / 1.2 * 0.8, -1, 1))
            else:
                a[1] = 0.4
                a[0] = float(np.clip(herr / 15.0 + (lane_v - v) / 1.2 * 0.8, -1, 1))
            a[2] = -1.0
            return a
        self.leg = "pass"
        return None

    def blend(self, action, st, target):
        lane = self.plan.lane_of(target[0], target[1]) if target else self.plan.lane_of(st.x, st.y)
        amp = self.amplitude(st, lane)
        if amp is None:
            return action
        a = np.array(action, float)
        a[2] = amp
        return a

    def amplitude(self, st, lane: int):
        """Planner-commanded vibration axis for this pass, or None to leave it to the policy."""
        if not self.amp_leg:
            return None
        amp = self.passes.amplitude(lane)
        deficit = self.plan.target_compaction - st.drum_comp
        return amp if (amp > 0.0 and deficit > self.vib_cutoff) else -1.0


class RollerSafety(SafetyAdapter):
    def __init__(self, cfg, plan):
        super().__init__(3)
        s = cfg.section("autorun.safety")
        self.margin = float(s.get("geofence_margin_m", 3.0))
        self.plan = plan

    def _bounds(self):
        lo, hi = self.plan.u_range
        return lo - 3.0 - self.margin, hi + 1.5 + self.margin, self.plan.width_m / 2.0 + self.margin

    def geofence(self, state, t: float, ok: bool):
        pl = self.plan
        u, v = (float(a) for a in pl.to_local(state.x, state.y))
        lo, hi, hw = self._bounds()
        m = 0.0 if ok else 0.5
        inside = (lo + m) <= u <= (hi - m) and abs(v) <= hw - m
        cu = 0.5 * (lo + hi)
        want = math.degrees(math.atan2(-v, cu - u)) + pl.heading_deg
        herr = ((want - state.heading_deg + 180.0) % 360.0) - 180.0
        fwd = abs(herr) <= 90.0
        steer = float(np.clip((herr if fwd else ((herr + 180.0) % 360.0) - 180.0) / 25.0, -1, 1))
        return inside, np.array([steer, 0.4 if fwd else -0.4, -1.0])

    def overload(self, state) -> bool:
        return state.slip > 0.6

    def violation(self, state) -> str | None:
        u, v = (float(a) for a in self.plan.to_local(state.x, state.y))
        lo, hi, hw = self._bounds()
        if u < lo - 3.0 or u > hi + 3.0 or abs(v) > hw + 3.0:
            return "work_area"
        return None


# ═══════════════════════════════════════════════════════════ kit
class RollerKit(MachineKit):
    kind = "roller"

    def randomize_scenario(self, cfg, seed: int):
        from ..config import Config
        r = np.random.default_rng(int(seed) + 31_337)
        sc = cfg.section("simulation.scenario")
        c = Config(copy.deepcopy(cfg._data), cfg.path)
        c.machine_path = cfg.machine_path
        tasks = sc.get("tasks") or [cfg.get("plan.task", "compact_vibratory")]
        task = str(r.choice(tasks))
        target = float(r.uniform(*sc.get("target_range", [0.93, 1.0])))
        length = float(r.uniform(*sc.get("length_range_m", [12.0, 20.0])))
        c0 = float(r.uniform(*sc.get("initial_compaction_range", [0.6, 0.8])))
        c.set("plan.task", task)
        c.set("plan.target_compaction", round(target, 3))
        c.set("plan.length_m", round(length, 1))
        c.set("simulation.soil.initial_compaction", round(c0, 3))
        mats = sc.get("materials")
        mat = str(cfg.get("simulation.soil.material", "mixed"))
        if mats:
            mat = str(r.choice(mats))
            c.set_material(mat)
            c.set("simulation.soil.initial_compaction", round(c0, 3))
        het = float(r.uniform(*sc.get("heterogeneity_range", [0.10, 0.40])))
        c.set("simulation.soil.heterogeneity", round(het, 2))
        pre = 0.0
        if r.random() < float(sc.get("mid_job_probability", 0.5)):
            pre = float(r.uniform(0.2, 0.7))
        return c, {"task": task, "target": round(target, 3), "length_m": round(length, 1), "material": mat,
                   "initial_compaction": round(c0, 3), "heterogeneity": round(het, 2), "pre_lanes": round(pre, 2)}

    def build_plan(self, cfg):
        return CompactionPlan.from_config(cfg)

    def prepare_terrain(self, cfg, terrain, plan, scenario: dict, rng) -> None:
        pre = float(scenario.get("pre_lanes", 0.0))
        if pre > 0.0:
            X, Y, TZ = plan.cell_arrays(terrain)
            nx, ny = terrain.z.shape
            ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
            iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
            lanes = np.array([plan.lane_of(float(a), float(b)) for a, b in zip(X, Y)])
            done = lanes < int(pre * plan.n_lanes)
            c = terrain.compaction[ix, iy]
            terrain.compaction[ix, iy] = np.where(done, np.clip(TZ + rng.normal(0.0, 0.01, size=TZ.shape), 0, 1.1), c)

    def build_sim(self, cfg, terrain, rng, plan, truck):
        from ..sim.roller import RollerState
        lo, hi = plan.u_range
        u0 = lo - 2.5 - float(cfg.get("machine.drum.offset_m", 1.3)) + float(rng.uniform(-1.0, 0.5))
        v0 = plan.lane_v(0) + float(rng.uniform(-0.5, 0.5))
        x0, y0 = (float(a) for a in plan.to_world(u0, v0))
        st = RollerState(x=x0, y=y0, heading_deg=plan.heading_deg + float(rng.uniform(-6.0, 6.0)))
        sim = RollerSim(cfg, terrain, rng, state=st)
        sim.vib_enabled = plan.vibratory          # static task: the vibration circuit is locked out
        self._sim = sim
        return sim

    def build_objective(self, cfg, terrain, plan, rng, truck):
        return CompactionPipeline(cfg, terrain, plan, self._sim, rng)

    def build_operator(self, cfg, sim, plan, rng, truck):
        self._passes = PassPattern(plan)
        return RollerOperator(cfg, sim, plan, rng, passes=self._passes)

    def sensor_rig(self, cfg, terrain, rng=None):
        return RollerRig(cfg, terrain, rng)

    def derive(self, obs, state, plan, objective, obj, prev_action=None, soil_density=1850.0, truck=None):
        target = plan.next_target(objective.terrain)
        passes = getattr(self, "_passes", None)
        if passes is None:
            passes = self._passes = PassPattern(plan)
        lane = plan.lane_of(target[0], target[1]) if target else plan.lane_of(state.x, state.y)
        passes.update(lane, state.speed)
        return inject_derived(obs, state, plan, objective, obj, prev_action,
                              drum_off=float(self.cfg.get("machine.drum.offset_m", 1.3)), target=target,
                              stage_amp=passes.amplitude(lane))

    def task_metrics(self, sim, truck=None) -> dict:
        return {"spilled_m3": 0.0}

    def hybrid(self, cfg, plan, truck, sim, stall: bool = True):
        passes = getattr(self, "_passes", None) or PassPattern(plan)
        self._passes = passes
        return RollerHybrid(cfg, plan, sim, stall=stall, passes=passes)

    def safety(self, cfg, plan, truck):
        return RollerSafety(cfg, plan)

    def pose_payload(self, sim) -> dict:
        st = sim.state
        return {
            "kind": self.kind,
            "body": {"x": round(st.x, 3), "y": round(st.y, 3), "z": round(st.z, 3),
                     "heading_deg": round(st.heading_deg, 2), "pitch_deg": round(st.pitch_deg, 2)},
            "drum": {"width_m": sim.drum_w, "radius_m": sim.drum_r, "offset_m": sim.drum_off,
                     "angle_deg": round(st.drum_angle_deg, 1), "vib_amp": round(st.vib_amp, 3)},
            "tool": [round(float(v), 3) for v in st.drum_world],
        }

    def telemetry(self, sim) -> dict:
        st = sim.state
        p = st.pressures_bar or {}
        return {
            "hud": [
                ["speed / yaw", f"{st.speed:.2f} m/s / {st.yaw_rate:.1f}°/s"],
                ["vibration", f"{st.vib_amp * 100:.0f} % @ {st.vib_freq_hz:.0f} Hz"],
                ["cmv / drum", f"{st.cmv:.1f} / {st.drum_comp:.2f}"],
                ["resist / pump", f"{st.soil_resistance_kn:.0f} kN / {p.get('p_pump', 0.0):.0f} bar"],
                ["fuel / work", f"{st.fuel_l:.2f} l / {st.work_s:.0f} s"],
            ],
            "cmv": round(st.cmv, 2),
            "soil_resistance_kn": round(st.soil_resistance_kn, 2),
            "engine_rpm": round(st.engine_rpm, 1),
            "pilot_pressure_bar": round(st.pilot_pressure_bar, 2),
            "dug_volume_m3": round(st.dug_volume_m3, 3),
            "pressures": {k: round(v, 2) for k, v in p.items()},
            "cmd": [round(float(v), 4) for v in st.cmd],
            "rates": [round(float(v), 3) for v in st.rates],
        }

    def info_lines(self, cfg) -> list[str]:
        d = cfg.section("machine.drum")
        return [f"machine    {cfg.get('machine.id')}  {cfg.get('machine.mass_t')}t  "
                f"drum {d.get('width_m')}m x r{d.get('radius_m')}m, vibration {d.get('vibration_hz')}Hz"]
