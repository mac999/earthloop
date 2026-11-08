"""Dozer kit: tracked machine with a lift/tilt blade working a strip plan.

Use cases (``plan.task``): cut_carry, spread_fill, backfill. Lanes of the strip
are the surface tokens; the learned policy drives the pushing, spreading and
dumping, a planner drives the reverse-and-align leg (``DozerHybrid``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..plan import StripPlan
from ..sensors import Channel, SensorRig
from ..sim.dozer import DozerOperator, DozerSim
from ..slam import SlamPipeline
from .base import Hybrid, MachineKit, SafetyAdapter


# ═══════════════════════════════════════════════════════════ sensor rig
class DozerRig(SensorRig):
    """Body IMU (pitch), blade IMU, lift/tilt cylinder position, track encoders."""

    def __init__(self, cfg, terrain, rng=None):
        self._prev_xy = None
        self._prev_t = 0.0
        self._prev_hdg = 0.0
        self._gnss_speed = 0.0
        self._yaw_rate = 0.0
        super().__init__(cfg, terrain, rng)

    def _machine_channels(self) -> None:
        c = self.cfg
        ko_link = {"body": "차체", "blade": "블레이드"}
        for s in c.get("sensors.imu", []):
            link = s["link"]
            self.channels.append(Channel(
                id=f"{s['id']}.pitch", group="imu",
                label_ko=f"{ko_link.get(link, link)} IMU 피치", label_en=f"{link} IMU pitch",
                unit="deg", rate_hz=float(s["rate_hz"]),
                meta={"link": link, "noise_deg": s["noise_deg"],
                      "bias_drift_deg_min": s["bias_drift_deg_min"]}))
            self._bias[f"{s['id']}.pitch"] = 0.0
        ko_cyl = {"cyl_lift": "블레이드 승강 실린더", "cyl_tilt": "블레이드 틸트 실린더"}
        en_cyl = {"cyl_lift": "Blade lift cylinder", "cyl_tilt": "Blade tilt cylinder"}
        for s in c.get("sensors.cylinder", []):
            self.channels.append(Channel(
                id=f"{s['id']}.pos", group="cylinder",
                label_ko=ko_cyl.get(s["id"], s["id"]), label_en=en_cyl.get(s["id"], s["id"]),
                unit=s.get("unit", "m"), rate_hz=float(s["rate_hz"]),
                meta={"noise": s.get("noise", 0.0)}))
        for s in c.get("sensors.encoder", []):
            side = "left" if "left" in s["id"] else "right"
            self.channels.append(Channel(
                id=f"{s['id']}.speed", group="encoder",
                label_ko=f"{'좌' if side == 'left' else '우'} 트랙 속도", label_en=f"{side} track speed",
                unit="m/s", rate_hz=float(s["rate_hz"]), meta={"noise_pct": s.get("noise_pct", 1.0)}))

    def _derived_channels(self) -> list[tuple]:
        return [
            ("est.speed", "지상 속도 (추정)", "Ground speed (est.)", "m/s"),
            ("est.yaw_rate", "요 각속도", "Yaw rate", "deg/s"),
            ("est.pitch_deg", "차체 피치", "Body pitch", "deg"),
            ("est.heading_deg", "방위각 (추정)", "Heading (est.)", "deg"),
            ("est.blade_lift_m", "블레이드 날 높이", "Blade edge lift", "m"),
            ("est.blade_tilt_deg", "블레이드 틸트", "Blade tilt", "deg"),
            ("est.lift_rate", "승강 속도", "Lift rate", "m/s"),
            ("est.tilt_rate", "틸트 속도", "Tilt rate", "deg/s"),
            ("est.slip", "트랙 슬립", "Track slip", "0..1"),
            ("est.edge_z", "블레이드 날 Z", "Blade edge Z", "m"),
            ("est.depth_to_target", "계획면까지 깊이", "Depth to plan", "m"),
            ("est.soil_resistance", "밀기 저항", "Push resistance", "kN"),
            ("est.blade_load", "블레이드 적재량", "Blade load", "m3"),
            ("est.edge_z_rel_ground", "지반면 대비 날 높이", "Edge vs ground", "m"),
            ("est.edge_z_rel_plan", "계획면 대비 날 높이", "Edge vs plan surface", "m"),
            ("est.lateral_m", "레인 중심 횡편차", "Lateral offset to lane", "m"),
            ("est.heading_err_deg", "레인 방위 편차", "Heading error to lane", "deg"),
            ("est.along_ratio", "스트립 진행 위치", "Position along strip", "0..1"),
            ("est.push_resistance_kn", "밀기 저항 (유압 역산)", "Push resistance (from hydraulics)", "kN"),
            ("est.blade_load_m3", "블레이드 적재량 (승강압 역산)", "Blade load (from lift pressure)", "m3"),
            ("prev.joy_left_x", "직전 지령 좌X (조향)", "Prev cmd L-X (steer)", "-1..1"),
            ("prev.joy_left_y", "직전 지령 좌Y (주행)", "Prev cmd L-Y (travel)", "-1..1"),
            ("prev.joy_right_x", "직전 지령 우X (틸트)", "Prev cmd R-X (tilt)", "-1..1"),
            ("prev.joy_right_y", "직전 지령 우Y (승강)", "Prev cmd R-Y (lift)", "-1..1"),
        ]

    def _sample_machine(self, out: dict, state, t: float) -> None:
        truth = {"body": state.pitch_deg, "blade": state.pitch_deg + state.blade_tilt_deg}
        for s in self.cfg.get("sensors.imu", []):
            cid = f"{s['id']}.pitch"
            if self._due(cid, t, float(s["rate_hz"])):
                drift = float(s["bias_drift_deg_min"]) / 60.0
                self._bias[cid] += self.rng.normal(0.0, drift * 0.1)
                self._bias[cid] = float(np.clip(self._bias[cid], -1.5, 1.5))
                self._last[cid] = truth[s["link"]] + self._bias[cid] + self.rng.normal(0.0, float(s["noise_deg"]))
            out[cid] = self._last.get(cid, truth[s["link"]])
        cyl_truth = {"cyl_lift": state.blade_lift_m, "cyl_tilt": state.blade_tilt_deg}
        for s in self.cfg.get("sensors.cylinder", []):
            cid = f"{s['id']}.pos"
            if self._due(cid, t, float(s["rate_hz"])):
                self._last[cid] = cyl_truth[s["id"]] + self.rng.normal(0.0, float(s.get("noise", 0.0)))
            out[cid] = self._last.get(cid, cyl_truth[s["id"]])
        # Track speeds: differential from the yaw rate; slip adds to the commanded side
        yaw = math.radians(state.yaw_rate)
        half = float(self.cfg.get("machine.track.gauge_m", 2.0)) / 2.0
        track = state.speed / max(1e-6, 1.0 - state.slip) if state.speed > 0 else state.speed
        truth_tr = {"left": track - yaw * half, "right": track + yaw * half}
        for s in self.cfg.get("sensors.encoder", []):
            cid = f"{s['id']}.speed"
            side = "left" if "left" in s["id"] else "right"
            if self._due(cid, t, float(s["rate_hz"])):
                v = truth_tr[side]
                self._last[cid] = v * (1.0 + self.rng.normal(0.0, float(s.get("noise_pct", 1.0)) / 100.0))
            out[cid] = self._last.get(cid, truth_tr[side])

    def estimate(self, obs: dict, target_z: float | None = None, t: float | None = None) -> dict:
        """Body pose from RTK + heading baseline, blade edge from cylinder positions and body pitch."""
        gnss = self.cfg.get("sensors.gnss", [])
        f = np.array(obs[f"{gnss[0]['id']}.enu"], float)
        r = np.array(obs[f"{gnss[1]['id']}.enu"], float)
        lever = self.calib.get("gnss_lever_arm_m", {})
        xy = 0.5 * (f[:2] + r[:2])
        hdg = float(obs.get("gnss.heading", 0.0))
        h = math.radians(hdg)
        xy = xy - np.array([float(lever.get("x", 0.0)) * math.cos(h), float(lever.get("x", 0.0)) * math.sin(h)])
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
        ids = {s["link"]: s["id"] for s in self.cfg.get("sensors.imu", [])}
        pitch = float(obs.get(f"{ids.get('body', 'imu_body')}.pitch", 0.0))
        lift = float(obs.get("cyl_lift.pos", 0.0))
        tilt = float(obs.get("cyl_tilt.pos", 0.0))
        enc = [obs.get(f"{s['id']}.speed", 0.0) for s in self.cfg.get("sensors.encoder", [])]
        track = float(np.mean(enc)) if enc else speed
        slip = float(np.clip((track - speed) / track, 0.0, 1.0)) if track > 0.1 else 0.0
        off = float(self.cfg.get("machine.blade.offset_m", 2.6))
        ex = float(xy[0] + off * math.cos(h)); ey = float(xy[1] + off * math.sin(h))
        gz = self.terrain.elevation_at(float(xy[0]), float(xy[1]))      # replaced by the SLAM map in derive()
        ez = gz + off * math.sin(math.radians(pitch)) + lift * math.cos(math.radians(pitch))
        ground = self.terrain.elevation_at(ex, ey)
        return {
            "speed": speed, "yaw_rate": yaw_rate, "pitch_deg": pitch, "heading_deg": hdg,
            "blade_lift_m": lift, "blade_tilt_deg": tilt,
            "lift_rate": 0.0, "tilt_rate": 0.0, "slip": slip,
            "edge_z": ez, "depth_to_target": float(ez - (target_z if target_z is not None else ground)),
            "soil_resistance": 0.0, "blade_load": 0.0,
        }


# ═══════════════════════════════════════════════════════════ derived observation
def inject_derived(obs: dict, state, plan, slam, obj: dict, prev_action=None,
                   soil_density: float = 1850.0, blade_off: float = 2.6, target=None) -> dict:
    """Derived channels fed to the model: lane geometry, blade vs ground and plan,
    load and resistance from hydraulic pressures. No absolute coordinates."""
    p = state.pressures_bar or {}
    cmd = np.asarray(prev_action if prev_action is not None else state.cmd, float).reshape(4)
    ex, ey, ez = (float(v) for v in state.edge_world)
    u, v = (float(a) for a in plan.to_local(state.x, state.y))
    lane_v = plan.lane_v(plan.lane_of(target[0], target[1])) if target else 0.0
    lo, hi = plan.u_range
    prev_res = float(obs.get("_resist_prev", 0.0))
    load_kn = max(0.0, (p.get("p_lift_head", 70.0) - 70.0 - 0.40 * prev_res
                        - 60.0 * max(0.0, -float(cmd[3]))) / 9.0)
    resist = max(0.0, (p.get("p_tilt", 45.0) - 45.0 - 70.0 * abs(float(cmd[2]))) / 0.2)
    g_slam = float(slam.map.elevation_at(ex, ey, slam.terrain.base_elevation))
    z_plan = float(plan.target_z(slam.terrain, ex, ey))
    obs.update({
        "est.soil_resistance": state.soil_resistance_kn,     # ground truth, display only
        "est.blade_load": state.blade_load_m3,               # ground truth, display only
        "est.lift_rate": float(state.rates[3]), "est.tilt_rate": float(state.rates[2]),
        "est.edge_z_rel_ground": ez - g_slam,
        "est.edge_z_rel_plan": ez - z_plan,
        "est.lateral_m": lane_v - v,
        "est.heading_err_deg": ((plan.heading_deg - state.heading_deg + 180.0) % 360.0) - 180.0,
        "est.along_ratio": (u + blade_off - lo) / max(hi - lo, 1e-6),
        "est.push_resistance_kn": resist,
        "est.blade_load_m3": load_kn / max(soil_density * 9.81e-3, 1e-6),
        "prev.joy_left_x": float(cmd[0]), "prev.joy_left_y": float(cmd[1]),
        "prev.joy_right_x": float(cmd[2]), "prev.joy_right_y": float(cmd[3]),
        "_resist_prev": resist,
        "slam.residual_rmse_m": float(obj.get("rmse_m", 0.0)),
        "slam.residual_mae_m": float(obj.get("mae_m", 0.0)),
        "slam.conformance": float(obj.get("conformance", 0.0)),
        "slam.remaining_m3": float(obj.get("remaining_m3", 0.0)),
        "slam.plan_coverage": float(obj.get("coverage", 0.0)),
        "slam.map_coverage": float(slam.map.coverage()),
        "slam.points_per_scan": float(slam.last.get("points", 0)),
        "slam.pose_drift_m": float(np.linalg.norm(slam.tracker.state.drift_xy)),
    })
    return obs


# ═══════════════════════════════════════════════════════════ deployment helpers
class DozerHybrid(Hybrid):
    """Planner for the reverse-and-align leg (geometry only), plus stall recovery.

    The learned policy drives whenever the blade is engaged or loaded inside the
    work region; the planner takes over once the blade is empty past the far end
    (or the machine has drifted off the lane, or backed out past the start) and
    hands back at the lane start.
    """

    def __init__(self, cfg, plan, sim, stall: bool = True):
        self.plan = plan
        self.sim = sim
        self.enabled = bool(cfg.get("deploy.hybrid_return", True))
        # Fill tasks: cutting the stockpile down to grade is geometry (survey grade, known zone),
        # so the planner drives that leg too (deploy.hybrid_load); the policy carries and spreads.
        self.load_leg = bool(cfg.get("deploy.hybrid_load", True)) and plan.is_fill
        self.load_full = float(cfg.get("deploy.hybrid_load_full_ratio", 0.7)) * sim.capacity
        self.push_speed = float(cfg.get("simulation.operator.push_speed", 0.5))
        self.edge_margin = float(cfg.get("deploy.hybrid_edge_margin_m", 1.0))
        self.stall_on = stall and bool(cfg.get("deploy.stall_recovery", True))
        self.window_s = float(cfg.get("deploy.stall_window_s", 20.0))
        self.min_progress = float(cfg.get("deploy.stall_min_progress_m3", 0.05))
        self.active = False
        self.leg = "push"
        self.stall_count = 0
        self._t0 = None
        self._dug0 = 0.0

    def _geometry(self, st, target):
        pl = self.plan
        u, v = (float(a) for a in pl.to_local(st.x, st.y))
        edge_u = u + self.sim.blade_off
        herr = ((pl.heading_deg - st.heading_deg + 180.0) % 360.0) - 180.0
        lane_v = pl.lane_v(pl.lane_of(target[0], target[1])) if target else 0.0
        return edge_u, v, herr, lane_v

    def drive(self, st, t: float, target, objective, terrain):
        if not self.enabled:
            return None
        pl = self.plan
        edge_u, v, herr, lane_v = self._geometry(st, target)
        lo, hi = pl.u_range
        start_u = (pl.source_u - pl.source_length_m / 2.0 - 1.0) if pl.is_fill else pl.u_start
        start_u -= 5.0 * min(1.0, abs(lane_v - v) / 1.2)           # room to steer onto the lane
        empty = st.blade_load_m3 < 0.12
        off_lane = abs(herr) > 25.0 or abs(lane_v - v) > 1.2 or abs(v) > pl.width_m / 2.0 + self.edge_margin
        past_end = edge_u > hi + 0.2 or (pl.is_fill and edge_u > hi + 0.3)
        behind = edge_u < start_u - 1.0 and st.speed < -0.1         # still reversing past the start
        # Stall: no material moved for a while while inside the region -> treat as a stuck policy
        if self.stall_on and not self.active:
            if self._t0 is None:
                self._t0, self._dug0 = t, st.dug_volume_m3
            elif t - self._t0 >= self.window_s:
                if st.dug_volume_m3 - self._dug0 < self.min_progress:
                    self.active = True
                    self.stall_count += 1
                self._t0, self._dug0 = t, st.dug_volume_m3
        if not self.active and (behind or (empty and (past_end or off_lane))):
            self.active = True
        if self.active:
            # Hand back once aligned at the start and no longer reversing
            at_start = (start_u - 1.0 <= edge_u <= start_u + 0.4 and abs(herr) < 10.0
                        and abs(lane_v - v) < 0.6 and st.speed > -0.2)
            if at_start:
                self.active = False
                self._t0, self._dug0 = t, st.dug_volume_m3
                self.leg = "push"
                return None if not self.load_leg else self._load(st, t, lane_v, v, herr, edge_u, terrain)
            self.leg = "return"
            a = np.zeros(4)
            ground = terrain.elevation_at(float(st.edge_world[0]), float(st.edge_world[1]))
            a[1] = -0.7 if edge_u > start_u + 2.0 else (-0.35 if edge_u > start_u + 0.3 else 0.25)
            lat = float(np.clip((lane_v - v) / 1.0, -1.0, 1.0)) * (-1.0 if a[1] < 0.0 else 1.0)
            a[0] = float(np.clip(herr / 18.0 + lat, -1.0, 1.0))
            a[3] = float(np.clip((ground + 0.45 - float(st.edge_world[2])) / 0.2, -1.0, 1.0))
            return a
        if self.load_leg:
            out = self._load(st, t, lane_v, v, herr, edge_u, terrain)
            if out is not None:
                return out
        self.leg = "push"
        return None

    def _load(self, st, t, lane_v, v, herr, edge_u, terrain):
        """Stockpile leg: edge on the original grade, push through the source zone until the
        blade is loaded or the zone ends; then hand the carry to the policy."""
        pl = self.plan
        src_hi = pl.source_u + pl.source_length_m / 2.0
        if st.blade_load_m3 >= self.load_full or edge_u >= src_hi or abs(lane_v - v) > 1.2 or abs(herr) > 25.0:
            return None
        self.leg = "load"
        ex, ey, ez = (float(q) for q in st.edge_world)
        a = np.zeros(4)
        a[1] = self.push_speed
        a[0] = float(np.clip(herr / 18.0 + (lane_v - v) / 1.0, -1.0, 1.0))
        a[3] = float(np.clip((terrain.original_at(ex, ey) + 0.02 - ez) / 0.12, -1.0, 1.0))
        return a


class DozerSafety(SafetyAdapter):
    """Work-area limit on the body position: the strip plus source/spoil zones and a margin."""

    def __init__(self, cfg, plan):
        super().__init__(4)
        s = cfg.section("autorun.safety")
        self.margin = float(s.get("geofence_margin_m", 3.0))
        self.drawbar = float(cfg.get("machine.drawbar_kn", 200.0))
        self.blade_off = float(cfg.get("machine.blade.offset_m", 2.6))
        self.plan = plan

    def _bounds(self):
        pl = self.plan
        lo, hi = pl.u_range
        # Manoeuvring area behind the start: the body sits one blade offset behind the edge and
        # backs up to 5 m further for a lane change (DozerHybrid), plus the spawn jitter
        start = (pl.source_u - pl.source_length_m / 2.0 - 1.0) if pl.source_u is not None else pl.u_start
        lo = start - self.blade_off - 5.0 - 1.5
        if pl.spoil_u is not None:
            hi = pl.spoil_u + pl.spoil_length_m / 2.0
        return lo - self.margin, hi + self.margin, pl.width_m / 2.0 + self.margin

    def geofence(self, state, t: float, ok: bool):
        pl = self.plan
        u, v = (float(a) for a in pl.to_local(state.x, state.y))
        lo, hi, hw = self._bounds()
        m = 0.0 if ok else 0.5                       # hysteresis on re-entry
        inside = (lo + m) <= u <= (hi - m) and abs(v) <= hw - m
        # Recovery: drive toward the centre of the allowed area
        cu, cv = 0.5 * (lo + hi), 0.0
        dx, dy = cu - u, cv - v
        want = math.degrees(math.atan2(dy, dx)) + pl.heading_deg
        herr = ((want - state.heading_deg + 180.0) % 360.0) - 180.0
        fwd = abs(herr) <= 90.0
        steer = float(np.clip((herr if fwd else ((herr + 180.0) % 360.0) - 180.0) / 25.0, -1, 1))
        travel = 0.5 if fwd else -0.5
        return inside, np.array([steer, travel, 0.0, 0.6])

    def overload(self, state) -> bool:
        return state.soil_resistance_kn > 1.15 * self.drawbar

    def violation(self, state) -> str | None:
        pl = self.plan
        u, v = (float(a) for a in pl.to_local(state.x, state.y))
        lo, hi, hw = self._bounds()
        if u < lo - 3.0 or u > hi + 3.0 or abs(v) > hw + 3.0:
            return "work_area"
        if state.soil_resistance_kn > 1.15 * self.drawbar:
            return "track_stall"
        return None


# ═══════════════════════════════════════════════════════════ kit
class DozerKit(MachineKit):
    kind = "dozer"

    def randomize_scenario(self, cfg, seed: int):
        from ..config import Config
        r = np.random.default_rng(int(seed) + 31_337)
        sc = cfg.section("simulation.scenario")
        c = Config(copy.deepcopy(cfg._data), cfg.path)
        c.machine_path = cfg.machine_path
        tasks = sc.get("tasks") or [cfg.get("plan.task", "cut_carry")]
        task = str(r.choice(tasks))
        lift = float(r.choice(sc.get("lift_choices_m", [0.08, 0.1, 0.15])))
        n_lo, n_hi = sc.get("lifts_range", [2, 4])
        n = int(r.integers(int(n_lo), int(n_hi) + 1))
        h = min(lift * n, float(sc.get("max_offset_m", 0.6)))
        length = float(r.uniform(*sc.get("length_range_m", [12.0, 20.0])))
        c.set("plan.task", task)
        c.set("plan.lift_thickness_m", lift)
        c.set("plan.depth_m", round(h, 3))
        c.set("plan.fill_m", round(h, 3))
        c.set("plan.length_m", round(length, 1))
        mats = sc.get("materials")
        if mats:
            # Pick a material preset and jitter its strength a little (same material, different site)
            mat = str(r.choice(mats))
            c.set_material(mat)
            jit = float(r.uniform(0.8, 1.2))
            c.set("simulation.soil.cohesion_kpa", round(float(c.get("simulation.soil.cohesion_kpa")) * jit, 2))
            coh, den, het = (float(c.get(f"simulation.soil.{k}")) for k in ("cohesion_kpa", "density_kg_m3", "heterogeneity"))
        else:
            mat = str(cfg.get("simulation.soil.material", "mixed"))
            coh = float(r.uniform(*sc.get("cohesion_range_kpa", [6.0, 25.0])))
            den = float(r.uniform(*sc.get("density_range", [1650.0, 2000.0])))
            het = float(r.uniform(*sc.get("heterogeneity_range", [0.10, 0.40])))
            c.set("simulation.soil.cohesion_kpa", round(coh, 1))
            c.set("simulation.soil.density_kg_m3", round(den))
            c.set("simulation.soil.heterogeneity", round(het, 2))
        pre = 0.0
        if r.random() < float(sc.get("mid_job_probability", 0.5)):
            pre = float(r.uniform(0.2, 0.7))            # fraction of lanes already done
        return c, {"task": task, "lift_m": lift, "lifts": n, "offset_m": round(h, 3),
                   "length_m": round(length, 1), "material": mat, "cohesion_kpa": round(coh, 1),
                   "density": round(den), "heterogeneity": round(het, 2), "pre_lanes": round(pre, 2)}

    def build_plan(self, cfg):
        return StripPlan.from_config(cfg)

    def prepare_plan(self, plan, terrain) -> None:
        """pattern.prefer_downhill: push in the direction the ground falls."""
        if not plan.pattern.get("prefer_downhill", False):
            return
        lo, hi = plan.u_range
        x0, y0 = (float(a) for a in plan.to_world(lo, 0.0))
        x1, y1 = (float(a) for a in plan.to_world(hi, 0.0))
        if terrain.original_at(x1, y1) > terrain.original_at(x0, y0) + 0.05:
            plan.heading_deg = ((plan.heading_deg + 180.0 + 180.0) % 360.0) - 180.0

    def prepare_terrain(self, cfg, terrain, plan, scenario: dict, rng) -> None:
        """Stockpile for spread_fill, trench + windrow for backfill, optional mid-job state."""
        if plan.is_fill:
            X, Y, TZ = plan.cell_arrays(terrain)
            need = plan.planned_volume(terrain)
            if plan.task == "backfill":
                x, y = (float(a) for a in plan.to_world(0.0, 0.0))
                terrain.dig_trench(x, y, plan.heading_deg, plan.trench_width_m, plan.width_m,
                                   plan.trench_depth_m)
            sx, sy = (float(a) for a in plan.to_world(plan.source_u, 0.0))
            vol = need * float(cfg.get("plan.source_surplus", 1.3))
            area = plan.source_length_m * plan.width_m
            height = max(0.25, vol / (area * 0.62))      # flat-topped ridge: ~62% of the box volume
            terrain.add_heap(sx, sy, plan.heading_deg, plan.source_length_m, plan.width_m, height)
            scenario["heap_m3"] = round(vol, 2)
        pre = float(scenario.get("pre_lanes", 0.0))
        if pre > 0.0:
            X, Y, TZ = plan.cell_arrays(terrain)
            nx, ny = terrain.z.shape
            ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
            iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
            lanes = np.array([plan.lane_of(float(a), float(b)) for a, b in zip(X, Y)])
            done = lanes < int(pre * plan.n_lanes)
            z = terrain.z[ix, iy]
            tz = TZ + rng.normal(0.0, 0.02, size=TZ.shape)
            terrain.z[ix, iy] = np.where(done, tz, z)
            scenario["pre_done_m3"] = round(float(np.sum(np.abs(z - terrain.z[ix, iy])) * terrain.grid_m ** 2), 2)

    def build_sim(self, cfg, terrain, rng, plan, truck):
        from ..sim.dozer import DozerState
        # Start somewhere behind the first lane, roughly aligned; vary it per episode
        # u_start is where the blade edge starts; the body sits one blade offset behind it
        start_u = (plan.source_u - plan.source_length_m / 2.0 - 1.0) if plan.is_fill else plan.u_start
        u0 = start_u - float(cfg.get("machine.blade.offset_m", 2.6)) + float(rng.uniform(-1.5, 0.5))
        import numpy as _np
        first = int(_np.argmin(plan.lane_rank(_np.arange(plan.n_lanes))))
        v0 = plan.lane_v(first) + float(rng.uniform(-0.8, 0.8))
        x0, y0 = (float(a) for a in plan.to_world(u0, v0))
        st = DozerState(x=x0, y=y0, heading_deg=plan.heading_deg + float(rng.uniform(-8.0, 8.0)))
        sim = DozerSim(cfg, terrain, rng, state=st)
        sim.set_design_surface(lambda x, y: plan.floor_z(terrain, x, y),
                               lambda x, y: plan.ceiling_z(terrain, x, y))
        return sim

    def build_objective(self, cfg, terrain, plan, rng, truck):
        return SlamPipeline(cfg, terrain, plan, rng)

    def build_operator(self, cfg, sim, plan, rng, truck):
        return DozerOperator(cfg, sim, plan, rng)

    def sensor_rig(self, cfg, terrain, rng=None):
        return DozerRig(cfg, terrain, rng)

    def derive(self, obs, state, plan, objective, obj, prev_action=None, soil_density=1850.0, truck=None):
        # The lane being worked is read from the plan's sweep order (what a site plan would give the machine)
        target = plan.next_target(objective.terrain)
        return inject_derived(obs, state, plan, objective, obj, prev_action, soil_density=soil_density,
                              blade_off=float(self.cfg.get("machine.blade.offset_m", 2.6)), target=target)

    def hybrid(self, cfg, plan, truck, sim, stall: bool = True):
        return DozerHybrid(cfg, plan, sim, stall=stall)

    def safety(self, cfg, plan, truck):
        return DozerSafety(cfg, plan)

    def pose_payload(self, sim) -> dict:
        st = sim.state
        return {
            "kind": self.kind,
            "body": {"x": round(st.x, 3), "y": round(st.y, 3), "z": round(st.z, 3),
                     "heading_deg": round(st.heading_deg, 2), "pitch_deg": round(st.pitch_deg, 2)},
            "blade": {"lift_m": round(st.blade_lift_m, 3), "tilt_deg": round(st.blade_tilt_deg, 2),
                      "width_m": sim.blade_w, "height_m": sim.blade_h, "offset_m": sim.blade_off,
                      "load_m3": round(st.blade_load_m3, 3)},
            "tool": [round(float(v), 3) for v in st.edge_world],
        }

    def telemetry(self, sim) -> dict:
        st = sim.state
        p = st.pressures_bar or {}
        return {
            "hud": [
                ["speed / yaw", f"{st.speed:.2f} m/s / {st.yaw_rate:.1f}°/s"],
                ["blade lift/tilt", f"{st.blade_lift_m:+.2f} m / {st.blade_tilt_deg:.1f}°"],
                ["edge xyz", " ".join(f"{float(v):.2f}" for v in st.edge_world)],
                ["load / resist", f"{st.blade_load_m3:.2f} m³ / {st.soil_resistance_kn:.0f} kN"],
                ["slip / pump", f"{st.slip * 100:.0f} % / {p.get('p_pump', 0.0):.0f} bar"],
                ["fuel / work", f"{st.fuel_l:.2f} l / {st.work_s:.0f} s"],
            ],
            "blade_load_m3": round(st.blade_load_m3, 4),
            "soil_resistance_kn": round(st.soil_resistance_kn, 2),
            "engine_rpm": round(st.engine_rpm, 1),
            "pilot_pressure_bar": round(st.pilot_pressure_bar, 2),
            "dug_volume_m3": round(st.dug_volume_m3, 3),
            "spilled_m3": round(sim.spilled_m3, 3),
            "pressures": {k: round(v, 2) for k, v in p.items()},
            "cmd": [round(float(v), 4) for v in st.cmd],
            "rates": [round(float(v), 3) for v in st.rates],
        }

    def info_lines(self, cfg) -> list[str]:
        b = cfg.section("machine.blade")
        return [f"machine    {cfg.get('machine.id')}  {cfg.get('machine.mass_t')}t  "
                f"blade {b.get('width_m')}x{b.get('height_m')}m {b.get('capacity_m3')}m³, "
                f"drawbar {cfg.get('machine.drawbar_kn')}kN"]
