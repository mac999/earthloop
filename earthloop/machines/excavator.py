"""Excavator kit: 4-DoF arm on a fixed undercarriage, cutting a sector plan and loading a truck.

Wraps the original single-machine implementation (``sim/machine.py``,
``sim/operator.py``, ``plan.CutPlan``, ``loading.py``) without changing its behavior.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..kinematics import (D2R, JointState, LinkGeometry, absolute_link_angles,
                          forward_kinematics, joints_from_absolute)
from ..loading import LoadingPlanner, StallRecovery
from ..plan import CutPlan
from ..sensors import Channel, SensorRig
from ..sim import ExcavatorSim, ScriptedOperator
from ..slam import SlamPipeline
from ..truck import DumpTruck
from .base import Hybrid, MachineKit, SafetyAdapter


# ═══════════════════════════════════════════════════════════ sensor rig
class ExcavatorRig(SensorRig):
    """IMU x3 on boom/arm/bucket (absolute pitch), rotary encoder on the swing axis."""

    def __init__(self, cfg, terrain, rng=None):
        self.geo = LinkGeometry.from_config(cfg)
        self._prev_est: np.ndarray | None = None
        self._prev_est_t: float = 0.0
        self._prev_rates: np.ndarray = np.zeros(4)
        super().__init__(cfg, terrain, rng)

    def _machine_channels(self) -> None:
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

    def _derived_channels(self) -> list[tuple]:
        return [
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

    def _extra_channels(self) -> None:
        rows = [
            ("truck.bearing_rel_deg", "트럭 상대 방위", "Truck bearing (rel.)", "deg",
             "Relative to swing. Must be driven to 0 to load the truck"),
            ("truck.range_m", "트럭 거리", "Truck range", "m", ""),
            ("truck.tip_to_bed_m", "버킷-베드 수평거리", "Tip to bed", "m", ""),
            ("truck.tip_above_rim_m", "버킷-측벽 높이차", "Tip above rim", "m", ""),
            ("truck.over_bed", "베드 위 여부", "Over bed", "0/1", ""),
            ("truck.fill_ratio", "트럭 적재율", "Truck fill", "0..1", ""),
            ("truck.loads", "상차 횟수", "Loads", "count", ""),
        ]
        rate = float(self.sync.get("resample_hz", 50))
        for cid, ko, en, unit, note in rows:
            self.channels.append(Channel(
                id=cid, group="truck", label_ko=ko, label_en=en, unit=unit, rate_hz=rate,
                meta={"source": "truck", "note": note} if note else {"source": "truck"}))

    def _sample_machine(self, out: dict, state, t: float) -> None:
        js = state.joints
        truth_abs = absolute_link_angles(js)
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
        rot = self.cfg.section("sensors.rotary")
        if rot:
            cid = f"{rot['id']}.angle"
            if self._due(cid, t, float(rot["rate_hz"])):
                res = float(rot.get("resolution_deg", 0.02))
                v = js.swing + self.rng.normal(0.0, float(rot.get("noise_deg", 0.03)))
                self._last[cid] = float(round(v / res) * res)
            out[cid] = self._last.get(cid, js.swing)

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
            "soil_resistance": 0.0, "bucket_fill": 0.0,     # overwritten with true values in derive()
        }


# ═══════════════════════════════════════════════════════════ derived observation
def inject_derived(obs: dict, state, plan, slam, obj: dict,
                   prev_action=None, soil_density: float = 1850.0,
                   truck=None) -> dict:
    """Post-estimator node: build the derived channels fed to the model.

    Only values the machine could actually know are produced:
      * No absolute coordinates; geometry is relative to the plan
        (tip_r, swing_rel_deg, tip_z_rel_plan).
      * Dig resistance and payload are inferred from hydraulic pressures
        (boom head for payload weighing, arm head for resistance), not sim truth.
      * The previous command is included; a 100Hz control loop knows its last output.
    """
    tip = state.tip_world
    p = state.pressures_bar or {}
    cmd = np.asarray(prev_action if prev_action is not None else state.cmd, float).reshape(4)

    swing_rel = ((float(state.joints.swing) - plan.sector_center_deg + 180.0) % 360.0) - 180.0
    tip_r = float(np.hypot(tip[0], tip[1]))

    # --- hydraulic-pressure estimators (instead of ground truth) ----------------
    reach = tip_r
    prev_res = float(obs.get("_resist_prev", 0.0))
    payload_kn = max(0.0, (p.get("p_boom_head", 85.0) - 85.0 - 13.0 * reach
                           - 0.55 * prev_res) / 6.5)
    resist_kn = max(0.0, (p.get("p_arm_head", 60.0) - 60.0 - 4.0 * payload_kn
                          - 40.0 * abs(float(cmd[1]))) / 0.95)
    payload_m3 = payload_kn / max(soil_density * 9.81e-3, 1e-6)

    # --- geometry relative to plan and ground (SLAM map = ground the machine sees)
    g_slam = float(slam.map.elevation_at(float(tip[0]), float(tip[1]),
                                         slam.terrain.base_elevation))
    z_plan = float(slam.terrain.original_at(float(tip[0]), float(tip[1]))
                   - plan.depth_below_surface_m)

    obs.update({
        "est.soil_resistance": state.soil_resistance_kn,   # ground truth, display only
        "est.bucket_fill": state.bucket_fill_m3,           # ground truth, display only
        "est.swing_rel_deg": swing_rel,
        "est.tip_r": tip_r,
        "est.tip_z_rel_ground": float(tip[2]) - g_slam,
        "est.tip_z_rel_plan": float(tip[2]) - z_plan,
        "est.reach_ratio": tip_r / 10.7,
        "est.dig_resistance_kn": resist_kn,
        "est.payload_m3": payload_m3,
        "prev.joy_left_x": float(cmd[0]), "prev.joy_left_y": float(cmd[1]),
        "prev.joy_right_x": float(cmd[2]), "prev.joy_right_y": float(cmd[3]),
        "_resist_prev": resist_kn,
        "slam.residual_rmse_m": float(obj.get("rmse_m", 0.0)),
        "slam.residual_mae_m": float(obj.get("mae_m", 0.0)),
        "slam.conformance": float(obj.get("conformance", 0.0)),
        "slam.remaining_m3": float(obj.get("remaining_m3", 0.0)),
        "slam.plan_coverage": float(obj.get("coverage", 0.0)),
        "slam.map_coverage": float(slam.map.coverage()),
        "slam.points_per_scan": float(slam.last.get("points", 0)),
        "slam.pose_drift_m": float(np.linalg.norm(slam.tracker.state.drift_xy)),
    })
    if truck is not None:
        rel = truck.relative(float(state.joints.swing), tip)
        obs.update({
            "truck.bearing_rel_deg": rel["bearing_rel_deg"],
            "truck.range_m": rel["range_m"],
            "truck.tip_to_bed_m": rel["tip_to_bed_m"],
            "truck.tip_above_rim_m": rel["tip_above_rim_m"],
            "truck.over_bed": rel["over_bed"],
            "truck.fill_ratio": rel["fill_ratio"],
            "truck.loads": float(truck.trucks_filled),
        })
    return obs


# ═══════════════════════════════════════════════════════════ deployment helpers
class ExcavatorHybrid(Hybrid):
    """Loading planner for the carry-and-dump leg, stall recovery as a safety net."""

    def __init__(self, cfg, plan, truck, geo, stall: bool = True):
        self.plan = plan
        self.loader = (LoadingPlanner(cfg, truck, geo)
                       if cfg.get("deploy.hybrid_loading", True) and truck is not None else None)
        self.stall = (StallRecovery(cfg, plan, geo)
                      if stall and cfg.get("deploy.stall_recovery", True) else None)
        self.enabled = self.loader is not None
        self.leg = "dig"

    @property
    def stall_count(self) -> int:
        return self.stall.count if self.stall else 0

    def drive(self, st, t: float, target, objective, terrain):
        if self.loader is not None and self.loader.should_drive(st.bucket_fill_m3, st.tip_world):
            self.leg = self.loader.phase
            return self.loader.act(st.joints, st.tip_world, st.bucket_fill_m3)
        if self.stall is not None and target is not None and self.stall.update(
                t, st.dug_volume_m3, st.bucket_fill_m3, st.tip_world, target):
            g = objective.map.elevation_at(
                float(target[0]), float(target[1]),
                default=float(terrain.elevation_at(float(target[0]), float(target[1]))))
            self.leg = "stall"
            return self.stall.act(st.joints, st.tip_world, float(g), target,
                                  cut_depth=self.plan.lift_thickness_m)
        self.leg = "dig"
        return None


class ExcavatorSafety(SafetyAdapter):
    """Work-area limit on the bucket tip: radius band and bearing window around the plan sector.

    The allowed area is the fan that contains the plan sector and the truck, plus a
    margin angle. Zeroing every command outside the area would leave the machine
    stuck outside forever, so the recovery command swings back toward the sector
    and pulls or pushes the arm back into the radius band.
    """

    def __init__(self, cfg, plan, truck):
        s = cfg.section("autorun.safety")
        self.bearing_margin = float(s.get("geofence_bearing_margin_deg", 25.0))
        self.truck = truck
        super().__init__(4)
        self.plan = plan

    @property
    def plan(self):
        return self._plan

    @plan.setter
    def plan(self, plan):
        self._plan = plan
        self._bearing_lo, self._bearing_hi = self._bearing_window(plan, self.truck)

    def _bearing_window(self, plan, truck) -> tuple[float, float]:
        if plan is None:
            return (-180.0, 180.0)
        c = plan.sector_center_deg
        edges = [-plan.sector_span_deg / 2.0, plan.sector_span_deg / 2.0]
        if truck is not None:
            rel = ((truck.bearing_deg() - c + 180.0) % 360.0) - 180.0
            edges += [rel]
        m = self.bearing_margin
        return (c + min(edges) - m, c + max(edges) + m)

    def geofence(self, state, t: float, ok: bool):
        plan = self._plan
        if plan is None:
            return True, np.zeros(4)
        tip = state.tip_world
        r = float(math.hypot(tip[0], tip[1]))
        r_lo = plan.radius_inner_m - 2.5
        r_hi = plan.radius_outer_m + 2.5
        rm = 0.0 if ok else 0.25                     # hysteresis on re-entry too
        inside = (r_lo + rm) <= r <= (r_hi - rm)
        # Out of radius: pull or push with the arm. Swinging alone does not
        # change radius, so the machine would stay stuck at the limit.
        if r > r_hi - rm:
            arm = -1.0
        elif r < r_lo + rm:
            arm = 0.6
        else:
            arm = 0.0
        b = math.degrees(math.atan2(float(tip[1]), float(tip[0])))
        db = ((b - self._bearing_lo + 180.0) % 360.0) - 180.0
        span = self._bearing_hi - self._bearing_lo
        # Hysteresis at the boundary; using the same line for re-entry makes
        # the alarm chatter hundreds of times.
        m = 0.0 if ok else 3.0
        inside = inside and (m <= db <= span - m)
        swing = 0.0
        if not inside:
            sw = float(state.joints.swing)
            lo_in = self._bearing_lo + 6.0
            hi_in = self._bearing_hi - 6.0
            e_lo = ((lo_in - sw + 180.0) % 360.0) - 180.0
            e_hi = ((hi_in - sw + 180.0) % 360.0) - 180.0
            err = e_lo if abs(e_lo) <= abs(e_hi) else e_hi
            swing = float(np.clip(err / 10.0, -1.0, 1.0))
        return inside, np.array([swing, arm, -0.4, 0.0])   # curl bucket in to avoid spilling

    def overload(self, state) -> bool:
        return state.soil_resistance_kn > 260.0

    def violation(self, state) -> str | None:
        tip = state.tip_world
        r = float(np.hypot(tip[0], tip[1]))
        if r > self._plan.radius_outer_m + 4.0 or r < 1.0:
            return "work_radius"
        if state.soil_resistance_kn > 260.0:
            return "stall_torque"
        return None


# ═══════════════════════════════════════════════════════════ kit
class ExcavatorKit(MachineKit):
    kind = "excavator"

    # --- scene
    def randomize_scenario(self, cfg, seed: int):
        return _randomize_scenario(cfg, seed)

    def build_plan(self, cfg):
        return CutPlan.from_config(cfg)

    def prepare_terrain(self, cfg, terrain, plan, scenario: dict, rng) -> None:
        if scenario.get("pre_lifts", 0.0) > 0.0:
            scenario["pre_cut_m3"] = _pre_excavate(terrain, plan, scenario["pre_lifts"], rng)

    def place_truck(self, cfg, plan, terrain):
        return _place_truck(cfg, plan, terrain)

    def build_sim(self, cfg, terrain, rng, plan, truck):
        # Randomize the starting pose. If every episode starts from the same pose, it is
        # over-represented in the data and the policy gets stuck there without starting
        # a cycle (this happened: 89% of time spent with the arm extended).
        j = JointState(
            swing=float(rng.uniform(-25.0, 25.0)) + plan.sector_center_deg,
            boom=float(rng.uniform(10.0, 40.0)),
            arm=float(rng.uniform(-115.0, -70.0)),
            bucket=float(rng.uniform(-125.0, -55.0)),
        )
        sim = ExcavatorSim(cfg, terrain, rng, joints=j)
        sim.set_design_surface(lambda x, y: plan.target_z(terrain, x, y))
        sim.set_truck(truck)
        return sim

    def build_objective(self, cfg, terrain, plan, rng, truck):
        slam = SlamPipeline(cfg, terrain, plan, rng)
        if truck is not None:
            slam.scanner.set_obstacle(truck)            # LiDAR sees the truck
        return slam

    def build_operator(self, cfg, sim, plan, rng, truck):
        return ScriptedOperator(cfg, sim, plan, rng, truck=truck)

    def sensor_rig(self, cfg, terrain, rng=None):
        return ExcavatorRig(cfg, terrain, rng)

    def describe(self, scene) -> dict:
        d = super().describe(scene)
        k = scene.truck
        reach = scene.sim.geo.max_reach
        d["truck"] = {
            "bearing_deg": round(k.bearing_deg(), 1),
            "range_m": round(k.range_m(), 2),
            "within_reach": bool(k.range_m() <= reach - 0.5),
            "bed_m": [k.bed_len_m, k.bed_wid_m],
            "rim_z": round(k.rim_z, 2),
            "capacity_m3": k.capacity_m3,
        }
        d["machine"]["max_reach_m"] = round(reach, 2)
        return d

    def summary_line(self, scene) -> str:
        d = self.describe(scene)
        return (super().summary_line(scene) + " / "
                f"truck bearing {d['truck']['bearing_deg']:.0f}° range "
                f"{d['truck']['range_m']:.1f}m (reach {d['machine']['max_reach_m']:.1f}m), "
                f"bed {d['truck']['bed_m'][0]}x{d['truck']['bed_m'][1]}m "
                f"capacity {d['truck']['capacity_m3']:.0f}m³")

    def task_metrics(self, sim, truck=None) -> dict:
        loaded = truck.trucks_filled * truck.capacity_m3 + truck.load_m3 if truck else 0.0
        dug = max(sim.state.dug_volume_m3, 1e-6)
        return {"spilled_m3": float(sim.spilled_m3), "loaded_m3": float(loaded),
                "loaded_ratio": float(min(1.0, loaded / dug)) if sim.state.dug_volume_m3 > 0.05 else 0.0}

    # --- observation
    def derive(self, obs, state, plan, objective, obj, prev_action=None,
               soil_density=1850.0, truck=None):
        return inject_derived(obs, state, plan, objective, obj, prev_action,
                              soil_density=soil_density, truck=truck)

    # --- deployment runtime
    def hybrid(self, cfg, plan, truck, sim, stall: bool = True):
        return ExcavatorHybrid(cfg, plan, truck, sim.geo, stall=stall)

    def safety(self, cfg, plan, truck):
        return ExcavatorSafety(cfg, plan, truck)

    # --- ui
    def pose_payload(self, sim) -> dict:
        js = sim.state.joints
        fk = forward_kinematics(sim.geo, js)
        return {
            "kind": self.kind,
            "swing_deg": round(js.swing, 3), "boom_deg": round(js.boom, 3),
            "arm_deg": round(js.arm, 3), "bucket_deg": round(js.bucket, 3),
            "pivot": [round(float(v), 3) for v in fk["pivot"]],
            "boom_tip": [round(float(v), 3) for v in fk["boom_tip"]],
            "arm_tip": [round(float(v), 3) for v in fk["arm_tip"]],
            "tip": [round(float(v), 3) for v in fk["tip"]],
        }

    def telemetry(self, sim) -> dict:
        st = sim.state
        js = st.joints
        p = st.pressures_bar or {}
        return {
            "hud": [
                ["swing/boom", f"{js.swing:.1f}° / {js.boom:.1f}°"],
                ["arm/bucket", f"{js.arm:.1f}° / {js.bucket:.1f}°"],
                ["tip xyz", " ".join(f"{float(v):.2f}" for v in st.tip_world)],
                ["fill / resist", f"{st.bucket_fill_m3:.2f} m³ / {st.soil_resistance_kn:.0f} kN"],
                ["pump", f"{p.get('p_pump', 0.0):.0f} bar"],
                ["fuel / work", f"{st.fuel_l:.2f} l / {st.work_s:.0f} s"],
            ],
            "bucket_fill_m3": round(st.bucket_fill_m3, 4),
            "soil_resistance_kn": round(st.soil_resistance_kn, 2),
            "engine_rpm": round(st.engine_rpm, 1),
            "pilot_pressure_bar": round(st.pilot_pressure_bar, 2),
            "dug_volume_m3": round(st.dug_volume_m3, 3),
            "pressures": {k: round(v, 2) for k, v in (st.pressures_bar or {}).items()},
            "cmd": [round(float(v), 4) for v in st.cmd],
            "rates": [round(float(v), 3) for v in st.rates],
        }

    def info_lines(self, cfg) -> list[str]:
        links = cfg.get("machine.links_m")
        reach = sum(links[k] for k in ("swing_to_boom_x", "boom", "arm", "bucket"))
        return [f"machine    {cfg.get('machine.id')}  {cfg.get('machine.mass_t')}t  "
                f"max reach {reach:.1f}m"]


# ═══════════════════════════════════════════════════════════ scene helpers
def _place_truck(cfg, plan, terrain) -> DumpTruck:
    """Place the truck within arm reach, clear of the plan sector, on flat ground."""
    t = cfg.section("truck")
    links = cfg.require("machine.links_m")
    reach = sum(float(links[k]) for k in ("swing_to_boom_x", "boom", "arm", "bucket"))

    want_b = float(t.get("bearing_deg", 55.0)) + plan.sector_center_deg
    want_r = float(t.get("radius_m", 7.2))
    # Within arm reach (0.8 m margin) and outside the minimum swing radius
    want_r = float(np.clip(want_r, plan.radius_inner_m, reach - 0.8))

    half = plan.sector_span_deg / 2.0 + float(t.get("clear_from_plan_deg", 18.0))
    # The bed *corners* must stay outside the residual map, not just its center bearing.
    # Otherwise the front corner of a 5.2 m bed enters the map edge, the LiDAR never
    # sees the ground beyond it, confidence stays 0 where training always saw 1.0, and
    # the policy freezes (terrain 106: zero cut in 240 s).
    patch_half = (plan.sector_span_deg / 2.0
                  + float(cfg.get("slam.residual.margin_a_deg", 8.0))
                  + float(t.get("clear_from_patch_deg", 4.0)))
    L, W = float(t.get("bed_len_m", 5.2)), float(t.get("bed_wid_m", 2.4))
    head_off = float(t.get("heading_offset_deg", 90.0))
    best, best_cost = None, 1e18
    for db in np.arange(-70.0, 70.1, 2.5):
        b = want_b + db
        rel = ((b - plan.sector_center_deg + 180.0) % 360.0) - 180.0
        if abs(rel) < half:                     # cannot sit on the plan sector
            continue
        for r in (want_r, want_r - 0.5, want_r + 0.5):
            if not (plan.radius_inner_m <= r <= reach - 0.8):
                continue
            x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
            h = math.radians(head_off + b)
            corner_rel = []
            for u, v in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)):
                cx = x + u * math.cos(h) - v * math.sin(h)
                cy = y + u * math.sin(h) + v * math.cos(h)
                cb = math.degrees(math.atan2(cy, cx))
                corner_rel.append(((cb - plan.sector_center_deg + 180.0) % 360.0) - 180.0)
            if (bool(t.get("check_bed_footprint", True))
                    and min(abs(c) for c in corner_rel) < patch_half):
                continue                        # bed would occlude the residual map
            flat = _flatness(terrain, x, y, 2.0)
            cost = abs(db) * 0.02 + flat * 8.0 + abs(r - want_r) * 0.3
            if cost < best_cost:
                best_cost, best = cost, (b, r, x, y)
    if best is None:
        b, r = want_b, want_r
        x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
    else:
        b, r, x, y = best

    ground = terrain.elevation_at(x, y)
    return DumpTruck(
        x=x, y=y,
        heading_deg=float(t.get("heading_offset_deg", 90.0)) + b,
        bed_len_m=float(t.get("bed_len_m", 5.2)),
        bed_wid_m=float(t.get("bed_wid_m", 2.4)),
        bed_floor_z=ground + float(t.get("bed_floor_m", 1.35)),
        ground_z=ground,
        rim_height_m=float(t.get("rim_height_m", 0.75)),
        capacity_m3=float(t.get("capacity_m3", 10.0)),
        pose_sigma_m=float(t.get("pose_sigma_m", 0.08)),
    )


def _flatness(terrain, x: float, y: float, radius: float) -> float:
    """Std. dev. of elevation within the radius; smaller means flatter."""
    n = max(1, int(radius / terrain.grid_m))
    xs = np.linspace(x - radius, x + radius, 2 * n + 1)
    ys = np.linspace(y - radius, y + radius, 2 * n + 1)
    zs = np.asarray([[terrain.elevation_at(float(a), float(b)) for b in ys] for a in xs])
    return float(zs.std())


def _randomize_scenario(cfg, seed: int):
    """Return a config copy with plan and soil randomized per scene.

    If synthetic data uses a single work setup (0.15 m lifts, 0.45 m depth, +/-20 deg
    sector, fixed soil), the policy memorizes it. On site, lifts may be 20 cm and depth
    and width vary by plan. Ranges come from simulation.scenario in the config.
    """
    from ..config import Config
    r = np.random.default_rng(int(seed) + 31_337)
    sc = cfg.section("simulation.scenario")
    c = Config(copy.deepcopy(cfg._data), cfg.path)
    c.machine_path = cfg.machine_path

    lift = float(r.choice(sc.get("lift_choices_m", [0.10, 0.15, 0.20, 0.25])))
    n_lo, n_hi = sc.get("lifts_range", [2, 4])
    n = int(r.integers(int(n_lo), int(n_hi) + 1))
    depth = min(lift * n, float(sc.get("max_depth_m", 0.8)))
    span = float(r.uniform(*sc.get("span_range_deg", [30.0, 50.0])))
    c.set("plan.lift_thickness_m", lift)
    c.set("plan.depth_below_surface_m", round(depth, 3))
    c.set("plan.passes", n)
    c.set("plan.sector_span_deg", round(span, 1))

    coh = float(r.uniform(*sc.get("cohesion_range_kpa", [6.0, 25.0])))
    den = float(r.uniform(*sc.get("density_range", [1650.0, 2000.0])))
    het = float(r.uniform(*sc.get("heterogeneity_range", [0.10, 0.40])))
    c.set("simulation.soil.cohesion_kpa", round(coh, 1))
    c.set("simulation.soil.density_kg_m3", round(den))
    c.set("simulation.soil.heterogeneity", round(het, 2))

    # Scenes that start mid-job, so finishing cuts near the plan surface appear in the data
    pre = 0.0
    if r.random() < float(sc.get("mid_job_probability", 0.5)):
        pre = float(r.uniform(0.3, max(0.3, n - 0.3)))   # how many lifts are already done
    return c, {"lift_m": lift, "lifts": n, "depth_m": round(depth, 3),
               "span_deg": round(span, 1), "cohesion_kpa": round(coh, 1),
               "density": round(den), "heterogeneity": round(het, 2),
               "pre_lifts": round(pre, 2)}


def _pre_excavate(terrain, plan, pre_lifts: float, rng) -> float:
    """Pre-cut the plan sector in lift order (a mid-job state).

    Finished lifts are cut to their level; the current lift only partly, from the outer
    band. A few cm of roughness is left like a real cut face. The pre-cut volume is not
    counted toward this episode's cut volume.
    """
    X, Y, TZ = plan.cell_arrays(terrain)
    nx, ny = terrain.z.shape
    ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
    iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
    lift = plan.lift_thickness_m
    full = int(np.floor(pre_lifts))
    frac = pre_lifts - full
    r = np.hypot(X, Y)
    # Current lift: cut fraction frac, starting from the outer band
    order = np.argsort(-r)
    partial = np.zeros(len(X), bool)
    partial[order[: int(frac * len(X))]] = True
    z0 = terrain.z0[ix, iy]
    target = z0 - lift * (full + partial.astype(float))
    target = np.maximum(target, TZ)                       # never dig below the plan surface
    target = target + rng.normal(0.0, 0.025, size=target.shape)
    target = np.minimum(target, terrain.z[ix, iy])
    before = terrain.z[ix, iy].copy()
    terrain.z[ix, iy] = target
    removed = float(np.sum(np.maximum(before - target, 0.0)) * terrain.grid_m ** 2)
    return removed
