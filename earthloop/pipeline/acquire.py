"""Stage 1: on-site acquisition.

Collapses the Orin board's ROS 2 graph into one function:

    driver nodes (IMU/rotary/lidar/GNSS/hydraulics/CAN)
      -> tf_publisher -> state_estimator -> resample to a common timebase
      -> lidar SLAM (point cloud -> live ground map -> plan-surface residual)
      -> one .npz per episode

The plan-surface residual recorded here defines the training objective:
per-step residual RMSE lets us later weight behavior-cloning samples by
how much each action reduced the residual.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..scene import Scene

OBJ_KEYS = ("rmse_m", "mae_m", "conformance", "remaining_m3", "coverage", "fuel_l", "work_s")


def _obj_row(o: dict, state=None) -> list[float]:
    row = [float(o.get(k, 0.0)) for k in OBJ_KEYS]
    if state is not None:
        row[OBJ_KEYS.index("fuel_l")] = float(getattr(state, "fuel_l", 0.0))
        row[OBJ_KEYS.index("work_s")] = float(getattr(state, "work_s", 0.0))
    return row


def run(cfg, store, episodes: int = 1, seconds: float | None = None,
        seed: int | None = None, progress=None,
        policy=None, beta: float = 1.0, tag: str = "ep") -> list[str]:
    """Collect episodes into raw/*.npz and return the file paths.

    With ``policy`` this becomes DAgger collection: the executed command is a
    ``beta`` blend of teacher and policy, while the recorded label is always
    the teacher's command. This captures recovery labels for states the policy
    drives itself into, which plain behavior cloning lacks in closed loop.
    """
    rate = float(cfg.get("sync.resample_hz", 50))
    dt = 1.0 / rate
    dur = float(seconds if seconds is not None else cfg.get("simulation.episode_length_s", 90))
    n_steps = int(dur * rate)
    base_seed = int(seed if seed is not None else cfg.get("train.seed", 0))

    paths: list[str] = []
    for ep in range(episodes):
        sc = Scene.build(cfg, seed=base_seed + ep * 101)
        terrain, plan, truck = sc.terrain, sc.plan, sc.truck
        sim, slam, op = sc.sim, sc.slam, sc.operator
        kit = sc.kit
        rig = kit.sensor_rig(cfg, terrain, sc.rng)
        if ep == 0:
            store.event("info", "scene", "Scene setup: " + sc.summary_line())

        chan_ids = [c.id for c in rig.channels if c.kind == "scalar"]
        rows = np.zeros((n_steps, len(chan_ids)), dtype=np.float32)
        surf = np.zeros((n_steps, slam.field.n_a, slam.field.token_dim), dtype=np.float32)
        obj_s = np.zeros((n_steps, len(OBJ_KEYS)), dtype=np.float32)
        obj_t = np.zeros((n_steps, len(OBJ_KEYS)), dtype=np.float32)
        phases = np.zeros(n_steps, dtype=np.int16)
        phase_names: list[str] = []
        t0 = time.time()
        t = 0.0
        cur_res = slam.residual()
        cur_os = slam.objective_slam()
        cur_ot = slam.objective_truth()
        last_action = kit.zeros()
        state = sim.state
        carry: dict = {"_resist_prev": 0.0}
        if policy is not None:
            policy.reset()
        hybrid = kit.hybrid(cfg, plan, truck, sim) if policy is not None else None
        n_policy = 0

        for i in range(n_steps):
            tgt = plan.next_target(terrain)
            target_z = tgt[2] if tgt else None

            label = op.act(dt)                 # label is always the teacher's command
            prev_action = last_action
            if policy is not None and policy.ready():
                p_act = policy.act(cur_res["tokens"])[0]
                if hybrid is not None:
                    p_act = hybrid.blend(p_act, state, tgt)
                action = beta * label + (1.0 - beta) * p_act
                n_policy += 1
            else:
                action = label
            state = sim.step(action, dt, target_z)
            last_action = action
            obs = rig.sample(state, label, t, target_z)
            obs["_resist_prev"] = carry["_resist_prev"]

            if slam.step(t, dt, state.sensor_heading_deg, state.body_xy) is not None:
                cur_res = slam.residual()
                cur_os = slam.objective_slam()
                cur_ot = slam.objective_truth()

            kit.derive(obs, state, plan, slam, cur_os, prev_action,
                       soil_density=sim.soil_density, truck=truck)
            carry["_resist_prev"] = obs["_resist_prev"]
            obs.pop("_resist_prev", None)
            if policy is not None:
                policy.push(obs)

            rows[i] = [float(obs.get(cid, 0.0)) for cid in chan_ids]
            surf[i] = cur_res["tokens"]
            obj_s[i] = _obj_row(cur_os, state)
            obj_t[i] = _obj_row(cur_ot, state)
            ph = op.phase.value
            if ph not in phase_names:
                phase_names.append(ph)
            phases[i] = phase_names.index(ph)
            t += dt

            if progress and i % max(1, n_steps // 20) == 0:
                progress(ep, i / n_steps)

        name = f"{tag}{ep:03d}_{int(time.time())}"
        path = store.path("raw", f"{name}.npz")
        np.savez_compressed(
            path,
            data=rows, channels=np.array(chan_ids),
            surf=surf, obj_slam=obj_s, obj_truth=obj_t,
            obj_keys=np.array(OBJ_KEYS),
            phases=phases, phase_names=np.array(phase_names),
            terrain_z=terrain.z.astype(np.float32),
            terrain_z0=terrain.z0.astype(np.float32),
            grid_m=np.float32(terrain.grid_m), rate_hz=np.float32(rate),
            plan=np.array(json.dumps(plan.to_dict())),
            machine=np.array(cfg.machine_kind),
        )
        paths.append(path)

        vol = rig.daily_volume()
        d_rmse = float(obj_t[0, 0] - obj_t[-1, 0])
        if truck is not None:
            store.event("info", "truck",
                        f"Episode {ep} loading: {truck.trucks_filled} trucks full + "
                        f"current {truck.load_m3:.2f}/{truck.capacity_m3:.0f}m³ "
                        f"(total {truck.trucks_filled * truck.capacity_m3 + truck.load_m3:.2f}m³), "
                        f"spilled outside bed {sim.spilled_m3:.2f}m³, {op.cycle} cycles")
        store.event(
            "info", "acquire",
            f"Episode {ep} collected ({n_steps} samples @ {rate:.0f}Hz, {dur:.0f}s): "
            f"plan residual RMSE {obj_t[0,0]:.3f} → {obj_t[-1,0]:.3f}m "
            f"({d_rmse:+.3f}), conformance {obj_t[-1,2]*100:.1f}%",
            episode=ep, path=path, cycles=op.cycle,
            policy_steps=n_policy, beta=beta,
            dug_m3=round(sim.state.dug_volume_m3, 3),
            wall_s=round(time.time() - t0, 2),
            est_raw_gb_per_day=vol["raw_gb_per_day"])
        done = sc.kit.completion(sc)
        store.event("info", "task",
                    f"Episode {ep} task {getattr(plan, 'task', '')}: completion {done['score']*100:.0f}%"
                    f" ({'done' if done['done'] else 'not done'}; "
                    + ", ".join(f"{c['key']} {c['value']}{'✓' if c['pass'] else '✗'}" for c in done['criteria']) + ")")
        si = slam.info()
        store.event("info", "slam",
                    f"SLAM map coverage {si['coverage']*100:.0f}% "
                    f"({si['cells_known']:,} cells @{si['grid_m']}m), "
                    f"scan {si['last_points']} pts/frame @{si['scan_hz']:.0f}Hz, "
                    f"pose drift {si['pose_drift_m']*100:.1f}cm, "
                    f"SLAM vs truth RMSE gap {abs(obj_s[-1,0]-obj_t[-1,0])*1000:.1f}mm")
        store.event("info", "acquire",
                    f"Time sync {cfg.get('sync.timebase')} / max skew "
                    f"{cfg.get('sync.max_skew_ms')}ms / resample {rate:.0f}Hz")
    return paths


def summary(cfg, store) -> dict:
    files = store.list("raw", ".npz")
    total = 0
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            total += int(z["data"].shape[0])
    rate = float(cfg.get("sync.resample_hz", 50))
    return {
        "episodes": len(files), "samples": total,
        "seconds": round(total / rate, 1) if rate else 0,
        "files": [p.split("/")[-1] for p in files],
    }
