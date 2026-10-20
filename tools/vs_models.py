"""Compare the teacher and several models on the same scenes (current deployment setup:
input clipping + loading hybrid + stall recovery).

Usage: vs_models.py <model1,model2,...> <seeds> <variation> <scenario 0|1> <seconds> <out.json>
"""
import json
import sys
import numpy as np
from earthloop.config import Config
from earthloop.scene import Scene
from earthloop.policy import PolicyRunner
from earthloop.loading import LoadingPlanner, StallRecovery
from earthloop.pipeline.acquire import _inject_derived
from earthloop.pipeline.autorun import SafetyMonitor

MODELS = sys.argv[1].split(",")
SEEDS = [int(x) for x in sys.argv[2].split(",")]
LV = float(sys.argv[3])
SCEN = sys.argv[4] == "1"
SEC = float(sys.argv[5])
OUT = sys.argv[6]


def cfg_for():
    over = [f"simulation.terrain.variation={LV}"]
    if SCEN:
        over.append("simulation.scenario.randomize=true")
    return Config.load(overrides=over)


def run(kind, seed):
    cfg = cfg_for()
    sc = Scene.build(cfg, seed=seed, with_operator=(kind == "teacher"))
    cfg = sc.cfg
    T, pl, tk, sim, sl, op = sc.terrain, sc.plan, sc.truck, sc.sim, sc.slam, sc.operator
    safety = SafetyMonitor(cfg, pl, tk)
    r = lp = sr = None
    if kind != "teacher":
        name, _, opt = kind.partition("@")
        r = PolicyRunner.load(f"runs/models/{name}.npz"); r.reset()
        if opt == "noclip":
            r.input_clip = 0.0                       # reproduce the behavior before the root-cause fix
        lp = LoadingPlanner(cfg, tk, sim.geo); sr = StallRecovery(cfg, pl, sim.geo)
    dt = 1 / 50; t = 0.0; prev = np.zeros(4); carry = 0.0
    res = sl.residual(); objs = sl.objective_slam(); o0 = sl.objective_truth()
    warm = 0 if r is None else max(2, r.T // 10)
    for i in range(int(SEC * 50)):
        tgt = pl.next_target(T); tz = tgt[2] if tgt else None
        if r is None:
            a = op.act(dt)
        else:
            obs = sim.observation(tz); obs["_resist_prev"] = carry
            _inject_derived(obs, sim.state, pl, sl, objs, prev,
                            soil_density=sim.soil_density, truck=tk)
            carry = obs["_resist_prev"]; r.push(obs)
            a = np.zeros(4) if i < warm else r.act(res["tokens"])[0]
            st = sim.state
            if i >= warm:
                if lp.should_drive(st.bucket_fill_m3, st.tip_world):
                    a = lp.act(st.joints, st.tip_world, st.bucket_fill_m3)
                elif tgt is not None and sr.update(t, st.dug_volume_m3, st.bucket_fill_m3,
                                                   st.tip_world, tgt):
                    g = sl.map.elevation_at(float(tgt[0]), float(tgt[1]),
                                            default=float(T.elevation_at(float(tgt[0]), float(tgt[1]))))
                    a = sr.act(st.joints, st.tip_world, float(g), tgt, cut_depth=pl.lift_thickness_m)
        prev = a
        safety.heartbeat(t); safety.check(sim.state, t)
        a, _ = safety.gate(a, dt, t); sim.step(a, dt, tz)
        if sl.step(t, dt, sim.state.joints.swing) is not None:
            res = sl.residual(); objs = sl.objective_slam()
        t += dt
    o1 = sl.objective_truth()
    L = tk.trucks_filled * tk.capacity_m3 + tk.load_m3
    return dict(kind=kind, seed=seed, level=LV, scenario=SCEN, scen=getattr(sc, "scenario", {}),
                red=(o0["rmse_m"] - o1["rmse_m"]) / max(o0["rmse_m"], 1e-9),
                conf0=o0["conformance"], conf=o1["conformance"],
                dug=sim.state.dug_volume_m3, loaded=L,
                acc=L / max(L + sim.spilled_m3, 1e-9), over=o1["overcut_cells"],
                stalls=(sr.count if sr else 0))


rows = []
for s in SEEDS:
    import os
    for k in ([] if os.environ.get("NO_TEACHER") else ["teacher"]) + MODELS:
        rows.append(run(k, s))
        json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=1)
        x = rows[-1]
        print(f"terrain {s} {k:<10} residual reduction {x['red']*100:5.1f}%  conformance {x['conf0']*100:4.1f}→{x['conf']*100:4.1f}%",
              flush=True)
