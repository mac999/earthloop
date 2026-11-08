"""Compare the teacher and several models on the same scenes (current deployment setup:
input clipping + loading hybrid + stall recovery).

Usage: vs_models.py <model1,model2,...> <seeds> <variation> <scenario 0|1> <seconds> <out.json>
Environment: EARTHLOOP_MACHINE selects the machine kind; VS_SET="k=v,k=v" adds config overrides
(e.g. VS_SET=plan.task=spread_fill); NO_TEACHER=1 skips the teacher rows.
"""
import json
import sys
import numpy as np
from earthloop.config import Config
from earthloop.scene import Scene
from earthloop.policy import PolicyRunner
from earthloop.pipeline.autorun import SafetyMonitor

MODELS = sys.argv[1].split(",")
SEEDS = [int(x) for x in sys.argv[2].split(",")]
LV = float(sys.argv[3])
SCEN = sys.argv[4] == "1"
SEC = float(sys.argv[5])
OUT = sys.argv[6]


def cfg_for():
    import os
    over = [f"simulation.terrain.variation={LV}"]
    if SCEN:
        over.append("simulation.scenario.randomize=true")
    over += [x for x in os.environ.get("VS_SET", "").split(",") if x]
    return Config.load(overrides=over)


def run(kind, seed):
    cfg = cfg_for()
    sc = Scene.build(cfg, seed=seed, with_operator=(kind == "teacher"))
    cfg = sc.cfg
    T, pl, tk, sim, sl, op = sc.terrain, sc.plan, sc.truck, sc.sim, sc.slam, sc.operator
    kit = sc.kit
    safety = SafetyMonitor(cfg, pl, tk, adapter=kit.safety(cfg, pl, tk))
    r = hyb = None
    if kind != "teacher":
        name, _, opt = kind.partition("@")
        r = PolicyRunner.load(f"{cfg.workspace()}/models/{name}.npz"); r.reset()
        if opt == "noclip":
            r.input_clip = 0.0                       # reproduce the behavior before the root-cause fix
        hyb = kit.hybrid(cfg, pl, tk, sim)
    dt = 1 / 50; t = 0.0; prev = kit.zeros(); carry = 0.0
    res = sl.residual(); objs = sl.objective_slam(); o0 = sl.objective_truth()
    warm = 0 if r is None else max(2, r.T // 10)
    for i in range(int(SEC * 50)):
        tgt = pl.next_target(T); tz = tgt[2] if tgt else None
        if r is None:
            a = op.act(dt)
        else:
            obs = sim.observation(tz); obs["_resist_prev"] = carry
            kit.derive(obs, sim.state, pl, sl, objs, prev,
                       soil_density=sim.soil_density, truck=tk)
            carry = obs["_resist_prev"]; r.push(obs)
            a = kit.zeros() if i < warm else r.act(res["tokens"])[0]
            if i >= warm and hyb is not None:
                a = hyb.blend(a, sim.state, tgt)
                over = hyb.drive(sim.state, t, tgt, sl, T)
                if over is not None:
                    a = over
        prev = a
        safety.heartbeat(t); safety.check(sim.state, t)
        a, _ = safety.gate(a, dt, t); sim.step(a, dt, tz)
        st = sim.state
        if sl.step(t, dt, st.sensor_heading_deg, st.body_xy) is not None:
            res = sl.residual(); objs = sl.objective_slam()
        t += dt
    o1 = sl.objective_truth()
    L = tk.trucks_filled * tk.capacity_m3 + tk.load_m3 if tk else 0.0
    return dict(kind=kind, seed=seed, level=LV, scenario=SCEN, scen=getattr(sc, "scenario", {}),
                red=(o0["rmse_m"] - o1["rmse_m"]) / max(o0["rmse_m"], 1e-9),
                conf0=o0["conformance"], conf=o1["conformance"],
                dug=sim.state.dug_volume_m3, loaded=L,
                acc=L / max(L + getattr(sim, "spilled_m3", 0.0), 1e-9), over=o1["overcut_cells"],
                stalls=(hyb.stall_count if hyb else 0),
                task=getattr(pl, "task", None), completion=kit.completion(sc)["score"],
                material=cfg.get("simulation.soil.material"), fuel_l=float(sim.state.fuel_l),
                done_m3=pl.planned_volume(T) - pl.remaining_volume(T))


rows = []
for s in SEEDS:
    import os
    for k in ([] if os.environ.get("NO_TEACHER") else ["teacher"]) + MODELS:
        rows.append(run(k, s))
        json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=1)
        x = rows[-1]
        print(f"terrain {s} {k:<10} residual reduction {x['red']*100:5.1f}%  conformance {x['conf0']*100:4.1f}→{x['conf']*100:4.1f}%  "
              f"completion {x['completion']*100:4.0f}%  overcut {x['over']}  fuel {x['fuel_l']:.2f}l "
              f"({x['fuel_l']/max(x['done_m3'],0.1):.3f} l/m3)", flush=True)
