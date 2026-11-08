"""Functional test suite: every machine kind and use case through the whole loop.

    PYTHONPATH=. python tools/test_all.py [--quick]

Checks, in order
    config      each machines/<kind>.json loads and merges; use-case specs resolve
    teacher     Scene build + teacher run per use case: no exception, residual drops, completion computed
    terrain     synthetic relief override and DEM source (.npz / .asc) load and resample
    pipeline    acquire → compress → transfer → dataset → train → validate → deploy → autorun per
                machine in a temporary workspace (short episodes, few epochs)
    web         server starts, machine switch, task change, plan apply, a job runs, snapshots are sane
Exit code 1 if any check fails. Prints a PASS/FAIL table.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from earthloop import machines                                  # noqa: E402
from earthloop.config import Config                             # noqa: E402
from earthloop.plan import done_spec, gate_spec, objective_spec  # noqa: E402
from earthloop.scene import Scene                               # noqa: E402

QUICK = "--quick" in sys.argv
RESULTS: list[tuple[str, str, bool, str]] = []


def check(group: str, name: str, fn):
    t0 = time.time()
    try:
        info = fn() or ""
        ok = True
    except Exception as exc:                                    # noqa: BLE001
        info = f"{type(exc).__name__}: {exc}"
        ok = False
        traceback.print_exc()
    RESULTS.append((group, name, ok, f"{info} ({time.time() - t0:.1f}s)"))
    print(f"  [{'PASS' if ok else 'FAIL'}] {group:<9s} {name:<34s} {info}", flush=True)


def use_cases(kind: str) -> list[str]:
    cfg = Config.load(machine=kind)
    return [u["key"] for u in cfg.get("machine.use_cases", [])]


# ─────────────────────────────────────────────────────────── config
def t_config(kind):
    cfg = Config.load(machine=kind)
    kit = machines.get(cfg)
    assert kit.kind == kind and kit.n_act >= 3
    for uc in use_cases(kind):
        o, d, g = objective_spec(cfg, uc), done_spec(cfg, uc), gate_spec(cfg, uc)
        assert o["direction"] in ("cut", "fill", "compact") and d and g
    return f"{len(use_cases(kind))} use cases, {kit.n_act} actions, workspace {cfg.get('project.workspace')}"


# ─────────────────────────────────────────────────────────── teacher
def t_teacher(kind, task, seconds):
    cfg = Config.load(overrides=[f"plan.task={task}"], machine=kind)
    sc = Scene.build(cfg, seed=1)
    T, pl, sim, sl, op = sc.terrain, sc.plan, sc.sim, sc.slam, sc.operator
    o0 = sl.objective_truth()
    dt, t = 1.0 / 50, 0.0
    phases = set()
    for _ in range(int(seconds * 50)):
        tgt = pl.next_target(T)
        st = sim.step(op.act(dt), dt, tgt[2] if tgt else None)
        sl.step(t, dt, st.sensor_heading_deg, st.body_xy)
        phases.add(op.phase.value)
        t += dt
    o1 = sl.objective_truth()
    done = sc.kit.completion(sc)
    red = (o0["rmse_m"] - o1["rmse_m"]) / max(o0["rmse_m"], 1e-9)
    assert red > 0.0, f"no residual reduction ({red:+.3f})"
    assert 0.0 <= done["score"] <= 1.0 and isinstance(done["done"], bool)
    assert np.isfinite(sl.residual()["tokens"]).all()
    return f"reduction {red*100:.1f}%, phases {sorted(phases)}, completion {done['score']*100:.0f}%"


# ─────────────────────────────────────────────────────────── terrain
def t_terrain_relief():
    cfg = Config.load(overrides=['simulation.terrain.relief=[{"wavelength_m":30,"amplitude":1.0}]'])
    T = Scene.build(cfg, seed=3, with_operator=False, warmup=False).terrain
    assert np.isfinite(T.z).all()
    return f"z {T.z.min():+.2f}..{T.z.max():+.2f}"


def t_terrain_source(tmp):
    x = np.arange(0, 80, 0.5)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    z = 100 + 0.02 * gx + 0.3 * np.sin(gx / 6) * np.cos(gy / 9)
    npz = os.path.join(tmp, "site.npz"); asc = os.path.join(tmp, "site.asc")
    np.savez(npz, z=z, grid_m=0.5)
    with open(asc, "w", encoding="utf-8") as f:
        f.write(f"ncols {z.shape[0]}\nnrows {z.shape[1]}\nxllcorner 0\nyllcorner 0\ncellsize 0.5\nNODATA_value -9999\n")
        for row in z.T[::-1]:
            f.write(" ".join(f"{v:.3f}" for v in row) + "\n")
    out = []
    for src in (npz, asc):
        cfg = Config.load(overrides=[f"simulation.terrain.source={src}"], machine="dozer")
        T = Scene.build(cfg, seed=3, with_operator=False, warmup=False).terrain
        assert T.shape == (241, 241) and abs(float(T.z.mean())) < 0.01
        out.append(T.z)
    assert float(np.abs(out[0] - out[1]).max()) < 0.01
    return "npz and asc agree"


# ─────────────────────────────────────────────────────────── pipeline
def cli(kind, args, ws, extra=()):
    cmd = [sys.executable, "-m", "earthloop.cli", "--machine", kind, "--set", f"project.workspace={ws}",
           *extra, "--json", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed: {r.stderr[-600:]}")
    out = r.stdout
    return json.loads(out[out.index("\n{") + 1:]) if "\n{" in out else {}


def t_pipeline(kind, ws):
    secs, eps, epochs = ("30", "1", "2") if QUICK else ("60", "2", "4")
    r = cli(kind, ["acquire", "--episodes", eps, "--seconds", secs], ws,
            extra=["--set", "simulation.scenario.randomize=true"])
    assert r["summary"]["episodes"] == int(eps)
    assert cli(kind, ["compress"], ws)["files"]
    assert cli(kind, ["transfer"], ws)["delivered"] > 0
    d = cli(kind, ["dataset", "--name", "t_ds"], ws)
    assert d["windows"] > 0, d
    tr = cli(kind, ["train", "--dataset", "t_ds", "--name", "t_model", "--epochs", epochs], ws)
    assert tr["epochs_run"] == int(epochs) and np.isfinite(tr["val_mae"])
    v = cli(kind, ["validate", "--model", "t_model", "--episodes", "1"], ws,
            extra=["--set", "validate.rollout_seconds=30"])
    assert "gates" in v and any(g["gate"] == "task_completion" for g in v["gates"])
    dp = cli(kind, ["deploy", "--model", "t_model", "--force"], ws)
    assert dp["ok"]
    a = cli(kind, ["autorun", "--seconds", "20"], ws)
    assert a["model"] == "t_model" and "completion" in a and a["inference_ms_p99"] < 10.0
    return f"{d['windows']} windows, val MAE {tr['val_mae']:.3f}, autorun {a['rmse_reduction']*100:+.1f}%"


# ─────────────────────────────────────────────────────────── web
def t_web(port, ws):
    srv = subprocess.Popen([sys.executable, "-m", "earthloop.cli", "--set", f"project.workspace={ws}",
                            "serve", "--port", str(port)], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"

    def get(p):
        return json.loads(urllib.request.urlopen(base + p, timeout=30).read())

    def post(p, body):
        req = urllib.request.Request(base + p, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        return json.loads(urllib.request.urlopen(req, timeout=120).read())
    try:
        for _ in range(60):
            try:
                get("/api/state"); break
            except Exception:
                time.sleep(0.5)
        kinds = [m["kind"] for m in get("/api/machines")["items"]]
        assert set(kinds) >= {"excavator", "dozer", "roller"}
        for kind in ("dozer", "roller", "excavator"):
            st = post("/api/machine", {"kind": kind})
            assert st["machine_info"]["kind"] == kind and st["pose"]["kind"] == kind
            assert st["plan"]["completion"]["score"] >= 0.0 and st["residual_grid"]["cells"]
            tasks = [u["key"] for u in st["machine_info"]["use_cases"]]
            for task in tasks:
                st = post("/api/plan", {"task": task})
                assert st["plan"]["task"] == task, (kind, task)
            fields = get("/api/config")["plan_fields"]
            key = fields[0]["key"]
            st = post("/api/plan", {key: st["plan"][key]})
            post("/api/sim", {"action": "play"}); time.sleep(1.5)
            st = get("/api/state"); assert st["t"] > 0.5
            post("/api/sim", {"action": "pause"})
            r = post("/api/job", {"stage": "acquire", "params": {"episodes": 1, "seconds": 10}})
            assert r["ok"]
            for _ in range(120):
                j = get("/api/job")
                if j and not j.get("running"):
                    break
                time.sleep(0.5)
            assert j.get("error") is None, j
        return "3 machines switched, tasks set, plan applied, acquire job ran"
    finally:
        srv.terminate()


# ─────────────────────────────────────────────────────────── main
def main() -> int:
    print(f"\nEarthLoop functional tests ({'quick' if QUICK else 'full'})\n")
    kinds = machines.kinds()
    for kind in kinds:
        check("config", kind, lambda k=kind: t_config(k))
    teacher_s = 40 if QUICK else 90
    for kind in kinds:
        for task in use_cases(kind):
            check("teacher", f"{kind}/{task}", lambda k=kind, t=task: t_teacher(k, t, teacher_s))
    tmp = tempfile.mkdtemp(prefix="earthloop_test_")
    try:
        check("terrain", "relief override", t_terrain_relief)
        check("terrain", "DEM source npz/asc", lambda: t_terrain_source(tmp))
        for kind in kinds:
            ws = os.path.join(tmp, "ws_" + kind)
            check("pipeline", kind, lambda k=kind, w=ws: t_pipeline(k, w))
        check("web", "api", lambda: t_web(8899, os.path.join(tmp, "ws_web")))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_fail = sum(1 for r in RESULTS if not r[2])
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed" + (f", {n_fail} FAILED" if n_fail else ""))
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
