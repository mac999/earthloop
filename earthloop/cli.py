"""Pipeline CLI.

    python -m earthloop.cli info
    python -m earthloop.cli acquire --episodes 3 --seconds 60
    python -m earthloop.cli compress
    python -m earthloop.cli transfer
    python -m earthloop.cli dataset
    python -m earthloop.cli train --epochs 30
    python -m earthloop.cli validate
    python -m earthloop.cli deploy
    python -m earthloop.cli autorun --seconds 40
    python -m earthloop.cli pipeline            # all of the above, in order
    python -m earthloop.cli serve --port 8800   # web view

Common options
    --config PATH         config file (default ./config.json)
    --machine KIND        machine kind: machines/<KIND>.json (default: machine.kind in config)
    --set key.path=value  temporary config override (repeatable)
    --json                print the result as JSON
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import machines
from .config import Config
from .pipeline import (acquire, autorun, compress, dagger, dataset, deploy,
                       train, transfer, validate)
from .store import Store
from .terrain import Terrain

BAR_W = 34


def _bar(frac: float) -> str:
    n = int(max(0.0, min(1.0, frac)) * BAR_W)
    return "[" + "#" * n + "." * (BAR_W - n) + f"] {frac*100:5.1f}%"


def _progress(label: str):
    state = {"last": -1.0}

    def cb(*args):
        frac = args[-1] if not isinstance(args[-1], dict) else args[0]
        if isinstance(frac, tuple):
            frac = frac[0]
        try:
            frac = float(frac)
        except (TypeError, ValueError):
            return
        if frac - state["last"] < 0.02:
            return
        state["last"] = frac
        sys.stdout.write(f"\r  {label:<10s} {_bar(frac)}")
        sys.stdout.flush()
    return cb


def _done(label: str):
    sys.stdout.write(f"\r  {label:<10s} {_bar(1.0)}\n")
    sys.stdout.flush()


def _emit(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


# --- subcommands
def cmd_machines(cfg, store, args) -> dict:
    out = []
    print()
    for kind in machines.kinds():
        c = Config.load(args.config, [], machine=kind)
        kit = machines.get(c)
        mark = "*" if kind == cfg.machine_kind else " "
        print(f"  {mark} {kind:<10s} {kit.label.get('en', kind):<12s} {c.get('machine.id')}  "
              f"workspace {c.get('project.workspace')}")
        for uc in kit.use_cases:
            print(f"      - {uc.get('key'):<14s} {uc.get('en', '')}")
        out.append({"kind": kind, "label": kit.label, "id": c.get("machine.id"),
                    "use_cases": kit.use_cases, "workspace": c.get("project.workspace")})
    print()
    return {"current": cfg.machine_kind, "machines": out}


def cmd_info(cfg, store, args) -> dict:
    terrain = Terrain.from_config(cfg)
    kit = machines.get(cfg)
    rig = kit.sensor_rig(cfg, terrain)
    vol = rig.daily_volume()
    groups: dict[str, int] = {}
    for c in rig.channels:
        groups[c.group] = groups.get(c.group, 0) + 1

    print(f"\n  {cfg.get('project.name')}  v{cfg.get('project.version')}")
    print(f"  config     {cfg.path}  (hash {cfg.hash()})")
    print(f"  machine    {cfg.machine_kind}  {cfg.machine_path}")
    print(f"  workspace  {store.root}")
    print(f"  site       {cfg.get('site.name_en')} / {cfg.get('site.crs')} "
          f"{cfg.get('site.extent_m.x')}×{cfg.get('site.extent_m.y')}m")
    for line in kit.info_lines(cfg):
        print(f"  {line}")
    print(f"  task       {cfg.get('plan.task')}  "
          f"({', '.join(u.get('key', '') for u in kit.use_cases) or 'n/a'})")
    print(f"  edge       {cfg.get('edge.device')} / ROS 2 {cfg.get('edge.ros_distro')} "
          f"/ {len(cfg.get('edge.nodes', []))} nodes")
    print(f"  sync       {cfg.get('sync.timebase')}, resample {cfg.get('sync.resample_hz')}Hz, "
          f"max skew {cfg.get('sync.max_skew_ms')}ms")
    print("\n  channels")
    for g, n in groups.items():
        print(f"    {g:<10s} {n:>3d}")
    print(f"\n  volume est.    raw {vol['raw_gb_per_day']}GB/day → "
          f"compressed {vol['compressed_gb_per_day']}GB/day (×{vol['ratio']})")
    print(f"  config basis   raw {vol['config_raw_gb_per_day']}GB/day → "
          f"compressed {vol['config_compressed_gb_per_day']}GB/day")
    print(f"\n  model      {cfg.get('model.arch')} d={cfg.get('model.d_model')} "
          f"h={cfg.get('model.n_heads')} L={cfg.get('model.n_layers')}")
    print(f"  obs {len(cfg.get('dataset.obs_channels', []))}ch → "
          f"labels {len(cfg.get('dataset.act_channels', []))}ch, "
          f"window {cfg.get('dataset.window_s')}s")

    man = deploy.status(store)
    active = man.get("active")
    dflt = cfg.get("deploy.default_model")
    print(f"\n  deployed    {active['model'] if active else 'none'}"
          + (f"  (default model {dflt})" if dflt else ""))
    print(f"  raw         {len(store.list('raw', '.npz'))}  "
          f"bundles {len(store.list('bundles', '.cpb'))}  "
          f"received {len(store.list('center', '.cpb'))}  "
          f"datasets {len(store.list('datasets', '.npz'))}  "
          f"models {len(store.list('models', '.npz'))}\n")
    return {"channels": groups, "volume": vol, "deploy": man}


def cmd_acquire(cfg, store, args) -> dict:
    n = args.episodes
    cb = _progress("acquire")
    r = acquire.run(cfg, store, episodes=n, seconds=args.seconds,
                    progress=lambda ep, f: cb((ep + f) / n))
    _done("acquire")
    s = acquire.summary(cfg, store)
    print(f"  → {len(r)} episodes acquired, {s['samples']:,} samples total ({s['seconds']}s)")
    return {"files": r, "summary": s}


def cmd_compress(cfg, store, args) -> dict:
    cb = _progress("compress")
    r = compress.run(cfg, store, progress=cb)
    _done("compress")
    if r.get("files"):
        print(f"  → {r['raw_bytes']/1e6:.1f}MB → {r['comp_bytes']/1e6:.1f}MB (×{r['ratio']})")
    return r


def cmd_transfer(cfg, store, args) -> dict:
    cb1 = _progress("bundle")
    transfer.make_bundles(cfg, store, progress=cb1)
    _done("bundle")
    cb2 = _progress("uplink")
    r = transfer.uplink(cfg, store, progress=cb2)
    _done("uplink")
    print(f"  → delivered {r['delivered']}/{r['bundles']}, {r['bytes']/1e6:.1f}MB, "
          f"{r['retransmits']} retransmits")
    return r


def cmd_dataset(cfg, store, args) -> dict:
    r = dataset.build(cfg, store, name=args.name)
    if r.get("windows"):
        print(f"  → {r['name']}: {r['windows']:,} windows "
              f"(train {r['train']:,} / val {r['val']:,}), "
              f"T={r['T']}, obs {r['n_obs']}ch → labels {r['n_act']}ch")
    return r


def cmd_train(cfg, store, args) -> dict:
    cb = _progress("train")
    def prog(f, rec):
        cb(f)
    r = train.run(cfg, store, dataset_name=args.dataset, epochs=args.epochs,
                  name=args.name, progress=prog,
                  ablate_surface=bool(getattr(args, "ablate_surface", False)))
    _done("train")
    print(f"  → {r['name']}: {r['epochs_run']} epochs, {r['n_params']:,} params, "
          f"val MAE {r['val_mae']} / R² {r['val_r2']}, {r['wall_s']}s")
    return r


def cmd_dagger(cfg, store, args) -> dict:
    cb = _progress("dagger")
    n = args.episodes or int(cfg.get("dagger.episodes_per_round", 3))
    r = dagger.run(cfg, store, model_name=args.model, episodes=n,
                   seconds=args.seconds, beta=args.beta, round_idx=args.round,
                   progress=lambda ep, f: cb((ep + f) / n))
    _done("dagger")
    if r.get("ok"):
        print(f"  → round {r['round']}: added {r['episodes']} episodes (β={r['beta']:.2f}, "
              f"base model {r['model']})")
    return r


def cmd_validate(cfg, store, args) -> dict:
    r = validate.run(cfg, store, model_name=args.model, episodes=args.episodes)
    if "gates" in r:
        print(f"\n  validation gates: {r['model']}")
        for g in r["gates"]:
            mark = "PASS" if g["pass"] else "FAIL"
            print(f"    [{mark}] {g['label']:<18s} {g['value']:>9} {g['op']} {g['limit']}")
        print(f"  → overall {'PASS' if r['ok'] else 'FAIL'}\n")
    return r


def cmd_deploy(cfg, store, args) -> dict:
    r = deploy.send(cfg, store, model_name=args.model, force=args.force)
    if r.get("ok"):
        print(f"  → deployed to site: {r['active']['model']} → {r['active']['target']}")
    else:
        print(f"  → deploy blocked: {r.get('reason')} {r.get('failed', '')}")
    return r


def cmd_rollback(cfg, store, args) -> dict:
    r = deploy.rollback(cfg, store, reason=args.reason)
    if r.get("ok"):
        print(f"  → rolled back to {r['active']['model']}")
    return r


def cmd_autorun(cfg, store, args) -> dict:
    cb = _progress("autorun")
    r = autorun.run(cfg, store, seconds=args.seconds, model_name=args.model, progress=cb)
    _done("autorun")
    if not r.get("ok") and r.get("rmse_start_m") is None:
        print("  → no model to run (run deploy first or pass --model)")
        return r
    if r.get("ok") is not None:
        print(f"  → plan residual {r.get('rmse_start_m')} → {r.get('rmse_end_m')} m "
              f"({(r.get('rmse_reduction') or 0)*100:+.1f}%), conformance "
              f"{(r.get('conformance_start') or 0)*100:.1f}% → "
              f"{(r.get('conformance_end') or 0)*100:.1f}%, overcut {r.get('overcut_cells')} cells")
        print(f"  → cut {r.get('dug_m3')}m³, progress "
              f"SLAM vs truth {r.get('slam_vs_truth_rmse_mm')}mm, "
              f"inference p99 {r.get('inference_ms_p99')}ms "
              f"(budget {r.get('inference_budget_ms')}ms, "
              f"{'within' if r.get('within_budget') else 'over'})")
        if r.get("aborted"):
            print(f"  ! aborted: {r['aborted']}")
    return r


def cmd_pipeline(cfg, store, args) -> dict:
    t0 = time.time()
    print("\n  E2E pipeline run\n" + "  " + "-" * 52)
    out = {}
    out["acquire"] = cmd_acquire(cfg, store, args)
    out["compress"] = cmd_compress(cfg, store, args)
    out["transfer"] = cmd_transfer(cfg, store, args)
    out["dataset"] = cmd_dataset(cfg, store, args)
    out["train"] = cmd_train(cfg, store, args)
    rounds = int(getattr(args, "dagger_rounds", None) or cfg.get("dagger.rounds", 0))
    for k in range(1, rounds + 1):
        args.round = k
        out[f"dagger{k}"] = cmd_dagger(cfg, store, args)
        out[f"dataset{k}"] = cmd_dataset(cfg, store, args)
        out[f"train{k}"] = cmd_train(cfg, store, args)
    out["validate"] = cmd_validate(cfg, store, args)
    out["deploy"] = cmd_deploy(cfg, store, args)
    if out["deploy"].get("ok"):
        out["autorun"] = cmd_autorun(cfg, store, args)
    print("  " + "-" * 52)
    print(f"  total time {time.time()-t0:.1f}s\n")
    return out


def cmd_report(cfg, store, args) -> dict:
    from . import report as rp
    name = args.model
    if name is None:
        import os as _os
        files = store.list("models", ".meta.json")
        files.sort(key=lambda f: _os.path.getmtime(f))
        cand = [_os.path.basename(f)[:-len(".meta.json")] for f in files]
        if not cand:
            print("  → no trained models")
            return {"ok": False}
        name = cand[-1]
    out = rp.training_curves(store, name, out_path=args.out)
    print(f"  → training curves saved: {out}")
    return {"ok": True, "model": name, "path": out}


def cmd_clean(cfg, store, args) -> dict:
    subs = args.only.split(",") if args.only else None
    removed = store.clear(subs)
    print(f"  → removed {len(removed)} files")
    return {"removed": len(removed)}


def cmd_serve(cfg, store, args) -> dict:
    from .web.app import create_app
    app, engine = create_app(cfg)
    host = args.host or cfg.get("server.host", "127.0.0.1")
    port = int(args.port or cfg.get("server.port", 8800))
    print(f"\n  web view  http://{host}:{port}")
    print(f"  machine {cfg.machine_kind} / theme {cfg.get('ui.theme')} / lang {cfg.get('ui.lang')} / "
          f"modes {', '.join(cfg.get('ui.modes', []))}")
    print("  press Ctrl+C to stop\n")
    if args.play:
        engine.start()
    app.run(host=host, port=port, debug=bool(cfg.get("server.debug", False)),
            threaded=True, use_reloader=False)
    return {}


# --- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="earthloop", description="EarthLoop: closed-loop training and validation simulator for earthwork machines",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--config", help="config file path (default ./config.json)")
    p.add_argument("--machine", default=None, metavar="KIND",
                   help="machine kind, merges machines/<KIND>.json (default: machine.kind in config)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="temporary config override")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="config, channel and data volume summary")
    sub.add_parser("machines", help="list machine kinds and their use cases")

    a = sub.add_parser("acquire", help="field acquisition (virtual generator)")
    a.add_argument("--episodes", type=int, default=2)
    a.add_argument("--seconds", type=float, default=None)

    sub.add_parser("compress", help="real-time compression on Orin")
    sub.add_parser("transfer", help="build 1-minute bundles and uplink over Wi-Fi")

    d = sub.add_parser("dataset", help="build training dataset")
    d.add_argument("--name", default=None)

    t = sub.add_parser("train", help="train the transformer")
    t.add_argument("--dataset", default=None)
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--name", default=None)
    t.add_argument("--ablate-surface", action="store_true",
                   dest="ablate_surface", help="train with the surface residual stream masked (ablation)")

    dg = sub.add_parser("dagger", help="DAgger recollection (distribution shift correction)")
    dg.add_argument("--model", default=None)
    dg.add_argument("--episodes", type=int, default=None)
    dg.add_argument("--seconds", type=float, default=None)
    dg.add_argument("--beta", type=float, default=None)
    dg.add_argument("--round", type=int, default=1)

    v = sub.add_parser("validate", help="pre-deployment validation gates")
    v.add_argument("--model", default=None)
    v.add_argument("--episodes", type=int, default=None)

    dp = sub.add_parser("deploy", help="send model to site")
    dp.add_argument("--model", default=None)
    dp.add_argument("--force", action="store_true", help="bypass validation gates")

    rb = sub.add_parser("rollback", help="roll back to the previous model")
    rb.add_argument("--reason", default="manual")

    ar = sub.add_parser("autorun", help="run the field machine autonomously")
    ar.add_argument("--seconds", type=float, default=40.0)
    ar.add_argument("--model", default=None)

    pl = sub.add_parser("pipeline", help="full run: acquire → train → deploy → autorun")
    pl.add_argument("--episodes", type=int, default=2)
    pl.add_argument("--seconds", type=float, default=None)
    pl.add_argument("--epochs", type=int, default=None)
    pl.add_argument("--dataset", default=None)
    pl.add_argument("--name", default=None)
    pl.add_argument("--model", default=None)
    pl.add_argument("--force", action="store_true")
    pl.add_argument("--dagger-rounds", type=int, default=None, dest="dagger_rounds")

    rpt = sub.add_parser("report", help="save training curve plots")
    rpt.add_argument("--model", default=None, help="defaults to the latest model")
    rpt.add_argument("--out", default=None, help="output PNG path")

    c = sub.add_parser("clean", help="clear the workspace")
    c.add_argument("--only", default=None, help="raw,bundles,center,datasets,models,deploy,logs")

    s = sub.add_parser("serve", help="start the web view")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--play", action="store_true", help="start virtual playback on launch")
    return p


HANDLERS = {
    "info": cmd_info, "machines": cmd_machines, "acquire": cmd_acquire, "compress": cmd_compress,
    "transfer": cmd_transfer, "dataset": cmd_dataset, "train": cmd_train,
    "dagger": cmd_dagger, "validate": cmd_validate,
    "deploy": cmd_deploy, "rollback": cmd_rollback,
    "autorun": cmd_autorun, "pipeline": cmd_pipeline, "report": cmd_report,
    "clean": cmd_clean,
    "serve": cmd_serve,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config, args.set, machine=args.machine)
    store = Store(cfg.workspace())
    # fill defaults that the pipeline subcommand expects
    for attr, default in (("seconds", None), ("episodes", 2), ("epochs", None),
                          ("dataset", None), ("name", None), ("model", None),
                          ("force", False), ("reason", "manual"), ("only", None),
                          ("ablate_surface", False), ("beta", None), ("round", 1),
                          ("out", None)):
        if not hasattr(args, attr):
            setattr(args, attr, default)
    try:
        result = HANDLERS[args.cmd](cfg, store, args)
    except KeyboardInterrupt:
        print("\n  interrupted")
        return 130
    _emit(result, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
