"""Flask web view for the control-room screen.

Shares the same ``Engine`` as the CLI. The browser only polls for state;
all computation happens in the engine.
"""
from __future__ import annotations

import json

from flask import Flask, jsonify, render_template, request

from .. import machines
from ..engine import MODES, Engine
from ..i18n import table as i18n_table
from ..pipeline import dataset as ds_mod
from ..pipeline import deploy as deploy_mod
from ..pipeline import train as train_mod


def create_app(cfg) -> tuple[Flask, Engine]:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["JSON_AS_ASCII"] = False
    engine = Engine(cfg)
    app.extensions["engine"] = engine
    overrides = list(getattr(cfg, "overrides", []) or [])

    # ───────────────────────────────────────────────────────────── pages
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            ui=cfg.section("ui"),
            project=cfg.section("project"),
            bootstrap=json.dumps({
                "ui": cfg.section("ui"),
                "project": cfg.section("project"),
                "modes": list(MODES),
                "i18n": i18n_table(),
                "site": cfg.section("site"),
                "machine": engine.machine_info(),
                "edge": cfg.section("edge"),
            }, ensure_ascii=False),
        )

    # ─────────────────────────────────────────────────────────────── queries
    @app.get("/api/config")
    def api_config():
        cfg = engine.cfg
        return jsonify({
            "ui": cfg.section("ui"),
            "project": cfg.section("project"),
            "site": cfg.section("site"),
            "machine": cfg.section("machine") | engine.machine_info(),
            "plan_fields": engine.plan.fields(),
            "sensors_summary": {k: len(cfg.get(f"sensors.{k}", []) or [1])
                                for k in ("imu", "lidar", "gnss", "hydraulic")},
            "edge": cfg.section("edge"),
            "sync": cfg.section("sync"),
            "calibration": cfg.section("calibration"),
            "compression": cfg.section("compression"),
            "transfer": cfg.section("transfer"),
            "storage": cfg.section("storage"),
            "dataset": cfg.section("dataset"),
            "model": cfg.section("model"),
            "train": cfg.section("train"),
            "validate": cfg.section("validate"),
            "autorun": cfg.section("autorun"),
            "plan": engine.plan.to_dict(),
            "hash": cfg.hash(),
        })

    @app.get("/api/i18n")
    def api_i18n():
        return jsonify(i18n_table())

    @app.get("/api/machines")
    def api_machines():
        items = []
        for kind in machines.kinds():
            c = cfg if kind == engine.kit.kind else type(cfg).load(cfg.path, [], machine=kind)
            kit = machines.get(c)
            items.append({"kind": kind, "label": kit.label, "id": c.get("machine.id"),
                          "use_cases": kit.use_cases})
        return jsonify({"current": engine.machine_info(), "items": items})

    @app.post("/api/machine")
    def api_machine():
        kind = (request.get_json(silent=True) or {}).get("kind")
        if kind not in machines.kinds():
            return jsonify({"error": "unknown machine"}), 400
        if engine.job and engine.job.get("running"):
            return jsonify({"error": "A job is already running"}), 409
        engine.switch_machine(kind, overrides)
        return jsonify(engine.snapshot(include_terrain=True))

    @app.get("/api/state")
    def api_state():
        return jsonify(engine.snapshot(include_terrain=False))

    @app.get("/api/scene")
    def api_scene():
        return jsonify(engine.snapshot(include_terrain=True))

    @app.get("/api/channels")
    def api_channels():
        return jsonify(engine.channels())

    @app.get("/api/channel/<path:cid>")
    def api_channel(cid):
        idx = {c.id: c for c in engine.rig.channels}
        ch = idx.get(cid)
        if ch is None:
            return jsonify({"error": "unknown channel"}), 404
        v = engine.last_obs.get(cid)
        return jsonify({
            **ch.to_dict(),
            "value": (round(float(v), 5) if isinstance(v, (int, float)) else v),
            "history": engine.channel_history(cid),
        })

    @app.get("/api/logs")
    def api_logs():
        after = float(request.args.get("after", 0) or 0)
        return jsonify(engine.recent_logs(after))

    @app.get("/api/assets")
    def api_assets():
        return jsonify({
            "datasets": ds_mod.listing(engine.store),
            "models": train_mod.listing(engine.store),
            "deploy": deploy_mod.status(engine.store),
            "validations": [engine.store.read_json(f"models/{p.split('/')[-1]}", {})
                            for p in engine.store.list("models", ".validate.json")],
            "counts": {
                "raw": len(engine.store.list("raw", ".npz")),
                "bundles": len(engine.store.list("bundles", ".cpb")),
                "center": len(engine.store.list("center", ".cpb")),
            },
        })

    @app.get("/api/strategies")
    def api_strategies():
        from ..pipeline import strategy as strat
        return jsonify({"current": strat.current(engine.cfg),
                        "items": strat.listing(engine.cfg, engine.store)})

    @app.post("/api/strategy")
    def api_strategy():
        from ..pipeline import strategy as strat
        key = (request.get_json(silent=True) or {}).get("key")
        if key not in strat.presets(engine.cfg):
            return jsonify({"error": "unknown strategy"}), 400
        engine.cfg.set("train.strategy", key)
        engine.log("info", "train", f"Learning strategy selected: {strat.presets(engine.cfg)[key].get('label', key)}")
        return jsonify({"current": key, "items": strat.listing(engine.cfg, engine.store)})

    @app.get("/api/job")
    def api_job():
        return jsonify(engine.job or {})

    # ─────────────────────────────────────────────────────────────── actions
    @app.post("/api/sim")
    def api_sim():
        body = request.get_json(silent=True) or {}
        action = body.get("action")
        if action == "play":
            engine.start()
        elif action == "pause":
            engine.pause()
        elif action == "reset":
            was = engine.playing
            engine.pause()
            engine.reset(hard=True)
            if was:
                engine.start()
        elif action == "speed":
            engine.speed = float(max(0.1, min(8.0, float(body.get("value", 1.0)))))
            engine.log("info", "sim", f"Playback speed {engine.speed:g}×")
        else:
            return jsonify({"error": "unknown action"}), 400
        return jsonify(engine.snapshot())

    @app.post("/api/mode")
    def api_mode():
        body = request.get_json(silent=True) or {}
        try:
            engine.set_mode(body.get("mode"))
        except ValueError:
            return jsonify({"error": "unknown mode"}), 400
        return jsonify(engine.snapshot())

    @app.post("/api/plan")
    def api_plan():
        body = request.get_json(silent=True) or {}
        allowed = [f["key"] for f in engine.plan.fields()] + ["passes"]
        kw = {k: body[k] for k in allowed if k in body and body[k] is not None}
        task = body.get("task")
        if task and task != getattr(engine.plan, "task", None):
            engine.set_task(task)
        elif kw:
            engine.update_plan(**kw)
        return jsonify(engine.snapshot(include_terrain=True))

    @app.post("/api/safety")
    def api_safety():
        body = request.get_json(silent=True) or {}
        return jsonify(engine.set_safety(
            estop=body.get("estop"), deadman=body.get("deadman"), link=body.get("link")))

    @app.post("/api/control")
    def api_control():
        body = request.get_json(silent=True) or {}
        mode = body.get("mode")
        if mode not in ("manual", "autonomous"):
            return jsonify({"error": "mode must be manual|autonomous"}), 400
        if mode == "autonomous" and engine.policy is None and not engine._load_active_policy():
            return jsonify({"error": "no_active_model"}), 409
        engine.switch.request(mode, engine.sim_t)
        engine.log("info", "autorun", f"Control mode requested: {mode}")
        return jsonify(engine.snapshot())

    @app.post("/api/job")
    def api_job_post():
        body = request.get_json(silent=True) or {}
        stage = body.get("stage")
        if not stage:
            return jsonify({"error": "stage required"}), 400
        res = engine.run_job(stage, body.get("params") or {})
        code = 200 if res.get("ok") else 409
        return jsonify(res), code

    return app, engine
