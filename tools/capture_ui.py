"""Capture key screens step by step: data capture -> learning strategy -> training -> model loading -> autorun.

Usage: python capture_ui.py <out_dir>
Set CHROME_PATH to use a specific Chromium binary; otherwise Playwright's default is used.
"""
import json, os, signal, subprocess, sys, time, urllib.request
from playwright.sync_api import sync_playwright

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
PORT = 8913
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME_PATH = os.environ.get("CHROME_PATH") or None
extra = []
for kv in [x for x in os.environ.get("REC_SET", "").split(",") if x]:
    extra += ["--set", kv]
srv = subprocess.Popen([sys.executable, "-m", "earthloop.cli", *extra, "serve", "--port", str(PORT),
                        "--host", "127.0.0.1"], cwd=ROOT,
                       stdout=open(os.path.join(OUT, "serve.log"), "w"),
                       stderr=subprocess.STDOUT, preexec_fn=os.setsid)
base = f"http://127.0.0.1:{PORT}"
for _ in range(90):
    try:
        urllib.request.urlopen(base + "/api/state", timeout=2).read(); break
    except Exception:
        time.sleep(0.5)


def post(path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        return json.loads(urllib.request.urlopen(req, timeout=120).read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b"{}")


def get(path):
    return json.loads(urllib.request.urlopen(base + path, timeout=30).read())


def wait_job(pred=None, limit=1800):
    t0 = time.time()
    while time.time() - t0 < limit:
        j = get("/api/job")
        if pred and pred(j):
            return j
        if not j.get("running"):
            return j
        time.sleep(2)
    return get("/api/job")


try:
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=CHROME_PATH,
                               args=["--no-sandbox", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        pg = br.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.25)
        pg.goto(base, wait_until="load", timeout=90000)
        pg.wait_for_timeout(3000)

        def shot(name, ms=2500):
            pg.wait_for_timeout(ms)
            pg.screenshot(path=os.path.join(OUT, name))
            print("saved", name, flush=True)

        # 1) Data capture: the teacher (rule-based operator) digs and loads while sensors and labels are recorded
        post("/api/mode", {"mode": "monitor"})
        post("/api/control", {"mode": "manual"})
        post("/api/sim", {"action": "speed", "value": 4})
        post("/api/sim", {"action": "play"})
        post("/api/job", {"stage": "acquire", "params": {"episodes": 1, "seconds": 40}})
        pg.wait_for_timeout(30000)
        shot("1_data_capture.png")
        wait_job()

        # 2) Learning strategy selection
        post("/api/mode", {"mode": "train"})
        post("/api/strategy", {"key": "div_finetune"})
        pg.reload(wait_until="load"); pg.wait_for_timeout(4000)
        shot("2_learning_strategy.png")

        # 3) Training with the default strategy (scenario-diverse fine-tune), a short 12 epochs
        post("/api/job", {"stage": "train", "params": {"epochs": 12, "strategy": "div_finetune"}})
        wait_job(lambda j: len(j.get("history") or []) >= 6)
        shot("3_training.png", 1500)
        j = wait_job()
        shot("3b_training_done.png")
        print("train result:", (j.get("result") or {}).get("name"), j.get("error"))

        # 4) Model loading: send the default model sp_ft to the field package and load it
        post("/api/mode", {"mode": "deploy"})
        post("/api/job", {"stage": "deploy", "params": {"model": "sp_ft", "force": True}})
        wait_job()
        shot("4_model_loading.png", 4000)

        # 5) Simulation: autonomous operation
        post("/api/sim", {"action": "reset"})
        post("/api/mode", {"mode": "autorun"})
        post("/api/control", {"mode": "autonomous"})
        post("/api/sim", {"action": "play"})
        pg.wait_for_timeout(45000)
        shot("5_autorun_dig.png")
        pg.wait_for_timeout(45000)
        shot("5b_autorun_loading.png")
        br.close()
finally:
    try:
        post("/api/sim", {"action": "pause"})
    except Exception:
        pass
    os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
