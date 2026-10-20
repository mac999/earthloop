"""Record a trained model's autonomous run exactly as it appears in the web control screen.

Usage: python record.py <out.webm> <model_name> <seconds> [speed]
Set CHROME_PATH to use a specific Chromium binary; otherwise Playwright's default is used.
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

OUT = sys.argv[1]
MODEL = sys.argv[2]
SECS = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0
SPEED = sys.argv[4] if len(sys.argv) > 4 else "4"
PORT = int(os.environ.get("REC_PORT", "8901"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME_PATH = os.environ.get("CHROME_PATH") or None
SCRATCH = os.path.dirname(os.path.abspath(OUT))
VID_DIR = os.path.join(SCRATCH, "_vid")
os.makedirs(VID_DIR, exist_ok=True)

extra = []
for kv in [x for x in os.environ.get("REC_SET", "").split(",") if x]:
    extra += ["--set", kv]
srv = subprocess.Popen(
    [sys.executable, "-m", "earthloop.cli", *extra, "serve", "--port", str(PORT), "--host", "127.0.0.1"],
    cwd=ROOT, stdout=open(os.path.join(SCRATCH, "serve_rec.log"), "w"),
    stderr=subprocess.STDOUT, preexec_fn=os.setsid)
base = f"http://127.0.0.1:{PORT}"
for _ in range(90):
    try:
        urllib.request.urlopen(base + "/api/state", timeout=2).read()
        break
    except Exception:
        time.sleep(0.5)


def post(path, body=None):
    req = urllib.request.Request(
        base + path, data=json.dumps(body or {}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


try:
    post("/api/job", {"stage": "deploy", "params": {"model": MODEL, "force": True}})
    post("/api/mode", {"mode": "autorun"})
    post("/api/sim", {"action": "speed", "value": float(SPEED)})
    r = post("/api/control", {"mode": "autonomous"})
    print("control mode:", r.get("control", {}).get("mode"), "| active model:",
          (r.get("deploy") or {}).get("active"))
    post("/api/sim", {"action": "play"})

    with sync_playwright() as p:
        br = p.chromium.launch(
            executable_path=CHROME_PATH,
            args=["--no-sandbox", "--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        ctx = br.new_context(viewport={"width": 1600, "height": 900},
                             record_video_dir=VID_DIR,
                             record_video_size={"width": 1600, "height": 900})
        pg = ctx.new_page()
        pg.goto(base, wait_until="load", timeout=90000)
        pg.wait_for_timeout(2500)
        pg.wait_for_timeout(int(SECS * 1000))
        path = pg.video.path()
        ctx.close()
        br.close()
    os.replace(path, OUT)
    print("saved", OUT)
finally:
    try:
        post("/api/sim", {"action": "pause"})
    except Exception:
        pass
    os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
