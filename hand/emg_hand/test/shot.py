import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))   # リポジトリの直下
import json, subprocess, sys, time, urllib.request
sys.path.insert(0, _os.path.join(_ROOT, "force_estimation", "live")); import wifi_link, threading
T=_os.path.join(_HERE, "run2"); import os; os.makedirs(T, exist_ok=True)
fake = subprocess.Popen([sys.executable, "fake_boards.py", "5", T], stdout=subprocess.PIPE, text=True)
ports = fake.stdout.readline().strip()
br = subprocess.Popen([sys.executable, "../pi/hand_bridge.py", "--ports", ports, "--from", "127.0.0.1", "--config", T+"/cfg.json", "--logdir", T+"/logs", "--http-port", "8098", "--udp-port", "5012"], stdout=open(T+"/b.out","w"), stderr=subprocess.STDOUT)
U="http://127.0.0.1:8098"
def post(p, **d):
    r = urllib.request.Request(U+p, data=json.dumps(d).encode(), headers={"Content-Type":"application/json"}); return json.load(urllib.request.urlopen(r))
time.sleep(1.5)
keys=[b["key"] for b in json.load(urllib.request.urlopen(U+"/api/state"))["boards"]]
for i,k in enumerate(keys[:4]): post("/api/set", board=k, finger=i+1, cap=500)
post("/api/alignall"); time.sleep(9)
post("/api/board", board=keys[1], cmd="CAL"); time.sleep(5)
post("/api/source", source="wifi")
snd = wifi_link.Sender("127.0.0.1:5012"); stop=False
def loop():
    n=0
    while not stop:
        snd.send([200, 450, 300, 700, 0]); time.sleep(0.02)
threading.Thread(target=loop, daemon=True).start()
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width":1280,"height":1500})
    errs=[]; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type=="error" else None)
    pg.goto(U); time.sleep(2.5)
    pg.screenshot(path=T+"/ui_wifi.png", full_page=True)
    pg.locator("details").nth(2).evaluate("e=>e.open=true")
    pg.set_viewport_size({"width":390,"height":900}); time.sleep(0.5)
    pg.screenshot(path=T+"/ui_mobile.png", full_page=False)
    print("errors:", errs)
    b.close()
stop=True; br.terminate(); fake.terminate()
