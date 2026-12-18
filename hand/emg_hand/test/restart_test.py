import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))   # リポジトリの直下
import json, subprocess, sys, time, urllib.request, os
T=_os.path.join(_HERE, "run")
fake = subprocess.Popen([sys.executable, "fake_boards.py", "5", T+"/r"] if os.makedirs(T+"/r", exist_ok=True) is None else [], stdout=subprocess.PIPE, text=True)
ports = fake.stdout.readline().strip()
br = subprocess.Popen([sys.executable, "../pi/hand_bridge.py", "--ports", ports, "--config", T+"/cfg.json", "--logdir", T+"/r", "--http-port", "8097", "--udp-port", "5013"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
time.sleep(1.5)
s = json.load(urllib.request.urlopen("http://127.0.0.1:8097/api/state"))
b = {x["key"]: x for x in s["boards"]}["1"]
print("finger", b["finger"], "tel f", b["tel"].get("f"), "rng", b["tel"].get("rng"), "ks", b["tel"].get("ks"))
log = open([os.path.join(T+"/r", f) for f in os.listdir(T+"/r") if f.endswith(".log")][0], encoding="utf-8").read()
print("K pushed:", "[指2]" in log and ">> K 100,120" in log, " RNG:", ">> RNG 271.0" in log, " G:", ">> G -1" in log)
br.terminate(); fake.terminate()
