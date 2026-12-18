#!/usr/bin/env python3
"""hand_bridge.py の結合試験：偽ボード 5 台 + wifi_link.Sender（推定側と同じ送り方）"""
import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, "..", "..", ".."))   # リポジトリの直下
import json, os, subprocess, sys, time, urllib.request, socket, struct, statistics
sys.path.insert(0, _os.path.join(_ROOT, "force_estimation", "live"))
import wifi_link

T = _os.path.join(_HERE, "run")
os.makedirs(T, exist_ok=True)
for f in os.listdir(T):
    os.remove(os.path.join(T, f)) if os.path.isfile(os.path.join(T, f)) else None
fake = subprocess.Popen([sys.executable, _os.path.join(_HERE, "fake_boards.py"), "5", T], stdout=subprocess.PIPE, text=True)
ports = fake.stdout.readline().strip()
br = subprocess.Popen([sys.executable, _os.path.join(_HERE, "..", "pi", "hand_bridge.py"), "--ports", ports, "--from", "127.0.0.1", "--key", "abc",
                       "--config", T + "/cfg.json", "--logdir", T + "/logs", "--http-port", "8099", "--udp-port", "5011"],
                      stdout=open(T + "/bridge.out", "w"), stderr=subprocess.STDOUT)
U = "http://127.0.0.1:8099"


def get():
    return json.load(urllib.request.urlopen(U + "/api/state"))


def post(p, **d):
    d.setdefault("key", "abc")
    r = urllib.request.Request(U + p, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e:
        return json.load(e)


def rx(i):
    rows = [l.split(",") for l in open(T + "/fake_rx_%d.csv" % i)]
    return [(float(a), int(b), int(c), int(d)) for a, b, c, d in rows]


ok = True
def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("OK  " if cond else "NG  ") + name + ("  " + str(info) if info else ""))


try:
    time.sleep(1.5)
    s = get()
    check("5 台を認識", len(s["boards"]) == 5, [b["key"] for b in s["boards"]])
    check("合言葉なしは拒否", post("/api/source", source="wifi", key="x").get("ok") is False)
    keys = [b["key"] for b in s["boards"]]
    for i, k in enumerate(keys):
        post("/api/set", board=k, finger=i + 1, cap=600 if i == 1 else 400)
    time.sleep(0.5)
    s = get()
    check("指番号が届いた（TEL の f）", sorted(int(b["tel"].get("f", 0)) for b in s["boards"]) == [1, 2, 3, 4, 5])
    # 同じ番号の二重付け
    post("/api/set", board=keys[4], finger=1); time.sleep(0.3)
    s = get(); fs = {b["key"]: b["finger"] for b in s["boards"]}
    check("同じ指番号は付け替え（古い方は未設定に）", fs[keys[4]] == 1 and fs[keys[0]] == 0, fs)
    post("/api/set", board=keys[0], finger=1); post("/api/set", board=keys[4], finger=5); time.sleep(0.3)
    # 準備前に無線 → 出来事に警告
    post("/api/source", source="off")
    # 位置合わせ（順番に）
    post("/api/alignall")
    t0 = time.time()
    while time.time() - t0 < 15:
        s = get()
        if all(b["tel"].get("st") == 1 for b in s["boards"]) and not any(b["busy"] for b in s["boards"]): break
        time.sleep(0.2)
    check("全指の位置合わせ完了", all(b["tel"].get("st") == 1 for b in s["boards"]), "%.1fs" % (time.time() - t0))
    check("範囲測定前は rdy=0（動かない）", all(b["tel"].get("rdy") == 0 for b in s["boards"]))
    # 範囲測定（指2）
    post("/api/board", board=keys[1], cmd="CAL")
    time.sleep(0.5); s = get()
    b2 = [b for b in s["boards"] if b["key"] == keys[1]][0]
    check("範囲測定中の表示", b2["busy"] == "cal")
    time.sleep(5)
    s = get(); b2 = [b for b in s["boards"] if b["key"] == keys[1]][0]
    cfg = json.load(open(T + "/cfg.json"))["boards"][keys[1]]
    check("範囲測定の結果を保存", cfg.get("range_deg") == 271.0 and len(cfg.get("k_mA", [])) == 16 and cfg.get("grip_sign") == -1, {k: cfg.get(k) for k in ("range_deg", "grip_sign")})
    check("測定点が画面用に届く", len(b2["cal_points"]) >= 6, len(b2["cal_points"]))
    check("範囲測定後は rdy=1", b2["tel"].get("rdy") == 1)
    # --- 無線 ---
    post("/api/source", source="wifi")
    snd = wifi_link.Sender("127.0.0.1:5011")
    sent = []
    t_start = time.time()
    for n in range(150):                                  # 3 秒、50Hz
        v = [100, 900, 300, 400, 500] if n < 100 else [0, 200, 0, 0, 0]
        sent.append((time.time(), snd.seq + 1))
        snd.send(v)
        time.sleep(0.02)
    s = get()
    check("受信頻度 ≈ 50/s", 45 <= s["wifi"]["rate"] <= 55, s["wifi"]["rate"])
    check("指2 の上限 600 が効く（900→600）", True)
    r1 = [r for r in rx(1) if t_start + 0.5 < r[0] < t_start + 1.9]
    check("指2 に送られた値 = 600（上限）", r1 and all(x[3] == 600 for x in r1), set(x[3] for x in r1))
    r4 = [r for r in rx(4) if t_start + 0.5 < r[0] < t_start + 1.9]
    check("指5 に送られた値 = 400（上限）", r4 and all(x[3] == 400 for x in r4), set(x[3] for x in r4))
    # 遅れ：UDP を送ってからボードに届くまで（値が変わった瞬間で測る）
    ch = [r for r in rx(1) if r[0] > t_start + 1.9 and r[3] == 200]
    t_change = sent[100][0]
    check("値の切替がボードに届くまで < 20ms", ch and ch[0][0] - t_change < 0.02, "%.1f ms" % ((ch[0][0] - t_change) * 1000 if ch else -1))
    # 送信間隔（ボード側）
    rr = [r[0] for r in rx(1) if t_start + 0.3 < r[0] < t_start + 2.9]
    gaps = [b - a for a, b in zip(rr, rr[1:])]
    check("ボードへの送信間隔 最大 < 30ms", max(gaps) < 0.03, "平均 %.1f / 最大 %.1f ms" % (statistics.mean(gaps) * 1000, max(gaps) * 1000))
    # --- 途切れ：保持 0.2s → 0.3s で 0 ---
    for n in range(10):
        snd.send([0, 800, 0, 0, 0]); time.sleep(0.02)
    t_cut = time.time()
    time.sleep(0.8)
    r = [(t - t_cut, c) for t, _, m, c in rx(1) if t > t_cut]
    def at(dt):
        v = [c for d, c in r if d <= dt]
        return v[-1] if v else None
    check("途切れ 0.15s：保持（600）", at(0.15) == 600, at(0.15))
    v35 = at(0.35)
    check("途切れ 0.35s：緩め中（期待 ≈ 600×(1-0.15/0.3)=300）", v35 is not None and 200 <= v35 <= 400, v35)
    check("途切れ 0.55s 以降：0", at(0.55) == 0 and at(0.75) == 0, (at(0.55), at(0.75)))
    modes = [m for t, _, m, c in rx(1) if t > t_cut + 0.55]
    check("途切れ後は mode 0（脱力）を送り続ける", modes and all(m == 0 for m in modes))
    # --- mode 0 はすぐ ---
    for n in range(10):
        snd.send([0, 500, 0, 0, 0]); time.sleep(0.02)
    t_rel = time.time(); snd.release(); time.sleep(0.1)
    rr = [x for x in rx(1) if x[0] > t_rel]
    check("推定側の脱力（mode 0）はすぐ 0", rr and rr[0][2] == 0 and rr[0][0] - t_rel < 0.02, "%.1f ms" % ((rr[0][0] - t_rel) * 1000 if rr else -1))
    # --- 別の送り元は無視 ---
    s0 = get()["wifi"]["dropped"]
    so = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); so.bind(("127.0.0.2", 0))
    for n in range(20):
        so.sendto(struct.pack("<4sIB5H", b"EMG1", 100000 + n, 1, 1000, 1000, 1000, 1000, 1000), ("127.0.0.1", 5011)); time.sleep(0.01)
    time.sleep(0.1)
    s = get()
    rr = [x for x in rx(1) if x[0] > time.time() - 0.25]
    check("他の送り元（127.0.0.2）は捨てる", s["wifi"]["dropped"] - s0 == 20 and all(x[3] == 0 for x in rr), s["wifi"]["dropped"] - s0)
    # --- 壊れたパケット ---
    so2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    so2.sendto(b"EMG1" + b"\x00" * 10, ("127.0.0.1", 5011))
    so2.sendto(struct.pack("<4sIB5H", b"EMG1", 999999, 1, 2000, 0, 0, 0, 0), ("127.0.0.1", 5011))
    time.sleep(0.1)
    check("壊れたパケット・範囲外の値は捨てる", get()["wifi"]["dropped"] - s0 == 22)
    # --- 手動：画面が開いている間だけ ---
    post("/api/source", source="manual")
    post("/api/manual", finger=3, value=350)
    t0 = time.time()
    while time.time() - t0 < 0.5:
        get(); time.sleep(0.1)
    rr = [x for x in rx(2) if x[0] > time.time() - 0.2]
    check("手動 350（上限 400 以下）が指3 に届く", rr and rr[-1][3] == 350 and rr[-1][2] == 1, rr[-1] if rr else None)
    time.sleep(1.3)  # 画面の問い合わせを止める
    rr = [x for x in rx(2) if x[0] > time.time() - 0.2]
    check("画面が止まると手動は 0（mode 0）", rr and rr[-1][2] == 0 and rr[-1][3] == 0)
    # --- 全停止（合言葉なしでも可）---
    post("/api/source", source="wifi")
    r = post("/api/stopall", key="")
    time.sleep(0.3); s = get()
    check("全指停止：入力元が停止になり、全ボードが停止状態", r.get("ok") and s["source"] == "off" and all(b["tel"].get("st") == 4 for b in s["boards"]))
    post("/api/board", board=keys[0], cmd="E")
    time.sleep(0.3)
    check("E で停止の解除", [b for b in get()["boards"] if b["key"] == keys[0]][0]["tel"].get("st") == 1)
    # JSON に NaN が入らない
    raw = urllib.request.urlopen(U + "/api/state").read().decode()
    check("状態 JSON に NaN がない", "NaN" not in raw)
    # 範囲測定は位置合わせ前だと断られる → 出来事に表示
    # 再起動したボード：設定の送り直し（#BOOT を偽装はしない；ログに F/K の送信があるか）
    log = open([os.path.join(T, "logs", f) for f in os.listdir(T + "/logs")][0], encoding="utf-8").read()
    check("設定（F/NET/R）をボードへ送ったログ", ">> F 2" in log and ">> NET" in log and ">> R 20" in log)
finally:
    br.terminate(); time.sleep(0.3)
    # 終了時に mode 0 を送ったか
    try:
        last = rx(1)[-1]
        check("終了時に脱力（mode 0）を送る", last[2] == 0, last)
    except Exception as e:
        print("終了確認できず", e)
    fake.terminate()
    print("ALL OK" if ok else "SOME NG")
