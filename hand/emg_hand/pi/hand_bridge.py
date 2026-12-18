#!/usr/bin/env python3
"""
hand_bridge.py — 【モーター側ラズパイ】推定側（live_infer.py --send）から Wi-Fi で指令を受け取り、
5 台の B-G431B-ESC1（BG431_EmgHand）へ送る。ブラウザ画面で準備（位置合わせ・範囲測定）と状態確認ができる。

  推定側 Pi5：live_infer.py --send <このPiのIP>:5010  ──Wi-Fi(UDP)──▶  このPi3：hand_bridge.py ──USB──▶ 5 台のボード

使い方
  python3 hand_bridge.py --from <推定側PiのIP>          # 画面：http://<このPiのIP>:8080
オプション
  --from IP/ホスト名   この送り元からの指令だけ受け取る（推奨。同じアクセスポイントの他の機器を無視）
  --udp-port 5010      指令を受け取る UDP ポート
  --http-port 8080     画面のポート
  --key 文字列         画面から操作するときに必要な合言葉（同じネットワークの他人に操作させない）
  --config hand_config.json   ボードの USB 固有番号ごとの設定（指の番号・向き・範囲・ばね補償・上限）

動き（安全）
  ・入力元は「停止」で起動する。画面で「無線に従う」を押すまで、ボードには脱力（mode 0）を送り続ける
  ・指令を受け取ったらすぐボードへ転送。来ない間も 50Hz で送り続ける（ボードは 100ms 届かないと自分で保持→脱力）
  ・途切れ：最後の指令を 0.2 秒保ち、0.3 秒かけて 0 へ。推定側の mode 0（脱力）はすぐ 0
  ・指ごとの上限（0〜1000）を掛けてから送る。位置合わせ・範囲測定の間は自動で「停止」にする
  ・画面の手動操作は、画面が開いている間だけ有効（閉じると 0 へ）
"""
import argparse, collections, datetime, glob, json, os, re, socket, struct, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    raise SystemExit("pyserial がありません: sudo apt install python3-serial")

HERE = os.path.dirname(os.path.abspath(__file__))
BAUD = 115200
ST_VID, ST_PID = 0x0483, 0x374B
FINGER_NAMES = {1: "親指", 2: "人差し指", 3: "中指", 4: "薬指", 5: "小指"}
HOLD_S, FADE_S = 0.2, 0.3          # 途切れたとき：保つ時間・緩める時間
SEND_HZ = 50
UI_ALIVE_S = 1.0

# ---- 無線パケット（wifi_link.py と同じ 19 バイト）----
PKT = struct.Struct("<4sIB5H")
MAGIC = b"EMG1"


# ---- ボードへのフレーム（stm32_link.py と同じ 14 バイト）----
def crc8(data, poly=0x07):
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ poly) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


def encode_frame(seq, mode, cmd):
    v = [int(max(0, min(1000, round(x)))) for x in cmd]
    body = struct.pack("<BB5h", seq & 0xFF, mode, *v)
    return bytes([0xAA]) + body + bytes([crc8(body)])


KV_RE = re.compile(r'([A-Za-z_]\w*)=(\S+)')


def parse_kv(text):
    out = {}
    for k, v in KV_RE.findall(text):
        try:
            f = float(v)
            out[k] = None if f != f or f in (float("inf"), float("-inf")) else f   # nan は JSON にできないので None
        except ValueError:
            out[k] = v
    return out


def now_str():
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]


# ================================ 設定ファイル ================================
class Config:
    DEFAULT_CAP = 400
    DEFAULT_NET = 0.4

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.data = {"boards": {}}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        self.data.setdefault("boards", {})

    def board(self, key):
        with self.lock:
            return dict(self.data["boards"].get(key, {}))

    def update(self, key, **kw):
        with self.lock:
            b = self.data["boards"].setdefault(key, {})
            b.update({k: v for k, v in kw.items() if v is not None})
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)          # 書き込み中に電源が切れても壊れにくい
            return dict(b)

    def cap_of(self, key):
        return int(self.board(key).get("cap", self.DEFAULT_CAP))


# ================================ ボード ================================
class Board:
    def __init__(self, hub, port, key):
        self.hub, self.port, self.key = hub, port, key
        self.ser = None
        self.connected = False
        self.lock = threading.Lock()
        self.log = collections.deque(maxlen=200)
        self.tel, self.tel_time = {}, 0.0
        self.fw = ""
        self._busy, self.busy_since = None, 0.0   # "align" / "cal" 実行中
        self.last_event = ""
        self.cal_points = collections.deque(maxlen=400)

    BUSY_TIMEOUT = {"align": 30.0, "cal": 180.0}

    @property
    def busy(self):                     # 返事が来ないまま固まらないよう、時間切れで解除
        if self._busy and time.time() - self.busy_since > self.BUSY_TIMEOUT.get(self._busy, 30.0):
            self._log("!! %s の結果が届かないので待つのをやめました" % self._busy)
            self._busy = None
        return self._busy

    @busy.setter
    def busy(self, v):
        self._busy = v
        self.busy_since = time.time()

    def open(self):
        self.ser = serial.Serial(self.port, BAUD, timeout=0.1, write_timeout=0.05)
        self.connected = True
        threading.Thread(target=self._reader, daemon=True).start()
        self.send_line("ID")

    def close(self):
        self.connected = False
        try:
            self.ser.close()
        except Exception:
            pass

    def write(self, data):
        if not self.connected:
            return False
        try:
            with self.lock:
                self.ser.write(data)
            return True
        except serial.SerialTimeoutException:
            return False                       # 詰まった：ボードの見張りが保持→脱力する
        except Exception as e:
            self._log("!! 送信失敗（USB が抜けた？）: %s" % e)
            self.close()
            return False

    def send_line(self, s):
        self._log(">> " + s)
        return self.write((s + "\n").encode("ascii"))

    # ---- 設定を送る（モーターは動かない）----
    def push_config(self):
        c = self.hub.config.board(self.key)
        f = int(c.get("finger", 0))
        self.send_line("F %d" % f)
        if c.get("grip_sign"):
            self.send_line("G %d" % int(c["grip_sign"]))
        if c.get("range_deg"):
            self.send_line("RNG %.1f" % float(c["range_deg"]))
        if c.get("k_mA") and len(c["k_mA"]) == 16:
            self.send_line("K " + ",".join(str(int(round(v))) for v in c["k_mA"]))
        self.send_line("NET %.3f" % float(c.get("net_A", Config.DEFAULT_NET)))
        self.send_line("R 20")

    # ---- 受信 ----
    def _reader(self):
        buf = b""
        while self.connected:
            try:
                chunk = self.ser.read(512)
            except Exception as e:
                self._log("!! 受信エラー（USB が抜けた？）: %s" % e)
                self.close()
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line.decode("utf-8", "replace").strip("\r "))

    def _log(self, s):
        line = "%s %s" % (now_str(), s)
        self.log.append(line)
        self.hub.write_log("[%s] %s" % (self.label(), line))

    def label(self):
        f = self.finger()
        return ("指%d" % f) if f else ("未設定 %s" % self.key[-6:])

    def finger(self):
        return int(self.hub.config.board(self.key).get("finger", 0))

    def _handle(self, line):
        if not line:
            return
        if line.startswith("#TEL"):
            self.tel = parse_kv(line[4:])
            self.tel_time = time.time()
            return
        if line.startswith("#CALPT"):
            kv = parse_kv(line)
            self.cal_points.append((kv.get("dir", ""), kv.get("x", 0.0), kv.get("i", 0.0)))
            return
        self._log(line)
        if line.startswith("#BOOT"):
            m = re.search(r"#BOOT (\S+)", line)
            self.fw = m.group(1) if m else ""
            self.busy = None
            self.hub.pushed[self.key] = True
            self.push_config()                   # 再起動したら設定を送り直す（位置合わせはやり直し）
        elif line.startswith("#ID"):
            m = re.search(r"fw=(\S+)", line)
            if m:
                self.fw = m.group(1)
            if not self.hub.pushed.get(self.key):
                self.hub.pushed[self.key] = True
                self.push_config()
        elif line.startswith("#ALIGN"):
            self.busy = None
            self.last_event = line
        elif line.startswith("#CALSTART"):
            self.busy = "cal"
            self.cal_points.clear()
            self.last_event = line
        elif line.startswith("#CAL "):
            self.busy = None
            self.last_event = line
            kv = parse_kv(line)
            if kv.get("ok") == 1.0:
                ks = [float(x) for x in str(kv.get("K", "")).split(",") if x]
                self.hub.config.update(self.key, grip_sign=int(kv["sign"]), range_deg=float(kv["range_deg"]),
                                       k_mA=ks, cal_time=datetime.datetime.now().isoformat(timespec="seconds"),
                                       fric_A=kv.get("fric_A"))
                self._log("範囲測定の結果を設定ファイルに保存しました")
        elif line.startswith(("#STOP", "#ERR", "#CLEAR")):
            self.last_event = line

    def snapshot(self):
        c = self.hub.config.board(self.key)
        age = (time.time() - self.tel_time) if self.tel_time else None
        return {"key": self.key, "port": self.port, "fw": self.fw, "connected": self.connected,
                "finger": int(c.get("finger", 0)), "cap": int(c.get("cap", Config.DEFAULT_CAP)),
                "net_A": float(c.get("net_A", Config.DEFAULT_NET)), "range_deg": c.get("range_deg"),
                "cal_time": c.get("cal_time"), "grip_sign": c.get("grip_sign"),
                "tel": self.tel, "tel_age": age, "busy": self.busy, "last_event": self.last_event,
                "log": list(self.log)[-10:], "cal_points": list(self.cal_points)[-200:]}


# ================================ 無線の受信 ================================
class Receiver(threading.Thread):
    """wifi_link.Receiver と同じ受け取り方。届いたらすぐ hub.on_packet() を呼ぶ"""

    def __init__(self, hub, port, allow):
        super().__init__(daemon=True)
        self.hub, self.allow_name = hub, allow
        self.allow_ip = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.port = port
        self.lock = threading.Lock()
        self.cmd, self.mode, self.t_last, self.last_seq, self.src = [0] * 5, 0, 0.0, None, None
        self.rx = self.lost = self.dropped = 0
        if allow:
            threading.Thread(target=self._resolve_loop, daemon=True).start()

    def _resolve_loop(self):                    # ホスト名でも指定できるように 10 秒ごとに引き直す
        while True:
            try:
                self.allow_ip = socket.gethostbyname(self.allow_name)
            except OSError:
                pass
            time.sleep(10)

    def run(self):
        while True:
            data, addr = self.sock.recvfrom(64)
            if self.allow_name and addr[0] != (self.allow_ip or self.allow_name):
                self.dropped += 1; continue
            if len(data) != PKT.size:
                self.dropped += 1; continue
            magic, seq, mode, *v = PKT.unpack(data)
            if magic != MAGIC or mode not in (0, 1) or max(v) > 1000:
                self.dropped += 1; continue
            with self.lock:
                fresh = time.monotonic() - self.t_last > 0.5
                if self.last_seq is not None and not fresh:
                    d = (seq - self.last_seq) & 0xFFFFFFFF
                    if d == 0 or d > 0x7FFFFFFF:
                        self.dropped += 1; continue
                    if d < 1000:
                        self.lost += d - 1
                self.last_seq, self.src = seq, addr[0]
                self.cmd, self.mode, self.t_last = list(v), mode, time.monotonic()
                self.rx += 1
            self.hub.on_packet()

    def get(self):
        with self.lock:
            age = time.monotonic() - self.t_last if self.t_last else float("inf")
            return list(self.cmd), self.mode, age


# ================================ 全体 ================================
class Hub:
    def __init__(self, a):
        self.config = Config(a.config)
        self.boards = {}               # key -> Board
        self.pushed = {}
        self.source = "off"            # off / wifi / manual
        self.manual = [0] * 5
        self.last_ui = 0.0
        self.out, self.out_mode = [0.0] * 5, 0
        self.seq = 0
        self.send_lock = threading.Lock()
        self.last_send = 0.0
        self.logdir = a.logdir
        os.makedirs(self.logdir, exist_ok=True)
        self.rx = Receiver(self, a.udp_port, a.allow)
        self.rx_rate, self._rx0, self._rxt = 0.0, 0, time.monotonic()
        self.events = collections.deque(maxlen=50)

    # ---- ポート検出 ----
    def scan(self):
        for p in list_ports.comports():
            if not ((p.vid == ST_VID and p.pid == ST_PID) or (p.vid is None and "ttyACM" in p.device)):
                continue
            key = p.serial_number or os.path.basename(p.device)
            b = self.boards.get(key)
            if b and b.connected:
                continue
            nb = Board(self, p.device, key)
            try:
                nb.open()
                self.boards[key] = nb
                self.pushed[key] = False
                self.event("ボードを検出: %s（%s）" % (p.device, key))
            except Exception as e:
                self.event("ポートを開けません %s: %s" % (p.device, e))

    def add_fixed_ports(self, ports):
        for dev in ports:
            key = os.path.basename(dev)
            nb = Board(self, dev, key)
            nb.open()
            self.boards[key] = nb
            self.pushed[key] = False

    def scan_loop(self, fixed):
        while True:
            if not fixed:
                self.scan()
            time.sleep(3)

    # ---- 指令の計算と送信 ----
    def caps(self):
        """指ごとの上限（指の番号はボードの設定から。ボードのない指は 0）"""
        caps = [0] * 5
        for b in self.boards.values():
            f = b.finger()
            if 1 <= f <= 5:
                caps[f - 1] = max(caps[f - 1], self.config.cap_of(b.key))
        return caps

    def compute(self):
        k, vals, m = 1.0, [0.0] * 5, 0
        if self.source == "wifi":
            cmd, mode, age = self.rx.get()
            if mode == 1 and age <= HOLD_S + FADE_S:
                vals, m = [float(x) for x in cmd], 1
                if age > HOLD_S:
                    k = 1.0 - (age - HOLD_S) / FADE_S          # 保持の後、0.3 秒かけて直線で 0 へ
        elif self.source == "manual" and time.time() - self.last_ui < UI_ALIVE_S:
            vals, m = [float(x) for x in self.manual], 1
        # 上限を掛けてから緩める（実際に送っていた値から直線で下がる）
        vals = [min(v, c) * k for v, c in zip(vals, self.caps())]
        return vals, m

    def send_now(self):
        with self.send_lock:
            vals, m = self.compute()
            self.out, self.out_mode = vals, m
            frame = encode_frame(self.seq, m, vals)
            self.seq = (self.seq + 1) & 0xFF
            for b in list(self.boards.values()):
                if b.connected and not b.busy:
                    b.write(frame)
            self.last_send = time.monotonic()

    def on_packet(self):
        if self.source == "wifi":
            self.send_now()                     # 届いたらすぐ送る（遅れを足さない）

    def send_loop(self):
        period = 1.0 / SEND_HZ
        nxt = time.monotonic()
        while True:
            nxt += period
            if time.monotonic() - self.last_send > period * 0.75:
                self.send_now()
            now = time.monotonic()
            if now - self._rxt >= 1.0:
                self.rx_rate = (self.rx.rx - self._rx0) / (now - self._rxt)
                self._rx0, self._rxt = self.rx.rx, now
            time.sleep(max(0.0, nxt - time.monotonic()))

    # ---- 操作 ----
    def set_source(self, s):
        if s not in ("off", "wifi", "manual"):
            return {"ok": False, "error": "入力元が不正です"}
        if s != "off":
            bad = [b.label() for b in self.boards.values() if b.connected and not (b.tel.get("rdy") == 1)]
            if bad:
                self.event("準備ができていない指: %s（その指は動きません）" % ", ".join(bad))
        self.source = s
        self.manual = [0] * 5
        self.event("入力元: %s" % {"off": "停止", "wifi": "無線（推定）", "manual": "画面（手動）"}[s])
        return {"ok": True}

    def by_key(self, key):
        b = self.boards.get(key)
        return b if b and b.connected else None

    def board_cmd(self, key, cmd):
        b = self.by_key(key)
        if not b:
            return {"ok": False, "error": "ボードがつながっていません"}
        if cmd in ("A", "AF", "CAL"):
            if self.source != "off":
                self.set_source("off")
                time.sleep(0.1)
            if cmd == "CAL" and not (b.tel.get("st") in (1.0,) or b.tel.get("rdy") == 1):
                pass                              # ボード側でも確認する（位置合わせ前なら断られる）
            b.busy = "cal" if cmd == "CAL" else "align"
            b.send_line(cmd)
            return {"ok": True}
        if cmd in ("X", "E", "S", "ID"):
            b.send_line(cmd)
            return {"ok": True}
        return {"ok": False, "error": "使えないコマンドです"}

    def align_all(self):
        if self.source != "off":
            self.set_source("off")
        def worker():
            for b in sorted([b for b in self.boards.values() if b.connected], key=lambda b: b.finger() or 9):
                b.busy = "align"
                b.send_line("A")
                t0 = time.time()
                while b.busy and b.connected and time.time() - t0 < 20:
                    time.sleep(0.05)
                b.busy = None
        threading.Thread(target=worker, daemon=True).start()
        return {"ok": True}

    def stop_all(self):
        self.source = "off"
        self.manual = [0] * 5
        self.send_now()
        for b in self.boards.values():
            if b.connected:
                b.send_line("X")
        self.event("全指 停止")
        return {"ok": True}

    def set_board(self, key, finger=None, cap=None, net_A=None):
        b = self.boards.get(key)
        if finger is not None:
            finger = int(finger)
            if not 0 <= finger <= 5:
                return {"ok": False, "error": "指の番号は 1〜5"}
            for other in self.boards.values():          # 同じ指の番号を二重に付けない
                if other.key != key and finger and other.finger() == finger:
                    self.config.update(other.key, finger=0)
                    if other.connected:
                        other.send_line("F 0")
        if cap is not None:
            cap = int(max(0, min(1000, int(cap))))
        if net_A is not None:
            net_A = float(max(0.0, min(0.8, float(net_A))))
        self.config.update(key, finger=finger, cap=cap, net_A=net_A)
        if b and b.connected:
            b.push_config()
        return {"ok": True}

    def set_manual(self, finger, value):
        if self.source != "manual":
            return {"ok": False, "error": "入力元を「画面（手動）」にしてください"}
        f = int(finger)
        if not 1 <= f <= 5:
            return {"ok": False, "error": "指の番号は 1〜5"}
        self.manual[f - 1] = int(max(0, min(1000, int(value))))
        return {"ok": True}

    # ---- ログ・状態 ----
    def event(self, s):
        line = "%s %s" % (now_str(), s)
        self.events.append(line)
        self.write_log(line)
        print(line, flush=True)

    def write_log(self, line):
        try:
            with open(os.path.join(self.logdir, "hand_%s.log" % datetime.date.today().strftime("%Y%m%d")), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def state(self):
        cmd, mode, age = self.rx.get()
        boards = [b.snapshot() for b in self.boards.values()]
        boards.sort(key=lambda x: (x["finger"] == 0, x["finger"], x["key"]))
        return {"source": self.source, "boards": boards,
                "wifi": {"port": self.rx.port, "allow": self.rx.allow_name, "allow_ip": self.rx.allow_ip, "src": self.rx.src,
                         "rate": round(self.rx_rate, 1), "lost": self.rx.lost, "dropped": self.rx.dropped,
                         "age_ms": None if age == float("inf") else round(age * 1000), "mode": mode, "cmd": cmd},
                "out": [round(v) for v in self.out], "out_mode": self.out_mode, "manual": self.manual,
                "events": list(self.events)[-12:], "names": FINGER_NAMES}


HUB = None
KEY = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "hand_bridge.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            HUB.last_ui = time.time()
            self._json(HUB.state())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            d = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return self._json({"ok": False, "error": "JSONが不正です"}, 400)
        if self.path != "/api/stopall" and KEY and d.get("key") != KEY:   # 全停止だけは合言葉なしでも受け付ける
            return self._json({"ok": False, "error": "合言葉が違います（画面右上に入力）"}, 403)
        p = self.path
        if p == "/api/source":
            self._json(HUB.set_source(d.get("source")))
        elif p == "/api/stopall":
            self._json(HUB.stop_all())
        elif p == "/api/alignall":
            self._json(HUB.align_all())
        elif p == "/api/board":
            self._json(HUB.board_cmd(d.get("board"), str(d.get("cmd", "")).upper()))
        elif p == "/api/set":
            self._json(HUB.set_board(d.get("board"), d.get("finger"), d.get("cap"), d.get("net_A")))
        elif p == "/api/manual":
            self._json(HUB.set_manual(d.get("finger", 0), d.get("value", 0)))
        elif p == "/api/rescan":
            HUB.scan(); self._json({"ok": True})
        else:
            self._json({"error": "not found"}, 404)


def main():
    global HUB, KEY
    ap = argparse.ArgumentParser(description="筋電義手 モーター側ラズパイ")
    ap.add_argument("--from", dest="allow", help="推定側ラズパイの IP またはホスト名（この送り元だけ受け取る）")
    ap.add_argument("--udp-port", type=int, default=5010)
    ap.add_argument("--http-port", type=int, default=8080)
    ap.add_argument("--http-host", default="0.0.0.0")
    ap.add_argument("--key", help="画面から操作するときの合言葉")
    ap.add_argument("--config", default=os.path.join(HERE, "hand_config.json"))
    ap.add_argument("--logdir", default=os.path.join(HERE, "logs"))
    ap.add_argument("--ports", default="", help="自動検出せずにポートを指定（カンマ区切り。試験用）")
    a = ap.parse_args()
    KEY = a.key
    HUB = Hub(a)
    fixed = [p for p in a.ports.split(",") if p]
    if fixed:
        HUB.add_fixed_ports(fixed)
    else:
        HUB.scan()
    HUB.rx.start()
    threading.Thread(target=HUB.scan_loop, args=(bool(fixed),), daemon=True).start()
    threading.Thread(target=HUB.send_loop, daemon=True).start()
    if not a.allow:
        HUB.event("注意: --from がないので、どの送り元の指令も受け取ります（同じアクセスポイントの他の機器にも注意）")
    srv = ThreadingHTTPServer((a.http_host, a.http_port), Handler)
    HUB.event("起動: 画面 http://<このPiのIP>:%d ／ 指令 UDP %d ／ 入力元は「停止」" % (a.http_port, a.udp_port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        HUB.source = "off"
        for _ in range(3):
            HUB.send_now(); time.sleep(0.02)
        for b in HUB.boards.values():
            b.close()


if __name__ == "__main__":
    main()
