"""
pieeg16-acq（ws://<Pi>:1616）から筋電を受け取る小さな部品。record_calib.py と live_infer.py が使う。

  from p16ws import Stream
  st = Stream("ws://127.0.0.1:1616", batch=20)   # 別スレッドで受信を始める
  for blk in st.blocks():                        # 受け取ったまとまりごとに
      blk.t (k,) UNIX 秒 / blk.n (k,) 連番 / blk.flags (k,) / blk.uv (k,16) µV

バイナリのフレーム（README 7 章）：ヘッダ 16 バイト "P16B" u16 版 / u16 フレーム数 / u16 内容 / u16 ペア数 / u32 config_seq
  フレーム：t_unix_ns i64 / n u64 / flags u32 / 生 i32×16（26.6 形式。µV = 値 × q_scale_uv[ch]）
q_scale_uv は welcome・restart（・config_get / config_result）の config から覚える。

必要なもの: pip install websockets numpy（websockets 11 以上。同期 API を使う）
"""
import json, queue, struct, threading, time
from dataclasses import dataclass
import numpy as np

HDR = struct.Struct("<4sHHHHI")
BAD_FLAGS = 1 | 2 | 16 | 32 | 256          # 補完・チップ 2 なし・整定中・はみ出し（学習・推定に使わない）


@dataclass
class Block:
    t: np.ndarray        # (k,) UNIX 秒（DRDY の時刻）
    n: np.ndarray        # (k,) 連番（飛び＝欠落）
    flags: np.ndarray    # (k,)
    uv: np.ndarray       # (k, 16) µV（生）


def frame_dtype(content, npair):
    f = [("t", "<i8"), ("n", "<u8"), ("fl", "<u4")]
    if content & 1:
        f.append(("raw", "<i4", (16,)))
    if content & 2:
        f.append(("filt", "<f4", (16,)))
    if content & 4 and npair:
        f.append(("pairs", "<f4", (npair,)))
    return np.dtype(f)


class Decoder:
    def __init__(self):
        self.scales, self.last_cfg, self.welcome = {}, None, None
        self.warned = False

    def on_text(self, m):
        """JSON のメッセージ。config があれば係数を覚える。戻り値はそのままの dict"""
        cfg = m.get("config") or (m.get("config_result") or {}).get("config") or (m.get("config_get") or {}).get("config")
        if isinstance(cfg, dict) and "q_scale_uv" in cfg:
            self.scales[int(cfg.get("config_seq", 0))] = np.asarray(cfg["q_scale_uv"], np.float64)
            self.last_cfg = cfg
        if m.get("event") == "welcome":
            self.welcome = m
        return m

    def on_bin(self, b):
        magic, ver, nfr, content, npair, cseq = HDR.unpack_from(b)
        if magic != b"P16B":
            raise ValueError("P16B のフレームではありません")
        if not content & 1:
            raise ValueError("生の値（raw）を購読していません")
        a = np.frombuffer(b, frame_dtype(content, npair), count=nfr, offset=HDR.size)
        q = self.scales.get(cseq)
        if q is None:
            if not self.scales:
                return None                                # welcome の前（まずない）
            q = self.scales[max(self.scales)]
            if not self.warned:
                print(f"※ config_seq {cseq} の係数がないので最新の係数で換算します")
                self.warned = True
        return Block(t=a["t"] / 1e9, n=a["n"].astype(np.int64), flags=a["fl"].astype(np.int64),
                     uv=a["raw"].astype(np.float64) * q)


class Stream:
    """別スレッドで受信し、Block をキューに入れる。切れたら 1 秒後につなぎ直す。"""

    def __init__(self, url="ws://127.0.0.1:1616", batch=20, token=None, on_json=None):
        self.url, self.batch, self.token, self.on_json = url, batch, token, on_json
        self.q = queue.Queue(maxsize=5000)
        self.dec = Decoder()
        self.ws, self.alive, self.connected = None, True, threading.Event()
        self.stats, self.aux = {}, []
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        from websockets.sync.client import connect
        while self.alive:
            try:
                with connect(self.url, max_size=None, open_timeout=5) as ws:
                    self.ws = ws
                    if self.token:
                        ws.send(json.dumps({"cmd": "auth", "token": self.token}))
                    ws.send(json.dumps({"cmd": "subscribe", "format": "bin", "raw": True, "filt": False,
                                        "pairs": False, "batch": self.batch}))
                    self.connected.set()
                    for msg in ws:
                        if not self.alive:
                            break
                        if isinstance(msg, (bytes, bytearray)):
                            blk = self.dec.on_bin(msg)
                            if blk is not None:
                                try:
                                    self.q.put_nowait(blk)
                                except queue.Full:
                                    pass                 # 受け手が止まっている。n の飛びとして見える
                        else:
                            m = self.dec.on_text(json.loads(msg))
                            if "stats" in m:
                                self.stats = m["stats"]
                            if "aux" in m:
                                self.aux.append(m["aux"])
                            if m.get("event") == "shutdown":
                                print(f"※ サーバーが終了します: {m}")
                            if self.on_json:
                                self.on_json(m)
            except Exception as e:                      # つながらない・切れた
                self.connected.clear(); self.ws = None
                if self.alive:
                    print(f"※ {self.url} に接続できません（{type(e).__name__}: {e}）。1 秒後に再接続")
                    time.sleep(1.0)

    def send(self, obj):
        """コマンドを送る（marker / rec_start など）。つながっていなければ False"""
        try:
            self.ws.send(json.dumps(obj)); return True
        except Exception:
            return False

    def blocks(self, timeout=1.0):
        while self.alive:
            try:
                yield self.q.get(timeout=timeout)
            except queue.Empty:
                yield None                                  # データが来ない（呼ぶ側で安全側に倒す）

    @property
    def rate(self):
        w = self.dec.welcome or {}
        return (self.dec.last_cfg or {}).get("rate") or w.get("nominal_rate")

    def close(self):
        self.alive = False
        try:
            self.ws.close()
        except Exception:
            pass
