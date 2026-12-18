"""
指 5 本の指令（0〜1000）を Wi-Fi（UDP）で送る・受け取る部品。

  推定側 Pi：live_infer.py --send <モーター側の IP>:5010   （中で Sender を使う）
  モーター側 Pi：motor_bridge.py（中で Receiver を使う）。自分のプログラムで受けるなら Receiver だけ使えばよい

パケット（19 バイト、20 ms ごと）
  [0:4]   b"EMG1"         印
  [4:8]   uint32          通し番号（1 ずつ増える。抜けると取りこぼし、古いものは捨てる）
  [8]     uint8           mode 0 = 脱力 / 1 = 指令に従う
  [9:19]  uint16 × 5      指 1〜5（1 = 親指 … 5 = 小指）の指令 0〜1000（STM32 に送る値と同じ）
  すべてリトルエンディアン

単体での確認（2 台で。モーターはつながない）
  受け取る側：python3 wifi_link.py recv                  # 受け取った値を表示
  送る側　　：python3 wifi_link.py send 10.42.0.1:5010   # 0〜500 をゆっくり上下させて送る

自分のプログラムで受け取る例
  from wifi_link import Receiver
  rx = Receiver(5010, allow="10.42.0.10"); rx.start()
  cmd, mode, age = rx.get()        # cmd = [0〜1000 ×5]、age = 最後に受け取ってからの秒数
  if age > 0.1 or mode == 0: ...   # 途切れた・脱力 → 指を開く
"""
import socket, struct, sys, threading, time

PKT = struct.Struct("<4sIB5H")
MAGIC = b"EMG1"
PORT = 5010


def clip1000(x):
    return int(max(0, min(1000, round(float(x)))))


class Sender:
    """0〜1000 ×5 を UDP で送る（送れなくても例外は出さない：向こうがタイムアウトで脱力する）"""

    def __init__(self, dest):
        host, port = dest.rsplit(":", 1) if ":" in dest else (dest, PORT)
        self.dest = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self.errors = 0

    def send(self, cmd, mode=1):
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        try:
            self.sock.sendto(PKT.pack(MAGIC, self.seq, mode, *[clip1000(x) for x in cmd]), self.dest)
        except OSError:
            self.errors += 1

    def release(self):
        self.send([0] * 5, mode=0)

    def close(self):
        for _ in range(3):
            self.release(); time.sleep(0.02)
        self.sock.close()


class Receiver(threading.Thread):
    """裏で受け取り続け、get() でいちばん新しい値を返す"""

    def __init__(self, port=PORT, allow=None):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.allow = allow
        self.lock = threading.Lock()
        self.cmd, self.mode, self.t_last, self.last_seq, self.src = [0] * 5, 0, 0.0, None, None
        self.rx = self.lost = self.dropped = 0

    def run(self):
        while True:
            data, addr = self.sock.recvfrom(64)
            if len(data) != PKT.size or (self.allow and addr[0] != self.allow):
                self.dropped += 1; continue
            magic, seq, mode, *v = PKT.unpack(data)
            if magic != MAGIC or mode not in (0, 1) or max(v) > 1000:
                self.dropped += 1; continue
            with self.lock:
                fresh = time.monotonic() - self.t_last > 0.5       # 0.5 秒以上空いた = 送る側が起動し直したかも → 番号を数え直す
                if self.last_seq is not None and not fresh:
                    d = (seq - self.last_seq) & 0xFFFFFFFF
                    if d == 0 or d > 0x7FFFFFFF:            # 同じか古い（順番が入れ替わった）→ 捨てる
                        self.dropped += 1; continue
                    if d < 1000:
                        self.lost += d - 1
                self.last_seq, self.src = seq, addr[0]
                self.cmd, self.mode, self.t_last = list(v), mode, time.monotonic()
                self.rx += 1

    def get(self):
        """(cmd 0〜1000 ×5, mode, 最後に受け取ってからの秒数)。一度も来ていなければ秒数は inf"""
        with self.lock:
            age = time.monotonic() - self.t_last if self.t_last else float("inf")
            return list(self.cmd), self.mode, age


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "send":
        dest = sys.argv[2] if len(sys.argv) > 2 else f"127.0.0.1:{PORT}"
        s = Sender(dest); t0 = time.time()
        print(f"{dest} に試しの値（0〜500）を送ります。Ctrl+C で止める（止めると脱力を送る）")
        try:
            while True:
                el = time.time() - t0
                s.send([500 * (1 - abs(((el / 4 + i / 5) % 1) * 2 - 1)) for i in range(5)]); time.sleep(0.02)
        except KeyboardInterrupt:
            s.close()
    elif len(sys.argv) >= 2 and sys.argv[1] == "recv":
        port = int(sys.argv[2]) if len(sys.argv) > 2 else PORT
        rx = Receiver(port); rx.start()
        print(f"UDP {port} で待っています（Ctrl+C で止める）")
        n0, t0 = 0, time.monotonic()
        try:
            while True:
                time.sleep(0.5)
                cmd, mode, age = rx.get()
                now = time.monotonic()
                print(f"  {(rx.rx - n0) / (now - t0):4.0f} 回/秒・取りこぼし {rx.lost}・送り元 {rx.src}・{age * 1000:6.0f} ms 前"
                      f"・mode {mode} | 指令 " + " ".join(f"{c:4d}" for c in cmd), flush=True)
                n0, t0 = rx.rx, now
        except KeyboardInterrupt:
            pass
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
