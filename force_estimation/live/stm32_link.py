"""
ラズパイ → STM32（B-G431B-ESC1）に「指ごとの力の指令」を送る。live_infer.py が使う。単体でモーターの試験にも使える。

フレーム（14 バイト、20 ms ごと）
  [0]    0xAA                  始まりの印
  [1]    seq                   0〜255 の通し番号（飛びで取りこぼしが分かる）
  [2]    mode                  0 = 脱力（全部の指を開く・トルク 0） / 1 = 力の指令に従う
  [3:13] int16 × 5（リトル）   指 1〜5 番（1 = 親指, 2 = 人差し指, 3 = 中指, 4 = 薬指, 5 = 小指）の力の指令 0〜1000（1000 = その指の最大）
  [13]   CRC-8（多項式 0x07、初期値 0）を [1:13] にかけた値

STM32 側でやること（stm32/BG431_EmgFinger（Arduino + SimpleFOC））
  ・100 ms フレームが来なければ mode 0 と同じ扱い（脱力）
  ・CRC が合わないフレームは捨てる
  ・電流の上限、指令 0 のときは開く向きの小さい電流（またはばね）、指令の急変を抑える
  ・B-G431B-ESC1 を指ごとに 1 枚使うなら、全部の板に同じフレームを送り、各板は自分の指の番号だけ使う

モーター単体の試験（電極は付けない）
  python3 stm32_link.py /dev/ttyACM1 --hold 2 200          # 人差し指（2 番）だけ 200 を 3 秒
  python3 stm32_link.py /dev/ttyACM1 --sweep 2 --max 400   # 人差し指（2 番）を 0→400→0 とゆっくり（トルクと指先の力の関係を測る用）
  python3 stm32_link.py - --sweep 1                         # ポートなし：送るバイト列を表示するだけ
  python3 stm32_link.py /dev/ttyACM0 --cmd I                 # 文字のコマンドを送り、返事を表示（I = 位置合わせ、S = 状態、E、X）
  python3 stm32_link.py /dev/serial/by-id/* --cmd S          # 全部の板の状態
"""
import argparse, struct, time

SYNC = 0xAA
FMT = struct.Struct("<BBB5hB")


def crc8(data, poly=0x07):
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ poly) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


def encode(seq, mode, cmd):
    v = [int(max(0, min(1000, round(x)))) for x in cmd]
    body = struct.pack("<BB5h", seq & 0xFF, mode, *v)
    return bytes([SYNC]) + body + bytes([crc8(body)])


def decode(b):
    """確認用（STM32 側と同じ手順）"""
    if len(b) != 14 or b[0] != SYNC or crc8(b[1:13]) != b[13]:
        return None
    _, seq, mode, *cmd, _ = FMT.unpack(b)
    return seq, mode, cmd


class Link:
    """複数のポートに同じフレームを送る。ポート '-' は表示だけ。"""

    def __init__(self, ports, baud=115200, verbose=False):
        self.ser, self.seq, self.verbose = [], 0, verbose
        for p in ports:
            if p == "-":
                self.ser.append(None); continue
            import serial
            self.ser.append(serial.Serial(p, baud, timeout=0, write_timeout=0))
        self.errors = 0

    def send(self, cmd, mode=1):
        f = encode(self.seq, mode, cmd)
        self.seq = (self.seq + 1) & 0xFF
        for s in self.ser:
            if s is None:
                if self.verbose:
                    print(f.hex(" "))
                continue
            try:
                s.write(f)
            except Exception:
                self.errors += 1                  # 書き込みが詰まった（STM32 側の watchdog が脱力させる）
        return f

    def release(self):
        return self.send([0] * 5, mode=0)

    def close(self):
        for _ in range(3):
            self.release(); time.sleep(0.02)
        for s in self.ser:
            if s is not None:
                s.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ports", nargs="+", help="STM32 の USB（/dev/serial/by-id/... が確実）。'-' で表示だけ")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--hold", nargs=2, type=int, metavar=("指", "値"), help="指（1=親指〜5=小指）に一定の値を 3 秒")
    ap.add_argument("--sweep", type=int, metavar="指", help="指（1〜5）を 0 → --max → 0 と --sec 秒で")
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--sec", type=float, default=10)
    ap.add_argument("--cmd", nargs="+", help="文字のコマンド（BG431_EmgFinger の I / IF / S / E / X / T0.1）を送って返事を表示")
    ap.add_argument("--wait", type=float, default=None, help="--cmd の返事を待つ秒数（既定：I は 15 秒、ほかは 1 秒）")
    a = ap.parse_args()
    if a.cmd:
        import serial
        for p in a.ports:
            with serial.Serial(p, a.baud, timeout=0.1) as s:
                s.reset_input_buffer()
                for c in a.cmd:
                    s.write((c + "\n").encode())
                    wait = a.wait if a.wait is not None else (15.0 if c.upper().startswith("I") else 1.0)
                    t_end, got = time.time() + wait, False
                    print(f"[{p}] > {c}")
                    while time.time() < t_end:
                        line = s.readline()
                        if line:
                            got = True
                            txt = line.decode("utf-8", "replace").rstrip()
                            print(f"[{p}] {txt}")
                            if c.upper().startswith("I") and ("運転可能" in txt or "不合格" in txt or "12V" in txt):
                                break
                    if not got:
                        print(f"[{p}] （返事なし）")
        return
    L = Link(a.ports, a.baud, verbose=True)
    assert decode(encode(7, 1, [1, 2, 3, 4, 1000])) == (7, 1, [1, 2, 3, 4, 1000])
    try:
        t0 = time.time()
        if a.hold:
            f, v = a.hold[0] - 1, a.hold[1]
            assert 0 <= f < 5, "指は 1〜5"
            while time.time() - t0 < 3:
                c = [0] * 5; c[f] = v; L.send(c); time.sleep(0.02)
        elif a.sweep is not None:
            f = a.sweep - 1
            assert 0 <= f < 5, "指は 1〜5"
            while (el := time.time() - t0) < a.sec:
                v = a.max * (1 - abs(2 * el / a.sec - 1))
                c = [0] * 5; c[f] = v; L.send(c)
                print(f"\r{el:5.1f} 秒  指令 {v:6.0f}", end="", flush=True); time.sleep(0.02)
            print()
    finally:
        L.close()


if __name__ == "__main__":
    main()
