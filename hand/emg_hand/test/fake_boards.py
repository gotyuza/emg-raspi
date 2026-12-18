#!/usr/bin/env python3
"""試験用：BG431_EmgHand を真似る偽ボードを pty で N 台作る（実機なしで hand_bridge.py を試す）
  python3 fake_boards.py 5 > ports.txt   … 1行目にポート名（カンマ区切り）を出す
受け取ったフレームを fake_rx_<n>.csv に記録（時刻, seq, mode, 自分の指令）"""
import os, pty, select, struct, sys, time, tty

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
OUT = sys.argv[2] if len(sys.argv) > 2 else "."


def crc8(d):
    c = 0
    for b in d:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 7) & 0xFF if c & 0x80 else (c << 1) & 0xFF
    return c


class Fake:
    def __init__(self, i):
        self.i = i
        self.m, s = pty.openpty()
        tty.setraw(s)
        self.name = os.ttyname(s)
        self.slave = s
        self.buf = b""
        self.f, self.sign, self.rng, self.k, self.net = 0, 0, 0.0, None, 0.4
        self.aligned, self.fault, self.stop = False, False, False
        self.cal_until, self.align_until = 0, 0
        self.x, self.c, self.last_ok, self.ok, self.crc, self.lost = 0.0, 0, 0.0, 0, 0, 0
        self.lastseq = None
        self.rec = open(os.path.join(OUT, "fake_rx_%d.csv" % i), "w")
        self.out(b"\n#BOOT EMGHAND-1.0(fake) enc=OK drv=OK cs=OK VBUS=12.00\n")
        self.cmd_id()

    def out(self, b):
        try:
            os.write(self.m, b)
        except OSError:
            pass

    def say(self, s):
        self.out((s + "\n").encode())

    def cmd_id(self):
        self.say("#ID fw=EMGHAND-1.0(fake) f=%d aligned=%d sign=%d rng=%.1f ks=%d" % (self.f, int(self.aligned), self.sign, self.rng, int(self.k is not None)))

    def line(self, s):
        p = s.split()
        if not p:
            return
        k, v = p[0].upper(), (p[1] if len(p) > 1 else None)
        if k == "ID": self.cmd_id()
        elif k == "F": self.f = int(float(v)); self.say("#ACK F %d" % self.f)
        elif k == "G": self.sign = int(float(v)); self.say("#ACK G %d" % self.sign)
        elif k == "RNG": self.rng = float(v); self.say("#ACK RNG deg=%.1f" % self.rng)
        elif k == "NET": self.net = float(v); self.say("#ACK NET A=%.3f" % self.net)
        elif k == "K":
            a = v.split(",")
            if len(a) == 16: self.k = [int(x) for x in a]; self.say("#ACK K")
            else: self.say("#ERR K は 16 個必要（受け取ったのは %d 個）" % len(a))
        elif k == "R": self.say("#ACK R hz=%s" % v)
        elif k in ("A", "AF"): self.align_until = time.time() + 1.5
        elif k == "CAL":
            if not self.aligned: self.say("#CAL ok=0 reason=先に位置合わせ(A)"); return
            self.say("#CALSTART 範囲測定を始めます（X で中止）"); self.cal_until = time.time() + 4.0; self.cal_t0 = time.time()
        elif k == "X":
            if self.cal_until: self.cal_until = 0; self.say("#CAL ok=0 reason=中止")
            self.stop = True; self.say("#STOP 停止の指令（X）")
        elif k == "E": self.stop = False; self.fault = False; self.say("#ACK E")
        else: self.say("#ERR 不明なコマンド: " + s)

    def feed(self, data):
        self.buf += data
        while self.buf:
            if self.buf[0] == 0xAA:
                if len(self.buf) < 14: return
                fr = self.buf[:14]
                if crc8(fr[1:13]) == fr[13]:
                    seq, mode, *v = struct.unpack("<BB5h", fr[1:13])
                    now = time.time()
                    if self.lastseq is not None: self.lost += ((seq - self.lastseq) & 0xFF) - 1
                    self.lastseq = seq
                    self.ok += 1; self.last_ok = now
                    mine = v[self.f - 1] if 1 <= self.f <= 5 else 0
                    self.c = mine if mode == 1 else 0
                    self.rec.write("%.4f,%d,%d,%d\n" % (now, seq, mode, mine)); self.rec.flush()
                    self.buf = self.buf[14:]
                else:
                    self.crc += 1
                    self.buf = self.buf[1:]
            else:
                j = self.buf.find(b"\n")
                a = self.buf.find(b"\xaa")
                if a != -1 and (j == -1 or a < j):
                    self.buf = self.buf[a:]; continue
                if j == -1: return
                self.line(self.buf[:j].decode(errors="replace").strip())
                self.buf = self.buf[j + 1:]

    def tick(self, dt):
        now = time.time()
        if self.align_until and now > self.align_until:
            self.align_until = 0; self.aligned = True; self.stop = False; self.fault = False
            self.say("#ALIGN ok=1 initFOC=1 pp_check=1 zero_elec=1.2345 dir=CW")
        if self.cal_until:
            t = now - self.cal_t0
            if int(t / 0.5) != int((t - dt) / 0.5):
                d = "flex" if t < 2 else "ext"
                x = 140 * t if t < 2 else 280 - 140 * (t - 2)
                self.say("#CALPT dir=%s x=%.1f i=%.3f" % (d, x, (0.15 + 0.3 * x / 280) * (1.2 if d == "flex" else 0.8)))
            if now > self.cal_until:
                self.cal_until = 0; self.sign = -1; self.rng = 270.0 + self.i
                self.k = [100 + 20 * j for j in range(16)]
                self.say("#CAL ok=1 sign=-1 range_deg=%.1f end_deg=%.1f fric_A=0.050 K=%s" % (self.rng, self.rng + 2, ",".join(map(str, self.k))))
        rdy = self.aligned and not self.fault and not self.stop and not self.cal_until and 1 <= self.f <= 5 and self.sign != 0 and self.rng > 5
        if now - self.last_ok > 0.1 and self.c: self.c = 0           # 簡略化した見張り
        tgt = (self.c / 1000.0) * (self.rng or 270) if rdy else 0
        self.x += (tgt - self.x) * min(1.0, dt * 5)
        st = 2 if (self.cal_until or self.align_until) else 3 if self.fault else 4 if self.stop else 1 if self.aligned else 0
        self.say("#TEL f=%d st=%d en=%d rdy=%d ks=%d x=%s rng=%.1f rpm=%.1f c=%d net=%.3f spr=%.3f isp=%.3f im=%.3f irms=%.3f vbus=12.03 tv=1.050 age=%d ok=%d crc=%d lost=%d zmis=0"
                 % (self.f, st, int(rdy and self.c > 0), int(rdy), int(self.k is not None), ("%.1f" % self.x) if self.aligned else "nan", self.rng,
                    0.0, self.c, self.net * self.c / 1000, 0.2, 0.2 + self.net * self.c / 1000, 0.2 + self.net * self.c / 1000, 0.25,
                    int((now - self.last_ok) * 1000) if self.ok else 99999, self.ok, self.crc, self.lost))


boards = [Fake(i) for i in range(N)]
print(",".join(b.name for b in boards), flush=True)
last = time.time(); tel = last
while True:
    r, _, _ = select.select([b.m for b in boards], [], [], 0.01)
    for b in boards:
        if b.m in r:
            try:
                b.feed(os.read(b.m, 1024))
            except OSError:
                pass
    now = time.time()
    if now - tel >= 0.05:
        for b in boards: b.tick(now - tel)
        tel = now
