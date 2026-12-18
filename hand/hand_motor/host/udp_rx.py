"""
推定側 Raspberry Pi 5 (emg_live/live_infer.py --send / wifi_link.py) 互換の UDP 受信・テスト送信モジュール。

パケット形式 (19 バイト, リトルエンディアン, 20 ms ごと):
  [0:4]   b"EMG1"
  [4:8]   uint32     通し番号
  [8]     uint8      mode (0=脱力, 1=指令に従う)
  [9:19]  uint16 × 5 指 1..5 の指令 (0..1000)
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from typing import List, Optional, Sequence, Tuple

PKT = struct.Struct("<4sIB5H")
MAGIC = b"EMG1"
DEFAULT_PORT = 5010


def _clip1000(x: float) -> int:
    return int(max(0, min(1000, round(float(x)))))


class UdpTestSender:
    """Pi 5 の live_infer.py --send の代わりにダミー UDP パケットを送る試験用クラス。"""

    def __init__(self, dest: str, port: int = DEFAULT_PORT):
        if ":" in dest:
            host, p_str = dest.rsplit(":", 1)
            self.dest = (host, int(p_str))
        else:
            self.dest = (dest, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0
        self.errors = 0

    def send(self, cmd: Sequence[float], mode: int = 1) -> None:
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        vals = [_clip1000(x) for x in cmd]
        pkt = PKT.pack(MAGIC, self.seq, 1 if mode else 0, *vals)
        try:
            self.sock.sendto(pkt, self.dest)
        except OSError:
            self.errors += 1

    def release(self) -> None:
        self.send([0] * 5, mode=0)

    def close(self) -> None:
        for _ in range(3):
            self.release()
            time.sleep(0.02)
        self.sock.close()


class UdpReceiver:
    """バックグラウンドスレッドで UDP 指令を受信し、最新の (cmd, mode, age) を返す。"""

    def __init__(self, port: int = DEFAULT_PORT, allow_ip: Optional[str] = None, bind_host: str = "0.0.0.0"):
        self.port = port
        self.allow_ip = allow_ip or None
        self.bind_host = bind_host

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.bind_host, self.port))
        self._sock.settimeout(0.2)
        self.bound_port = self._sock.getsockname()[1]

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="udp-rx", daemon=True)

        self._cmd: List[int] = [0] * 5
        self._mode: int = 0
        self._t_last: float = 0.0
        self._last_seq: Optional[int] = None
        self.src_ip: Optional[str] = None
        self.rx_count: int = 0
        self.lost_count: int = 0
        self.dropped_count: int = 0

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self._sock.close()
        except OSError:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(64)
            except socket.timeout:
                continue
            except OSError:
                break

            if len(data) != PKT.size or (self.allow_ip and addr[0] != self.allow_ip):
                with self._lock:
                    self.dropped_count += 1
                continue

            magic, seq, mode, *vals = PKT.unpack(data)
            if magic != MAGIC or mode not in (0, 1) or max(vals) > 1000:
                with self._lock:
                    self.dropped_count += 1
                continue

            now = time.monotonic()
            with self._lock:
                fresh = (self._t_last == 0.0) or ((now - self._t_last) > 0.5)
                if self._last_seq is not None and not fresh:
                    d = (seq - self._last_seq) & 0xFFFFFFFF
                    if d == 0 or d > 0x7FFFFFFF:
                        self.dropped_count += 1
                        continue
                    if d < 1000:
                        self.lost_count += d - 1
                self._last_seq = seq
                self.src_ip = addr[0]
                self._cmd = list(vals)
                self._mode = mode
                self._t_last = now
                self.rx_count += 1

    def get(self) -> Tuple[List[int], int, float]:
        """(cmd[5], mode, 最後受信からの経過秒数)。未受信なら経過秒数は inf。"""
        with self._lock:
            age = (time.monotonic() - self._t_last) if self._t_last else float("inf")
            return list(self._cmd), self._mode, age

    def stats(self) -> Tuple[int, int, int, Optional[str]]:
        with self._lock:
            return self.rx_count, self.lost_count, self.dropped_count, self.src_ip
