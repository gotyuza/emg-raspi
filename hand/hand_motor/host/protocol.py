"""
STM32 (BG431_HandFinger) との通信プロトコル（14B バイナリ指令フレーム＆テキスト/テレメトリ解析）。

14 バイト指令フレーム（emg_live/stm32_link.py と完全互換）:
  [0]    0xAA
  [1]    seq   (0..255)
  [2]    mode  (0=脱力, 1=指令に従う)
  [3:13] int16 × 5 (little-endian, 指 1=親指 .. 5=小指, 0..1000)
  [13]   CRC-8 (poly=0x07, init=0x00, [1:13])

定期テレメトリ行（STM32 → ホスト, 整数固定小数点）:
  #T <finger> <flagsHex> <cmd> <itgt_mA> <imeas_mA> <ang_0.1deg> <rpm_0.1> <vbus_10mV> <irms_mA>
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
import time
from typing import Dict, Optional, Sequence, Tuple

SYNC = 0xAA
FRAME_STRUCT = struct.Struct("<BBB5hB")
FRAME_LEN = 14

FLAG_ENABLED       = 0x01
FLAG_READY         = 0x02  # aligned && pp_ok
FLAG_FAULT         = 0x04
FLAG_USER_STOP     = 0x08
FLAG_LINK_ALIVE    = 0x10
FLAG_ANGLE_LIMITED = 0x20
FLAG_ANGLE_UNDER   = 0x40


def crc8(data: bytes, poly: int = 0x07) -> int:
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ poly) & 0xFF if (c & 0x80) else (c << 1) & 0xFF
    return c


def clip1000(val: float) -> int:
    return int(max(0, min(1000, round(float(val)))))


def encode_frame(seq: int, mode: int, cmd: Sequence[float]) -> bytes:
    if len(cmd) != 5:
        raise ValueError(f"cmd must have 5 elements, got {len(cmd)}")
    vals = [clip1000(x) for x in cmd]
    body = struct.pack("<BB5h", seq & 0xFF, 1 if mode else 0, *vals)
    return bytes([SYNC]) + body + bytes([crc8(body)])


def decode_frame(raw: bytes) -> Optional[Tuple[int, int, list[int]]]:
    if len(raw) != FRAME_LEN or raw[0] != SYNC:
        return None
    if crc8(raw[1:13]) != raw[13]:
        return None
    _, seq, mode, c0, c1, c2, c3, c4, _ = FRAME_STRUCT.unpack(raw)
    if mode not in (0, 1):
        return None
    return seq, mode, [c0, c1, c2, c3, c4]


@dataclass
class Telemetry:
    finger: int = 0
    flags: int = 0
    cmd: int = 0
    itgt_a: float = 0.0
    imeas_a: float = 0.0
    angle_deg: float = 0.0
    rpm: float = 0.0
    vbus_v: float = 0.0
    irms_a: float = 0.0
    timestamp: float = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.flags & FLAG_ENABLED)

    @property
    def ready(self) -> bool:
        return bool(self.flags & FLAG_READY)

    @property
    def fault(self) -> bool:
        return bool(self.flags & FLAG_FAULT)

    @property
    def user_stop(self) -> bool:
        return bool(self.flags & FLAG_USER_STOP)

    @property
    def link_alive(self) -> bool:
        return bool(self.flags & FLAG_LINK_ALIVE)

    @property
    def angle_limited(self) -> bool:
        return bool(self.flags & FLAG_ANGLE_LIMITED)

    @property
    def angle_under(self) -> bool:
        return bool(self.flags & FLAG_ANGLE_UNDER)

    def state_label(self) -> str:
        if self.fault:
            return "FAULT"
        if self.user_stop:
            return "STOP"
        if not self.ready:
            return "UNALIGN"
        if self.angle_limited:
            return "LIM"
        if self.angle_under:
            return "UNDER"
        if self.enabled:
            return "RUN"
        return "IDLE"


def parse_telemetry(line: str, now: Optional[float] = None) -> Optional[Telemetry]:
    if not line.startswith("#T "):
        return None
    parts = line.split()
    if len(parts) != 10:
        return None
    try:
        finger = int(parts[1])
        flags = int(parts[2], 16)
        cmd = int(parts[3])
        itgt_a = int(parts[4]) / 1000.0
        imeas_a = int(parts[5]) / 1000.0
        angle_deg = int(parts[6]) / 10.0
        rpm = int(parts[7]) / 10.0
        vbus_v = int(parts[8]) / 100.0
        irms_a = int(parts[9]) / 1000.0
    except ValueError:
        return None
    return Telemetry(
        finger=finger,
        flags=flags,
        cmd=cmd,
        itgt_a=itgt_a,
        imeas_a=imeas_a,
        angle_deg=angle_deg,
        rpm=rpm,
        vbus_v=vbus_v,
        irms_a=irms_a,
        timestamp=time.monotonic() if now is None else now,
    )


def parse_kv_line(line: str) -> Tuple[str, Dict[str, str]]:
    """'#ALIGN finger=2 initFOC=1 dir=CW' のような行を (tag, dict) に分解する。"""
    parts = line.strip().split()
    if not parts:
        return "", {}
    tag = parts[0]
    kv: Dict[str, str] = {}
    for tok in parts[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            kv[k] = v
    return tag, kv
