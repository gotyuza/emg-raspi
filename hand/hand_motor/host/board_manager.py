"""
ST-LINK/V2-1 (VID 0483 / PID 374B) の USB 固有番号で 5 台の B-G431B-ESC1 を識別・管理するモジュール。

Linux (Raspberry Pi 3) / Windows / macOS すべてで動作する。
各ボードごとにバックグラウンド受信スレッドを持ち、定期テレメトリ (#T) とイベント (#STOP 等) を
リアルタイムに監視しつつ、20 ms 周期で指令フレームを送信する。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import queue
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from config import FINGER_NAMES, FingerConfig, HandConfig, STLINK_PID, STLINK_VID
from protocol import Telemetry, encode_frame, parse_kv_line, parse_telemetry


@dataclass
class DetectedPort:
    device: str
    serial_number: str
    description: str
    vid: Optional[int]
    pid: Optional[int]
    hwid: str = ""


def scan_stlink_ports(
    vid: int = STLINK_VID,
    pid: int = STLINK_PID,
    include_all: bool = False,
) -> List[DetectedPort]:
    """接続中の ST-LINK/V2-1 仮想 COM ポートを列挙する。"""
    from serial.tools import list_ports

    out: List[DetectedPort] = []
    for p in list_ports.comports():
        if not include_all:
            if p.vid != vid or p.pid != pid:
                continue
        sn = (p.serial_number or "").strip()
        out.append(
            DetectedPort(
                device=p.device,
                serial_number=sn,
                description=p.description or "",
                vid=p.vid,
                pid=p.pid,
                hwid=p.hwid or "",
            )
        )
    out.sort(key=lambda x: (x.serial_number, x.device))
    return out


def _default_serial_factory(port: str, baud: int) -> Any:
    import serial

    return serial.Serial(
        port=port,
        baudrate=baud,
        timeout=0.05,
        write_timeout=0.02,
    )


@dataclass
class AlignResult:
    finger: int
    ok: bool
    direction: str = "UNKNOWN"
    zero_elec: Optional[float] = None
    zero_deg: Optional[float] = None
    pp_check: bool = False
    preset_dir: bool = False
    message: str = ""


class BoardConn:
    """1 台の STM32 (B-G431B-ESC1) との非同期シリアル接続。"""

    def __init__(
        self,
        finger_cfg: FingerConfig,
        port: str,
        baud: int = 115200,
        serial_factory: Callable[[str, int], Any] = _default_serial_factory,
        on_event: Optional[Callable[[int, str], None]] = None,
    ):
        self.cfg = finger_cfg
        self.finger = finger_cfg.finger
        self.port = port
        self.baud = baud
        self._serial_factory = serial_factory
        self._on_event = on_event

        self._ser: Any = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._resp_q: "queue.Queue[str]" = queue.Queue(maxsize=256)

        self._telemetry: Optional[Telemetry] = None
        self._events: Deque[Tuple[float, str]] = deque(maxlen=200)
        self.last_stop: str = "-"
        self.tx_errors: int = 0
        self.rx_errors: int = 0
        self.connected: bool = False

    def open(self) -> None:
        self._ser = self._serial_factory(self.port, self.baud)
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass
        self._stop.clear()
        self.connected = True
        self._thread = threading.Thread(
            target=self._read_loop,
            name=f"stm32-f{self.finger}",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        self.connected = False

    def _read_loop(self) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            try:
                chunk = self._ser.readline()
            except Exception:
                self.rx_errors += 1
                time.sleep(0.05)
                continue
            if not chunk:
                continue
            buf.extend(chunk)
            if not (chunk.endswith(b"\n") or chunk.endswith(b"\r")) and len(buf) < 256:
                continue
            line = buf.decode("utf-8", errors="replace").strip()
            buf.clear()
            if not line:
                continue
            self._handle_line(line)

    def _handle_line(self, line: str) -> None:
        now = time.monotonic()
        tel = parse_telemetry(line, now=now)
        if tel is not None:
            with self._state_lock:
                self._telemetry = tel
            return

        with self._state_lock:
            self._events.append((now, line))
            if line.startswith("#STOP"):
                self.last_stop = line[5:].strip() or "STOP"
            elif line.startswith("#CLEAR"):
                self.last_stop = "-"

        try:
            self._resp_q.put_nowait(line)
        except queue.Full:
            try:
                self._resp_q.get_nowait()
                self._resp_q.put_nowait(line)
            except queue.Empty:
                pass

        if self._on_event is not None:
            try:
                self._on_event(self.finger, line)
            except Exception:
                pass

    def _drain_resp_queue(self) -> None:
        while True:
            try:
                self._resp_q.get_nowait()
            except queue.Empty:
                break

    def write_raw(self, data: bytes) -> bool:
        if not self.connected or self._ser is None:
            return False
        with self._write_lock:
            try:
                self._ser.write(data)
                return True
            except Exception:
                self.tx_errors += 1
                return False

    def send_text(self, cmd: str) -> bool:
        return self.write_raw((cmd.strip() + "\n").encode("ascii", errors="ignore"))

    def send_command(
        self,
        cmd: str,
        expect_prefixes: Optional[Sequence[str]] = None,
        timeout: float = 1.5,
    ) -> List[str]:
        """テキストコマンドを送り、条件に一致する応答行が来るまで待つ。"""
        self._drain_resp_queue()
        if not self.send_text(cmd):
            return []
        lines: List[str] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rem = max(0.01, min(0.1, deadline - time.monotonic()))
            try:
                line = self._resp_q.get(timeout=rem)
            except queue.Empty:
                continue
            lines.append(line)
            if expect_prefixes:
                if any(line.startswith(p) for p in expect_prefixes):
                    break
        return lines

    def ping(self, timeout: float = 1.0) -> Optional[Dict[str, str]]:
        lines = self.send_command("PING", expect_prefixes=("#PONG",), timeout=timeout)
        for ln in lines:
            if ln.startswith("#PONG"):
                _, kv = parse_kv_line(ln)
                return kv
        return None

    def apply_config(self, fcfg: Optional[FingerConfig] = None) -> Tuple[bool, List[str]]:
        """FingerConfig の全項目を CFG コマンドで STM32 へ送信する。"""
        cfg = fcfg or self.cfg
        self.cfg = cfg
        errors: List[str] = []
        for cmd in cfg.to_cfg_commands():
            resp = self.send_command(cmd, expect_prefixes=("#CFG ", "#ERR "), timeout=0.8)
            ok = any(r.startswith("#CFG ") and r.endswith(" OK") for r in resp)
            if not ok:
                errors.append(f"{cmd} -> {resp or 'no reply'}")
        return (len(errors) == 0), errors

    def align(self, full: bool = False, timeout: float = 15.0) -> AlignResult:
        """位置合わせ (I または IF) を実行し、結果を構造化して返す。"""
        cmd = "IF" if full else "I"
        lines = self.send_command(cmd, expect_prefixes=("#ALIGN_OK", "#ALIGN_ERR"), timeout=timeout)
        res = AlignResult(finger=self.finger, ok=False)
        for ln in lines:
            if ln.startswith("#ALIGN "):
                _, kv = parse_kv_line(ln)
                res.direction = kv.get("dir", "UNKNOWN")
                res.pp_check = kv.get("pp_check", "0") == "1"
                res.preset_dir = kv.get("preset_dir", "0") == "1"
                try:
                    res.zero_elec = float(kv["zero_elec"])
                except (KeyError, ValueError):
                    pass
                try:
                    res.zero_deg = float(kv["zero_deg"])
                except (KeyError, ValueError):
                    pass
            elif ln.startswith("#ALIGN_OK"):
                res.ok = True
                res.message = ln
            elif ln.startswith("#ALIGN_ERR"):
                res.ok = False
                res.message = ln
        if not lines:
            res.message = "TIMEOUT (返事なし)"
        return res

    def approve_pp(self, timeout: float = 1.5) -> bool:
        lines = self.send_command("IA", expect_prefixes=("#ALIGN_OK", "#ALIGN_ERR"), timeout=timeout)
        return any(ln.startswith("#ALIGN_OK") for ln in lines)

    def zero_origin(self, timeout: float = 1.0) -> Optional[float]:
        lines = self.send_command("Z", expect_prefixes=("#ZERO",), timeout=timeout)
        for ln in lines:
            if ln.startswith("#ZERO"):
                _, kv = parse_kv_line(ln)
                try:
                    return float(kv["zero_deg"])
                except (KeyError, ValueError):
                    return 0.0
        return None

    def query_status(self, timeout: float = 1.0) -> Optional[Dict[str, str]]:
        lines = self.send_command("S", expect_prefixes=("#STATUS",), timeout=timeout)
        for ln in lines:
            if ln.startswith("#STATUS"):
                _, kv = parse_kv_line(ln)
                return kv
        return None

    def stop_motor(self) -> None:
        self.send_text("X")

    def enable_motor(self) -> None:
        self.send_text("E")

    def set_manual_torque(self, amp: float) -> List[str]:
        return self.send_command(f"T{amp:.3f}", expect_prefixes=("#TORQUE", "#ERR"), timeout=0.8)

    def set_manual_grip(self, cmd_0_1000: int) -> List[str]:
        return self.send_command(f"G{int(cmd_0_1000)}", expect_prefixes=("#GRIP", "#ERR"), timeout=0.8)

    def telemetry(self) -> Tuple[Optional[Telemetry], float]:
        """(最新 Telemetry, 最終受信からの経過秒数)"""
        with self._state_lock:
            if self._telemetry is None:
                return None, float("inf")
            return self._telemetry, max(0.0, time.monotonic() - self._telemetry.timestamp)

    def recent_events(self, limit: int = 10) -> List[Tuple[float, str]]:
        with self._state_lock:
            return list(self._events)[-limit:]


class BoardManager:
    """最大 5 台の B-G431B-ESC1 ボードをまとめて制御・監視するマネージャ。"""

    def __init__(
        self,
        cfg: HandConfig,
        serial_factory: Callable[[str, int], Any] = _default_serial_factory,
        port_scanner: Callable[..., List[DetectedPort]] = scan_stlink_ports,
        on_event: Optional[Callable[[int, str], None]] = None,
    ):
        self.cfg = cfg
        self._serial_factory = serial_factory
        self._port_scanner = port_scanner
        self._on_event = on_event
        self.boards: Dict[int, BoardConn] = {}
        self.seq: int = 0

    def connect(self, only_fingers: Optional[Sequence[int]] = None) -> Tuple[List[int], List[str]]:
        """config の usb_serial / port_override に基づき接続可能なボードをすべて開く。"""
        self.close_all()
        detected = self._port_scanner(vid=self.cfg.host.usb_vid, pid=self.cfg.host.usb_pid)
        by_serial = {p.serial_number: p.device for p in detected if p.serial_number}

        connected_ids: List[int] = []
        warnings: List[str] = []

        for fcfg in self.cfg.fingers:
            if not fcfg.enabled:
                continue
            if only_fingers is not None and fcfg.finger not in only_fingers:
                continue

            port = fcfg.port_override.strip()
            if not port and fcfg.usb_serial.strip():
                port = by_serial.get(fcfg.usb_serial.strip(), "")
            if not port:
                if fcfg.usb_serial.strip():
                    warnings.append(
                        f"指{fcfg.finger}({fcfg.name}): USB 固有番号 {fcfg.usb_serial} が見つかりません"
                    )
                else:
                    warnings.append(
                        f"指{fcfg.finger}({fcfg.name}): usb_serial が未設定です（setup で登録してください）"
                    )
                continue

            conn = BoardConn(
                finger_cfg=fcfg,
                port=port,
                baud=self.cfg.host.baud,
                serial_factory=self._serial_factory,
                on_event=self._on_event,
            )
            try:
                conn.open()
                self.boards[fcfg.finger] = conn
                connected_ids.append(fcfg.finger)
            except Exception as e:
                warnings.append(f"指{fcfg.finger}({fcfg.name}) [{port}]: オープン失敗 ({e})")

        return connected_ids, warnings

    def close_all(self) -> None:
        if self.boards:
            for _ in range(3):
                self.release_all()
                time.sleep(0.015)
        for conn in list(self.boards.values()):
            conn.close()
        self.boards.clear()

    def sync_all_configs(self) -> Dict[int, Tuple[bool, List[str]]]:
        results: Dict[int, Tuple[bool, List[str]]] = {}
        for fid in sorted(self.boards):
            fcfg = self.cfg.get_finger(fid)
            if fcfg is None:
                continue
            results[fid] = self.boards[fid].apply_config(fcfg)
        return results

    def align_all(self, full: bool = False, fingers: Optional[Sequence[int]] = None) -> Dict[int, AlignResult]:
        """電源負荷を抑えるため 1 台ずつ順次位置合わせを行う。"""
        targets = sorted(self.boards) if fingers is None else [f for f in fingers if f in self.boards]
        results: Dict[int, AlignResult] = {}
        for fid in targets:
            results[fid] = self.boards[fid].align(full=full)
        return results

    def zero_all(self) -> Dict[int, Optional[float]]:
        return {fid: self.boards[fid].zero_origin() for fid in sorted(self.boards)}

    def stop_all(self) -> None:
        for conn in self.boards.values():
            conn.stop_motor()

    def enable_all(self) -> None:
        for conn in self.boards.values():
            conn.enable_motor()

    def broadcast_frame(self, cmd: Sequence[float], mode: int = 1) -> bytes:
        frame = encode_frame(self.seq, mode, cmd)
        self.seq = (self.seq + 1) & 0xFF
        for conn in self.boards.values():
            conn.write_raw(frame)
        return frame

    def release_all(self) -> bytes:
        return self.broadcast_frame([0, 0, 0, 0, 0], mode=0)

    def all_ready(self) -> bool:
        if not self.boards:
            return False
        for conn in self.boards.values():
            tel, age = conn.telemetry()
            if tel is None or age > 1.0 or not tel.ready or tel.fault or tel.user_stop:
                return False
        return True

    def format_status_table(
        self,
        rx_cmd: Optional[Sequence[int]] = None,
        out_cmd: Optional[Sequence[float]] = None,
    ) -> str:
        lines = [
            "指        状態     受信  出力  目標A  実測A   角度deg    rpm   VBUS  Irms30s  備考"
        ]
        for fid in range(1, 6):
            fcfg = self.cfg.get_finger(fid)
            fname = f"{fid}:{FINGER_NAMES[fid]}"
            rc = f"{rx_cmd[fid - 1]:4d}" if rx_cmd is not None else "   -"
            oc = f"{out_cmd[fid - 1]:4.0f}" if out_cmd is not None else "   -"
            conn = self.boards.get(fid)
            if conn is None:
                tag = "OFF" if (fcfg and not fcfg.enabled) else "未接続"
                lines.append(f"{fname:<8s} {tag:<7s} {rc}  {oc}      -      -         -      -      -        -")
                continue
            tel, age = conn.telemetry()
            if tel is None or age > 1.5:
                lines.append(
                    f"{fname:<8s} {'NO_TEL':<7s} {rc}  {oc}      -      -         -      -      -        -  {conn.port}"
                )
                continue
            note = conn.last_stop if conn.last_stop != "-" else ""
            if tel.angle_limited:
                note = (note + " 角リミット").strip()
            if tel.angle_under:
                note = (note + " 逆巻き注意").strip()
            lines.append(
                f"{fname:<8s} {tel.state_label():<7s} {rc}  {oc} "
                f"{tel.itgt_a:+6.2f} {tel.imeas_a:6.2f} {tel.angle_deg:9.1f} "
                f"{tel.rpm:6.1f} {tel.vbus_v:6.2f} {tel.irms_a:8.2f}  {note}"
            )
        return "\n".join(lines)
