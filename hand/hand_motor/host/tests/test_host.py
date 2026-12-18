"""
hand_motor/host の自動単体・結合テスト（標準 unittest のみ使用）。
実行:
  python3 -m unittest discover -s /home/ht/Documents/pi_hand/hand_motor/host/tests -v
"""
from __future__ import annotations

import math
from pathlib import Path
import queue
import sys
import tempfile
import threading
import time
import unittest

HOST_DIR = Path(__file__).resolve().parents[1]
EMG_LIVE_DIR = Path(__file__).resolve().parents[3] / "emg_live"
sys.path.insert(0, str(HOST_DIR))

from board_manager import BoardManager, DetectedPort
from config import FingerConfig, HandConfig, default_config, load_config, save_config
from hand_motor import apply_response_curve, compute_host_output, format_curve_preview, resolve_finger_mapping
from protocol import (
    FLAG_ANGLE_LIMITED,
    FLAG_ENABLED,
    FLAG_FAULT,
    FLAG_READY,
    decode_frame,
    encode_frame,
    parse_kv_line,
    parse_telemetry,
)
from udp_rx import UdpReceiver, UdpTestSender


class FakeSTM32Serial:
    """BG431_HandFinger ファームウェアを模擬するインメモリ仮想シリアルポート。"""

    def __init__(self, port: str, baud: int, direction: str = "CW") -> None:
        self.port = port
        self.baud = baud
        self.direction = direction
        self.rx_q: "queue.Queue[bytes]" = queue.Queue()
        self.closed = False
        self.cfg: dict[str, str] = {"FINGER": "0", "SDIR": "0"}
        self.aligned = False
        self.frames_received: list[tuple[int, int, list[int]]] = []
        self._buf = bytearray()
        self._telem_stop = threading.Event()
        self._telem_thread = threading.Thread(target=self._telem_loop, daemon=True)
        self._telem_thread.start()

    def _emit(self, line: str) -> None:
        if not self.closed:
            self.rx_q.put((line + "\n").encode("utf-8"))

    def _telem_loop(self) -> None:
        while not self._telem_stop.is_set():
            flags = FLAG_READY if self.aligned else 0
            if self.frames_received and self.frames_received[-1][1] == 1:
                flags |= FLAG_ENABLED | 0x10
            fid = int(self.cfg.get("FINGER", "0"))
            self._emit(f"#T {fid} {flags:02X} 250 250 245 450 12 1205 180")
            time.sleep(0.03)

    def reset_input_buffer(self) -> None:
        while True:
            try:
                self.rx_q.get_nowait()
            except queue.Empty:
                break

    def readline(self) -> bytes:
        try:
            return self.rx_q.get(timeout=0.05)
        except queue.Empty:
            return b""

    def write(self, data: bytes) -> int:
        if self.closed:
            raise OSError("port closed")
        # 14 バイトバイナリフレーム
        if len(data) == 14 and data[0] == 0xAA:
            dec = decode_frame(data)
            if dec is not None:
                self.frames_received.append(dec)
            return len(data)
        # テキストコマンド
        txt = data.decode("utf-8", errors="ignore").strip()
        if txt == "PING":
            self._emit(f"#PONG finger={self.cfg.get('FINGER', '0')} fw=1.0")
        elif txt.startswith("CFG "):
            kv = txt[4:]
            if "=" in kv:
                k, v = kv.split("=", 1)
                self.cfg[k.upper()] = v
                self._emit(f"#CFG {k.upper()}={v} OK")
            else:
                self._emit("#ERR CFG_SYNTAX")
        elif txt in ("I", "IF"):
            preset = 1 if (txt == "I" and self.cfg.get("SDIR", "0") != "0") else 0
            self.aligned = True
            self._emit(
                f"#ALIGN finger={self.cfg.get('FINGER', '0')} initFOC=1 pp_check=1 "
                f"preset_dir={preset} zero_elec=1.2345 dir={self.direction} zero_deg=0.00"
            )
            self._emit("#ALIGN_OK")
        elif txt == "Z":
            self._emit(f"#ZERO finger={self.cfg.get('FINGER', '0')} zero_deg=0.00")
        elif txt == "X":
            self._emit("#STOP USER_STOP")
        elif txt == "E":
            self._emit("#ENABLE")
        return len(data)

    def close(self) -> None:
        self.closed = True
        self._telem_stop.set()


class TestProtocolAndCompatibility(unittest.TestCase):
    def test_frame_roundtrip_and_compat_with_emg_live(self) -> None:
        raw = encode_frame(42, 1, [0, 250, 500, 750, 1000])
        self.assertEqual(len(raw), 14)
        self.assertEqual(decode_frame(raw), (42, 1, [0, 250, 500, 750, 1000]))

        # 破損バイトは拒否
        bad = bytearray(raw)
        bad[5] ^= 0x01
        self.assertIsNone(decode_frame(bytes(bad)))

        # emg_live/stm32_link.py と完全一致を検証
        if (EMG_LIVE_DIR / "stm32_link.py").exists():
            sys.path.insert(0, str(EMG_LIVE_DIR))
            import stm32_link  # type: ignore

            self.assertEqual(raw, stm32_link.encode(42, 1, [0, 250, 500, 750, 1000]))

    def test_parse_telemetry_and_kv(self) -> None:
        tel = parse_telemetry("#T 2 23 450 -350 342 1235 -45 1205 210", now=10.0)
        self.assertIsNotNone(tel)
        assert tel is not None
        self.assertEqual(tel.finger, 2)
        self.assertTrue(tel.enabled and tel.ready and tel.angle_limited)
        self.assertFalse(tel.fault)
        self.assertEqual(tel.state_label(), "LIM")
        self.assertAlmostEqual(tel.itgt_a, -0.350)
        self.assertAlmostEqual(tel.imeas_a, 0.342)
        self.assertAlmostEqual(tel.angle_deg, 123.5)
        self.assertAlmostEqual(tel.rpm, -4.5)
        self.assertAlmostEqual(tel.vbus_v, 12.05)
        self.assertAlmostEqual(tel.irms_a, 0.210)

        tag, kv = parse_kv_line("#ALIGN finger=2 initFOC=1 dir=CCW zero_elec=2.3456")
        self.assertEqual(tag, "#ALIGN")
        self.assertEqual(kv["dir"], "CCW")
        self.assertEqual(kv["zero_elec"], "2.3456")


class TestUdpReceiver(unittest.TestCase):
    def test_udp_receive_and_compat_with_wifi_link(self) -> None:
        rx = UdpReceiver(port=0, allow_ip="127.0.0.1", bind_host="127.0.0.1")
        rx.start()
        try:
            sender = UdpTestSender("127.0.0.1", port=rx.bound_port)
            sender.send([100, 200, 300, 400, 500], mode=1)
            time.sleep(0.05)
            cmd, mode, age = rx.get()
            self.assertEqual(cmd, [100, 200, 300, 400, 500])
            self.assertEqual(mode, 1)
            self.assertLess(age, 0.5)

            # emg_live/wifi_link.py の Sender からのパケットも受信できることを確認
            if (EMG_LIVE_DIR / "wifi_link.py").exists():
                sys.path.insert(0, str(EMG_LIVE_DIR))
                import wifi_link  # type: ignore

                s2 = wifi_link.Sender(f"127.0.0.1:{rx.bound_port}")
                s2.seq = 10  # シーケンス前進
                s2.send([10, 20, 30, 40, 50], mode=1)
                time.sleep(0.05)
                cmd2, mode2, _ = rx.get()
                self.assertEqual(cmd2, [10, 20, 30, 40, 50])
                self.assertEqual(mode2, 1)
                s2.sock.close()
            sender.sock.close()
        finally:
            rx.stop()


class TestConfigAndMath(unittest.TestCase):
    def test_config_roundtrip_and_cfg_commands(self) -> None:
        cfg = default_config()
        cfg.fingers[1].usb_serial = "066EFF5555"
        cfg.fingers[1].grip_sign = -1
        cfg.fingers[1].sensor_direction = "CCW"
        cfg.fingers[1].angle_min_deg = -5.0
        cfg.fingers[1].angle_max_deg = 180.0

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            save_config(cfg, p)
            loaded = load_config(p)
        f2 = loaded.get_finger(2)
        assert f2 is not None
        self.assertEqual(f2.usb_serial, "066EFF5555")
        self.assertEqual(f2.grip_sign, -1)
        self.assertEqual(f2.sensor_direction, "CCW")
        cmds = f2.to_cfg_commands()
        self.assertIn("CFG FINGER=2", cmds)
        self.assertIn("CFG SIGN=-1", cmds)
        self.assertIn("CFG SDIR=-1", cmds)
        self.assertIn("CFG AMIN=-5.0", cmds)
        self.assertIn("CFG AMAX=180.0", cmds)
        self.assertIn("CFG RDAMP=0.200", cmds)
        self.assertIn("CFG RDMAX=0.400", cmds)

    def test_host_output_slew_cap_and_estop(self) -> None:
        caps = [400, 400, 400, 400, 400]
        # 50Hz (dt=0.02s), slew=3000/s -> 1ステップ最大 +60
        out, mode = compute_host_output([1000, 50, 0, 0, 0], 1, True, [0.0] * 5, caps, 3000.0, 0.02)
        self.assertEqual(mode, 1)
        self.assertAlmostEqual(out[0], 60.0)
        self.assertAlmostEqual(out[1], 50.0)

        # 減少は即時反映
        out2, mode2 = compute_host_output([10, 0, 0, 0, 0], 1, True, [300.0, 50.0, 0, 0, 0], caps, 3000.0, 0.02)
        self.assertEqual(mode2, 1)
        self.assertAlmostEqual(out2[0], 10.0)
        self.assertAlmostEqual(out2[1], 0.0)

        # タイムアウトまたは ESTOP で即脱力
        out3, mode3 = compute_host_output([500] * 5, 1, False, [300.0] * 5, caps, 3000.0, 0.02)
        self.assertEqual((out3, mode3), ([0.0] * 5, 0))
        out4, mode4 = compute_host_output([500] * 5, 1, True, [300.0] * 5, caps, 3000.0, 0.02, estop=True)
        self.assertEqual((out4, mode4), ([0.0] * 5, 0))

    def test_response_curves_and_gains(self) -> None:
        # 1. 対数カーブ: 0 -> 0, 700 * 1.43 >= 1000 -> cap(400), 低域は線形より高く立ち上がる
        y0 = apply_response_curve(0, cap=400, gain=1.43, curve="log", curve_param=10.0)
        y_low_log = apply_response_curve(100, cap=400, gain=1.43, curve="log", curve_param=10.0)
        y_low_lin = apply_response_curve(100, cap=400, gain=1.43, curve="linear")
        y_max = apply_response_curve(700, cap=400, gain=1.43, curve="log", curve_param=10.0)
        self.assertAlmostEqual(y0, 0.0)
        self.assertGreater(y_low_log, y_low_lin * 2.0)
        self.assertAlmostEqual(y_max, 400.0, places=3)

        # 2. ガンマカーブ (0.5 = sqrt): u=0.25 -> y=0.5 -> cap*0.5 = 200
        y_gam = apply_response_curve(250, cap=400, gain=1.0, curve="gamma", curve_param=0.5)
        self.assertAlmostEqual(y_gam, 200.0, places=4)

        # 3. デッドバンド以下は 0
        self.assertEqual(apply_response_curve(15, cap=400, gain=1.43, curve="log", curve_param=10.0, deadband=15.0), 0.0)
        self.assertGreater(apply_response_curve(20, cap=400, gain=1.43, curve="log", curve_param=10.0, deadband=15.0), 0.0)

        # 4. 全体倍率 × 指別倍率 & プレビュー表
        cfg = default_config()
        cfg.host.global_gain = 1.43
        cfg.host.curve = "log"
        cfg.host.curve_param = 10.0
        cfg.fingers[1].gain = 1.2
        cfg.fingers[1].curve = "gamma"
        cfg.fingers[1].curve_param = 0.5
        cap, gain, cv, cp, db = resolve_finger_mapping(cfg, cfg.fingers[1])
        self.assertAlmostEqual(gain, 1.43 * 1.2, places=4)
        self.assertEqual(cv, "gamma")
        self.assertAlmostEqual(cp, 0.5)
        preview = format_curve_preview(cfg)
        self.assertIn("log(10)", preview)
        self.assertIn("gamma(0.5)", preview)


class TestBoardManagerIntegration(unittest.TestCase):
    def test_5_boards_connect_sync_align_broadcast(self) -> None:
        cfg = default_config()
        fake_ports: list[DetectedPort] = []
        fake_serials: dict[str, FakeSTM32Serial] = {}

        for fid in range(1, 6):
            sn = f"STLINK-SN-00{fid}"
            dev = f"/dev/ttyFAKE{fid}"
            cfg.fingers[fid - 1].usb_serial = sn
            cfg.fingers[fid - 1].sensor_direction = "CW" if fid % 2 else "CCW"
            fake_ports.append(DetectedPort(dev, sn, "STLink", 0x0483, 0x374B))

        def serial_factory(port: str, baud: int) -> FakeSTM32Serial:
            fid = int(port[-1])
            s = FakeSTM32Serial(port, baud, direction="CW" if fid % 2 else "CCW")
            fake_serials[port] = s
            return s

        events: list[tuple[int, str]] = []
        mgr = BoardManager(
            cfg,
            serial_factory=serial_factory,
            port_scanner=lambda **kw: fake_ports,
            on_event=lambda f, ln: events.append((f, ln)),
        )
        try:
            ids, warns = mgr.connect()
            self.assertEqual(ids, [1, 2, 3, 4, 5])
            self.assertEqual(warns, [])

            sync = mgr.sync_all_configs()
            for fid in range(1, 6):
                self.assertTrue(sync[fid][0], f"finger {fid} sync failed: {sync[fid][1]}")

            align = mgr.align_all(full=False)
            for fid in range(1, 6):
                self.assertTrue(align[fid].ok)
                self.assertTrue(align[fid].preset_dir)

            mgr.broadcast_frame([100, 200, 300, 400, 500], mode=1)
            time.sleep(0.08)

            for fid in range(1, 6):
                s = fake_serials[f"/dev/ttyFAKE{fid}"]
                self.assertGreaterEqual(len(s.frames_received), 1)
                self.assertEqual(s.frames_received[-1][2], [100, 200, 300, 400, 500])

            self.assertTrue(mgr.all_ready())
            table = mgr.format_status_table([100, 200, 300, 400, 500], [100, 200, 300, 400, 500])
            self.assertIn("親指", table)
            self.assertIn("RUN", table)

            mgr.stop_all()
            time.sleep(0.05)
            self.assertTrue(any("#STOP USER_STOP" in ln for _, ln in events))
        finally:
            mgr.close_all()


if __name__ == "__main__":
    unittest.main()
