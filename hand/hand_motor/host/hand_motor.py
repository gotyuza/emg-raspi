#!/usr/bin/env python3
"""
hand_motor.py — 筋電義手 モーター駆動側（Raspberry Pi 3 / PC 共通）統合 CLI ツール

推定側 Raspberry Pi 5 (emg_live/live_infer.py --send <IP>:5010) から Wi-Fi (UDP) で
指 5 本の指令 (0..1000) を受け取り、ST-LINK/V2-1 (VID 0483 / PID 374B) の USB 固有番号で
識別した 5 台の B-G431B-ESC1 ボードを統括制御・監視する。

依存パッケージ: pyserial のみ（Python 3.9+）

主な使い方:
  python3 hand_motor.py                       # 統合対話シェルを起動（既定）
  python3 hand_motor.py scan                  # 接続中の ST-LINK ボード一覧
  python3 hand_motor.py setup                 # USB 固有番号と指 1..5 の割当ウィザード
  python3 hand_motor.py init                  # 設定同期＋一括位置合わせ (I)＋原点設定
  python3 hand_motor.py calibrate 2           # 人差し指の方向・向き・可動域(完全伸展〜完全屈曲)計測
  python3 hand_motor.py test --hold 2 200     # 単体ホールド試験
  python3 hand_motor.py test --sweep 2 --max 400 --sec 10
  python3 hand_motor.py run --log run.csv     # 本番 UDP リアルタイム駆動＋監視＋CSV ログ
  python3 hand_motor.py udp-sim               # Pi 5 なしでのループバック試験用 UDP 送信
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

# スクリプト単体実行でも同じフォルダのモジュールを解決できるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from board_manager import BoardConn, BoardManager, scan_stlink_ports
from config import (
    FINGER_NAMES,
    FingerConfig,
    HandConfig,
    default_config,
    load_config,
    save_config,
)
from udp_rx import DEFAULT_PORT, UdpReceiver, UdpTestSender


# ===== ノンブロッキング単一キー読み取り（Linux/macOS/Windows 共通）=====
class KeyPoller:
    """run モード中に Enter なしで 1 文字キー操作を受け取る（非 TTY 環境では無害に無効化）。"""

    def __init__(self) -> None:
        self._active = False
        self._is_win = os.name == "nt"
        self._fd: Optional[int] = None
        self._old_term = None

    def __enter__(self) -> "KeyPoller":
        if not sys.stdin.isatty():
            return self
        if self._is_win:
            self._active = True
        else:
            try:
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._old_term = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
                self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, *args: object) -> None:
        if not self._active:
            return
        if not self._is_win and self._fd is not None and self._old_term is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            except Exception:
                pass
        self._active = False

    def poll(self) -> Optional[str]:
        if not self._active:
            return None
        if self._is_win:
            import msvcrt

            if msvcrt.kbhit():
                try:
                    return msvcrt.getwch()
                except Exception:
                    return None
            return None
        import select

        if self._fd is None:
            return None
        r, _, _ = select.select([self._fd], [], [], 0.0)
        if r:
            try:
                return os.read(self._fd, 1).decode("utf-8", errors="ignore")
            except Exception:
                return None
        return None


# ===== 応答カーブ＆ホスト側スルーレート計算 =====
def apply_response_curve(
    raw_cmd: float,
    cap: float,
    gain: float = 1.0,
    curve: str = "linear",
    curve_param: float = 10.0,
    deadband: float = 0.0,
) -> float:
    """
    UDP 受信値 (0..1000) を、デッドバンド → 倍率 → 非線形カーブ → 上限 cap に変換する。
      - linear: y = u
      - log   : y = ln(1 + k*u) / ln(1 + k)   (k > 0: 値が大きいほど低域で素早く立ち上がる)
      - gamma : y = u ** gamma                (0 < gamma < 1 で低域敏感、gamma > 1 で低域鈍感)
    """
    x = float(raw_cmd)
    db = max(0.0, min(500.0, float(deadband)))
    if x <= db or cap <= 0 or gain <= 0:
        return 0.0
    span = max(1.0, 1000.0 - db)
    u = max(0.0, min(1.0, ((x - db) / span) * float(gain)))
    if u <= 0.0:
        return 0.0

    cv = str(curve).strip().lower()
    if cv == "log":
        k = max(0.01, float(curve_param))
        y = math.log1p(k * u) / math.log1p(k)
    elif cv == "gamma":
        g = max(0.01, float(curve_param))
        y = u ** g
    else:
        y = u
    return float(cap) * max(0.0, min(1.0, y))


def resolve_finger_mapping(
    cfg: HandConfig,
    fcfg: FingerConfig,
    global_gain_override: Optional[float] = None,
    curve_override: Optional[str] = None,
    curve_param_override: Optional[float] = None,
    deadband_override: Optional[float] = None,
    cap_override: Optional[int] = None,
) -> Tuple[int, float, str, float, float]:
    """(cap, total_gain, curve, curve_param, deadband) を解決する。"""
    cap = cap_override if cap_override is not None else fcfg.cmd_cap
    g_global = global_gain_override if global_gain_override is not None else cfg.host.global_gain
    total_gain = max(0.0, g_global * fcfg.gain)
    cv = curve_override if curve_override is not None else (fcfg.curve or cfg.host.curve)
    cp = (
        curve_param_override
        if curve_param_override is not None
        else (fcfg.curve_param if fcfg.curve_param is not None else cfg.host.curve_param)
    )
    db = (
        deadband_override
        if deadband_override is not None
        else (fcfg.input_deadband if fcfg.input_deadband is not None else cfg.host.input_deadband)
    )
    return cap, total_gain, cv, cp, db


def format_curve_preview(cfg: HandConfig) -> str:
    """現在の感度・カーブ設定で入力 0..1000 が各指でいくつに変換されるかを表形式で返す。"""
    test_in = [0, 50, 100, 200, 350, 500, 700, 1000]
    lines = [
        f"全体設定: global_gain={cfg.host.global_gain:.2f}  curve={cfg.host.curve}({cfg.host.curve_param:g})"
        f"  deadband={cfg.host.input_deadband:g}",
        "指        倍率  カーブ         上限 | " + " ".join(f"{v:4d}" for v in test_in),
    ]
    for fcfg in cfg.fingers:
        cap, gain, cv, cp, db = resolve_finger_mapping(cfg, fcfg)
        cv_txt = f"{cv}({cp:g})" if cv != "linear" else "linear"
        outs = [apply_response_curve(v, cap, gain, cv, cp, db) for v in test_in]
        lines.append(
            f"{fcfg.finger}:{fcfg.name:<6s} {gain:4.2f}  {cv_txt:<13s} {cap:4d} | "
            + " ".join(f"{o:4.0f}" for o in outs)
        )
    return "\n".join(lines)


def compute_host_output(
    rx_cmd: Sequence[int],
    mode: int,
    alive: bool,
    prev_out: Sequence[float],
    caps: Sequence[int],
    slew_per_sec: float,
    dt: float,
    estop: bool = False,
    gains: Optional[Sequence[float]] = None,
    curves: Optional[Sequence[str]] = None,
    curve_params: Optional[Sequence[float]] = None,
    deadbands: Optional[Sequence[float]] = None,
) -> Tuple[List[float], int]:
    """UDP 指令から STM32 送信用の出力 (0..1000 × 5) と mode を計算する。"""
    if estop or not alive or mode != 1:
        return [0.0] * 5, 0
    step_up = max(0.0, slew_per_sec * dt)
    out = [0.0] * 5
    for i in range(5):
        if gains is None and curves is None and deadbands is None:
            tgt = float(max(0, min(caps[i], rx_cmd[i])))
        else:
            g = gains[i] if gains is not None else 1.0
            cv = curves[i] if curves is not None else "linear"
            cp = curve_params[i] if curve_params is not None else 10.0
            db = deadbands[i] if deadbands is not None else 0.0
            tgt = apply_response_curve(rx_cmd[i], caps[i], gain=g, curve=cv, curve_param=cp, deadband=db)
        if tgt > prev_out[i]:
            out[i] = min(tgt, prev_out[i] + step_up)
        else:
            out[i] = tgt  # 減少（緩める側）は即時反映
    return out, 1


# ===== 共通ヘルパ =====
def parse_finger_list(spec: Optional[str]) -> Optional[List[int]]:
    if not spec or spec.strip().lower() == "all":
        return None
    out: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        f = int(tok)
        if not (1 <= f <= 5):
            raise ValueError(f"指番号は 1〜5 で指定してください: {f}")
        if f not in out:
            out.append(f)
    return out or None


def prompt_yn(msg: str, default: bool = True) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    ans = input(msg + suffix).strip().lower()
    if not ans:
        return default
    return ans in ("y", "yes")


def read_live_angle_until_enter(conn: BoardConn) -> Tuple[Optional[float], Optional[float]]:
    """
    Enter が押されるまで現在角度と最大角度をリアルタイム表示し、(終了時角度, 最大角度) を返す。
    """
    if not sys.stdin.isatty():
        input()
        tel, age = conn.telemetry()
        if tel is None or age > 1.5:
            return None, None
        return tel.angle_deg, tel.angle_deg

    cur_ang: Optional[float] = None
    peak_ang: Optional[float] = None
    with KeyPoller() as kp:
        while True:
            key = kp.poll()
            if key in ("\r", "\n"):
                break
            tel, age = conn.telemetry()
            if tel is not None and age <= 1.5:
                cur_ang = tel.angle_deg
                peak_ang = cur_ang if peak_ang is None else max(peak_ang, cur_ang)
                print(
                    f"\r  現在角度: {cur_ang:+7.1f} deg | 最大角度: {peak_ang:+7.1f} deg  (位置が決まったら Enter) ",
                    end="",
                    flush=True,
                )
            time.sleep(0.05)
    print()
    return cur_ang, peak_ang


# ===== サブコマンド実装 =====
def cmd_scan(cfg: HandConfig, include_all: bool = False) -> None:
    ports = scan_stlink_ports(vid=cfg.host.usb_vid, pid=cfg.host.usb_pid, include_all=include_all)
    serial_to_finger = {
        f.usb_serial: f"{f.finger}:{f.name}"
        for f in cfg.fingers
        if f.usb_serial.strip()
    }
    if not ports:
        print("ST-LINK/V2-1 (VID 0483 / PID 374B) のボードが見つかりません。")
        if not include_all:
            print("  ヒント: すべてのシリアルポートを見るには `scan --all` を実行してください。")
        return
    print(f"検出されたポート ({len(ports)} 台):")
    print(f"  {'ポート':<20s} {'USB固有番号(ST-LINK)':<28s} {'割当済みの指':<12s} 説明")
    for p in ports:
        assigned = serial_to_finger.get(p.serial_number, "(未割当)")
        print(f"  {p.device:<20s} {p.serial_number or '(なし)':<28s} {assigned:<12s} {p.description}")


def cmd_setup(cfg: HandConfig, cfg_path: Path) -> None:
    print("=== ST-LINK USB 固有番号 ↔ 指 (1〜5) 登録ウィザード ===")
    print("登録方式を選んでください:")
    print("  1) 1台ずつ USB を挿して自動識別する（おすすめ・取り違え防止）")
    print("  2) 今つながっているボード一覧から指番号を選ぶ")
    choice = input("番号 [1/2] (既定 1): ").strip() or "1"

    if choice == "1":
        print("\nまず、登録したい指のボードをすべて抜いた状態にしてください（すでに抜いてあればそのまま）。")
        input("準備ができたら Enter を押してください...")
        known = {p.serial_number for p in scan_stlink_ports(cfg.host.usb_vid, cfg.host.usb_pid) if p.serial_number}
        print(f"現在の接続数: {len(known)} 台\n")

        for fid in range(1, 6):
            fcfg = cfg.get_finger(fid)
            assert fcfg is not None
            cur = fcfg.usb_serial or "(未登録)"
            print(f"--- 指 {fid} ({fcfg.name}) [現在: {cur}] ---")
            ans = input("この指のボードを USB に挿して Enter（スキップは s + Enter）: ").strip().lower()
            if ans == "s":
                continue
            found_sn = ""
            for _ in range(30):
                now_ports = scan_stlink_ports(cfg.host.usb_vid, cfg.host.usb_pid)
                added = [p for p in now_ports if p.serial_number and p.serial_number not in known]
                if len(added) == 1:
                    found_sn = added[0].serial_number
                    known.add(found_sn)
                    print(f"  ▶ 検出: {added[0].device} / USB固有番号 = {found_sn}")
                    break
                if len(added) > 1:
                    print("  複数台が同時に増えました。1台ずつ挿してください:")
                    for idx, p in enumerate(added, 1):
                        print(f"    {idx}) {p.device}  {p.serial_number}")
                    sel = input("  該当する番号を選んでください: ").strip()
                    if sel.isdigit() and 1 <= int(sel) <= len(added):
                        found_sn = added[int(sel) - 1].serial_number
                        known.add(found_sn)
                        break
                time.sleep(0.1)
            if found_sn:
                fcfg.usb_serial = found_sn
            else:
                print("  新しい ST-LINK が検出できませんでした（スキップします）。")
    else:
        ports = scan_stlink_ports(cfg.host.usb_vid, cfg.host.usb_pid)
        if not ports:
            print("ST-LINK ボードが 1 台も見つかりません。USB 接続を確認してください。")
            return
        for idx, p in enumerate(ports, 1):
            print(f"  {idx}) {p.device:<18s} SN={p.serial_number}")
        print("")
        for p in ports:
            cur_f = next((f.finger for f in cfg.fingers if f.usb_serial == p.serial_number), None)
            hint = f" [現在: 指{cur_f}]" if cur_f else ""
            ans = input(f"ポート {p.device} (SN={p.serial_number}){hint} の指番号 (1..5, 空でスキップ): ").strip()
            if ans.isdigit() and 1 <= int(ans) <= 5:
                fid = int(ans)
                # 他の指に同じ SN が入っていればクリア
                for f in cfg.fingers:
                    if f.usb_serial == p.serial_number and f.finger != fid:
                        f.usb_serial = ""
                fcfg = cfg.get_finger(fid)
                if fcfg is not None:
                    fcfg.usb_serial = p.serial_number

    # 推定側 Pi 5 の IP もついでに確認
    cur_ip = cfg.udp.allow_ip or ""
    ip_in = input(f"\n推定側 Pi 5 の IP 制限 (空で制限なし / 現在: {cur_ip or '制限なし'}): ").strip()
    if ip_in:
        cfg.udp.allow_ip = None if ip_in.lower() in ("none", "null", "-") else ip_in

    save_config(cfg, cfg_path)
    print(f"\n設定を保存しました: {cfg_path}")
    cmd_scan(cfg)


def do_sync_and_align(
    mgr: BoardManager,
    cfg: HandConfig,
    cfg_path: Path,
    full: bool = False,
    fingers: Optional[Sequence[int]] = None,
    do_align: bool = True,
) -> bool:
    if not mgr.boards:
        print("接続中のボードがありません。")
        return False

    print("1) 各ボードへ設定 (CFG) を送信します...")
    sync_res = mgr.sync_all_configs()
    all_sync_ok = True
    for fid, (ok, errs) in sync_res.items():
        name = FINGER_NAMES[fid]
        if ok:
            print(f"  指{fid}({name}): CFG OK")
        else:
            all_sync_ok = False
            print(f"  指{fid}({name}): CFG エラー {errs[:2]}")

    if not do_align:
        return all_sync_ok

    print(f"2) 位置合わせ ({'IF: フル掃引' if full else 'I: 事前方向優先・最小回転'}) を 1 台ずつ実行します...")
    print("   ※ モーター用 12V 電源が入っており、すべての指が全開（無負荷）であることを確認してください。")
    align_res = mgr.align_all(full=full, fingers=fingers)
    all_ok = True
    dir_updated = False
    for fid, r in align_res.items():
        name = FINGER_NAMES[fid]
        mode_tag = "高速(方向事前設定)" if r.preset_dir else "フル掃引"
        if r.ok:
            print(
                f"  指{fid}({name}): OK [{mode_tag}] dir={r.direction} "
                f"zero_elec={r.zero_elec} zero_deg={r.zero_deg}"
            )
            fcfg = cfg.get_finger(fid)
            if fcfg and fcfg.sensor_direction == "UNKNOWN" and r.direction in ("CW", "CCW"):
                fcfg.sensor_direction = r.direction
                dir_updated = True
        else:
            all_ok = False
            print(f"  指{fid}({name}): 失敗 ({r.message}) dir={r.direction} pp={r.pp_check}")

    if dir_updated:
        print("\n未設定だったセンサー方向 (CW/CCW) が検出されました。")
        if sys.stdin.isatty() and prompt_yn(f"次回から最小回転アライメントにするため {cfg_path} へ保存しますか？", True):
            save_config(cfg, cfg_path)
            print("保存しました。")
            mgr.sync_all_configs()

    return all_sync_ok and all_ok


def do_calibrate(
    mgr: BoardManager,
    cfg: HandConfig,
    cfg_path: Path,
    finger: int,
    step: str = "all",
) -> None:
    fcfg = cfg.get_finger(finger)
    conn = mgr.boards.get(finger)
    if fcfg is None or conn is None:
        print(f"指 {finger} のボードが接続されていません。")
        return

    print(f"\n=== 指 {finger} ({fcfg.name}) キャリブレーション [{step}] ===")
    conn.apply_config(fcfg)

    def step_dir() -> bool:
        print("\n[1/3] センサー方向 (CW/CCW) と極対数チェック (IF)")
        print("  ※ 電気角 1 周期 (~51°) 回ります。糸に余裕があるか外した状態で行ってください。")
        input("  準備ができたら Enter を押してください...")
        res = conn.align(full=True)
        print(f"  結果: ok={res.ok}, dir={res.direction}, pp_check={res.pp_check}, zero_elec={res.zero_elec}, msg={res.message}")
        if res.direction in ("CW", "CCW"):
            fcfg.sensor_direction = res.direction
            conn.apply_config(fcfg)
            save_config(cfg, cfg_path)
            print(f"  ▶ sensor_direction = {res.direction} を保存しました。")
        if not res.ok and res.direction in ("CW", "CCW"):
            if prompt_yn("  極対数 7 を確認済みなら IA で強制許可しますか？", False):
                conn.approve_pp()
                return True
        return res.ok

    def step_sign() -> None:
        print("\n[2/3] 握り方向 (grip_sign: +1 / -1) の確認")
        tel, _ = conn.telemetry()
        if tel is None or not tel.ready:
            print("  位置合わせが未完了のため、I を実行します...")
            res = conn.align(full=(fcfg.sensor_direction == "UNKNOWN"))
            if not res.ok:
                print(f"  位置合わせ失敗: {res.message}")
                return
        amp_in = input("  確認用に流す電流 [A] (既定 0.15): ").strip()
        amp = float(amp_in) if amp_in else 0.15
        amp = max(0.05, min(0.4, abs(amp)))
        conn.zero_origin()
        print(f"  +{amp:.2f} A を 1.2 秒流します。指が『握る(曲げる)』向きに動くか確認してください...")
        conn.set_manual_torque(+amp)
        time.sleep(1.2)
        tel, _ = conn.telemetry()
        conn.set_manual_torque(0.0)
        time.sleep(0.3)
        conn.stop_motor()
        conn.enable_motor()
        if tel:
            print(f"  終了時の角度変化: {tel.angle_deg:+.1f} deg")
        if prompt_yn("  指は『握る（糸を巻く）』向きに動きましたか？", True):
            fcfg.grip_sign = +1
        else:
            fcfg.grip_sign = -1
        conn.apply_config(fcfg)
        save_config(cfg, cfg_path)
        print(f"  ▶ grip_sign = {fcfg.grip_sign:+d} を保存しました。")

    def step_range() -> None:
        print("\n[3/3] 可動域 (完全伸展 0° 〜 完全屈曲 angle_max_deg) の測定")
        print("  ※ モーターを脱力（空転）状態にします。手でモーター（プーリー）をゆっくり回して糸のたるみを取って計測してください。")
        conn.set_manual_torque(0.0)
        conn.stop_motor()
        time.sleep(0.1)
        input("  1) 指を『完全伸展』にし、手でプーリーを回して糸のたるみが無い状態にしたら Enter を押してください...")
        conn.zero_origin()
        time.sleep(0.15)
        print("  完全伸展 = 0.0 deg として記録しました。")
        print("  2) 次に、指を『完全屈曲』にし、手でプーリーをゆっくり回して糸のたるみが無い状態にして Enter を押してください。")
        cur_ang, peak_ang = read_live_angle_until_enter(conn)
        conn.enable_motor()
        if cur_ang is None:
            print("  テレメトリが取得できませんでした。")
            return
        print(f"  計測結果: Enter 時の角度 = {cur_ang:.1f} deg (計測中の最大 = {peak_ang:.1f} deg)")
        if cur_ang <= 5.0:
            print("  角度が小さすぎます。grip_sign が逆か、エンコーダが動いていません。")
            return
        rec = round(cur_ang, 1)
        val_in = input(f"  angle_max_deg として設定する値 [deg] (Enter で {rec} / 0 でリミット無効): ").strip()
        fcfg.angle_max_deg = float(val_in) if val_in else rec
        conn.apply_config(fcfg)
        save_config(cfg, cfg_path)
        print(f"  ▶ angle_max_deg = {fcfg.angle_max_deg:.1f} deg を保存しました。")

    if step in ("all", "dir"):
        step_dir()
    if step in ("all", "sign"):
        step_sign()
    if step in ("all", "range"):
        step_range()


def do_test(
    mgr: BoardManager,
    finger: int,
    mode: str,
    value: float,
    sec: float,
) -> None:
    if finger not in mgr.boards:
        print(f"指 {finger} が接続されていません。")
        return
    conn = mgr.boards[finger]
    name = FINGER_NAMES[finger]
    conn.last_stop = "-"
    print(f"試験開始: 指{finger}({name}) mode={mode} val={value} sec={sec:.1f}s (Ctrl+C で即停止)")

    t0 = time.monotonic()
    t_print = 0.0
    max_imeas = 0.0
    max_abs_rpm = 0.0
    min_vbus = float("inf")
    max_vbus = 0.0
    fault_seen = False

    def sample_and_print(el: float, cmd_disp: Optional[float] = None) -> None:
        nonlocal t_print, max_imeas, max_abs_rpm, min_vbus, max_vbus, fault_seen
        tel, _ = conn.telemetry()
        if tel is None:
            return
        max_imeas = max(max_imeas, abs(tel.imeas_a))
        max_abs_rpm = max(max_abs_rpm, abs(tel.rpm))
        if tel.vbus_v > 0:
            min_vbus = min(min_vbus, tel.vbus_v)
            max_vbus = max(max_vbus, tel.vbus_v)
        if tel.fault:
            fault_seen = True
        if el - t_print >= 0.15 or tel.fault:
            t_print = el
            c_txt = f"cmd={cmd_disp:5.0f} " if cmd_disp is not None else ""
            reason = f" [{conn.last_stop}]" if conn.last_stop != "-" else ""
            print(
                f"\r  {el:4.1f}s | {c_txt}{tel.state_label():<7s} Itgt={tel.itgt_a:+.2f}A "
                f"Imeas={tel.imeas_a:.2f}A ang={tel.angle_deg:6.1f}deg rpm={tel.rpm:+6.1f} "
                f"V={tel.vbus_v:.1f}V Irms={tel.irms_a:.2f}A{reason}   ",
                end="",
                flush=True,
            )

    try:
        if mode == "torque":
            conn.set_manual_torque(value)
            while (el := time.monotonic() - t0) < sec:
                sample_and_print(el)
                if fault_seen:
                    break
                time.sleep(0.02)
            conn.set_manual_torque(0.0)
        elif mode == "grip":
            conn.set_manual_grip(int(value))
            while (el := time.monotonic() - t0) < sec:
                sample_and_print(el, cmd_disp=value)
                if fault_seen:
                    break
                time.sleep(0.02)
            conn.set_manual_grip(0)
        else:
            # hold または sweep（20ms 周期バイナリフレーム送信）
            nxt = t0
            while (el := time.monotonic() - t0) < sec:
                nxt += 0.02
                if mode == "hold":
                    v = value
                else:  # sweep: 0 -> value -> 0
                    v = value * (1.0 - abs(2.0 * el / sec - 1.0))
                cmd = [0.0] * 5
                cmd[finger - 1] = v
                mgr.broadcast_frame(cmd, mode=1)
                sample_and_print(el, cmd_disp=v)
                if fault_seen:
                    break
                time.sleep(max(0.0, nxt - time.monotonic()))
    except KeyboardInterrupt:
        print("\n中断しました（脱力します）。")
    finally:
        if mode == "torque":
            conn.set_manual_torque(0.0)
        elif mode == "grip":
            conn.set_manual_grip(0)
        else:
            for _ in range(3):
                mgr.release_all()
                time.sleep(0.02)
        v_txt = f"{min_vbus:.2f}..{max_vbus:.2f}V" if math.isfinite(min_vbus) else "-"
        print(f"\n試験終了（ピーク: Imeas={max_imeas:.2f}A, |rpm|={max_abs_rpm:.1f}, VBUS={v_txt}）")
        if fault_seen or conn.last_stop != "-":
            st = conn.query_status(timeout=1.0)
            print(f"  !! FAULT 詳細: last_stop={conn.last_stop}")
            if st:
                print(
                    f"     STM32 #STATUS: last={st.get('last')} fault={st.get('fault')} "
                    f"Imeas={st.get('Imeas')}A Irms30s={st.get('Irms30s')}A "
                    f"rpm={st.get('rpm')} ang={st.get('angle_deg')}deg VBUS={st.get('VBUS')}V Zmis={st.get('Zmis')}"
                )


def do_run(
    mgr: BoardManager,
    cfg: HandConfig,
    udp_port: Optional[int] = None,
    allow_ip: Optional[str] = None,
    max_override: Optional[int] = None,
    gain_override: Optional[float] = None,
    curve_override: Optional[str] = None,
    curve_param_override: Optional[float] = None,
    deadband_override: Optional[float] = None,
    log_csv: Optional[str] = None,
    dry_run: bool = False,
) -> None:
    port = udp_port if udp_port is not None else cfg.udp.port
    allow = allow_ip if allow_ip is not None else cfg.udp.allow_ip
    if gain_override is not None:
        cfg.host.global_gain = max(0.0, min(10.0, float(gain_override)))
    if curve_override is not None:
        cfg.host.curve = curve_override
    if curve_param_override is not None:
        cfg.host.curve_param = max(0.01, min(1000.0, float(curve_param_override)))
    if deadband_override is not None:
        cfg.host.input_deadband = max(0.0, min(500.0, float(deadband_override)))

    dt = 1.0 / max(10.0, cfg.host.loop_hz)
    slew = cfg.host.slew_per_sec
    timeout_s = cfg.udp.timeout_s

    def current_mapping() -> Tuple[List[int], List[float], List[str], List[float], List[float]]:
        caps_l, gains_l, curves_l, cparams_l, dbs_l = [], [], [], [], []
        for fcfg in cfg.fingers:
            cap, g, cv, cp, db = resolve_finger_mapping(cfg, fcfg, cap_override=max_override)
            caps_l.append(cap)
            gains_l.append(g)
            curves_l.append(cv)
            cparams_l.append(cp)
            dbs_l.append(db)
        return caps_l, gains_l, curves_l, cparams_l, dbs_l

    caps, gains, curves, cparams, dbs = current_mapping()

    csv_file = None
    csv_writer = None
    if log_csv:
        p = Path(log_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        csv_file = p.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        header = [
            "t_epoch", "t_rel_s", "udp_mode", "udp_age_ms", "estop",
            "rx1", "rx2", "rx3", "rx4", "rx5",
            "out1", "out2", "out3", "out4", "out5",
        ]
        for fid in range(1, 6):
            header += [f"f{fid}_state", f"f{fid}_itgt", f"f{fid}_imeas", f"f{fid}_ang", f"f{fid}_rpm", f"f{fid}_vbus", f"f{fid}_irms"]
        csv_writer.writerow(header)

    rx = UdpReceiver(port=port, allow_ip=allow)
    rx.start()

    print(f"\n=== UDP リアルタイム駆動を開始します ({'DRY-RUN' if dry_run else f'{len(mgr.boards)}台接続'}) ===")
    print(f"  UDP: 0.0.0.0:{rx.bound_port} (送り元制限: {allow or 'なし'} / タイムアウト: {timeout_s*1000:.0f} ms)")
    print(
        f"  感度: global_gain={cfg.host.global_gain:.2f} curve={cfg.host.curve}({cfg.host.curve_param:g}) "
        f"deadband={cfg.host.input_deadband:g} / 上限: {caps}"
    )
    if log_csv:
        print(f"  CSV ログ保存先: {log_csv}")
    print("  キー操作: [x]緊急停止 [e]解除 [z]原点0° [+/-]全体倍率 [c]カーブ切替 [q/Ctrl+C]終了\n")

    out = [0.0] * 5
    estop = False
    alive_prev: Optional[bool] = None
    t_start = time.monotonic()
    nxt = t_start
    t_rep = t_start
    n_rx_prev = 0

    try:
        with KeyPoller() as kp:
            while True:
                nxt += dt
                key = kp.poll()
                if key:
                    kl = key.lower()
                    if kl == "q":
                        print("\n終了要求を受け取りました（脱力します）。")
                        break
                    elif kl == "x":
                        estop = True
                        if not dry_run:
                            mgr.stop_all()
                        print("\n[ESTOP] 全指を緊急停止しました（解除は e キー）。")
                    elif kl == "e":
                        estop = False
                        if not dry_run:
                            mgr.enable_all()
                        print("\n[ENABLE] 緊急停止/フォルトを解除しました。")
                    elif kl == "z":
                        if not dry_run:
                            mgr.zero_all()
                        print("\n[ZERO] 全指の伸展 0° 原点を再設定しました。")
                    elif key in ("+", "=", "]"):
                        cfg.host.global_gain = round(min(10.0, cfg.host.global_gain + 0.1), 2)
                        caps, gains, curves, cparams, dbs = current_mapping()
                    elif key in ("-", "["):
                        cfg.host.global_gain = round(max(0.1, cfg.host.global_gain - 0.1), 2)
                        caps, gains, curves, cparams, dbs = current_mapping()
                    elif kl == "c":
                        order = ("linear", "log", "gamma")
                        nxt_idx = (order.index(cfg.host.curve) + 1) % len(order) if cfg.host.curve in order else 0
                        cfg.host.curve = order[nxt_idx]
                        if cfg.host.curve == "gamma" and cfg.host.curve_param > 2.0:
                            cfg.host.curve_param = 0.5
                        elif cfg.host.curve == "log" and cfg.host.curve_param < 1.0:
                            cfg.host.curve_param = 10.0
                        caps, gains, curves, cparams, dbs = current_mapping()

                rx_cmd, rx_mode, age = rx.get()
                alive = age < timeout_s
                if alive != alive_prev:
                    print(
                        "\n▶ UDP 受信中：指令に従います" if alive else "\n■ UDP 受信なし：脱力中",
                        flush=True,
                    )
                    alive_prev = alive

                out, send_mode = compute_host_output(
                    rx_cmd=rx_cmd,
                    mode=rx_mode,
                    alive=alive,
                    prev_out=out,
                    caps=caps,
                    slew_per_sec=slew,
                    dt=dt,
                    estop=estop,
                    gains=gains,
                    curves=curves,
                    curve_params=cparams,
                    deadbands=dbs,
                )

                if not dry_run:
                    if send_mode == 1:
                        mgr.broadcast_frame(out, mode=1)
                    else:
                        mgr.release_all()

                now = time.monotonic()
                if csv_writer is not None:
                    row: List[object] = [
                        f"{time.time():.3f}",
                        f"{now - t_start:.3f}",
                        rx_mode,
                        f"{age*1000:.1f}" if math.isfinite(age) else "inf",
                        1 if estop else 0,
                        *rx_cmd,
                        *[round(v, 1) for v in out],
                    ]
                    for fid in range(1, 6):
                        conn = mgr.boards.get(fid)
                        tel, tage = conn.telemetry() if conn else (None, float("inf"))
                        if tel and tage <= 1.5:
                            row += [
                                tel.state_label(),
                                f"{tel.itgt_a:.3f}",
                                f"{tel.imeas_a:.3f}",
                                f"{tel.angle_deg:.1f}",
                                f"{tel.rpm:.1f}",
                                f"{tel.vbus_v:.2f}",
                                f"{tel.irms_a:.3f}",
                            ]
                        else:
                            row += ["-", "", "", "", "", "", ""]
                    csv_writer.writerow(row)

                if now - t_rep >= 0.5:
                    rx_cnt, lost_cnt, drop_cnt, src_ip = rx.stats()
                    hz = (rx_cnt - n_rx_prev) / max(1e-3, now - t_rep)
                    age_txt = f"{age*1000:5.0f}ms" if math.isfinite(age) else "   inf"
                    es_txt = " [ESTOP]" if estop else ""
                    if sys.stdout.isatty():
                        sys.stdout.write("\x1b[2J\x1b[H")
                    print(
                        f"UDP {hz:4.0f}Hz | lost={lost_cnt} drop={drop_cnt} | src={src_ip or '-'} "
                        f"| age={age_txt} | mode={rx_mode}{es_txt}"
                    )
                    print(
                        f"感度: gain={cfg.host.global_gain:.2f}  curve={cfg.host.curve}({cfg.host.curve_param:g})  "
                        f"deadband={cfg.host.input_deadband:g}  caps={caps}"
                    )
                    print(mgr.format_status_table(rx_cmd=rx_cmd, out_cmd=out))
                    print("\nキー: [x]緊急停止 [e]解除 [z]原点0° [+/-]倍率 [c]カーブ [q/Ctrl+C]終了", flush=True)
                    t_rep = now
                    n_rx_prev = rx_cnt

                sleep_s = nxt - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    nxt = time.monotonic()
    except KeyboardInterrupt:
        print("\n停止します（脱力を送ります）。")
    finally:
        rx.stop()
        if not dry_run:
            for _ in range(3):
                mgr.release_all()
                time.sleep(0.02)
        if csv_file is not None:
            csv_file.close()
            print(f"CSV ログを保存しました: {log_csv}")


def run_shell(cfg: HandConfig, cfg_path: Path) -> None:
    def on_event(fid: int, line: str) -> None:
        if line.startswith("#STOP") or line.startswith("#CLEAR") or line.startswith("#FATAL"):
            print(f"\n[イベント 指{fid}({FINGER_NAMES[fid]})] {line}", flush=True)

    mgr = BoardManager(cfg, on_event=on_event)

    print("============================================================")
    print("  筋電義手 モーター制御 統合コンソール (hand_motor.py)")
    print(f"  設定ファイル: {cfg_path}")
    print("  'help' でコマンド一覧を表示します")
    print("============================================================")

    ids, warns = mgr.connect()
    if ids:
        print(f"自動接続: 指 {ids}")
    for w in warns:
        print(f"  注意: {w}")

    help_text = """
利用可能なコマンド:
  scan [--all]                      ST-LINK ボード一覧表示
  setup                             USB 固有番号 ↔ 指番号の登録ウィザード
  connect [1,2,...]                 設定に基づきボードを再接続
  sync                              設定ファイルの内容を全ボードへ CFG 送信
  align [all|1,2,...] [full]        位置合わせ (I / full=IF)＋伸展 0° 原点設定
  zero                              全ボードの現在位置を伸展 0° 原点に設定
  status                            5 指の最新テレメトリ表を表示
  calibrate <指> [all|dir|sign|range]       キャリブレーション支援
  hold <指> <0..1000> [秒]          指令フレームで単体ホールド試験
  sweep <指> [max=400] [秒=10]      0→max→0 三角波スイープ試験
  torque <指> <電流A> [秒=2]        生電流の単体試験
  grip <指> <0..1000> [秒=3]        G コマンド (可動域リミット込み) 単体試験
  gain [倍率 | <指> <倍率>]         全体倍率または指ごとの倍率を設定 (例: gain 1.43 / gain 2 1.2)
  curve [linear|log|gamma] [強さ] [<指>]  応答カーブ設定＆入出力プレビュー表を表示 (例: curve log 10)
  deadband <値> [<指>]              入力デッドバンド設定 (例: deadband 15)
  cap [上限 | <指> <上限>]          出力上限 cmd_cap (0..1000) を全体または指ごとに設定
  damp [値 | <指> <値>]             復元ダンピング RDAMP [A/100rpm] を全体または指ごとに設定＋即時反映 (0で無効)
  run [--log file.csv] [--max 400] [--gain 1.43] [--curve log]  本番 UDP リアルタイム駆動を開始
  stop / enable                     全指緊急停止 (X) / 解除 (E)
  raw <指> <文字列>                 指定ボードへ生コマンド送信 (例: raw 2 S)
  save                              現在の設定を保存
  quit / exit                       脱力して終了
"""

    try:
        while True:
            try:
                line = input("hand> ").strip()
            except EOFError:
                break
            if not line:
                continue
            try:
                args = shlex.split(line)
            except ValueError as e:
                print(f"構文エラー: {e}")
                continue
            cmd = args[0].lower()
            rest = args[1:]

            try:
                if cmd in ("quit", "exit", "q"):
                    break
                elif cmd in ("help", "h", "?"):
                    print(help_text)
                elif cmd == "scan":
                    cmd_scan(cfg, include_all="--all" in rest)
                elif cmd == "setup":
                    mgr.close_all()
                    cmd_setup(cfg, cfg_path)
                    ids, warns = mgr.connect()
                    print(f"再接続: 指 {ids}")
                    for w in warns:
                        print(f"  注意: {w}")
                elif cmd == "connect":
                    flist = parse_finger_list(rest[0]) if rest else None
                    ids, warns = mgr.connect(only_fingers=flist)
                    print(f"接続完了: 指 {ids}")
                    for w in warns:
                        print(f"  注意: {w}")
                elif cmd == "sync":
                    do_sync_and_align(mgr, cfg, cfg_path, do_align=False)
                elif cmd == "align":
                    full = "full" in [r.lower() for r in rest]
                    flist = None
                    for r in rest:
                        if r.lower() not in ("full", "all"):
                            flist = parse_finger_list(r)
                    do_sync_and_align(mgr, cfg, cfg_path, full=full, fingers=flist, do_align=True)
                elif cmd == "zero":
                    res = mgr.zero_all()
                    for fid, deg in res.items():
                        print(f"  指{fid}({FINGER_NAMES[fid]}): zero_deg={deg}")
                elif cmd in ("status", "st", "s"):
                    print(mgr.format_status_table())
                elif cmd == "calibrate" and len(rest) >= 1:
                    fid = int(rest[0])
                    step = rest[1] if len(rest) >= 2 else "all"
                    do_calibrate(mgr, cfg, cfg_path, fid, step=step)
                elif cmd == "hold" and len(rest) >= 2:
                    do_test(mgr, int(rest[0]), "hold", float(rest[1]), float(rest[2]) if len(rest) >= 3 else 3.0)
                elif cmd == "sweep" and len(rest) >= 1:
                    do_test(
                        mgr,
                        int(rest[0]),
                        "sweep",
                        float(rest[1]) if len(rest) >= 2 else 400.0,
                        float(rest[2]) if len(rest) >= 3 else 10.0,
                    )
                elif cmd == "torque" and len(rest) >= 2:
                    do_test(mgr, int(rest[0]), "torque", float(rest[1]), float(rest[2]) if len(rest) >= 3 else 2.0)
                elif cmd == "grip" and len(rest) >= 2:
                    do_test(mgr, int(rest[0]), "grip", float(rest[1]), float(rest[2]) if len(rest) >= 3 else 3.0)
                elif cmd == "gain":
                    if len(rest) == 0:
                        print(format_curve_preview(cfg))
                    elif len(rest) == 1:
                        cfg.host.global_gain = max(0.0, min(10.0, float(rest[0])))
                        print(format_curve_preview(cfg))
                    else:
                        fid = int(rest[0])
                        fcfg = cfg.get_finger(fid)
                        if fcfg is None:
                            print(f"指番号は 1〜5 で指定してください: {fid}")
                        else:
                            fcfg.gain = max(0.0, min(10.0, float(rest[1])))
                            print(format_curve_preview(cfg))
                elif cmd == "curve":
                    if len(rest) == 0:
                        print(format_curve_preview(cfg))
                    else:
                        cv = rest[0].lower()
                        if cv not in ("linear", "log", "gamma", "default"):
                            print("カーブは linear / log / gamma（指別リセットは default）を指定してください。")
                        else:
                            param = float(rest[1]) if len(rest) >= 2 and rest[1].lower() != "default" else None
                            fid = int(rest[2]) if len(rest) >= 3 else None
                            if fid is not None:
                                fcfg = cfg.get_finger(fid)
                                if fcfg is None:
                                    print(f"指番号は 1〜5 で指定してください: {fid}")
                                else:
                                    fcfg.curve = "" if cv == "default" else cv
                                    fcfg.curve_param = None if cv == "default" else param
                            else:
                                cfg.host.curve = "linear" if cv == "default" else cv
                                if param is not None:
                                    cfg.host.curve_param = max(0.01, min(1000.0, param))
                                elif cfg.host.curve == "gamma" and cfg.host.curve_param > 2.0:
                                    cfg.host.curve_param = 0.5
                                elif cfg.host.curve == "log" and cfg.host.curve_param < 1.0:
                                    cfg.host.curve_param = 10.0
                            print(format_curve_preview(cfg))
                elif cmd == "deadband":
                    if len(rest) == 0:
                        print(format_curve_preview(cfg))
                    elif len(rest) == 1:
                        cfg.host.input_deadband = max(0.0, min(500.0, float(rest[0])))
                        print(format_curve_preview(cfg))
                    else:
                        fid = int(rest[1])
                        fcfg = cfg.get_finger(fid)
                        if fcfg is None:
                            print(f"指番号は 1〜5 で指定してください: {fid}")
                        else:
                            fcfg.input_deadband = None if rest[0].lower() == "default" else max(0.0, min(500.0, float(rest[0])))
                            print(format_curve_preview(cfg))
                elif cmd == "cap":
                    if len(rest) == 0:
                        print(format_curve_preview(cfg))
                    elif len(rest) == 1:
                        v = max(0, min(1000, int(rest[0])))
                        for f in cfg.fingers:
                            f.cmd_cap = v
                        print(format_curve_preview(cfg))
                    else:
                        fid = int(rest[0])
                        fcfg = cfg.get_finger(fid)
                        if fcfg is None:
                            print(f"指番号は 1〜5 で指定してください: {fid}")
                        else:
                            fcfg.cmd_cap = max(0, min(1000, int(rest[1])))
                            print(format_curve_preview(cfg))
                elif cmd == "damp":
                    if len(rest) == 0:
                        for f in cfg.fingers:
                            print(
                                f"  指{f.finger}({f.name}): RDAMP={f.ret_damp_a_per_100rpm:.3f} A/100rpm"
                                f"  RDMAX={f.ret_damp_max_a:.2f} A"
                            )
                    elif len(rest) == 1:
                        v = max(0.0, min(2.0, float(rest[0])))
                        for f in cfg.fingers:
                            f.ret_damp_a_per_100rpm = v
                            if f.finger in mgr.boards:
                                mgr.boards[f.finger].send_command(f"CFG RDAMP={v:.3f}", expect_prefixes=("#CFG ", "#ERR "), timeout=0.8)
                        print(f"全指の復元ダンピングを RDAMP={v:.3f} A/100rpm に設定・反映しました（永続化は save）")
                    else:
                        fid = int(rest[0])
                        fcfg = cfg.get_finger(fid)
                        if fcfg is None:
                            print(f"指番号は 1〜5 で指定してください: {fid}")
                        else:
                            v = max(0.0, min(2.0, float(rest[1])))
                            fcfg.ret_damp_a_per_100rpm = v
                            if fid in mgr.boards:
                                mgr.boards[fid].send_command(f"CFG RDAMP={v:.3f}", expect_prefixes=("#CFG ", "#ERR "), timeout=0.8)
                            print(f"指{fid}({fcfg.name}) の復元ダンピングを RDAMP={v:.3f} A/100rpm に設定・反映しました（永続化は save）")
                elif cmd == "run":
                    log_path = None
                    max_ov = None
                    gain_ov = None
                    curve_ov = None
                    cp_ov = None
                    db_ov = None
                    dry = "--dry-run" in rest
                    for i, tok in enumerate(rest):
                        if tok == "--log" and i + 1 < len(rest):
                            log_path = rest[i + 1]
                        elif tok == "--max" and i + 1 < len(rest):
                            max_ov = int(rest[i + 1])
                        elif tok == "--gain" and i + 1 < len(rest):
                            gain_ov = float(rest[i + 1])
                        elif tok == "--curve" and i + 1 < len(rest):
                            curve_ov = rest[i + 1]
                        elif tok == "--curve-param" and i + 1 < len(rest):
                            cp_ov = float(rest[i + 1])
                        elif tok == "--deadband" and i + 1 < len(rest):
                            db_ov = float(rest[i + 1])
                    do_run(
                        mgr,
                        cfg,
                        max_override=max_ov,
                        gain_override=gain_ov,
                        curve_override=curve_ov,
                        curve_param_override=cp_ov,
                        deadband_override=db_ov,
                        log_csv=log_path,
                        dry_run=dry,
                    )
                elif cmd in ("stop", "x"):
                    mgr.stop_all()
                    print("全指に緊急停止 (X) を送信しました。")
                elif cmd in ("enable", "e"):
                    mgr.enable_all()
                    print("全指に運転許可 (E) を送信しました。")
                elif cmd == "raw" and len(rest) >= 2:
                    fid = int(rest[0])
                    conn = mgr.boards.get(fid)
                    if conn is None:
                        print(f"指 {fid} は未接続です。")
                    else:
                        raw_cmd = " ".join(rest[1:])
                        lines = conn.send_command(raw_cmd, timeout=1.0)
                        for ln in lines:
                            print(f"  [{fid}] {ln}")
                        if not lines:
                            print("  (返事なし)")
                elif cmd == "save":
                    save_config(cfg, cfg_path)
                    print(f"保存しました: {cfg_path}")
                else:
                    print(f"不明または引数不足のコマンドです: {line} ('help' を参照)")
            except Exception as e:
                print(f"エラー: {e}")
    except KeyboardInterrupt:
        print("\n終了します。")
    finally:
        mgr.close_all()


def cmd_udp_sim(dest: str, max_val: int, hz: float) -> None:
    sender = UdpTestSender(dest)
    print(f"{sender.dest} へダミー UDP 指令 (0..{max_val}, {hz:.0f} Hz) を送信します (Ctrl+C で脱力終了)")
    t0 = time.monotonic()
    dt = 1.0 / max(1.0, hz)
    try:
        while True:
            el = time.monotonic() - t0
            vals = [max_val * (1.0 - abs(((el / 4.0 + i / 5.0) % 1.0) * 2.0 - 1.0)) for i in range(5)]
            sender.send(vals, mode=1)
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\n脱力を送って終了します。")
    finally:
        sender.close()


def build_parser() -> argparse.ArgumentParser:
    default_cfg_path = str(Path(__file__).resolve().parent / "config.json")
    ap = argparse.ArgumentParser(description="筋電義手 モーター側 (Pi 3 / PC) 統合 CLI ツール")
    ap.add_argument("-c", "--config", default=default_cfg_path, help=f"設定 JSON ファイル (既定: {default_cfg_path})")
    sub = ap.add_subparsers(dest="subcmd")

    p_scan = sub.add_parser("scan", help="接続中の ST-LINK/V2-1 ボード一覧を表示")
    p_scan.add_argument("--all", action="store_true", help="ST-LINK 以外の全シリアルポートも表示")

    sub.add_parser("setup", help="USB 固有番号 ↔ 指 (1..5) の登録ウィザード")

    p_init = sub.add_parser("init", help="設定同期 (CFG)＋位置合わせ (I)＋原点設定")
    p_init.add_argument("--full", action="store_true", help="方向掃引ありのフル位置合わせ (IF) を実行")
    p_init.add_argument("--fingers", default="all", help="対象指 (例: 1,2,3 / 既定 all)")
    p_init.add_argument("--sync-only", action="store_true", help="位置合わせせず CFG 同期のみ")

    p_cal = sub.add_parser("calibrate", help="指定指のキャリブレーション (方向・向き・可動域)")
    p_cal.add_argument("finger", type=int, choices=[1, 2, 3, 4, 5], help="対象の指 (1=親指..5=小指)")
    p_cal.add_argument("--step", choices=["all", "dir", "sign", "range"], default="all")

    p_test = sub.add_parser("test", help="モーター単体テスト")
    g = p_test.add_mutually_exclusive_group(required=True)
    g.add_argument("--hold", nargs=2, type=float, metavar=("指", "指令"), help="指令フレームで一定値保持 (0..1000)")
    g.add_argument("--sweep", type=int, metavar="指", help="0→--max→0 三角波スイープ")
    g.add_argument("--torque", nargs=2, type=float, metavar=("指", "電流A"), help="生電流指令 (可動域リミットなし)")
    g.add_argument("--grip", nargs=2, type=float, metavar=("指", "指令"), help="G コマンド (可動域リミット込み)")
    p_test.add_argument("--max", type=float, default=400.0, help="--sweep の最大指令 (0..1000)")
    p_test.add_argument("--sec", type=float, default=None, help="実行秒数")
    p_test.add_argument("--no-align", action="store_true", help="開始前の位置合わせ確認を省略")

    p_run = sub.add_parser("run", help="本番 UDP リアルタイム駆動モード")
    p_run.add_argument("--port", type=int, default=None, help="UDP 受信ポート (既定 config.json / 5010)")
    p_run.add_argument("--from", dest="allow_ip", default=None, help="許可する推定側 Pi 5 の IP")
    p_run.add_argument("--max", type=int, default=None, help="全指の上限キャップを一時上書き (0..1000)")
    p_run.add_argument("--gain", type=float, default=None, help="全体感度倍率を一時上書き (例: 1.43)")
    p_run.add_argument("--curve", choices=["linear", "log", "gamma"], default=None, help="応答カーブ (linear/log/gamma)")
    p_run.add_argument("--curve-param", type=float, default=None, help="カーブの強さ (log: k>0 例10 / gamma: γ 例0.5)")
    p_run.add_argument("--deadband", type=float, default=None, help="入力デッドバンド (0..500)")
    p_run.add_argument("--no-init", action="store_true", help="起動時の設定同期・未アライメント位置合わせを省略")
    p_run.add_argument("--log", default=None, help="運転データを CSV ファイルに保存")
    p_run.add_argument("--dry-run", action="store_true", help="STM32 なしで UDP 受信と計算のみ確認")

    sub.add_parser("shell", help="統合対話コンソールを起動（引数なし時の既定）")

    p_sim = sub.add_parser("udp-sim", help="Pi 5 の代わりにテスト用 UDP パケットを送信")
    p_sim.add_argument("--dest", default=f"127.0.0.1:{DEFAULT_PORT}", help="送信先 IP:ポート")
    p_sim.add_argument("--max", type=int, default=500)
    p_sim.add_argument("--hz", type=float, default=50.0)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    cfg_path = Path(a.config)
    cfg = load_config(cfg_path) if cfg_path.exists() else default_config()

    sub = a.subcmd or "shell"

    if sub == "scan":
        cmd_scan(cfg, include_all=a.all)
        return 0
    if sub == "setup":
        cmd_setup(cfg, cfg_path)
        return 0
    if sub == "udp-sim":
        cmd_udp_sim(a.dest, a.max, a.hz)
        return 0
    if sub == "shell":
        run_shell(cfg, cfg_path)
        return 0

    def on_subcmd_event(fid: int, line: str) -> None:
        if line.startswith("#STOP") or line.startswith("#FATAL"):
            print(f"\n[イベント 指{fid}({FINGER_NAMES[fid]})] {line}", flush=True)

    mgr = BoardManager(cfg, on_event=on_subcmd_event)
    try:
        if sub == "init":
            flist = parse_finger_list(a.fingers)
            ids, warns = mgr.connect(only_fingers=flist)
            for w in warns:
                print(f"注意: {w}")
            if not ids:
                return 1
            ok = do_sync_and_align(mgr, cfg, cfg_path, full=a.full, fingers=flist, do_align=not a.sync_only)
            return 0 if ok else 1

        if sub == "calibrate":
            ids, warns = mgr.connect(only_fingers=[a.finger])
            for w in warns:
                print(f"注意: {w}")
            if a.finger not in ids:
                return 1
            do_calibrate(mgr, cfg, cfg_path, a.finger, step=a.step)
            return 0

        if sub == "test":
            if a.hold:
                fid, mode, val, sec = int(a.hold[0]), "hold", float(a.hold[1]), a.sec or 3.0
            elif a.sweep is not None:
                fid, mode, val, sec = int(a.sweep), "sweep", float(a.max), a.sec or 10.0
            elif a.torque:
                fid, mode, val, sec = int(a.torque[0]), "torque", float(a.torque[1]), a.sec or 2.0
            else:
                fid, mode, val, sec = int(a.grip[0]), "grip", float(a.grip[1]), a.sec or 3.0

            ids, warns = mgr.connect(only_fingers=[fid])
            for w in warns:
                print(f"注意: {w}")
            if fid not in ids:
                return 1
            mgr.sync_all_configs()
            if not a.no_align:
                time.sleep(0.25)
                tel, _ = mgr.boards[fid].telemetry()
                if tel is None or not tel.ready:
                    print(f"指 {fid} が未アライメントのため I を実行します...")
                    res = mgr.boards[fid].align(full=(cfg.get_finger(fid).sensor_direction == "UNKNOWN"))
                    if not res.ok:
                        print(f"位置合わせ失敗: {res.message}")
                        return 1
            do_test(mgr, fid, mode, val, sec)
            return 0

        if sub == "run":
            if not a.dry_run:
                ids, warns = mgr.connect()
                for w in warns:
                    print(f"注意: {w}")
                if not ids:
                    print("接続できる STM32 がありません。--dry-run で通信のみ確認するか setup を実行してください。")
                    return 1
                if not a.no_init:
                    mgr.sync_all_configs()
                    time.sleep(0.25)
                    unaligned = []
                    for fid, conn in mgr.boards.items():
                        tel, _ = conn.telemetry()
                        if tel is None or not tel.ready:
                            unaligned.append(fid)
                    if unaligned:
                        print(f"未アライメントの指 {unaligned} があるため位置合わせ (I) を実行します...")
                        do_sync_and_align(mgr, cfg, cfg_path, full=False, fingers=unaligned, do_align=True)
            do_run(
                mgr,
                cfg,
                udp_port=a.port,
                allow_ip=a.allow_ip,
                max_override=a.max,
                gain_override=a.gain,
                curve_override=a.curve,
                curve_param_override=a.curve_param,
                deadband_override=a.deadband,
                log_csv=a.log,
                dry_run=a.dry_run,
            )
            return 0
    finally:
        mgr.close_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
