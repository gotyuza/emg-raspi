"""
5本指モーター制御の設定ファイル（JSON）スキーマ・読み書き・バリデーション。

ST-LINK/V2-1 の USB 固有番号 (serial_number) で各 B-G431B-ESC1 ボードを識別し、
指番号 (1..5)・回転方向・センサー方向・可動域（完全伸展 0° 〜 完全屈曲 angle_max_deg）を一元管理する。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

FINGER_NAMES: Dict[int, str] = {
    1: "親指",
    2: "人差し指",
    3: "中指",
    4: "薬指",
    5: "小指",
}

STLINK_VID = 0x0483
STLINK_PID = 0x374B


@dataclass
class FingerConfig:
    finger: int                         # 1=親指 .. 5=小指
    name: str = ""
    enabled: bool = True
    usb_serial: str = ""                # ST-LINK USB 固有番号（setup コマンドで登録）
    port_override: str = ""             # 必要時のみ直接ポート指定（通常は空で usb_serial を使う）

    # 向き・モーター定数
    grip_sign: int = 1                  # +1 または -1（握る向き）
    sensor_direction: str = "UNKNOWN"   # "UNKNOWN", "CW", "CCW"（事前確認後は CW/CCW で高速アライメント）
    r_phase_ohm: float = 3.0            # 実測約 3.0Ω（仕様 2.565Ω）
    uq_align_v: float = 2.2             # 位置合わせ印加電圧 [V]

    # トルク（電流）リミット
    i_max_a: float = 0.50               # 指令 1000 時の電流 [A] (<= 0.80)

    # 可動域制限（完全伸展 0° 〜 完全屈曲 angle_max_deg [deg]。angle_max_deg=0 で無効）
    angle_min_deg: float = -5.0         # 完全伸展側の下限監視マージン [deg]
    angle_max_deg: float = 0.0          # 完全屈曲側の上限角 [deg]（calibrate range で計測）
    angle_soft_deg: float = 15.0        # 完全屈曲手前で電流を滑らかに絞る幅 [deg]

    # 応答・安全パラメータ
    rise_ms: float = 300.0
    fall_ms: float = 30.0
    speed_soft_rpm: float = 120.0
    speed_limit_rpm: float = 600.0
    ret_damp_a_per_100rpm: float = 0.20  # 脱力復元時の粘性ブレーキ [A / 100rpm] (0 で無効)
    ret_damp_max_a: float = 0.40         # 復元ブレーキ電流の上限 [A]
    watchdog_ms: int = 100
    idle_disable_ms: int = 1000
    telemetry_ms: int = 100

    # ホスト側の指令マッピング・安全上限
    gain: float = 1.0                   # 指ごとの感度倍率（host.global_gain に掛け算）
    curve: str = ""                     # ""=全体設定を使用, "linear" / "log" / "gamma" で指別上書き
    curve_param: Optional[float] = None # None=全体設定を使用（log: k>0, gamma: γ>0）
    input_deadband: Optional[float] = None  # None=全体設定を使用（低域ノイズ切り捨て 0..500）
    cmd_cap: int = 400                  # 出力上限 (0..1000)。最初は 400 など低めから調整

    def __post_init__(self) -> None:
        if not self.name:
            self.name = FINGER_NAMES.get(self.finger, f"指{self.finger}")
        self.grip_sign = -1 if int(self.grip_sign) < 0 else 1
        sd = str(self.sensor_direction).upper()
        self.sensor_direction = sd if sd in ("CW", "CCW", "UNKNOWN") else "UNKNOWN"
        self.i_max_a = max(0.0, min(0.80, float(self.i_max_a)))
        self.ret_damp_a_per_100rpm = max(0.0, min(2.0, float(self.ret_damp_a_per_100rpm)))
        self.ret_damp_max_a = max(0.0, min(0.80, float(self.ret_damp_max_a)))
        self.gain = max(0.0, min(10.0, float(self.gain)))
        cv = str(self.curve).strip().lower()
        self.curve = cv if cv in ("", "linear", "log", "gamma") else ""
        if self.curve_param is not None:
            self.curve_param = max(0.01, min(1000.0, float(self.curve_param)))
        if self.input_deadband is not None:
            self.input_deadband = max(0.0, min(500.0, float(self.input_deadband)))
        self.cmd_cap = max(0, min(1000, int(self.cmd_cap)))

    def sdir_int(self) -> int:
        if self.sensor_direction == "CW":
            return 1
        if self.sensor_direction == "CCW":
            return -1
        return 0

    def to_cfg_commands(self) -> List[str]:
        """STM32 の CFG コマンド列を生成する。"""
        return [
            f"CFG FINGER={self.finger}",
            f"CFG SIGN={self.grip_sign}",
            f"CFG SDIR={self.sdir_int()}",
            f"CFG RPHASE={self.r_phase_ohm:.3f}",
            f"CFG UQALIGN={self.uq_align_v:.2f}",
            f"CFG IMAX={self.i_max_a:.3f}",
            f"CFG AMIN={self.angle_min_deg:.1f}",
            f"CFG AMAX={self.angle_max_deg:.1f}",
            f"CFG ASOFT={self.angle_soft_deg:.1f}",
            f"CFG RISE={self.rise_ms:.0f}",
            f"CFG FALL={self.fall_ms:.0f}",
            f"CFG VSOFT={self.speed_soft_rpm:.0f}",
            f"CFG VLIM={self.speed_limit_rpm:.0f}",
            f"CFG RDAMP={self.ret_damp_a_per_100rpm:.3f}",
            f"CFG RDMAX={self.ret_damp_max_a:.3f}",
            f"CFG WDG={int(self.watchdog_ms)}",
            f"CFG IDLE={int(self.idle_disable_ms)}",
            f"CFG TELEM={int(self.telemetry_ms)}",
        ]


@dataclass
class UdpConfig:
    port: int = 5010
    allow_ip: Optional[str] = None      # 推定側 Pi 5 の IP（null なら制限なし）
    timeout_s: float = 0.10             # これ以上途切れたら脱力 [秒]


@dataclass
class HostControlConfig:
    baud: int = 115200
    loop_hz: float = 50.0               # STM32 送信周期（既定 50 Hz = 20 ms）
    slew_per_sec: float = 3000.0        # ホスト側の指令増加レート上限 [/秒]（減少は即時）
    global_gain: float = 1.0            # 全指共通の感度倍率（例: 最大 700 なら 1.43 で 100% 到達）
    curve: str = "linear"               # 応答カーブ: "linear" / "log" (対数・低域敏感) / "gamma" (べき乗)
    curve_param: float = 10.0           # log: 立ち上がり強さ k (>0, 目安 5..20) / gamma: 指数 γ (例 0.5)
    input_deadband: float = 0.0         # 入力デッドバンド (0..500)。対数カーブ時の微小ノイズ抑制用
    usb_vid: int = STLINK_VID
    usb_pid: int = STLINK_PID

    def __post_init__(self) -> None:
        self.global_gain = max(0.0, min(10.0, float(self.global_gain)))
        cv = str(self.curve).strip().lower()
        self.curve = cv if cv in ("linear", "log", "gamma") else "linear"
        self.curve_param = max(0.01, min(1000.0, float(self.curve_param)))
        self.input_deadband = max(0.0, min(500.0, float(self.input_deadband)))


@dataclass
class HandConfig:
    udp: UdpConfig = field(default_factory=UdpConfig)
    host: HostControlConfig = field(default_factory=HostControlConfig)
    fingers: List[FingerConfig] = field(default_factory=lambda: [
        FingerConfig(finger=i, name=FINGER_NAMES[i]) for i in range(1, 6)
    ])

    def get_finger(self, finger_id: int) -> Optional[FingerConfig]:
        for f in self.fingers:
            if f.finger == finger_id:
                return f
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "udp": asdict(self.udp),
            "host": asdict(self.host),
            "fingers": [asdict(f) for f in sorted(self.fingers, key=lambda x: x.finger)],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HandConfig":
        udp_fields = set(UdpConfig.__dataclass_fields__.keys())
        host_fields = set(HostControlConfig.__dataclass_fields__.keys())
        udp = UdpConfig(**{k: v for k, v in data.get("udp", {}).items() if k in udp_fields})
        host = HostControlConfig(**{k: v for k, v in data.get("host", {}).items() if k in host_fields})
        valid_fields = set(FingerConfig.__dataclass_fields__.keys())
        f_list: List[FingerConfig] = []
        seen = set()
        for item in data.get("fingers", []):
            # 旧設定ファイルの不要キーがあっても安全に無視する
            filtered = {k: v for k, v in item.items() if k in valid_fields}
            fc = FingerConfig(**filtered)
            if 1 <= fc.finger <= 5 and fc.finger not in seen:
                f_list.append(fc)
                seen.add(fc.finger)
        for fid in range(1, 6):
            if fid not in seen:
                f_list.append(FingerConfig(finger=fid, name=FINGER_NAMES[fid]))
        f_list.sort(key=lambda x: x.finger)
        return cls(udp=udp, host=host, fingers=f_list)


def default_config() -> HandConfig:
    return HandConfig()


def load_config(path: str | Path) -> HandConfig:
    p = Path(path)
    if not p.exists():
        return default_config()
    with p.open("r", encoding="utf-8") as f:
        return HandConfig.from_dict(json.load(f))


def save_config(cfg: HandConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, ensure_ascii=False, indent=2)
        f.write("\n")
