/*
  BG431_HandFinger — 全5台共通 STM32 (B-G431B-ESC1) トルク制御スケッチ

  ハードウェア:
    - ST B-G431B-ESC1 (STM32G431CB, 6PWM, 3シャント, ST-LINK/V2-1 仮想COM 115200bps)
    - SteadyWin GB2806 (極対数 7, 実測相抵抗 ~3.0Ω, KV 195, Kt 0.07 Nm/A, 定格 0.81A)
    - MT6835 エンコーダ (ABZ 16384 PPR, J8: A=PB6, B=PB7, Z=PB8)
    - 電源 12V

  特徴:
    - 5台すべてに同一スケッチを書き込み可能。
      ホスト (Raspberry Pi 3 / PC) が ST-LINK の USB 固有番号で各ボードを識別し、
      起動時に CFG コマンドで指番号・回転方向・可動域制限等を自動設定する。
    - 指令 0..1000 を 0..I_MAX [A] に比例変換し、完全伸展 (0°) 〜 完全屈曲 (AMAX) の
      可動域ソフトリミットと空振り時の速度絞りを適用する。
    - 事前確認済みセンサー方向 (SDIR=CW/CCW) を使うことで、起動時アライメント (I) の
      大きな方向掃引回転を省略し、糸が付いた状態でも安全に位置合わせ＋完全伸展原点(0°)設定が可能。
    - 14バイト指令フレーム (0xAA 開始, CRC-8) と文字コマンドを自動区別して処理。
    - 定期テレメトリ (#T ...) を非ブロッキング送信 (loopFOC を止めない)。

  必要ファイル (同じフォルダに配置):
    G431Tim4Encoder.h, build_opt.h, finger_ctrl.h, finger_ctrl.c

  開発環境:
    Arduino IDE / STM32duino / SimpleFOC 2.4.0 (enableTimerClock 修正済み)
*/
#include <SimpleFOC.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include "G431Tim4Encoder.h"
#include "finger_ctrl.h"

#if !defined(HAL_OPAMP_MODULE_ENABLED)
#error "build_opt.h（中身: -DHAL_OPAMP_MODULE_ENABLED）をスケッチと同じフォルダに置いてください"
#endif

// ---- ファームウェア情報 ----
static const char* FW_VER = "1.0";

// ---- モーター仕様（GB2806）----
static const int   POLE_PAIRS   = 7;
static const float R_PHASE_DEF  = 3.0f;            // 実測約 3.0Ω（仕様 2.565Ω。CFG RPHASE で変更可）
static const float KV_RATING    = 195.0f;
static const float L_PHASE      = 1.64e-3f / 2.0f;
static const float KT           = 0.07f;           // [Nm/A]
static const float I_RATED      = 0.81f;           // 定格（連続）[A]

// ---- B-G431B-ESC1 ボード定数（UM2516）----
static const float SUPPLY       = 12.0f;
static const float SHUNT_OHM    = 0.003f;
static const float AMP_GAIN     = -64.0f / 7.0f;
static const float VBUS_DIV     = (169.0f + 18.0f) / 18.0f;

// ---- 安全監視定数 ----
static const float I_CMD_MAX    = FC_HARD_I_LIMIT_A; // 0.80A
static const float I_SLEW_MAN   = 4.0f;              // 手動 T 指令の変化速度上限 [A/s]
static const float I_TRIP       = 1.25f;             // 実測電流の非常停止閾値 [A]
static const unsigned long I_TRIP_MS          = 30;
static const unsigned long SPEED_TRIP_MS      = 30;
static const float VBUS_MIN     = 10.8f;
static const float VBUS_MAX     = 13.2f;
static const float THERMAL_TAU_S = 30.0f;
static const unsigned long RELEASE_TO_CLEAR_MS = 300;

static const float RPM_TO_RADS  = _2PI / 60.0f;
static const float RAD_TO_DEG_F = 57.2957795f;
static const float DEG_TO_RAD_F = 0.0174532925f;

// ---- SimpleFOC / 制御オブジェクト ----
BLDCMotor motor = BLDCMotor(POLE_PAIRS, R_PHASE_DEF, KV_RATING, L_PHASE);
BLDCDriver6PWM driver = BLDCDriver6PWM(A_PHASE_UH, A_PHASE_UL, A_PHASE_VH, A_PHASE_VL, A_PHASE_WH, A_PHASE_WL);
LowsideCurrentSense cs = LowsideCurrentSense(SHUNT_OHM, AMP_GAIN, A_OP1_OUT, A_OP2_OUT, A_OP3_OUT);
G431Tim4Encoder encoder(16384, 3, true);
FingerCtrl fc;

// ---- 動的設定（CFG コマンドで変更可）----
int8_t        g_sdirCfg      = 0;      // 0=UNKNOWN, +1=CW, -1=CCW
float         g_uqAlign      = 2.2f;   // 位置合わせ電圧 [V]
unsigned long g_idleDisableMs = 1000;  // 脱力継続で無効化する時間 [ms] (0=無効化しない)
unsigned long g_telemPeriodMs = 100;   // 定期テレメトリ周期 [ms] (0=停止)

// ---- 運転・監視状態 ----
bool  g_csOk         = false;
bool  g_aligned      = false;
bool  g_ppOk         = false;
bool  g_userStop     = false;          // X で停止（E まで動かない）
bool  g_fault        = false;          // 安全監視停止（脱力 300ms または E で解除）

// 手動モード: 0=なし, 1=直接電流(T), 2=把持指令(G)
uint8_t g_manualMode = 0;
float   g_manualAmp  = 0.0f;
int16_t g_manualGrip = 0;

float g_zeroAngleRad = 0.0f;           // 伸展 0° 原点（motor.shaftAngle() 基準）
float g_iFilt        = 0.0f;
float g_iSqAvg       = 0.0f;
float g_vbus         = NAN;

unsigned long g_overSince     = 0;
unsigned long g_speedOverSince = 0;
unsigned long g_lastUs        = 0;
unsigned long g_lastVbusMs    = 0;
unsigned long g_lastTickMs    = 0;
unsigned long g_lastTelemMs   = 0;
unsigned long g_releasedSince = 0;
unsigned long g_idleSince     = 0;
const char*   g_lastStop      = "-";

// ---- ADC 計測（analogRead は電流センサーの DMA を壊すため使わない）----
static float readVbus() {
  return _readADCVoltageLowSide(A_VBUS, cs.params) * VBUS_DIV;
}

static float readIMag() {
  PhaseCurrent_s p = cs.getPhaseCurrents();
  float a = (2.0f * p.a - p.b - p.c) / 3.0f;
  float b = (p.b - p.c) * _1_SQRT3;
  return sqrtf(a * a + b * b);
}

static float currentShaftAngle() {
  if (motor.sensor_direction == Direction::UNKNOWN) {
    return encoder.getAngle();
  }
  return motor.shaftAngle();
}

static float currentGripAngleRad() {
  return fc.grip_sign * (currentShaftAngle() - g_zeroAngleRad);
}

static float currentGripVelRpm() {
  return fc.grip_sign * (motor.shaft_velocity / RPM_TO_RADS);
}

static void kv(const char* k, float v, int d) {
  Serial.print(' '); Serial.print(k); Serial.print('='); Serial.print(v, d);
}

static void disableMotor() {
  motor.target = 0.0f;
  if (motor.enabled) motor.disable();
}

static void enableMotor() {
  encoder.update();
  motor.shaft_angle = currentShaftAngle();
  motor.target = 0.0f;
  motor.enable();
}

static void stopMotor(const char* reason, bool fault) {
  g_manualMode = 0;
  g_manualAmp  = 0.0f;
  g_manualGrip = 0;
  fc_reset_output(&fc);
  disableMotor();
  if (fault) {
    g_fault = true;
    g_releasedSince = 0;
  }
  g_lastStop = reason;
  Serial.print(F("#STOP ")); Serial.println(reason);
}

// ---- 安全監視（毎ループ）----
static void monitor(float dt) {
  float i = readIMag();
  g_iFilt  += (i - g_iFilt) * (dt / (0.003f + dt));
  g_iSqAvg += (i * i - g_iSqAvg) * (dt / (THERMAL_TAU_S + dt));

  unsigned long nowMs = millis();
  if (nowMs - g_lastVbusMs >= 20) {
    g_lastVbusMs = nowMs;
    g_vbus = readVbus();
  }

  if (!motor.enabled) {
    g_overSince = 0;
    g_speedOverSince = 0;
    return;
  }

  if (g_iFilt > I_TRIP) {
    if (!g_overSince) g_overSince = nowMs;
    else if (nowMs - g_overSince > I_TRIP_MS) {
      stopMotor("OVERCURRENT", true);
      return;
    }
  } else {
    g_overSince = 0;
  }

  if (isnan(g_vbus) || g_vbus < VBUS_MIN - 0.5f || g_vbus > VBUS_MAX + 0.5f) {
    stopMotor("VBUS_RANGE", true);
    return;
  }

  if (fabsf(motor.shaft_velocity) > fc.speed_limit_rpm * RPM_TO_RADS) {
    if (!g_speedOverSince) g_speedOverSince = nowMs;
    else if (nowMs - g_speedOverSince > SPEED_TRIP_MS) {
      stopMotor("OVERSPEED", true);
      return;
    }
  } else {
    g_speedOverSince = 0;
  }

  if (g_iSqAvg > I_RATED * I_RATED) {
    stopMotor("THERMAL_30S", true);
    return;
  }
}

// ---- 制御ティック（1ms ごと、実経過 dt_ms 対応）----
static void controlTick(unsigned long nowMs, unsigned long dtMs) {
  float gripAng = currentGripAngleRad();
  float gripRpm = currentGripVelRpm();

  float iMotorFrame = fc_step(&fc, nowMs, (uint32_t)dtMs, gripAng, gripRpm);
  int16_t myCmd = fc_my_cmd(&fc);
  bool relaxed = (fc.link_recent && (fc.mode == 0 || (fc.my_finger >= 1 && fc.my_finger <= 5 && fc.cmd[fc.my_finger - 1] <= 0)));

  if (g_fault) {
    if (relaxed) {
      if (!g_releasedSince) g_releasedSince = nowMs;
      else if (nowMs - g_releasedSince > RELEASE_TO_CLEAR_MS) {
        g_fault = false;
        g_releasedSince = 0;
        Serial.println(F("#CLEAR"));
      }
    } else {
      g_releasedSince = 0;
    }
    return;
  }

  if (!g_aligned || !g_ppOk || g_userStop) {
    if (motor.enabled) disableMotor();
    return;
  }

  // ホストからのバイナリ指令が生きている場合は常にホスト優先
  if (fc.alive) {
    g_manualMode = 0;
    bool idleNow = (myCmd == 0);
    bool settled = (idleNow && fabsf(fc.i_out_grip) < 1e-4f && fabsf(gripRpm) < 5.0f);
    if (!settled) {
      g_idleSince = 0;
    } else if (!g_idleSince) {
      g_idleSince = nowMs;
    }

    if (!motor.enabled) {
      if (idleNow) return;
      enableMotor();
    } else if (settled && g_idleDisableMs > 0 && (nowMs - g_idleSince) > g_idleDisableMs) {
      disableMotor();
      return;
    }

    motor.target = iMotorFrame;
    return;
  }

  // ホスト指令が来ていない（または mode==0）
  if (g_manualMode == 1) {
    // 直接電流指令 (T<A>): loop() 側でスルーレート適用。0A 指定が続いたら無効化
    if (fabsf(g_manualAmp) < 1e-4f && fabsf(motor.target) < 1e-4f) {
      if (!g_idleSince) g_idleSince = nowMs;
      else if (g_idleDisableMs > 0 && (nowMs - g_idleSince) > g_idleDisableMs) {
        disableMotor();
        g_manualMode = 0;
      }
    } else {
      g_idleSince = 0;
    }
    return;
  }

  if (g_manualMode == 2) {
    // 手動把持指令 (G<0..1000>): 可動域ソフトリミット＋復元ダンピング込みで計算
    float iManGrip = fc_compute_current(&fc, (uint32_t)dtMs, g_manualGrip, gripAng, gripRpm);
    bool idleNow = (g_manualGrip == 0);
    bool settled = (idleNow && fabsf(fc.i_out_grip) < 1e-4f && fabsf(gripRpm) < 5.0f);
    if (!settled) {
      g_idleSince = 0;
    } else if (!g_idleSince) {
      g_idleSince = nowMs;
    }

    if (!motor.enabled) {
      if (idleNow) return;
      enableMotor();
    } else if (settled && g_idleDisableMs > 0 && (nowMs - g_idleSince) > g_idleDisableMs) {
      disableMotor();
      g_manualMode = 0;
      return;
    }
    motor.target = iManGrip;
    return;
  }

  // 脱力待機中（復元中は粘性ダンピングを維持し、静止後に自動で空転へ移行）
  motor.target = iMotorFrame;
  if (motor.enabled) {
    bool settled = (fabsf(fc.i_out_grip) < 1e-4f && fabsf(gripRpm) < 5.0f);
    if (!settled) {
      g_idleSince = 0;
    } else if (!g_idleSince) {
      g_idleSince = nowMs;
    } else if (g_idleDisableMs > 0 && (nowMs - g_idleSince) > g_idleDisableMs) {
      disableMotor();
    }
  }
}

// ---- 定期テレメトリ送信（非ブロッキング、整数出力で newlib-nano の %f 無効を回避）----
// 形式: #T <finger> <flagsHex> <cmd> <itgt_mA> <imeas_mA> <ang_0.1deg> <rpm_0.1> <vbus_10mV> <irms_mA>
static void sendTelemetry(unsigned long nowMs) {
  if (g_telemPeriodMs == 0 || (nowMs - g_lastTelemMs) < g_telemPeriodMs) return;
  g_lastTelemMs = nowMs;

  float gripAngRad = currentGripAngleRad();
  uint8_t flags = 0;
  if (motor.enabled)             flags |= 0x01u;
  if (g_aligned && g_ppOk)       flags |= 0x02u;
  if (g_fault)                   flags |= 0x04u;
  if (g_userStop)                flags |= 0x08u;
  if (fc.alive)                  flags |= 0x10u;
  if (fc.angle_limited)          flags |= 0x20u;
  if (gripAngRad < fc.angle_min_rad) flags |= 0x40u;

  int16_t cmdShow = fc.alive ? fc_my_cmd(&fc) : (g_manualMode == 2 ? g_manualGrip : 0);
  long itgt_ma   = lroundf(motor.target * 1000.0f);
  long imeas_ma  = lroundf(g_iFilt * 1000.0f);
  long ang_ddeg  = lroundf(gripAngRad * RAD_TO_DEG_F * 10.0f);
  long rpm_drpm  = lroundf(currentGripVelRpm() * 10.0f);
  long vbus_cv   = isnan(g_vbus) ? 0L : lroundf(g_vbus * 100.0f);
  long irms_ma   = lroundf(sqrtf(g_iSqAvg) * 1000.0f);

  char line[64];
  int len = snprintf(line, sizeof(line), "#T %u %02X %d %ld %ld %ld %ld %ld %ld\n",
                     (unsigned)fc.my_finger, (unsigned)flags, (int)cmdShow,
                     itgt_ma, imeas_ma, ang_ddeg, rpm_drpm, vbus_cv, irms_ma);
  if (len > 0 && len < (int)sizeof(line) && Serial.availableForWrite() >= len) {
    Serial.write((const uint8_t*)line, (size_t)len);
  }
}

// ---- コマンド処理 ----
static void cmdZeroOrigin() {
  encoder.update();
  g_zeroAngleRad = currentShaftAngle();
  Serial.print(F("#ZERO finger=")); Serial.print(fc.my_finger);
  kv("zero_deg", g_zeroAngleRad * RAD_TO_DEG_F, 2);
  Serial.println();
}

static void cmdAlign(bool fullSweep, bool forceApprove) {
  g_vbus = readVbus();
  if (isnan(g_vbus) || g_vbus < VBUS_MIN) {
    Serial.print(F("#ALIGN_ERR VBUS_LOW vbus=")); Serial.println(g_vbus, 2);
    return;
  }

  if (forceApprove) {
    if (g_aligned) {
      g_ppOk = true;
      g_userStop = false;
      g_fault = false;
      Serial.println(F("#ALIGN_OK forced_pp=1"));
    } else {
      Serial.println(F("#ALIGN_ERR NOT_ALIGNED"));
    }
    return;
  }

  g_manualMode = 0;
  fc_reset_output(&fc);

  bool usePresetDir = (!fullSweep && g_sdirCfg != 0);
  motor.voltage_sensor_align = g_uqAlign;
  motor.zero_electric_angle  = NOT_SET;
  if (usePresetDir) {
    motor.sensor_direction = (g_sdirCfg > 0) ? Direction::CW : Direction::CCW;
  } else {
    motor.sensor_direction = Direction::UNKNOWN;
  }

  motor.enable();
  int ok = motor.initFOC();
  motor.disable();

  g_aligned = (ok == 1);
  // 事前設定の方向を使った場合、SimpleFOC は掃引(pp_check)をスキップするため ok==1 を合格扱い
  g_ppOk = usePresetDir ? g_aligned : (g_aligned && motor.pp_check_result);

  // 脱力してばねで全開位置へ落ち着かせてから伸展 0° 原点を取得
  unsigned long t0 = millis();
  while (millis() - t0 < 250) {
    encoder.update();
    delay(2);
  }
  g_zeroAngleRad = currentShaftAngle();
  motor.shaft_angle = g_zeroAngleRad;
  g_lastUs = micros();
  g_lastTickMs = millis();

  const char* dirStr = (motor.sensor_direction == Direction::CW) ? "CW" :
                       (motor.sensor_direction == Direction::CCW) ? "CCW" : "UNKNOWN";
  Serial.print(F("#ALIGN finger=")); Serial.print(fc.my_finger);
  kv("initFOC", (float)ok, 0);
  kv("pp_check", (float)(g_ppOk ? 1 : 0), 0);
  kv("preset_dir", (float)(usePresetDir ? 1 : 0), 0);
  kv("zero_elec", motor.zero_electric_angle, 4);
  Serial.print(F(" dir=")); Serial.print(dirStr);
  kv("zero_deg", g_zeroAngleRad * RAD_TO_DEG_F, 2);
  Serial.println();

  if (g_aligned && g_ppOk) {
    g_userStop = false;
    g_fault = false;
    Serial.println(F("#ALIGN_OK"));
  } else if (g_aligned && !g_ppOk) {
    Serial.println(F("#ALIGN_ERR PP_CHECK_FAIL"));
  } else {
    Serial.println(F("#ALIGN_ERR INITFOC_FAIL"));
  }
}

static void cmdManualTorque(float amp) {
  if (!g_aligned || !g_ppOk) { Serial.println(F("#ERR NOT_ALIGNED")); return; }
  if (g_fault) { Serial.println(F("#ERR FAULT")); return; }
  g_manualAmp  = constrain(amp, -I_CMD_MAX, I_CMD_MAX);
  g_manualMode = 1;
  g_userStop   = false;
  if (!motor.enabled) enableMotor();
  Serial.print(F("#TORQUE"));
  kv("I_cmd", g_manualAmp, 3);
  kv("torque_Nm", KT * g_manualAmp, 4);
  Serial.println();
}

static void cmdManualGrip(int val) {
  if (!g_aligned || !g_ppOk) { Serial.println(F("#ERR NOT_ALIGNED")); return; }
  if (g_fault) { Serial.println(F("#ERR FAULT")); return; }
  g_manualGrip = (int16_t)constrain(val, 0, 1000);
  g_manualMode = 2;
  g_userStop   = false;
  g_idleSince  = 0;
  if (g_manualGrip > 0 && !motor.enabled) enableMotor();
  Serial.print(F("#GRIP cmd=")); Serial.println(g_manualGrip);
}

static void cmdCfgDump() {
  Serial.print(F("#CFGDUMP"));
  Serial.print(F(" FINGER=")); Serial.print(fc.my_finger);
  kv("SIGN", fc.grip_sign, 0);
  Serial.print(F(" SDIR=")); Serial.print((int)g_sdirCfg);
  kv("RPHASE", motor.phase_resistance, 3);
  kv("IMAX", fc.i_max_A, 3);
  kv("AMAX", fc.angle_max_rad * RAD_TO_DEG_F, 1);
  kv("ASOFT", fc.angle_soft_rad * RAD_TO_DEG_F, 1);
  kv("AMIN", fc.angle_min_rad * RAD_TO_DEG_F, 1);
  kv("RISE", fc.rise_ms, 0);
  kv("FALL", fc.fall_ms, 0);
  kv("VSOFT", fc.speed_soft_rpm, 0);
  kv("VLIM", fc.speed_limit_rpm, 0);
  kv("RDAMP", fc.ret_damp_A_per_100rpm, 3);
  kv("RDMAX", fc.ret_damp_max_A, 3);
  Serial.print(F(" WDG=")); Serial.print(fc.watchdog_ms);
  Serial.print(F(" IDLE=")); Serial.print(g_idleDisableMs);
  kv("UQALIGN", g_uqAlign, 2);
  Serial.print(F(" TELEM=")); Serial.print(g_telemPeriodMs);
  Serial.println();
}

static void cmdCfgSet(const char* arg) {
  while (*arg == ' ') arg++;
  if (*arg == '?' || *arg == '\0') { cmdCfgDump(); return; }

  const char* eq = strchr(arg, '=');
  if (!eq) { Serial.println(F("#ERR CFG_SYNTAX")); return; }

  char key[16];
  size_t klen = (size_t)(eq - arg);
  if (klen == 0 || klen >= sizeof(key)) { Serial.println(F("#ERR CFG_KEY")); return; }
  for (size_t i = 0; i < klen; i++) key[i] = (char)toupper((unsigned char)arg[i]);
  key[klen] = '\0';

  float val = (float)atof(eq + 1);
  bool ok = true;

  if      (strcmp(key, "FINGER") == 0)  { int f = (int)lroundf(val); if (f >= 0 && f <= 5) fc.my_finger = (uint8_t)f; else ok = false; }
  else if (strcmp(key, "SIGN") == 0)    { fc.grip_sign = (val < 0.0f) ? -1.0f : +1.0f; }
  else if (strcmp(key, "SDIR") == 0)    { int d = (int)lroundf(val); g_sdirCfg = (d > 0) ? 1 : (d < 0 ? -1 : 0); }
  else if (strcmp(key, "RPHASE") == 0)  { if (val >= 0.5f && val <= 20.0f) motor.phase_resistance = val; else ok = false; }
  else if (strcmp(key, "IMAX") == 0)    { fc.i_max_A = constrain(val, 0.0f, I_CMD_MAX); }
  else if (strcmp(key, "AMAX") == 0)    { fc.angle_max_rad = constrain(val, 0.0f, 3600.0f) * DEG_TO_RAD_F; }
  else if (strcmp(key, "ASOFT") == 0)   { fc.angle_soft_rad = constrain(val, 1.0f, 180.0f) * DEG_TO_RAD_F; }
  else if (strcmp(key, "AMIN") == 0)    { fc.angle_min_rad = constrain(val, -360.0f, 0.0f) * DEG_TO_RAD_F; }
  else if (strcmp(key, "RISE") == 0)    { fc.rise_ms = constrain(val, 10.0f, 5000.0f); }
  else if (strcmp(key, "FALL") == 0)    { fc.fall_ms = constrain(val, 5.0f, 2000.0f); }
  else if (strcmp(key, "VSOFT") == 0)   { fc.speed_soft_rpm = constrain(val, 20.0f, 500.0f); }
  else if (strcmp(key, "VLIM") == 0)    { fc.speed_limit_rpm = constrain(val, 50.0f, 600.0f); }
  else if (strcmp(key, "RDAMP") == 0)   { fc.ret_damp_A_per_100rpm = constrain(val, 0.0f, 2.0f); }
  else if (strcmp(key, "RDMAX") == 0)   { fc.ret_damp_max_A = constrain(val, 0.0f, I_CMD_MAX); }
  else if (strcmp(key, "WDG") == 0)     { fc.watchdog_ms = (uint32_t)constrain((long)lroundf(val), 20L, 2000L); }
  else if (strcmp(key, "IDLE") == 0)    { g_idleDisableMs = (unsigned long)constrain((long)lroundf(val), 0L, 60000L); }
  else if (strcmp(key, "UQALIGN") == 0) { g_uqAlign = constrain(val, 0.5f, 4.0f); }
  else if (strcmp(key, "TELEM") == 0)   { long t = (long)lroundf(val); g_telemPeriodMs = (t <= 0) ? 0UL : (unsigned long)constrain(t, 20L, 2000L); }
  else { ok = false; }

  if (ok) {
    Serial.print(F("#CFG ")); Serial.print(key); Serial.print('='); Serial.print(eq + 1); Serial.println(F(" OK"));
  } else {
    Serial.print(F("#ERR CFG_BAD ")); Serial.println(key);
  }
}

static void cmdStatus() {
  Serial.print(F("#STATUS finger=")); Serial.print(fc.my_finger);
  Serial.print(F(" enabled=")); Serial.print(motor.enabled ? 1 : 0);
  Serial.print(F(" aligned=")); Serial.print(g_aligned ? 1 : 0);
  Serial.print(F(" pp_ok=")); Serial.print(g_ppOk ? 1 : 0);
  Serial.print(F(" fault=")); Serial.print(g_fault ? 1 : 0);
  Serial.print(F(" userStop=")); Serial.print(g_userStop ? 1 : 0);
  Serial.print(F(" last=")); Serial.print(g_lastStop);
  Serial.print(F(" link_alive=")); Serial.print(fc.alive);
  Serial.print(F(" ang_lim=")); Serial.print(fc.angle_limited);
  kv("cmd", (float)fc_my_cmd(&fc), 0);
  kv("ok", (float)fc.n_ok, 0);
  kv("crc", (float)fc.n_crc, 0);
  kv("lost", (float)fc.n_lost, 0);
  kv("target", motor.target, 3);
  kv("Igrip", fc.i_grip_now, 3);
  kv("Idamp", fc.i_damp_now, 3);
  kv("Imeas", g_iFilt, 3);
  kv("Uq", motor.voltage.q, 2);
  kv("rpm", currentGripVelRpm(), 1);
  kv("angle_deg", currentGripAngleRad() * RAD_TO_DEG_F, 2);
  kv("Irms30s", sqrtf(g_iSqAvg), 3);
  kv("VBUS", g_vbus, 2);
  kv("Zmis", (float)encoder.indexMismatch, 0);
  Serial.println();
}

static void cmdHelp() {
  Serial.print(F("#HELP BG431_HandFinger fw=")); Serial.print(FW_VER);
  Serial.print(F(" finger=")); Serial.println(fc.my_finger);
  Serial.println(F("Commands: I=align(fast) IF=align(full) IA=approve_pp Z=zero_origin E=enable X=stop"));
  Serial.println(F("          T<A>=manual_amp G<0..1000>=manual_grip S=status CFG <K>=<V> CFG? PING H"));
}

static void handleLine(char* buf) {
  while (*buf == ' ') buf++;
  if (*buf == '\0') return;

  if (strncasecmp(buf, "CFG", 3) == 0 && (buf[3] == ' ' || buf[3] == '?' || buf[3] == '\0')) {
    cmdCfgSet(buf + 3);
    return;
  }
  if (strcasecmp(buf, "PING") == 0) {
    Serial.print(F("#PONG finger=")); Serial.print(fc.my_finger);
    Serial.print(F(" fw=")); Serial.println(FW_VER);
    return;
  }

  char c0 = (char)toupper((unsigned char)buf[0]);
  char c1 = (char)toupper((unsigned char)buf[1]);

  if      (c0 == 'I' && c1 == 'F') { cmdAlign(true,  false); }
  else if (c0 == 'I' && c1 == 'A') { cmdAlign(false, true);  }
  else if (c0 == 'I' && (c1 == '\0' || c1 == ' ')) { cmdAlign(false, false); }
  else if (c0 == 'Z' && (c1 == '\0' || c1 == ' ')) { cmdZeroOrigin(); }
  else if (c0 == 'T' && buf[1] != '\0')            { cmdManualTorque((float)atof(buf + 1)); }
  else if (c0 == 'G' && buf[1] != '\0')            { cmdManualGrip(atoi(buf + 1)); }
  else if (c0 == 'S' && (c1 == '\0' || c1 == ' ')) { cmdStatus(); }
  else if (c0 == 'H' || c0 == '?')                 { cmdHelp(); }
  else if (c0 == 'E' && (c1 == '\0' || c1 == ' ')) { g_userStop = false; g_fault = false; g_releasedSince = 0; Serial.println(F("#ENABLE")); }
  else if (c0 == 'X' && (c1 == '\0' || c1 == ' ')) { g_userStop = true; stopMotor("USER_STOP", false); }
  else {
    // バイナリフレームの断片の可能性があるので停止させない
    Serial.print(F("#UNKNOWN ")); Serial.println(buf);
  }
}

void setup() {
  Serial.begin(115200);
  delay(800);
  // SimpleFOCDebug は #T テレメトリと混ざるため必要なときだけ有効化
  // SimpleFOCDebug::enable(&Serial);

  fc_init(&fc, 0);  // 既定は未割当(0)。ホストから CFG FINGER=1..5 で設定

  encoder.init();
  motor.linkSensor(&encoder);

  driver.voltage_power_supply = SUPPLY;
  driver.voltage_limit        = SUPPLY;
  driver.pwm_frequency        = 25000;
  bool drvOk = driver.init();
  motor.linkDriver(&driver);

  cs.linkDriver(&driver);
  cs.skip_align = true;
  g_csOk = (cs.init() == 1);  // 監視専用（motor.linkCurrentSense はしない）

  motor.torque_controller = TorqueControlType::estimated_current;
  motor.controller        = MotionControlType::torque;
  motor.voltage_limit     = SUPPLY / 2.0f;
  motor.current_limit     = I_CMD_MAX;
  motor.init();
  motor.disable();

  if (g_csOk) {
    g_vbus = readVbus();
  }
  g_lastUs     = micros();
  g_lastTickMs = millis();
  g_lastVbusMs = g_lastTickMs;
  g_lastTelemMs = g_lastTickMs;

  Serial.print(F("#INIT fw=")); Serial.print(FW_VER);
  Serial.print(F(" finger=")); Serial.print(fc.my_finger);
  Serial.print(F(" enc=")); Serial.print(encoder.initialized ? "OK" : "NG");
  Serial.print(F(" drv=")); Serial.print(drvOk ? "OK" : "NG");
  Serial.print(F(" cs=")); Serial.print(g_csOk ? "OK" : "NG");
  kv("VBUS", g_vbus, 2);
  Serial.println();

  if (!g_csOk) {
    Serial.println(F("#FATAL CS_INIT_FAIL"));
    while (1) { delay(200); }
  }
}

void loop() {
  unsigned long nowUs = micros();
  float dt = (nowUs - g_lastUs) * 1e-6f;
  g_lastUs = nowUs;
  if (dt <= 0.0f || dt > 0.05f) dt = 0.0f;

  unsigned long nowMs = millis();
  fc_check_rx_timeout(&fc, nowMs);

  unsigned long dtMs = nowMs - g_lastTickMs;
  if (dtMs >= 1) {
    g_lastTickMs = nowMs;
    controlTick(nowMs, dtMs);
  }

  if (motor.enabled) {
    if (g_manualMode == 1) {
      float d = g_manualAmp - motor.target;
      float st = I_SLEW_MAN * dt;
      motor.target += (d > st) ? st : (d < -st) ? -st : d;
    }
    motor.loopFOC();
    motor.move();
  } else {
    encoder.update();
    motor.shaft_angle = currentShaftAngle();
    if (motor.sensor_direction != Direction::UNKNOWN) {
      motor.shaft_velocity = motor.shaftVelocity();
    } else {
      motor.shaft_velocity = 0.0f;
    }
  }

  monitor(dt > 0.0f ? dt : 1e-4f);
  sendTelemetry(nowMs);

  // シリアル受信：0xAA 開始はバイナリ指令フレーム、それ以外はテキストコマンド
  static char buf[48];
  static int n = 0;
  static unsigned long lastChMs = 0;
  bool done = false;
  int budget = 32;  // 1 ループあたりの読み取り上限（FOC 遅延防止）

  while (Serial.available() && budget--) {
    uint8_t b = (uint8_t)Serial.read();
    if (fc.pos > 0 || b == FC_SYNC_BYTE) {
      if (b == FC_SYNC_BYTE && fc.pos == 0) n = 0;
      fc_rx_byte(&fc, b, millis());
      continue;
    }
    char c = (char)b;
    if (c == '\n' || c == '\r') {
      if (n > 0) { done = true; break; }
      continue;
    }
    if (b < 0x20 || b > 0x7E) continue;
    lastChMs = millis();
    if (n < (int)sizeof(buf) - 1) buf[n++] = c;
  }

  bool streaming = (fc.n_ok > 0 && (millis() - fc.last_ok_ms) < 300);
  if (!done && n > 0 && !streaming && (millis() - lastChMs) > 150) {
    done = true;  // 改行なし端末からの手動入力にも対応
  }
  if (done) {
    buf[n] = '\0';
    n = 0;
    handleLine(buf);
  }
}
