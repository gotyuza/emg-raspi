/*
  BG431_EmgHand  —  筋電義手の指 1 本（5 台とも同じスケッチ）
  B-G431B-ESC1 + MT6835(ABZ 16384PPR) + GB2806 / SimpleFOC 2.4.0（推定電流方式）
  ==========================================================================================
  指の番号・握る向き・可動範囲・ばね補償表は、モーター側ラズパイ（hand_bridge.py）が USB の固有番号ごとの
  設定ファイルから送る。ボードごとに書き換える定数はない。

  必要ファイル（同じフォルダ）: G431Tim4Encoder.h, finger_link.h, finger_link.c, build_opt.h
     build_opt.h: -DHAL_OPAMP_MODULE_ENABLED -DSERIAL_TX_BUFFER_SIZE=1024 -DSERIAL_RX_BUFFER_SIZE=512

  ■ 指令（ラズパイ → ボード、20 ms ごと。stm32_link.py と同じ 14 バイト）
    [0]0xAA [1]seq [2]mode(0 脱力/1 従う) [3..12]int16×5 指1〜5 の指令 0〜1000 [13]CRC-8(0x07, [1..12])
    指令 → 指先の力：電流 = ばね補償(位置) ＋ 指令/1000 × NET（握る向き）。指令 0 は電流 0（ばねで開く）
    可動範囲の端の手前 LIMIT_SOFT_DEG から押す分を絞り、端の LIMIT_HARD_DEG 手前で 0（ばね補償だけ残す）
    途切れ：最後の指令を LINK_HOLD_MS 保ち、LINK_FADE_MS かけて 0 へ。mode 0 は即座に 0 へ（減る向きは 30 ms）
  ■ 文字のコマンド（1 行ずつ。0xAA は文字に現れないので指令と区別できる）
    ID  S  H                 情報・状態・説明
    F n                      指の番号 1〜5（0 = 未設定。未設定の間は指令に従わない）
    G s                      握る向き +1 / -1（範囲測定 CAL で自動判定もできる）
    RNG deg                  可動範囲 [deg]（伸展位置からの滑車の角度）
    K a0,a1,...,a15          ばね補償表 [mA]（0〜範囲を 16 等分した位置での電流）
    NET a                    指令 1000 のときに足す電流 [A]（ばね補償に上乗せ。合計は 0.8A まで）
    A / AF                   位置合わせ（AF：極対数チェック不合格でも許可）。終わると脱力して伸展位置を 0 点にする
    Z                        今の位置を 0 点（伸展位置）にする
    CAL                      範囲測定：向きの判定 → ゆっくり曲げて端を探す → ゆっくり戻す → ばね補償表を作る
    X / E                    停止 / 停止の解除          R hz  状態送信（#TEL）の頻度 0〜50（初期 20）
  ■ 安全（指令・範囲測定とも）
    実測電流 > 1.25A が 30ms / VBUS 範囲外 / 速度 > 300rpm / 30 秒平均電流 > 定格 / 可動範囲を大きく超えた → 停止
    → 停止したら「この指の指令 0（脱力）を 0.3 秒」受け取るまで再開しない（握ったまま勝手に再開しない）
    握る向きに SPEED_SOFT_RPM を超えたら押す分を絞る（空振り対策）
  ==========================================================================================
*/
#include <SimpleFOC.h>
#include "G431Tim4Encoder.h"
#include "finger_link.h"

#if !defined(HAL_OPAMP_MODULE_ENABLED)
#error "build_opt.h（中身: -DHAL_OPAMP_MODULE_ENABLED ...）をスケッチと同じフォルダに置いてください"
#endif

#define SKETCH_ID "EMGHAND-1.0"

// ---- モーター（仕様表）----
const int   POLE_PAIRS = 7;
const float R_PHASE    = 5.13f / 2.0f;
const float KV_RATING  = 195.0f;
const float L_PHASE    = 1.64e-3f / 2.0f;
const float KT         = 0.07f;             // [Nm/A]
const float I_RATED    = 0.81f;             // 定格（連続）[A]
// ---- ボード ----
const float SUPPLY     = 12.0f;
const float SHUNT_OHM  = 0.003f, AMP_GAIN = -64.0f / 7.0f;
const float VBUS_DIV   = (169.0f + 18.0f) / 18.0f;
// ---- 制限・安全 ----
const float I_CMD_MAX  = 0.8f;              // 電流の上限（ばね補償＋押す分の合計）[A]
const float I_TRIP     = 1.25f;
const unsigned long I_TRIP_MS = 30;
const float VBUS_MIN = 10.8f, VBUS_MAX = 13.2f;
const float SPEED_LIMIT_RPM = 300.0f;
const float SPEED_SOFT_RPM  = 150.0f;
const float THERMAL_TAU_S = 30.0f;
const float UQ_ALIGN   = 2.5f;
const float RANGE_FAULT_DEG = 30.0f;        // 可動範囲をこれ以上超えたら停止（ワイヤ外れ・滑りなど）
const float LIMIT_SOFT_DEG = 25.0f;         // 端のこれだけ手前から押す分を絞る
const float LIMIT_HARD_DEG = 3.0f;          // 端のこれだけ手前で押す分 0
const float LIMIT_DAMP_A_PER_RPM = 0.004f;  // 端の手前の区間で、握る向きの速さに比例して効かせるブレーキ [A/rpm]
const float LIMIT_BACK_A = 0.05f;           // LIMIT_HARD_DEG を越えたら、ばね補償からこれだけ引いて押し戻す [A]
// ---- 指令 ----
const unsigned long LINK_WATCH_MS = 100;    // これより新しいフレームがあれば「届いている」
const unsigned long LINK_HOLD_MS  = 200;    // 途切れたら最後の指令を保つ時間
const unsigned long LINK_FADE_MS  = 300;    // その後 0 まで緩める時間
const float NET_RISE_S = 0.3f;              // 押す分が 0 → NET になるまでの最短時間
const float NET_FALL_S = 0.03f;             // NET → 0 の最短時間
const unsigned long RELEASE_TO_CLEAR_MS = 300;
const unsigned long IDLE_DISABLE_MS     = 1000;
// ---- 範囲測定 ----
const float CAL_RPM   = 8.0f;               // 測定の速さ（滑車）[rpm]
const float CAL_I     = 0.6f;               // 測定中の電流上限 [A]
const float CAL_MAX_DEG = 450.0f;           // これ以上曲げても端に当たらなければ中止
const float DET_RPM   = 10.0f, DET_I = 0.3f, DET_MOVE_DEG = 8.0f;   // 向きの判定
const int   NK = 16;                        // ばね補償表の点数
const int   NB = 460;                       // 測定の 1° ごとの記録数
const float RPM = _2PI / 60.0f, DEG = 360.0f / _2PI;

BLDCMotor motor = BLDCMotor(POLE_PAIRS, R_PHASE, KV_RATING, L_PHASE);
BLDCDriver6PWM driver = BLDCDriver6PWM(A_PHASE_UH, A_PHASE_UL, A_PHASE_VH, A_PHASE_VL, A_PHASE_WH, A_PHASE_WL);
LowsideCurrentSense cs = LowsideCurrentSense(SHUNT_OHM, AMP_GAIN, A_OP1_OUT, A_OP2_OUT, A_OP3_OUT);
G431Tim4Encoder encoder(16384, 3, true);
FingerLink fl;

// Arduino IDE は関数のプロトタイプを最初の関数の前に挿入するため、型はここより上で定義する
enum State { ST_NOALIGN = 0, ST_READY = 1, ST_CAL = 2, ST_FAULT = 3, ST_STOP = 4 };

// 設定（ラズパイから）
int   g_finger = 0;                         // 0 = 未設定
float g_sign = 0.0f;                        // 握る向き（+1/-1、0 = 未設定）
float g_rangeDeg = 0.0f;                    // 可動範囲 [deg]
float g_k[NK];                              // ばね補償 [A]（握る向きが正）
bool  g_kSet = false;
float g_net = 0.5f;                         // 指令 1000 のときの押す分 [A]
// 状態
bool  g_csOk = false, g_aligned = false, g_ppOk = false, g_fault = false, g_userStop = false;
State g_calState = ST_NOALIGN;
float g_zero = 0.0f;
float g_netNow = 0.0f;                      // なだらかにした押す分 [A]
float g_cEff = 0.0f;                        // 実際に使った指令 0〜1000
float g_lastGood = 0.0f;                    // 最後に届いた指令
float g_iSpr = 0.0f;                        // 今のばね補償 [A]
float g_iFilt = 0.0f, g_iSqAvg = 0.0f, g_vbus = NAN, g_telHz = 20.0f;
unsigned long g_overSince = 0, g_lastUs = 0, g_lastVbusMs = 0, g_lastMs = 0, g_lastTelMs = 0;
unsigned long g_releasedSince = 0, g_idleSince = 0;
bool  g_calAbort = false;
const char* g_lastStop = "-";
// 範囲測定の記録（1° ごと）
float g_binF[NB], g_binE[NB];
uint16_t g_cntF[NB], g_cntE[NB];

// ---------------- 計測 ----------------
float readVbus();
float readTempV();
float readIMag();
void kv(const char* k, float v, int d);
float posDeg();
bool ready();
float springAt(float xDeg);
void disableMotor();
void stopMotor(const char* reason, bool fault);
void enableMotor();
void monitor(float dt);
float linkCmd(unsigned long nowMs);
void emgTick(unsigned long nowMs);
void addF(char* b, int& n, const char* k, float v, int d);
int stateCode();
void sendTel();
void pollSerialDuringCal();
bool runFor(unsigned long ms);
void restAndZero(unsigned long ms);
void cmdCal();
void cmdId();
void cmdAlign(bool force);
void cmdStatus();
void cmdHelp();
void handleLine(char* s);
void setup();
void loop();
float readVbus() { return _readADCVoltageLowSide(A_VBUS, cs.params) * VBUS_DIV; }
float readTempV() { return _readADCVoltageLowSide(A_TEMPERATURE, cs.params); }
float readIMag() {
  PhaseCurrent_s p = cs.getPhaseCurrents();
  float a = (2.0f * p.a - p.b - p.c) / 3.0f, b = (p.b - p.c) * _1_SQRT3;
  return sqrtf(a * a + b * b);
}
void kv(const char* k, float v, int d) { Serial.print(' '); Serial.print(k); Serial.print('='); Serial.print(v, d); }

// 伸展位置からの角度 [deg]（握る向きが正）
float posDeg() { return (motor.shaft_angle - g_zero) * DEG * (g_sign != 0.0f ? g_sign : 1.0f); }
bool  ready() { return g_aligned && g_ppOk && g_finger >= 1 && g_finger <= 5 && g_sign != 0.0f && g_rangeDeg > 5.0f && !g_userStop; }

// ばね補償表の直線補間（範囲外は端の値）
float springAt(float xDeg) {
  if (!g_kSet || g_rangeDeg <= 0) return 0.0f;
  float u = xDeg / g_rangeDeg * (NK - 1);
  if (u <= 0) return g_k[0];
  if (u >= NK - 1) return g_k[NK - 1];
  int i = (int)u; float f = u - i;
  return g_k[i] + (g_k[i + 1] - g_k[i]) * f;
}

// ---------------- 停止・有効化 ----------------
void disableMotor() { motor.target = 0; if (motor.enabled) motor.disable(); }
void stopMotor(const char* reason, bool fault) {
  disableMotor();
  g_netNow = 0;
  if (fault) { g_fault = true; g_releasedSince = 0; }
  if (g_calState == ST_CAL) g_calAbort = true;
  g_lastStop = reason;
  Serial.print(F("#STOP ")); Serial.println(reason);
}
void enableMotor() {
  encoder.update();
  motor.shaft_angle = motor.shaftAngle();   // 無効中に動いた分を反映
  motor.shaft_velocity = 0;
  motor.target = 0;
  motor.enable();
}

// ---------------- 毎ループの監視 ----------------
void monitor(float dt) {
  float i = readIMag();
  g_iFilt  += (i - g_iFilt) * (dt / (0.003f + dt));
  g_iSqAvg += (i * i - g_iSqAvg) * (dt / (THERMAL_TAU_S + dt));
  if (millis() - g_lastVbusMs > 20) { g_lastVbusMs = millis(); g_vbus = readVbus(); }
  if (!motor.enabled) return;
  if (g_iFilt > I_TRIP) {
    if (!g_overSince) g_overSince = millis();
    else if (millis() - g_overSince > I_TRIP_MS) { stopMotor("過電流", true); return; }
  } else g_overSince = 0;
  if (g_vbus < VBUS_MIN - 0.5f || g_vbus > VBUS_MAX + 0.5f) { stopMotor("VBUS範囲外", true); return; }
  if (fabsf(motor.shaft_velocity) > SPEED_LIMIT_RPM * RPM) { stopMotor("速度超過", true); return; }
  if (g_iSqAvg > I_RATED * I_RATED) { stopMotor("発熱保護（30秒平均電流が定格超過）", true); return; }
  if (g_calState != ST_CAL && g_sign != 0.0f && g_rangeDeg > 0 && posDeg() > g_rangeDeg + RANGE_FAULT_DEG) { stopMotor("可動範囲を大きく超えた（ワイヤ外れ・滑り?）", true); return; }
}

// ---------------- 指令に従う（1 ms ごと）----------------
// 指令の決め方：届いている → その値 / 途切れ → 最後の値を LINK_HOLD_MS 保ち LINK_FADE_MS で 0 へ / mode 0 → 0
float linkCmd(unsigned long nowMs) {
  if (!fl.n_ok || g_finger < 1) return 0.0f;
  unsigned long age = nowMs - fl.last_ok_ms;
  if (age < LINK_WATCH_MS) {
    if (fl.mode != 1) { g_lastGood = 0; return 0.0f; }
    int16_t c = fl.cmd[g_finger - 1];
    g_lastGood = (float)constrain((int)c, 0, 1000);
    return g_lastGood;
  }
  if (age < LINK_HOLD_MS) return g_lastGood;
  if (age < LINK_HOLD_MS + LINK_FADE_MS) return g_lastGood * (1.0f - (float)(age - LINK_HOLD_MS) / LINK_FADE_MS);
  g_lastGood = 0;
  return 0.0f;
}

void emgTick(unsigned long nowMs) {
  float c = linkCmd(nowMs);
  bool released = (c <= 0.0f);
  if (g_fault) {                            // 停止後：脱力（この指 0）が続いたら解除
    if (released && fl.n_ok && nowMs - fl.last_ok_ms < LINK_WATCH_MS) {
      if (!g_releasedSince) g_releasedSince = nowMs;
      else if (nowMs - g_releasedSince > RELEASE_TO_CLEAR_MS) { g_fault = false; Serial.println(F("#CLEAR 脱力を確認したので再開できます")); }
    } else g_releasedSince = 0;
    g_cEff = 0; return;
  }
  if (!ready()) { g_cEff = 0; if (motor.enabled) disableMotor(); return; }

  // 押す分をなだらかに（強める向きは NET_RISE_S、弱める向きは NET_FALL_S かけて）
  float tgt = g_net * c / 1000.0f;
  float d = tgt - g_netNow, up = g_net / (NET_RISE_S * 1000.0f), dn = g_net / (NET_FALL_S * 1000.0f);
  g_netNow += (d > up) ? up : (d < -dn) ? -dn : d;
  g_cEff = c;

  if (released && g_netNow <= 0.0f) {       // 脱力：電流 0（ばねで開く）→ 1 秒続いたら無効（空転）
    if (!g_idleSince) g_idleSince = nowMs;
    if (motor.enabled) { motor.target = 0; if (nowMs - g_idleSince > IDLE_DISABLE_MS) disableMotor(); }
    g_iSpr = 0; return;
  }
  g_idleSince = 0;
  if (!motor.enabled) enableMotor();

  float x = posDeg();
  g_iSpr = springAt(x);
  // 端の手前で押す分を絞る
  float hard = g_rangeDeg - LIMIT_HARD_DEG, soft = g_rangeDeg - LIMIT_SOFT_DEG;
  float kLim = constrain((hard - x) / (hard - soft), 0.0f, 1.0f);
  // 握る向きに速すぎたら押す分を絞る（空振り）
  float v = g_sign * motor.shaft_velocity / RPM;
  float kSpd = (v > SPEED_SOFT_RPM) ? constrain((SPEED_LIMIT_RPM - v) / (SPEED_LIMIT_RPM - SPEED_SOFT_RPM), 0.0f, 1.0f) : 1.0f;
  float iGrip = g_iSpr + g_netNow * kLim * kSpd;
  if (x > soft && v > 0) iGrip -= LIMIT_DAMP_A_PER_RPM * v * (1.0f - kLim);   // 端に向かう速さを殺す
  if (x > hard) iGrip -= LIMIT_BACK_A;                                          // 端の手前に押し戻す
  iGrip = constrain(iGrip, -I_CMD_MAX, I_CMD_MAX);
  motor.target = g_sign * iGrip;
}

// ---------------- 状態送信 ----------------
void addF(char* b, int& n, const char* k, float v, int d) {
  if (n > 220) return;
  n += snprintf(b + n, 256 - n, " %s=", k);
  if (isnan(v)) { n += snprintf(b + n, 256 - n, "nan"); return; }
  long scale = 1; for (int i = 0; i < d; i++) scale *= 10;
  long x = lroundf(fabsf(v) * scale);
  if (v < 0 && x != 0) b[n++] = '-';
  if (d > 0) n += snprintf(b + n, 256 - n, "%ld.%0*ld", x / scale, d, x % scale);
  else n += snprintf(b + n, 256 - n, "%ld", x);
}
int stateCode() {
  if (g_calState == ST_CAL) return ST_CAL;
  if (g_fault) return ST_FAULT;
  if (g_userStop) return ST_STOP;
  return (g_aligned && g_ppOk) ? ST_READY : ST_NOALIGN;
}
void sendTel() {
  char b[256];
  int n = snprintf(b, sizeof(b), "#TEL f=%d st=%d en=%d rdy=%d ks=%d", g_finger, stateCode(), motor.enabled ? 1 : 0, ready() ? 1 : 0, g_kSet ? 1 : 0);
  addF(b, n, "x", (g_aligned ? posDeg() : NAN), 1);
  addF(b, n, "rng", g_rangeDeg, 1);
  addF(b, n, "rpm", (g_sign != 0.0f ? g_sign : 1.0f) * motor.shaft_velocity / RPM, 1);
  addF(b, n, "c", g_cEff, 0);
  addF(b, n, "net", g_netNow, 3);
  addF(b, n, "spr", g_iSpr, 3);
  addF(b, n, "isp", (g_sign != 0.0f ? g_sign : 1.0f) * motor.current_sp, 3);
  addF(b, n, "im", g_iFilt, 3);
  addF(b, n, "irms", sqrtf(g_iSqAvg), 3);
  addF(b, n, "vbus", g_vbus, 2);
  addF(b, n, "tv", readTempV(), 3);
  n += snprintf(b + n, sizeof(b) - n, " age=%lu ok=%lu crc=%lu lost=%lu zmis=%lu\n",
                fl.n_ok ? (unsigned long)(millis() - fl.last_ok_ms) : 99999UL, (unsigned long)fl.n_ok,
                (unsigned long)fl.n_crc, (unsigned long)fl.n_lost, (unsigned long)encoder.indexMismatch);
  if (Serial.availableForWrite() >= n) Serial.write((const uint8_t*)b, n);
}

// ---------------- 範囲測定などで使う「監視しながら待つ」----------------
// 届いたフレームは受け取るだけ（使わない）。X か E 以外の文字が届いたら中止
void pollSerialDuringCal() {
  static char t[8]; static int tn = 0;
  while (Serial.available()) {
    uint8_t b = (uint8_t)Serial.read();
    if (fl.pos > 0 || b == 0xAA) { fl_rx_byte(&fl, b, millis()); continue; }
    if (b == '\n' || b == '\r') { if (tn > 0) { t[tn] = 0; if (toupper(t[0]) == 'X') { g_calAbort = true; } tn = 0; } continue; }
    if (b >= 0x20 && b <= 0x7E && tn < 7) t[tn++] = (char)b;
  }
}
bool runFor(unsigned long ms) {
  unsigned long t0 = millis();
  while (millis() - t0 < ms) {
    unsigned long now = micros(); float dt = (now - g_lastUs) * 1e-6f; g_lastUs = now;
    if (dt <= 0 || dt > 0.05f) dt = 1e-4f;
    if (motor.enabled) { motor.loopFOC(); motor.move(); } else { encoder.update(); motor.shaft_angle = motor.shaftAngle(); }
    monitor(dt);
    pollSerialDuringCal();
    if (g_calAbort) return false;
  }
  return true;
}
void restAndZero(unsigned long ms) {        // 脱力してばねで伸展位置へ戻し、そこを 0 点にする
  disableMotor();
  runFor(ms);
  encoder.update(); motor.shaft_angle = motor.shaftAngle();
  g_zero = motor.shaft_angle;
}

// ---------------- 範囲測定 ----------------
// 向き → 曲げ（端で止まるまで）→ 戻し、の電流を 1° ごとに記録。曲げと戻しの平均 = ばねの張力分（摩擦は打ち消し合う）
void cmdCal() {
  if (!g_aligned || !g_ppOk) { Serial.println(F("#CAL ok=0 reason=先に位置合わせ(A)")); return; }
  if (g_fault) { Serial.println(F("#CAL ok=0 reason=停止中（脱力の指令かEで解除）")); return; }
  g_calState = ST_CAL; g_calAbort = false; g_userStop = false;
  Serial.println(F("#CALSTART 範囲測定を始めます（X で中止）"));
  restAndZero(600);
  enableMotor();
  motor.updateMotionControlType(MotionControlType::velocity);
  motor.updateCurrentLimit(DET_I);
  motor.PID_velocity.reset();

  // 1. 握る向きの判定（伸展側はばねで端に押し付けられているので、動けるのは曲げる向きだけ）
  float s0 = motor.shaft_angle, sign = 0.0f;
  motor.target = DET_RPM * RPM;
  bool ok = runFor(1500);
  if (ok && (motor.shaft_angle - s0) * DEG > DET_MOVE_DEG) sign = +1.0f;
  if (ok && sign == 0.0f) {
    disableMotor(); ok = runFor(800); s0 = motor.shaft_angle; enableMotor();
    motor.updateMotionControlType(MotionControlType::velocity); motor.PID_velocity.reset();
    motor.target = -DET_RPM * RPM;
    ok = ok && runFor(1500);
    if (ok && (motor.shaft_angle - s0) * DEG < -DET_MOVE_DEG) sign = -1.0f;
  }
  if (!ok || sign == 0.0f) {
    motor.updateMotionControlType(MotionControlType::torque); disableMotor(); g_calState = ST_NOALIGN;
    Serial.println(ok ? F("#CAL ok=0 reason=どちらの向きにも動かない（ワイヤ・ばねを確認）") : F("#CAL ok=0 reason=中止"));
    return;
  }
  g_sign = sign;
  restAndZero(1000);

  // 2. 曲げ：端（止まる）まで
  for (int i = 0; i < NB; i++) { g_binF[i] = g_binE[i] = 0; g_cntF[i] = g_cntE[i] = 0; }
  enableMotor();
  motor.updateMotionControlType(MotionControlType::velocity); motor.updateCurrentLimit(CAL_I); motor.PID_velocity.reset();
  motor.target = g_sign * CAL_RPM * RPM;
  float endDeg = NAN, ref = 0; unsigned long stallSince = 0, t0 = millis(), lastPt = 0;
  unsigned long tLimit = (unsigned long)(CAL_MAX_DEG / (CAL_RPM * 6.0f) * 2000.0f) + 5000;
  while (millis() - t0 < tLimit) {
    if (!runFor(2)) break;
    float x = posDeg(), iA = g_sign * motor.current_sp;
    int b = (int)x;
    if (b >= 0 && b < NB) { g_binF[b] += iA; g_cntF[b]++; }
    if (millis() - lastPt > 500) { lastPt = millis(); Serial.print(F("#CALPT dir=flex")); kv("x", x, 1); kv("i", iA, 3); Serial.println(); }
    bool sat = fabsf(motor.current_sp) >= 0.95f * CAL_I;
    if (!sat || !stallSince || fabsf(x - ref) > 0.5f) { if (!sat) stallSince = 0; else { stallSince = millis(); ref = x; } }
    else if (millis() - stallSince > 400) { endDeg = x; break; }
    if (x > CAL_MAX_DEG) break;
  }
  if (g_calAbort || isnan(endDeg)) {
    motor.updateMotionControlType(MotionControlType::torque); restAndZero(1000); g_calState = ST_NOALIGN;
    Serial.println(g_calAbort ? F("#CAL ok=0 reason=中止") : F("#CAL ok=0 reason=端に当たらない（ワイヤ外れ・滑り?）"));
    return;
  }
  // 3. 戻し：伸展位置の近くまで（ばねに逆らって支えながら）
  //    速度 PI の積分はリセットしない（リセットすると支えが一瞬抜けて、ばねで指が急に戻る）
  motor.target = -g_sign * CAL_RPM * RPM;
  t0 = millis();
  while (millis() - t0 < tLimit) {
    if (!runFor(2)) break;
    float x = posDeg(), iA = g_sign * motor.current_sp;
    int b = (int)x;
    if (b >= 0 && b < NB) { g_binE[b] += iA; g_cntE[b]++; }
    if (millis() - lastPt > 500) { lastPt = millis(); Serial.print(F("#CALPT dir=ext")); kv("x", x, 1); kv("i", iA, 3); Serial.println(); }
    if (x < 3.0f) break;
  }
  motor.updateMotionControlType(MotionControlType::torque);
  motor.updateCurrentLimit(I_CMD_MAX);
  restAndZero(1000);
  if (g_calAbort) { g_calState = ST_NOALIGN; Serial.println(F("#CAL ok=0 reason=中止")); return; }

  // 4. ばね補償表：範囲 = 端 − 2°。各点の前後 3° の平均（曲げと戻しの平均。片方しかなければその値）
  //    端に押し付けた区間（端から END_EXCL_DEG 以内）の記録は電流が上限に張り付くので使わず、手前の 2 点から直線で延ばす
  g_rangeDeg = endDeg - 2.0f;
  const float END_EXCL_DEG = 5.0f;
  int useMax = (int)(endDeg - END_EXCL_DEG);
  float fricSum = 0; int fricN = 0, lastValid = -1;
  for (int k = 0; k < NK; k++) {
    float xk = g_rangeDeg * k / (NK - 1);
    float sf = 0, se = 0; int nf = 0, ne = 0;
    for (int b = (int)xk - 3; b <= (int)xk + 3; b++) {
      if (b < 0 || b >= NB || b > useMax) continue;
      if (g_cntF[b]) { sf += g_binF[b] / g_cntF[b]; nf++; }
      if (g_cntE[b]) { se += g_binE[b] / g_cntE[b]; ne++; }
    }
    bool valid = (nf && ne) || ((nf || ne) && xk <= useMax);
    if (nf && ne) { g_k[k] = 0.5f * (sf / nf + se / ne); fricSum += 0.5f * (sf / nf - se / ne); fricN++; }
    else if (valid) g_k[k] = nf ? sf / nf : se / ne;
    if (valid) lastValid = k;
    else if (lastValid >= 1) {                       // 直線で延ばす
      float x1 = g_rangeDeg * (lastValid - 1) / (NK - 1), x2 = g_rangeDeg * lastValid / (NK - 1);
      g_k[k] = g_k[lastValid] + (g_k[lastValid] - g_k[lastValid - 1]) / (x2 - x1) * (xk - x2);
    } else g_k[k] = (lastValid == 0) ? g_k[0] : 0.0f;
    if (g_k[k] < 0) g_k[k] = 0;
    if (g_k[k] > I_CMD_MAX) g_k[k] = I_CMD_MAX;
  }
  g_kSet = true;
  g_calState = ST_NOALIGN;
  Serial.print(F("#CAL ok=1")); kv("sign", g_sign, 0); kv("range_deg", g_rangeDeg, 1); kv("end_deg", endDeg, 1);
  kv("fric_A", fricN ? fricSum / fricN : NAN, 3); Serial.print(F(" K="));
  for (int k = 0; k < NK; k++) { Serial.print(lroundf(g_k[k] * 1000.0f)); if (k < NK - 1) Serial.print(','); }
  Serial.println();
}

// ---------------- コマンド ----------------
void cmdId() {
  Serial.print(F("#ID fw=" SKETCH_ID)); Serial.print(F(" f=")); Serial.print(g_finger);
  Serial.print(F(" aligned=")); Serial.print((g_aligned && g_ppOk) ? 1 : 0);
  Serial.print(F(" sign=")); Serial.print((int)g_sign); kv("rng", g_rangeDeg, 1); Serial.print(F(" ks=")); Serial.println(g_kSet ? 1 : 0);
}
void cmdAlign(bool force) {
  if (g_calState == ST_CAL) return;
  if (!(g_vbus >= VBUS_MIN)) { Serial.println(F("#ALIGN ok=0 reason=モーター用12Vが入っていません")); return; }
  if (force && g_aligned) { g_ppOk = true; Serial.println(F("#ALIGN ok=1 forced=1")); return; }
  disableMotor();
  motor.updateMotionControlType(MotionControlType::torque);
  motor.voltage_sensor_align = UQ_ALIGN;
  motor.zero_electric_angle = NOT_SET;
  motor.sensor_direction = Direction::UNKNOWN;
  motor.enable();
  int ok = motor.initFOC();
  motor.disable();
  g_aligned = (ok == 1);
  g_ppOk = g_aligned && (motor.pp_check_result || force);
  g_calState = ST_CAL; g_calAbort = false;          // 0 点合わせの間だけ（runFor を使うため）
  restAndZero(700);                                  // ばねで伸展位置に戻ったところを 0 点に
  g_calState = ST_NOALIGN;
  if (g_ppOk) { g_userStop = false; g_fault = false; }
  Serial.print(F("#ALIGN ok=")); Serial.print(g_ppOk ? 1 : 0); kv("initFOC", ok, 0); kv("pp_check", motor.pp_check_result, 0);
  kv("zero_elec", motor.zero_electric_angle, 4); Serial.print(F(" dir=")); Serial.println(motor.sensor_direction == Direction::CW ? "CW" : "CCW");
}
void cmdStatus() {
  Serial.print(F("#STATUS fw=" SKETCH_ID)); Serial.print(F(" f=")); Serial.print(g_finger);
  Serial.print(F(" aligned=")); Serial.print(g_aligned); Serial.print(F(" pp_ok=")); Serial.print(g_ppOk);
  Serial.print(F(" fault=")); Serial.print(g_fault); Serial.print(F(" stop=")); Serial.print(g_userStop);
  Serial.print(F(" last=")); Serial.print(g_lastStop);
  kv("sign", g_sign, 0); kv("rng", g_rangeDeg, 1); kv("net", g_net, 3); Serial.print(F(" K="));
  for (int k = 0; k < NK; k++) { Serial.print(lroundf(g_k[k] * 1000.0f)); if (k < NK - 1) Serial.print(','); }
  kv("vbus", g_vbus, 2); kv("zmis", encoder.indexMismatch, 0); Serial.println();
}
void cmdHelp() { Serial.println(F("#HELP ID S H | F n  G s  RNG deg  K a0,..,a15[mA]  NET A | A AF Z CAL | X E | R hz")); }

void handleLine(char* s) {
  for (char* p = s; *p; p++) *p = toupper(*p);
  while (*s == ' ') s++;
  if (!*s) return;
  char* arg = s; while (*arg && *arg >= 'A' && *arg <= 'Z') arg++;
  char key[5] = {0}; for (int i = 0; i < 4 && s + i < arg; i++) key[i] = s[i];
  while (*arg == ' ') arg++;
  bool hasV = *arg != 0; float v = hasV ? atof(arg) : 0;
  if (!strcmp(key, "ID")) cmdId();
  else if (!strcmp(key, "S")) cmdStatus();
  else if (!strcmp(key, "H")) cmdHelp();
  else if (!strcmp(key, "F") && hasV) { int f = (int)v; g_finger = (f >= 1 && f <= 5) ? f : 0; Serial.print(F("#ACK F ")); Serial.println(g_finger); }
  else if (!strcmp(key, "G") && hasV) { g_sign = v > 0 ? 1.0f : v < 0 ? -1.0f : 0.0f; Serial.print(F("#ACK G ")); Serial.println((int)g_sign); }
  else if (!strcmp(key, "RNG") && hasV) { g_rangeDeg = constrain(v, 0.0f, CAL_MAX_DEG); Serial.print(F("#ACK RNG")); kv("deg", g_rangeDeg, 1); Serial.println(); }
  else if (!strcmp(key, "NET") && hasV) { g_net = constrain(v, 0.0f, I_CMD_MAX); Serial.print(F("#ACK NET")); kv("A", g_net, 3); Serial.println(); }
  else if (!strcmp(key, "K") && hasV) {
    int k = 0; char* p = arg;
    float tmp[NK];
    while (k < NK && *p) { tmp[k++] = constrain((float)atof(p) / 1000.0f, 0.0f, I_CMD_MAX); while (*p && *p != ',') p++; if (*p == ',') p++; }
    if (k == NK) { for (int i = 0; i < NK; i++) g_k[i] = tmp[i]; g_kSet = true; Serial.println(F("#ACK K")); }
    else { Serial.print(F("#ERR K は 16 個必要（受け取ったのは ")); Serial.print(k); Serial.println(F(" 個）")); }
  }
  else if (!strcmp(key, "A")) cmdAlign(false);
  else if (!strcmp(key, "AF")) cmdAlign(true);
  else if (!strcmp(key, "Z")) { encoder.update(); motor.shaft_angle = motor.shaftAngle(); g_zero = motor.shaft_angle; Serial.println(F("#ACK Z")); }
  else if (!strcmp(key, "CAL")) cmdCal();
  else if (!strcmp(key, "X")) { g_userStop = true; stopMotor("ユーザー停止", false); }
  else if (!strcmp(key, "E")) { g_userStop = false; g_fault = false; Serial.println(F("#ACK E")); }
  else if (!strcmp(key, "R") && hasV) { g_telHz = constrain(v, 0.0f, 50.0f); Serial.print(F("#ACK R")); kv("hz", g_telHz, 1); Serial.println(); }
  else { Serial.print(F("#ERR 不明なコマンド: ")); Serial.println(s); }   // フレームの切れ端の可能性があるので止めない
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  SimpleFOCDebug::enable(&Serial);
  for (int k = 0; k < NK; k++) g_k[k] = 0;
  fl_init(&fl, 1, 0.0f);                    // 受け取り（CRC・ずれの立て直し）だけ使う
  encoder.init();
  motor.linkSensor(&encoder);
  driver.voltage_power_supply = SUPPLY;
  driver.voltage_limit        = SUPPLY;
  driver.pwm_frequency        = 25000;
  bool drvOk = driver.init();
  motor.linkDriver(&driver);
  cs.linkDriver(&driver);
  cs.skip_align = true;
  g_csOk = (cs.init() == 1);                 // 監視専用
  motor.torque_controller = TorqueControlType::estimated_current;
  motor.controller        = MotionControlType::torque;   // target = 電流 [A]
  motor.voltage_limit     = SUPPLY / 2.0f;
  motor.current_limit     = I_CMD_MAX;
  motor.velocity_limit    = 30 * RPM;
  motor.PID_velocity.P = 0.06f; motor.PID_velocity.I = 1.2f; motor.PID_velocity.D = 0;
  motor.PID_velocity.output_ramp = 400.0f;
  motor.LPF_velocity.Tf = 0.01f;
  motor.P_angle.P = 10.0f;
  motor.init();
  motor.disable();
  Serial.print(F("\n#BOOT " SKETCH_ID " enc=")); Serial.print(encoder.initialized ? "OK" : "NG");
  Serial.print(F(" drv=")); Serial.print(drvOk ? "OK" : "NG");
  Serial.print(F(" cs=")); Serial.print(g_csOk ? "OK" : "NG");
  kv("VBUS", g_csOk ? readVbus() : NAN, 2); Serial.println();
  if (!g_csOk) { Serial.println(F("#ERR 電流センサー不可。安全監視が働かないので運転しません")); while (1) { delay(100); } }
  cmdId();
}

void loop() {
  unsigned long now = micros();
  float dt = (now - g_lastUs) * 1e-6f; g_lastUs = now;
  if (dt <= 0 || dt > 0.05f) dt = 0.0f;

  unsigned long ms = millis();
  if (ms != g_lastMs) { g_lastMs = ms; emgTick(ms); }   // 指令の処理は 1 ms に 1 回

  if (motor.enabled) { motor.loopFOC(); motor.move(); }
  else { encoder.update(); if (g_aligned) motor.shaft_angle = motor.shaftAngle(); }
  monitor(dt > 0 ? dt : 1e-4f);

  if (g_telHz > 0 && millis() - g_lastTelMs >= (unsigned long)(1000.0f / g_telHz)) { g_lastTelMs = millis(); sendTel(); }

  // シリアル：0xAA で始まるものは指令フレーム、それ以外は文字のコマンド
  static char buf[160]; static int n = 0;
  int budget = 64;                                        // 1 回の loop で読む上限（FOC を止めない）
  while (Serial.available() && budget--) {
    uint8_t b = (uint8_t)Serial.read();
    if (fl.pos > 0 || b == 0xAA) {
      if (b == 0xAA && fl.pos == 0) n = 0;                // 手前の切れ端は文字として扱わない
      fl_rx_byte(&fl, b, millis()); continue;
    }
    if (b == '\n' || b == '\r') { if (n > 0) { buf[n] = 0; n = 0; handleLine(buf); } continue; }
    if (b < 0x20 || b > 0x7E) continue;
    if (n < (int)sizeof(buf) - 1) buf[n++] = (char)b;
  }
}
