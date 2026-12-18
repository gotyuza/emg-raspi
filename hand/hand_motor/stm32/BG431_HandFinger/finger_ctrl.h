/*
 * finger_ctrl.h — STM32 (B-G431B-ESC1) 用の指1本トルク制御コア＆フレームパーサ
 *
 * マイコン非依存の純粋 C99 モジュール（PC 上で gcc 単体テスト可能）。
 *
 * 機能:
 *  1. ホストからの 14 バイト指令フレーム受信（0xAA + seq + mode + int16×5 + CRC-8）
 *     - CRC 検証・再同期・途中途切れタイムアウトによるテキストコマンド保護
 *  2. 20 ms 周期フレームの 100 ms ウォッチドッグ監視とスルーレート制限
 *  3. 可動域制限（完全伸展 0° 〜 完全屈曲 angle_max のソフトリミット＆下限監視）
 *  4. 空振り時の速度絞りおよび絶対電流上限クランプ
 */
#ifndef FINGER_CTRL_H
#define FINGER_CTRL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FC_SYNC_BYTE         0xAAu
#define FC_FRAME_LEN         14u
#define FC_FRAME_RX_TIMEOUT  15u   /* 14B @ 115200bps ≈ 1.2ms。これを超えたら途中欠損として破棄 */
#define FC_HARD_I_LIMIT_A    0.80f /* GB2806 定格 0.81A に対する絶対上限 */

typedef struct {
    /* ===== 動的に変更可能な設定パラメータ ===== */
    uint8_t  my_finger;         /* 1=親指 .. 5=小指（0=未割当：指令無視） */
    float    grip_sign;         /* +1.0f または -1.0f（握り方向） */

    float    i_max_A;           /* 指令 1000 時の電流 [A] (<= FC_HARD_I_LIMIT_A) */

    float    angle_min_rad;     /* 完全伸展側の下限監視角 [rad] (既定 -5 deg 相当) */
    float    angle_max_rad;     /* 完全屈曲側の上限角 [rad] (<= 0 で可動域ソフトリミット無効) */
    float    angle_soft_rad;    /* 完全屈曲手前の減衰ゾーン幅 [rad] */

    float    speed_soft_rpm;    /* 握り方向の速度絞り開始 [rpm] */
    float    speed_limit_rpm;   /* 速度上限（暴走停止閾値）[rpm] */

    float    ret_damp_A_per_100rpm; /* 脱力復元時の粘性ブレーキ [A / 100rpm] (0 で無効) */
    float    ret_damp_max_A;        /* 復元ブレーキ電流の上限 [A] */

    float    rise_ms;           /* 0 -> i_max_A の立ち上がり時間 [ms] */
    float    fall_ms;           /* i_max_A -> 0 の立ち下がり時間 [ms] */
    uint32_t watchdog_ms;       /* フレーム途絶で脱力する時間 [ms] */

    /* ===== フレーム受信状態 ===== */
    uint8_t  buf[FC_FRAME_LEN];
    uint8_t  pos;
    uint32_t rx_start_ms;

    int16_t  cmd[5];
    uint8_t  mode;
    uint8_t  last_seq;
    uint32_t last_ok_ms;
    uint32_t n_ok;
    uint32_t n_crc;
    uint32_t n_lost;

    /* ===== 制御内部状態（参照用） ===== */
    uint8_t  alive;             /* 1 = フレーム生存かつ mode==1 */
    uint8_t  link_recent;       /* 1 = フレーム自体はウォッチドッグ内に届いている (mode 0 含む) */
    uint8_t  angle_limited;     /* 1 = 完全屈曲側ソフトリミット作動中 */
    uint8_t  angle_under;       /* 1 = 完全伸展側下限 (angle_min_rad) を下回っている */
    float    i_grip_now;        /* スルーレート後の電流指令 [A] */
    float    i_damp_now;        /* 復元時の粘性ブレーキ電流 [A] */
    float    i_out_grip;        /* 握り方向正の最終電流指令 [A] */
} FingerCtrl;

void    fc_init(FingerCtrl *fc, uint8_t my_finger);
void    fc_reset_rx(FingerCtrl *fc);
void    fc_reset_output(FingerCtrl *fc);
uint8_t fc_crc8(const uint8_t *data, int len);

/* 1バイト受信処理。正常フレームを1件確定したら 1、それ以外は 0 を返す */
uint8_t fc_rx_byte(FingerCtrl *fc, uint8_t b, uint32_t now_ms);

/* 途中欠損フレームのタイムアウト監視（loop の各回で呼ぶ） */
void    fc_check_rx_timeout(FingerCtrl *fc, uint32_t now_ms);

/* 現在この指に適用されている指令 0..1000（脱力・未割当なら 0） */
int16_t fc_my_cmd(const FingerCtrl *fc);

/*
 * 制御ステップ（通常 1ms ごとに呼ぶ。dt_ms は実経過 ms）。
 *   grip_angle_rad : 完全伸展原点 (0°) からの握り方向角度 [rad]
 *   grip_vel_rpm   : 握り方向正の角速度 [rpm]
 * 戻り値: モーター座標系の電流指令 [A]（= grip_sign * i_out_grip）
 */
float   fc_step(FingerCtrl *fc, uint32_t now_ms, uint32_t dt_ms,
                float grip_angle_rad, float grip_vel_rpm);

/* 手動把持テスト（G コマンド）向けに、指定の指令 0..1000 に対する出力を計算 */
float   fc_compute_current(FingerCtrl *fc, uint32_t dt_ms, int16_t cmd_0_1000,
                           float grip_angle_rad, float grip_vel_rpm);

#ifdef __cplusplus
}
#endif

#endif /* FINGER_CTRL_H */
