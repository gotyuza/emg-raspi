/*
 * test_finger_ctrl.c — finger_ctrl.c の単体テスト（可動域制限・スルーレート・再同期）
 * ビルド・実行:
 *   gcc -Wall -Wextra -Werror -std=c99 -I../BG431_HandFinger \
 *       test_finger_ctrl.c ../BG431_HandFinger/finger_ctrl.c -lm -o test_finger_ctrl && ./test_finger_ctrl
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "finger_ctrl.h"

static int g_fail = 0;

#define ASSERT_TRUE(cond, msg) do { \
    if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); g_fail++; } \
} while (0)

#define ASSERT_NEAR(actual, expected, eps, msg) do { \
    float _a = (actual), _e = (expected); \
    if (fabsf(_a - _e) > (eps)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s (actual=%.5f expected=%.5f)\n", __FILE__, __LINE__, msg, _a, _e); \
        g_fail++; \
    } \
} while (0)

static void make_frame(uint8_t out[14], uint8_t seq, uint8_t mode, const int16_t cmd[5]) {
    out[0] = FC_SYNC_BYTE;
    out[1] = seq;
    out[2] = mode;
    for (int i = 0; i < 5; i++) {
        uint16_t u = (uint16_t)cmd[i];
        out[3 + 2 * i] = (uint8_t)(u & 0xFFu);
        out[4 + 2 * i] = (uint8_t)((u >> 8) & 0xFFu);
    }
    out[13] = fc_crc8(&out[1], 12);
}

static uint8_t feed_frame(FingerCtrl *fc, const uint8_t f[14], uint32_t now_ms) {
    uint8_t ok = 0;
    for (int i = 0; i < 14; i++) {
        ok |= fc_rx_byte(fc, f[i], now_ms);
    }
    return ok;
}

static void test_frame_parse_and_resync(void) {
    FingerCtrl fc;
    fc_init(&fc, 2);

    int16_t cmd[5] = {100, 500, 300, 400, 50};
    uint8_t f[14];
    make_frame(f, 10, 1, cmd);
    ASSERT_TRUE(feed_frame(&fc, f, 100) == 1, "valid frame accepted");
    ASSERT_TRUE(fc.n_ok == 1 && fc.n_crc == 0 && fc.n_lost == 0, "counters ok");

    float i_out = fc_step(&fc, 101, 1, 0.0f, 0.0f);
    ASSERT_TRUE(fc.alive == 1, "alive after valid frame");
    ASSERT_TRUE(fc_my_cmd(&fc) == 500, "finger 2 cmd is 500");
    ASSERT_TRUE(i_out > 0.0f, "current ramps up");

    /* ゴミバイト + 偽0xAA の後ろに正しいフレーム → 再同期 */
    uint8_t garbage[4] = {0x12, FC_SYNC_BYTE, 0x01, 0x02};
    for (int i = 0; i < 4; i++) fc_rx_byte(&fc, garbage[i], 120);
    make_frame(f, 13, 1, cmd);
    uint8_t ok = feed_frame(&fc, f, 121);
    ASSERT_TRUE(ok == 1, "resyncs after fake 0xAA");
    ASSERT_TRUE(fc.n_crc >= 1, "crc error counted for fake sync");
    ASSERT_TRUE(fc.n_lost == 2, "seq gap counted as lost=2");

    /* 途中欠損タイムアウト */
    fc_rx_byte(&fc, FC_SYNC_BYTE, 200);
    fc_rx_byte(&fc, 0x01, 200);
    ASSERT_TRUE(fc.pos == 2, "partial frame buffered");
    fc_check_rx_timeout(&fc, 220);
    ASSERT_TRUE(fc.pos == 0, "partial frame cleared on timeout");
}

static void test_slew_sign_and_watchdog(void) {
    FingerCtrl fc;
    fc_init(&fc, 1);
    fc.grip_sign = -1.0f;
    fc.i_max_A = 0.50f;
    fc.rise_ms = 250.0f; /* 0.002 A/ms */
    fc.fall_ms = 50.0f;  /* 0.010 A/ms */
    fc.watchdog_ms = 100;

    int16_t cmd[5] = {1000, 0, 0, 0, 0};
    uint8_t f[14];
    uint32_t t = 0;
    float out = 0.0f;
    for (int step = 0; step < 300; step++) {
        if (step % 20 == 0) {
            make_frame(f, (uint8_t)(step / 20), 1, cmd);
            feed_frame(&fc, f, t);
        }
        t += 1;
        out = fc_step(&fc, t, 1, 0.5f, 0.0f);
        if (step == 99) {
            ASSERT_NEAR(fc.i_out_grip, 0.20f, 0.005f, "100ms ramp reaches 0.20A");
            ASSERT_NEAR(out, -0.20f, 0.005f, "grip_sign=-1 applied");
        }
    }
    ASSERT_NEAR(fc.i_out_grip, 0.50f, 0.001f, "300ms reaches full 0.50A");
    ASSERT_NEAR(out, -0.50f, 0.001f, "motor target -0.50A");

    /* ウォッチドッグ途絶 */
    for (int step = 0; step < 160; step++) {
        t += 1;
        out = fc_step(&fc, t, 1, 0.5f, 0.0f);
    }
    ASSERT_TRUE(fc.alive == 0, "watchdog expires");
    ASSERT_NEAR(out, 0.0f, 0.001f, "decays to 0A after watchdog");
}

static void test_angle_range_limit_and_velocity_derate(void) {
    FingerCtrl fc;
    fc_init(&fc, 1);
    fc.i_max_A = 0.50f;
    fc.rise_ms = 10.0f;
    fc.angle_min_rad  = -0.1f;
    fc.angle_max_rad  = 2.0f;  /* 完全屈曲 2.0 rad */
    fc.angle_soft_rad = 0.5f;  /* 1.5 rad から減衰開始 */

    /* 可動域内（通常運転） */
    float out = 0.0f;
    for (int i = 0; i < 20; i++) {
        out = fc_compute_current(&fc, 1, 1000, 1.0f, 0.0f);
    }
    ASSERT_TRUE(fc.angle_limited == 0 && fc.angle_under == 0, "inside range");
    ASSERT_NEAR(out, 0.50f, 0.001f, "full current inside range");

    /* 完全伸展下限を下回った場合（フラグ検知、握り方向復帰は許可） */
    out = fc_compute_current(&fc, 1, 1000, -0.2f, 0.0f);
    ASSERT_TRUE(fc.angle_under == 1, "angle_under flagged below min");
    ASSERT_NEAR(out, 0.50f, 0.001f, "grip direction still allowed to pull back into range");

    /* 完全屈曲手前の減衰ゾーン中間 (1.75 rad -> 50%) */
    out = fc_compute_current(&fc, 1, 1000, 1.75f, 0.0f);
    ASSERT_TRUE(fc.angle_limited == 1 && fc.angle_under == 0, "limited in soft zone");
    ASSERT_NEAR(out, 0.25f, 0.001f, "half current at midpoint of soft zone");

    /* 完全屈曲到達 (>= 2.0 rad -> 0A) */
    out = fc_compute_current(&fc, 1, 1000, 2.1f, 0.0f);
    ASSERT_TRUE(fc.angle_limited == 1, "limited at/above angle_max");
    ASSERT_NEAR(out, 0.0f, 0.001f, "zero current at/above angle_max");

    /* 空振り速度絞り (speed_soft=120, vel_zero=270 -> 中間 195 rpm で 50%, 270 rpm で 0%) */
    out = fc_compute_current(&fc, 1, 1000, 0.5f, 195.0f);
    ASSERT_NEAR(out, 0.25f, 0.001f, "velocity derating 50% at 195 rpm");
    out = fc_compute_current(&fc, 1, 1000, 0.5f, 270.0f);
    ASSERT_NEAR(out, 0.0f, 0.001f, "velocity derating 0% at 270 rpm before VLIM");
}

static void test_return_damping(void) {
    FingerCtrl fc;
    fc_init(&fc, 2);
    fc.grip_sign = -1.0f;
    fc.i_max_A = 0.80f;
    fc.ret_damp_A_per_100rpm = 0.20f;
    fc.ret_damp_max_A = 0.40f;
    fc.angle_max_rad = 2.0f;

    /* 脱力・静止（-3 rpm は 5 rpm 不感帯内）→ ブレーキ 0 A */
    float out = fc_compute_current(&fc, 1, 0, 1.0f, -3.0f);
    ASSERT_NEAR(fc.i_damp_now, 0.0f, 0.0001f, "no damping inside 5rpm deadband");
    ASSERT_NEAR(out, 0.0f, 0.0001f, "0A at rest");

    /* 脱力・ばね復元 -105 rpm（実効 100 rpm）→ 握り方向に +0.20A (motor は grip_sign=-1 で -0.20A) */
    out = fc_compute_current(&fc, 1, 0, 2.0f, -105.0f);
    ASSERT_NEAR(fc.i_damp_now, 0.20f, 0.001f, "0.20A return damping at -105rpm even at angle_max");
    ASSERT_NEAR(out, -0.20f, 0.001f, "motor brake matches grip_sign");

    /* 強い戻り -400 rpm → 上限 ret_damp_max_A = 0.40A でクランプ */
    out = fc_compute_current(&fc, 1, 0, 1.0f, -400.0f);
    ASSERT_NEAR(fc.i_damp_now, 0.40f, 0.001f, "clamped at ret_damp_max_A");
    ASSERT_NEAR(out, -0.40f, 0.001f, "clamped motor output");

    /* 握り方向の回転 (+100 rpm) にはブレーキがかからない */
    out = fc_compute_current(&fc, 1, 0, 1.0f, +100.0f);
    ASSERT_NEAR(fc.i_damp_now, 0.0f, 0.0001f, "no damping on positive grip velocity");
}

int main(void) {
    test_frame_parse_and_resync();
    test_slew_sign_and_watchdog();
    test_angle_range_limit_and_velocity_derate();
    test_return_damping();

    if (g_fail == 0) {
        printf("ALL finger_ctrl TESTS PASSED!\n");
        return 0;
    }
    printf("FAILED: %d assertions\n", g_fail);
    return 1;
}
