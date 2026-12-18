#include "finger_ctrl.h"
#include <math.h>

static float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

uint8_t fc_crc8(const uint8_t *data, int len) {
    uint8_t c = 0;
    for (int i = 0; i < len; i++) {
        c ^= data[i];
        for (int k = 0; k < 8; k++) {
            c = (c & 0x80u) ? (uint8_t)((c << 1) ^ 0x07u) : (uint8_t)(c << 1);
        }
    }
    return c;
}

void fc_init(FingerCtrl *fc, uint8_t my_finger) {
    uint8_t *p = (uint8_t *)fc;
    for (unsigned i = 0; i < sizeof(*fc); i++) p[i] = 0;

    fc->my_finger       = (my_finger <= 5u) ? my_finger : 0u;
    fc->grip_sign       = +1.0f;

    fc->i_max_A         = 0.50f;

    fc->angle_min_rad   = -5.0f * (3.14159265f / 180.0f);
    fc->angle_max_rad   = 0.00f; /* 0 = 可動域ソフトリミット無効（計測後に設定） */
    fc->angle_soft_rad  = 15.0f * (3.14159265f / 180.0f);

    fc->speed_soft_rpm  = 120.0f;
    fc->speed_limit_rpm = 600.0f;

    fc->ret_damp_A_per_100rpm = 0.20f; /* 100rpm の戻りで 0.20A の穏やかなブレーキ (0 で無効) */
    fc->ret_damp_max_A        = 0.40f;

    fc->rise_ms         = 300.0f;
    fc->fall_ms         = 30.0f;
    fc->watchdog_ms     = 100u;
}

void fc_reset_rx(FingerCtrl *fc) {
    fc->pos = 0;
    fc->rx_start_ms = 0;
}

void fc_reset_output(FingerCtrl *fc) {
    fc->i_grip_now    = 0.0f;
    fc->i_damp_now    = 0.0f;
    fc->i_out_grip    = 0.0f;
    fc->angle_limited = 0u;
    fc->angle_under   = 0u;
}

void fc_check_rx_timeout(FingerCtrl *fc, uint32_t now_ms) {
    if (fc->pos > 0u && (uint32_t)(now_ms - fc->rx_start_ms) > FC_FRAME_RX_TIMEOUT) {
        fc->pos = 0u;
        fc->n_crc++;
    }
}

static uint8_t parse_frame(FingerCtrl *fc, uint32_t now_ms) {
    const uint8_t *b = fc->buf;
    if (b[2] > 1u) {
        fc->n_crc++;
        return 0u;
    }
    uint8_t seq = b[1];
    if (fc->n_ok > 0u) {
        uint8_t diff = (uint8_t)(seq - fc->last_seq);
        if (diff != 1u) {
            fc->n_lost += (uint8_t)(diff - 1u);
        }
    }
    fc->last_seq = seq;
    for (int i = 0; i < 5; i++) {
        uint16_t raw = (uint16_t)((uint16_t)b[3 + 2 * i] | ((uint16_t)b[4 + 2 * i] << 8));
        fc->cmd[i] = (int16_t)raw;
    }
    fc->mode = b[2];
    fc->last_ok_ms = now_ms;
    fc->n_ok++;
    return 1u;
}

uint8_t fc_rx_byte(FingerCtrl *fc, uint8_t b, uint32_t now_ms) {
    if (fc->pos == 0u) {
        if (b != FC_SYNC_BYTE) return 0u;
        fc->rx_start_ms = now_ms;
    }
    fc->buf[fc->pos++] = b;
    if (fc->pos < FC_FRAME_LEN) return 0u;

    if (fc_crc8(&fc->buf[1], 12) == fc->buf[13]) {
        uint8_t ok = parse_frame(fc, now_ms);
        fc->pos = 0u;
        return ok;
    }

    /* CRC 不一致：バッファ内に次の 0xAA があればそこから再同期 */
    fc->n_crc++;
    uint8_t k = 1u;
    while (k < FC_FRAME_LEN && fc->buf[k] != FC_SYNC_BYTE) k++;
    uint8_t n = 0u;
    for (uint8_t j = k; j < FC_FRAME_LEN; j++) {
        fc->buf[n++] = fc->buf[j];
    }
    fc->pos = n;
    if (n > 0u) fc->rx_start_ms = now_ms;
    return 0u;
}

int16_t fc_my_cmd(const FingerCtrl *fc) {
    if (!fc->alive || fc->my_finger < 1u || fc->my_finger > 5u) return 0;
    int16_t c = fc->cmd[fc->my_finger - 1u];
    if (c < 0) return 0;
    if (c > 1000) return 1000;
    return c;
}

float fc_compute_current(FingerCtrl *fc, uint32_t dt_ms, int16_t cmd_0_1000,
                         float grip_angle_rad, float grip_vel_rpm) {
    if (dt_ms > 50u) dt_ms = 50u;
    float dt = (float)dt_ms;

    float i_max = clampf(fc->i_max_A, 0.0f, FC_HARD_I_LIMIT_A);

    int16_t c = cmd_0_1000;
    if (c < 0) c = 0;
    if (c > 1000) c = 1000;

    float i_tgt = (c > 0) ? (i_max * ((float)c / 1000.0f)) : 0.0f;

    /* スルーレート制限（立ち上がりは緩やか、立ち下がりは素早く） */
    float rise_step = (fc->rise_ms > 1.0f && i_max > 0.0f) ? (i_max * dt / fc->rise_ms) : i_max;
    float fall_step = (fc->fall_ms > 1.0f && i_max > 0.0f) ? (i_max * dt / fc->fall_ms) : i_max;
    float d = i_tgt - fc->i_grip_now;
    if (d > rise_step) d = rise_step;
    if (d < -fall_step) d = -fall_step;
    fc->i_grip_now += d;
    if (fc->i_grip_now < 1e-5f) fc->i_grip_now = 0.0f;

    /* 完全伸展側の下限監視 */
    fc->angle_under = (grip_angle_rad < fc->angle_min_rad) ? 1u : 0u;

    /* 完全屈曲側の可動域ソフトリミット（angle_max_rad に向けて握り電流を滑らかに 0 へ絞る） */
    float k_ang = 1.0f;
    fc->angle_limited = 0u;
    if (fc->angle_max_rad > 0.0f) {
        float soft = (fc->angle_soft_rad > 1e-3f) ? fc->angle_soft_rad : 1e-3f;
        float start = fc->angle_max_rad - soft;
        if (start < 0.0f) start = 0.0f;
        if (grip_angle_rad >= fc->angle_max_rad) {
            k_ang = 0.0f;
            fc->angle_limited = 1u;
        } else if (grip_angle_rad > start) {
            k_ang = (fc->angle_max_rad - grip_angle_rad) / (fc->angle_max_rad - start);
            k_ang = clampf(k_ang, 0.0f, 1.0f);
            fc->angle_limited = 1u;
        }
    }

    /* 空振り時の速度絞り（暴走停止閾値 VLIM より手前 speed_soft + 150 rpm で確実に 0 へ絞る） */
    float k_vel = 1.0f;
    float vel_zero = fc->speed_soft_rpm + 150.0f;
    if (vel_zero > fc->speed_limit_rpm) vel_zero = fc->speed_limit_rpm;
    if (grip_vel_rpm > fc->speed_soft_rpm && vel_zero > fc->speed_soft_rpm) {
        k_vel = (vel_zero - grip_vel_rpm) / (vel_zero - fc->speed_soft_rpm);
        k_vel = clampf(k_vel, 0.0f, 1.0f);
    }

    /* 復元時の粘性ダンピング（ばねで開く負速度に対してのみ、糸を軽く引き留めるブレーキをかける） */
    fc->i_damp_now = 0.0f;
    if (fc->ret_damp_A_per_100rpm > 0.0f && fc->ret_damp_max_A > 0.0f && grip_vel_rpm < -5.0f) {
        float ret_rpm = -grip_vel_rpm - 5.0f; /* 5 rpm 未満は不感帯（静止時ノイズ防止） */
        float d_max = clampf(fc->ret_damp_max_A, 0.0f, FC_HARD_I_LIMIT_A);
        fc->i_damp_now = clampf(fc->ret_damp_A_per_100rpm * (ret_rpm / 100.0f), 0.0f, d_max);
    }

    float i_grip_eff = clampf(fc->i_grip_now * k_ang * k_vel, 0.0f, i_max);
    fc->i_out_grip = clampf(i_grip_eff + fc->i_damp_now, 0.0f, FC_HARD_I_LIMIT_A);
    return fc->grip_sign * fc->i_out_grip;
}

float fc_step(FingerCtrl *fc, uint32_t now_ms, uint32_t dt_ms,
              float grip_angle_rad, float grip_vel_rpm) {
    fc->link_recent = (fc->n_ok > 0u && (uint32_t)(now_ms - fc->last_ok_ms) < fc->watchdog_ms) ? 1u : 0u;
    fc->alive = (fc->link_recent && fc->mode == 1u) ? 1u : 0u;
    int16_t c = fc_my_cmd(fc);
    return fc_compute_current(fc, dt_ms, c, grip_angle_rad, grip_vel_rpm);
}
