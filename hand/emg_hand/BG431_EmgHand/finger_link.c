#include "finger_link.h"

static uint8_t crc8(const uint8_t *d, int n) {
    uint8_t c = 0;
    for (int i = 0; i < n; i++) {
        c ^= d[i];
        for (int k = 0; k < 8; k++) c = (c & 0x80) ? (uint8_t)((c << 1) ^ 0x07) : (uint8_t)(c << 1);
    }
    return c;
}

void fl_init(FingerLink *fl, uint8_t my_finger, float i_max_A) {
    uint8_t *p = (uint8_t *)fl;
    for (unsigned i = 0; i < sizeof(*fl); i++) p[i] = 0;
    fl->my_finger = (my_finger >= 1 && my_finger <= 5) ? my_finger : 1;
    fl->watchdog_ms = 100;
    fl->i_max_A = i_max_A;
    fl->i_open_A = 0.0f;
    fl->rise_A_per_ms = i_max_A / 300.0f;   /* 0 → 最大に 0.3 秒以上かける */
    fl->fall_A_per_ms = i_max_A / 30.0f;    /* 最大 → 0 は 0.03 秒 */
}

static void parse(FingerLink *fl, uint32_t now_ms) {
    const uint8_t *b = fl->buf;
    if (b[2] > 1) { fl->n_crc++; return; }
    uint8_t seq = b[1];
    if (fl->n_ok && (uint8_t)(seq - fl->last_seq) != 1) fl->n_lost += (uint8_t)(seq - fl->last_seq - 1);
    fl->last_seq = seq;
    for (int i = 0; i < 5; i++) fl->cmd[i] = (int16_t)(b[3 + 2 * i] | (b[4 + 2 * i] << 8));
    fl->mode = b[2];
    fl->last_ok_ms = now_ms;
    fl->n_ok++;
}

void fl_rx_byte(FingerLink *fl, uint8_t b, uint32_t now_ms) {
    if (fl->pos == 0 && b != 0xAA) return;            /* 始まりの印を待つ */
    fl->buf[fl->pos++] = b;
    if (fl->pos < 14) return;
    if (crc8(&fl->buf[1], 12) == fl->buf[13]) {
        parse(fl, now_ms);
        fl->pos = 0;
        return;
    }
    /* CRC が合わない：途中から読み始めた可能性があるので、受け取った中の次の 0xAA から読み直す */
    fl->n_crc++;
    uint8_t k = 1;
    while (k < 14 && fl->buf[k] != 0xAA) k++;
    uint8_t n = 0;
    for (uint8_t j = k; j < 14; j++) fl->buf[n++] = fl->buf[j];
    fl->pos = n;
}

int16_t fl_my_cmd(const FingerLink *fl) {
    if (!fl->alive) return 0;
    int16_t c = fl->cmd[fl->my_finger - 1];
    return c < 0 ? 0 : (c > 1000 ? 1000 : c);
}

float fl_tick(FingerLink *fl, uint32_t now_ms) {
    fl->alive = fl->n_ok > 0 && (uint32_t)(now_ms - fl->last_ok_ms) < fl->watchdog_ms && fl->mode == 1;
    int16_t c = fl_my_cmd(fl);
    float target = (c > 0) ? fl->i_max_A * (float)c / 1000.0f : fl->i_open_A;
    float d = target - fl->i_now;
    if (d > fl->rise_A_per_ms) d = fl->rise_A_per_ms;
    if (d < -fl->fall_A_per_ms) d = -fl->fall_A_per_ms;
    fl->i_now += d;
    return fl->i_now;
}
