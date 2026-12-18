/*
 * finger_link：ラズパイ（stm32_link.py / motor_bridge.py）からの指令フレームを受け取り、
 * この板のモーターの電流指令 [A] を返す部品。マイコンの機能には依存しない（PC でもテストできる）。
 *
 * フレーム（14 バイト、20 ms ごと、115200 bps）
 *   [0] 0xAA  [1] seq  [2] mode（0 = 脱力 / 1 = 指令に従う）
 *   [3..12] int16 × 5（リトル）指 1〜5（1 = 親指 … 5 = 小指）の指令 0〜1000
 *   [13] CRC-8（多項式 0x07、初期値 0）を [1..12] にかけた値
 *
 * 使い方
 *   受信した 1 バイトごとに   fl_rx_byte(&fl, b, now_ms);
 *   1 ms ごとに               float i_A = fl_tick(&fl, now_ms);   → 電流指令にする
 */
#ifndef FINGER_LINK_H
#define FINGER_LINK_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* 設定（fl_init のあとで変えてよい） */
    uint8_t  my_finger;      /* この板が動かす指 1〜5 */
    uint32_t watchdog_ms;    /* これより長く正しいフレームが来なければ脱力（既定 100） */
    float    i_max_A;        /* 指令 1000 のときの電流 [A] */
    float    i_open_A;       /* 脱力・指令 0 のときの電流 [A]（開く向きは負。ばねで開くなら 0） */
    float    rise_A_per_ms;  /* 強める向きの速さの上限 [A/ms]（急に握らない） */
    float    fall_A_per_ms;  /* 弱める向きの速さの上限 [A/ms]（大きめ = すぐ緩む） */

    /* 受信の状態（読むだけ） */
    uint8_t  buf[14], pos;
    volatile int16_t  cmd[5];
    volatile uint8_t  mode, last_seq;
    volatile uint32_t last_ok_ms;
    volatile uint32_t n_ok, n_crc, n_lost;
    float    i_now;
    uint8_t  alive;          /* 1 = 指令に従っている（届いている・mode 1） / 0 = 脱力 */
} FingerLink;

void  fl_init(FingerLink *fl, uint8_t my_finger, float i_max_A);
void  fl_rx_byte(FingerLink *fl, uint8_t b, uint32_t now_ms);
float fl_tick(FingerLink *fl, uint32_t now_ms);
int16_t fl_my_cmd(const FingerLink *fl);   /* この指の指令 0〜1000（脱力中は 0） */

#ifdef __cplusplus
}
#endif
#endif
