// G431Tim4Encoder.h
// B-G431B-ESC1 専用: TIM4 ハードウェアエンコーダ（SimpleFOC Sensor）
//
//  A -> PB6 (TIM4_CH1, AF2)   ボード上の HALL1/ENCODER_A (J8: A+/H1)
//  B -> PB7 (TIM4_CH2, AF2)   ボード上の HALL2/ENCODER_B (J8: B+/H2)
//  Z -> PB8 (TIM4_CH3, AF2)   ボード上の HALL3/ENCODER_Z (J8: Z+/H3)  ※任意
//
// ・STM32duinoのB-G431B-ESC1用 PinMap_TIM では PB6/PB7/PB8 の TIM4 行がコメントアウト
//   されているため、SimpleFOC純正の STM32HWEncoder は init() に失敗する。
//   本クラスはピンマップを使わず、GPIOとTIM4を直接設定する。
// ・A/Bは TIM4 エンコーダモード(4逓倍)でハードウェア計数 → 割り込み不要・取りこぼしなし
// ・ZはTIM4_CH3のインプットキャプチャで「Zの瞬間のカウント値」をハードウェアで記録。
//   カウンタは0..CPR-1で一周するので、同じ方向に通過する限り毎回同じ値がキャプチャされる。
//   逆方向から通過するとZパルス幅＋ヒステリシスぶん（数カウント）ずれるのは正常な現象なので、
//   方向が変わった場合は indexReversal として別に数える。
// ・TIM4は16bit。CPR(=4*PPR)は65536以下（PPR<=16384）である必要がある。

#pragma once

#include <Arduino.h>
#include "common/base_classes/Sensor.h"
#include "common/foc_utils.h"
#include "drivers/hardware_specific/stm32/stm32_mcu.h"

#if !defined(STM32G4xx)
#error "G431Tim4Encoder は STM32G4 (B-G431B-ESC1) 用です"
#endif

class G431Tim4Encoder : public Sensor {
public:
  // ppr      : A相の1回転パルス数（MT6835のABZ分解能と同じ値）
  // icFilter : 入力デジタルフィルタ ICxF (0..15)。0=なし、3=fCK_INTで8サンプル一致（推奨の軽いフィルタ）
  // useIndex : PB8(Z)のハードウェアキャプチャを使うか
  explicit G431Tim4Encoder(uint32_t ppr, uint32_t icFilter = 3, bool useIndex = true)
    : cpr(ppr * 4u), _icFilter(icFilter & 0xFu), _useIndex(useIndex) {}

  void init() override {
    initialized = false;
    if (cpr == 0 || cpr > 65536u) return;            // 16bitカウンタに収まらない

    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_TIM4_CLK_ENABLE();

    GPIO_InitTypeDef g = {};
    g.Pin       = GPIO_PIN_6 | GPIO_PIN_7 | (_useIndex ? GPIO_PIN_8 : 0);
    g.Mode      = GPIO_MODE_AF_PP;
    g.Pull      = GPIO_NOPULL;                       // MT6835はプッシュプル出力
    g.Speed     = GPIO_SPEED_FREQ_HIGH;
    g.Alternate = GPIO_AF2_TIM4;
    HAL_GPIO_Init(GPIOB, &g);

    _htim.Instance               = TIM4;
    _htim.Init.Prescaler         = 0;
    _htim.Init.CounterMode       = TIM_COUNTERMODE_UP;
    _htim.Init.Period            = cpr - 1u;         // 0..CPR-1 で一周
    _htim.Init.ClockDivision     = TIM_CLOCKDIVISION_DIV1;
    _htim.Init.RepetitionCounter = 0;
    _htim.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;

    TIM_Encoder_InitTypeDef e = {};
    e.EncoderMode  = TIM_ENCODERMODE_TI12;           // A,B両エッジ = 4逓倍
    e.IC1Polarity  = TIM_ICPOLARITY_RISING;
    e.IC1Selection = TIM_ICSELECTION_DIRECTTI;
    e.IC1Prescaler = TIM_ICPSC_DIV1;
    e.IC1Filter    = _icFilter;
    e.IC2Polarity  = TIM_ICPOLARITY_RISING;
    e.IC2Selection = TIM_ICSELECTION_DIRECTTI;
    e.IC2Prescaler = TIM_ICPSC_DIV1;
    e.IC2Filter    = _icFilter;
    if (HAL_TIM_Encoder_Init(&_htim, &e) != HAL_OK) return;

    if (_useIndex) {
      // CH3 = 入力キャプチャ（TI3、立ち上がり、フィルタ同じ）。割り込みは使わずポーリング
      TIM4->CCER  &= ~(TIM_CCER_CC3E | TIM_CCER_CC3P | TIM_CCER_CC3NP);
      TIM4->CCMR2 &= ~(TIM_CCMR2_CC3S_Msk | TIM_CCMR2_IC3F_Msk | TIM_CCMR2_IC3PSC_Msk);
      TIM4->CCMR2 |= (1u << TIM_CCMR2_CC3S_Pos) | (_icFilter << TIM_CCMR2_IC3F_Pos);
      TIM4->SR     = ~(TIM_SR_CC3IF | TIM_SR_CC3OF);
      TIM4->CCER  |= TIM_CCER_CC3E;
    }

    if (HAL_TIM_Encoder_Start(&_htim, TIM_CHANNEL_ALL) != HAL_OK) return;
    TIM4->CNT = 0;

    stm32_reserveTimer(TIM4);                        // SimpleFOCのPWMドライバ等にTIM4を使わせない
    initialized = true;
    Sensor::init();                                  // 基底クラスの初期化（角度/速度の初期値）
  }

  // loopFOC()/motor.move() から毎回呼ばれる。Zキャプチャのポーリングもここで行う
  void update() override {
    Sensor::update();
    if (!_useIndex || !initialized) return;
    uint32_t sr = TIM4->SR;
    if (sr & TIM_SR_CC3IF) {
      uint16_t cap = (uint16_t)TIM4->CCR3;           // 読むとCC3IFはクリアされる
      if (sr & TIM_SR_CC3OF) {                       // 前回値を読む前に次のZが来た
        indexOvercapture++;
        TIM4->SR = ~TIM_SR_CC3OF;
      }
      uint8_t dir = (TIM4->CR1 & TIM_CR1_DIR) ? 0 : 1;   // 1=アップカウント（ポーリング時点の方向）
      if (indexCount > 0 && cap != indexCapture) {
        if (dir == _indexDirPrev) indexMismatch++;        // 同方向なのに位置がずれた = 取りこぼし/ノイズ
        else                      indexReversal++;        // 逆方向から通過（正常）
      }
      _indexDirPrev = dir;
      indexCapture = cap;
      indexCount++;
    }
  }

  uint16_t rawCount() const { return (uint16_t)TIM4->CNT; }

  bool     initialized      = false;
  uint32_t cpr;                       // 4*PPR
  // Z（インデックス）関連の統計
  uint32_t indexCount       = 0;      // Zを検出した回数
  uint16_t indexCapture     = 0;      // 直近のZでのカウント値
  uint32_t indexMismatch    = 0;      // 同じ方向で通過したのに前回と違う値だった回数（取りこぼし/ノイズ）
  uint32_t indexReversal    = 0;      // 逆方向から通過して値がずれた回数（正常）
  uint32_t indexOvercapture = 0;      // Zが速すぎてキャプチャを読み逃した回数

protected:
  float getSensorAngle() override {
    return _2PI * (float)TIM4->CNT / (float)cpr;
  }

private:
  TIM_HandleTypeDef _htim = {};
  uint32_t _icFilter;
  bool _useIndex;
  uint8_t _indexDirPrev = 1;
};
