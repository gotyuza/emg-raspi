// Arduino UNO R4：指先 5 枚の FlexiForce（OP07 回路の出力 0〜5 V）を A0〜A4 で読み、
// 1 秒に 200 回、USB でラズパイに送る。
// 【オーバーサンプリング版】5 ms の間に各 ch を何回も読んで平均し、ノイズを減らしてから送る。
//   回数 N は起動時に analogRead の速さを測って、5 ms の 6 割に収まる最大の値に自動で決める（上限 64）。
//   平均の回数を 4 倍にすると、ばらばらなノイズは約半分になる。
//
// 送る形（1 行 = 1 回）： 番号,A0,A1,A2,A3,A4\n   （値は 0〜16383、14 ビット。今までと同じ形）
//   A0 = 親指, A1 = 人差し指, A2 = 中指, A3 = 薬指, A4 = 小指
//   起動時に "# ..." で始まる行を 1 回だけ送る（ラズパイ側は数字 6 個でない行を読み飛ばす）
//
// 配線：各 OP07 回路の出力 → 1 kΩ（保護用）→ A0〜A4。OP07 回路の GND と Arduino の GND をつなぐ。
// 電源：Arduino はラズパイの USB から。OP07 の ±5 V は電池から（Arduino の 5V ピンからはとらない）。

const unsigned long PERIOD_US = 5000;   // 5 ms = 200 Hz（送る回数。変えない）
const int PINS[5] = {A0, A1, A2, A3, A4};
const int N_MAX = 64;

unsigned long next_t;
unsigned long seq = 0;
int N = 1;

void setup() {
  Serial.begin(115200);
  analogReadResolution(14);             // UNO R4 は 14 ビットまで
  // analogRead 1 回の時間を測る（5 ch × 20 回）
  unsigned long t0 = micros();
  for (int k = 0; k < 20; k++)
    for (int i = 0; i < 5; i++) analogRead(PINS[i]);
  float us_per_read = (micros() - t0) / 100.0;
  N = (int)(PERIOD_US * 0.6 / (us_per_read * 5));
  if (N < 1) N = 1;
  if (N > N_MAX) N = N_MAX;
  delay(1500);                          // USB がつながるのを待つ（ラズパイ側が読み始めるまで）
  Serial.print("# analogRead "); Serial.print(us_per_read, 1);
  Serial.print(" us, oversample N="); Serial.println(N);
  next_t = micros();
}

void loop() {
  if ((long)(micros() - next_t) < 0) return;
  next_t += PERIOD_US;
  long sum[5] = {0, 0, 0, 0, 0};
  for (int k = 0; k < N; k++)            // 5 ch を順番に、N 周
    for (int i = 0; i < 5; i++) sum[i] += analogRead(PINS[i]);
  Serial.print(seq++);
  for (int i = 0; i < 5; i++) { Serial.print(','); Serial.print((sum[i] + N / 2) / N); }
  Serial.print('\n');
}
