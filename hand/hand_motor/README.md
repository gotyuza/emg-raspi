# hand_motor — 筋電義手 モーター駆動側システム（Raspberry Pi 3 / PC ＋ B-G431B-ESC1 × 5）

推定側 Raspberry Pi 5（`emg_live/live_infer.py --send`）から Wi-Fi（UDP 19 バイト・ポート 5010）で受け取った指 5 本の指令（0〜1000）をもとに、ST-LINK/V2-1 の USB 固有番号で識別した 5 台の ST B-G431B-ESC1 をトルク制御するシステムです。

## フォルダ構成

```
hand_motor/
├── README.md                          # 本手順書
├── stm32/
│   ├── BG431_HandFinger/              # Arduino IDE で開くスケッチ（5台すべてに同一バイナリを書き込み）
│   │   ├── BG431_HandFinger.ino       # 本体（SimpleFOC 2.4.0・可動域制限・安全監視）
│   │   ├── finger_ctrl.h / .c         # 制御コア＆14Bフレームパーサ（MCU 非依存）
│   │   ├── G431Tim4Encoder.h          # TIM4 ハードウェアエンコーダ（PB6/PB7/PB8）
│   │   └── build_opt.h                # -DHAL_OPAMP_MODULE_ENABLED
│   └── test/
│       └── test_finger_ctrl.c         # PC 上の gcc 単体テスト
└── host/                              # モーター側 Raspberry Pi 3 / PC プログラム（pyserial のみ）
    ├── hand_motor.py                  # 統合 CLI ツール（対話シェル＋サブコマンド）
    ├── board_manager.py               # ST-LINK USB 固有番号識別・5台並列通信＆テレメトリ監視
    ├── protocol.py                    # 14B バイナリフレーム＆テレメトリ/コマンド解析
    ├── udp_rx.py                      # 推定側 Pi 5（wifi_link.py）互換 UDP 受信
    ├── config.py                      # 設定ファイル管理
    ├── config_example.json            # 5本指設定テンプレート
    ├── requirements.txt               # pyserial
    └── tests/
        └── test_host.py               # 単体・仮想5台結合テスト
```

---

## 1. STM32（B-G431B-ESC1）への書き込み

1. Arduino IDE で `hand_motor/stm32/BG431_HandFinger/BG431_HandFinger.ino` を開きます。
2. ボード設定：
   - Board: `B-G431B-ESC1`（STM32duino）
   - SimpleFOC 2.4.0（`enableTimerClock(handle->Instance)` 修正済み）
   - 同じフォルダに `build_opt.h`・`G431Tim4Encoder.h`・`finger_ctrl.h`・`finger_ctrl.c` があることを確認します。
3. **5 台すべてに同じスケッチをそのまま書き込みます**（ボードごとにコードを書き換える必要はありません）。

---

## 2. モーター側 Raspberry Pi 3 / PC の準備

`hand_motor/host` フォルダを Raspberry Pi 3 または PC にコピーし、`pyserial` を入れます。

```bash
# Raspberry Pi 3（公式 OS）
pip install --break-system-packages -r requirements.txt
# ユーザーを dialout グループに入れておくと sudo 不要で /dev/ttyACM* にアクセス可能
sudo usermod -aG dialout $USER

# Windows / Linux PC
pip install -r requirements.txt
```

---

## 3. 初回セットアップ（1 回だけ実施）

### 3-1. ST-LINK USB 固有番号と指（1〜5）の紐づけ

```bash
python3 hand_motor.py setup
```

- **方式 1（1 台ずつ USB を挿す）** を使うと、差し間違いなく親指（1）〜小指（5）の ST-LINK 固有番号（VID `0483` / PID `374B`）を `config.json` に登録できます。
- 登録後は USB ハブのどのポートに挿し直しても（Windows の COM 番号が変わっても）自動で正しい指と設定が対応づきます。
- 確認コマンド：
  ```bash
  python3 hand_motor.py scan
  ```

### 3-2. 各指のキャリブレーション（方向・握り向き・可動域）

モーター用 12V 電源を入れ、指 1 本ずつ（例：人差し指 = 2）キャリブレーションします。

```bash
python3 hand_motor.py calibrate 2
```

ガイドに従って以下の 3 ステップを実施すると、すべて `config.json` に自動保存されます（個別ステップ `--step dir|sign|range` も可能）：

1. **`dir`（初回のみ）**：`IF` フル位置合わせでセンサー方向（`CW` / `CCW`）と極対数 7 を確認します。
   - **一度 `CW/CCW` を保存すれば、次回からの通常位置合わせ（`I`）は方向掃引の大きな回転を省略し、糸が付いたまま最小回転で安全に完了します。**
2. **`sign`**：微小電流（既定 0.15 A）を短時間流し、指が曲がる向きに合わせて `grip_sign`（`+1` / `-1`）を決定します。
3. **`range`**：モーターを脱力（空転）状態にして完全伸展〜完全屈曲の可動域を測ります。
   - **手でモーター（プーリー）をゆっくり回して糸のたるみがない状態**にし、完全伸展で Enter（0° 原点記録）→ 完全屈曲で Enter（リアルタイム角度表示を見ながら `angle_max_deg` 記録）します。
   - 可動域ソフトリミットを無効にしたい場合は `angle_max_deg: 0.0` に設定します。

### 3-3. 単体テスト（電極を付けずに確認）

```bash
# 人差し指（2番）を指令 200 で 3 秒保持
python3 hand_motor.py test --hold 2 200 --sec 3

# 0 → 400 → 0 を 10 秒でスイープ（指先力センサーでのキャリブレーション用）
python3 hand_motor.py test --sweep 2 --max 400 --sec 10
```

---

## 4. 当日の運用手順

1. **電源投入**：モーター用 12V を入れてから、5 台の USB をモーター側 Pi 3 / PC に接続（すべての指が全開であることを確認）。
2. **起動・位置合わせ・本番駆動**：

   **方法 A：統合対話コンソールを使う（おすすめ）**
   ```bash
   python3 hand_motor.py
   ```
   コンソール内で順に実行：
   ```
   hand> align              # 全ボードへ CFG 同期 → 1台ずつ最小回転位置合わせ＋全開0°原点設定
   hand> status             # 5 指すべて IDLE / VBUS ≈ 12V / angle ≈ 0° を確認
   hand> run --log run.csv  # 本番 UDP 受信・駆動開始（CSV ログ保存）
   ```

   **方法 B：コマンド一発で起動する**
   ```bash
   python3 hand_motor.py run --from <推定側Pi5のIP> --max 400 --log run.csv
   ```
   （未アライメントの指があれば起動時に自動で設定同期と位置合わせ `I` を実行します）

3. **推定側 Raspberry Pi 5（変更なし）から送信**：
   ```bash
   python3 live_infer.py bundle/S01_xxx.npz --send <モーター側Pi3のIP>:5010
   ```

4. **感度・応答カーブの調整**（推論側の最大値が 700 程度しか出ない場合など）：
   対話コンソール（`python3 hand_motor.py`）で以下を設定・確認し、`save` で `config.json` に保存できます：
   ```
   hand> gain 1.43          # 全体倍率（700 × 1.43 ≒ 1000 で最大出力に到達）
   hand> gain 2 1.2         # 人差し指だけさらに 1.2 倍
   hand> curve log 10       # 対数カーブ（低めの値から素早く反応。強さは 5〜20 で調整）
   hand> deadband 10        # 脱力時の微小ノイズをカット
   hand> save               # config.json に保存
   ```
   `run` 起動時にコマンド引数で一時変更も可能です：
   ```bash
   python3 hand_motor.py run --gain 1.43 --curve log --curve-param 10 --deadband 10
   ```

5. **運転中のキー操作（`run` 画面）**：
   - `x`：全指緊急停止（`X` 送信）
   - `e`：緊急停止／フォルト解除（`E` 送信）
   - `z`：全指の現在位置を伸展 0° 原点に再設定
   - `+` / `-`（または `]` / `[`）：全体倍率 `global_gain` を ±0.1 リアルタイム調整
   - `c`：応答カーブ（`linear` / `log` / `gamma`）をリアルタイム切替
   - `q` または `Ctrl+C`：脱力フレームを 3 回送信して安全終了

---

## 5. テストの実行（開発・確認用）

### STM32 制御コアの単体テスト（PC / Linux）
```bash
gcc -Wall -Wextra -Werror -std=c99 \
    -Ihand_motor/stm32/BG431_HandFinger \
    hand_motor/stm32/test/test_finger_ctrl.c \
    hand_motor/stm32/BG431_HandFinger/finger_ctrl.c \
    -lm -o /tmp/test_finger_ctrl && /tmp/test_finger_ctrl
```

### ホスト側 Python テスト（仮想 5 台 STM32＋`emg_live` 互換検証）
```bash
python3 -m unittest discover -s hand_motor/host/tests -v
```

### Pi 5・STM32 なしでの UDP ループバック試験
端末 1：`python3 hand_motor.py run --dry-run`
端末 2：`python3 hand_motor.py udp-sim --dest 127.0.0.1:5010 --max 400`

---

## 6. 安全機構のまとめ

- **二重ウォッチドッグ**：UDP が 100 ms 途絶えるとホストが脱力（mode=0）を送信。さらに STM32 側も 100 ms フレーム途絶で自動脱力し、1 秒続くとモーターを無効（空転）にします。
- **STM32 側ハード監視**：3 シャント実測電流 > 1.25 A（30 ms）、VBUS 範囲外（< 10.3 V または > 13.7 V）、速度超過（> 300 rpm）、30 秒実効電流 > 0.81 A（発熱保護）で即時停止。脱力が 300 ms 続くまで自動再開しません。
- **可動域制限・復元ダンピング**：完全伸展（0°）〜完全屈曲（`angle_max_deg`）の範囲で、完全屈曲の手前（`angle_soft_deg` 幅）から握り電流を滑らかに 0 A へ絞り、上限超えを防止します。完全伸展側（`angle_min_deg` 未満）は下限フラグで監視します。脱力してばねで戻る際は、戻し速度に比例した穏やかな粘性ブレーキ（`ret_damp_a_per_100rpm`、`damp` コマンドで調整可）をかけて糸のたるみを防ぎ、静止後に自動で空転へ移行します。空振り時の速度絞り（120〜270 rpm）と電流上限（≦ 0.80 A）も併用します。
