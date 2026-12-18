# live — 実機での記録・校正・推定（PiEEG-16 → Raspberry Pi 5 → Wi-Fi → モーター側）

筋電から指 5 本の力を推定し、0〜1000 の指令を Wi-Fi（UDP）でモーター側へ送るまでのプログラムです。
モーター側（受け取って STM32 へ送る部分）は `hand/` にあります。

```
電極 9ch ─ PiEEG-16 ─ pieeg16-acq（1000 SPS・ゲイン 6）
                         │ WebSocket
                         ├─ record_calib.py → <被験者>_calib_<日時>.npz（筋電 ＋ 目標の線 ＋ 力センサー（あれば））
                         │        └→ PC の task_view.py（本人が見る画面）
                         │  finetune_device.py（事前学習モデル ＋ 校正の記録 → bundle/<名前>.onnx / .npz）
                         └─ live_infer.py（20 ms ごとに推定）──UDP 5010──→ モーター側（hand/）
                                  └→ PC の task_view.py（推定の棒）
```

## ファイル

| ファイル | 動かす場所 | 役割 |
|---|---|---|
| `p16ws.py` | （部品） | pieeg16-acq の WebSocket から筋電を µV で受け取る |
| `record_calib.py` | Pi | 校正の記録（安静 → 全力（MVC）→ 校正の課題 × 3、約 7 分） |
| `task_view.py` | PC | 本人が見る画面（目標の線・筋電・力センサー）。推定中は推定値の棒 |
| `device_data.py` | （部品） | 記録 → 学習用の形（フィルタ・150 ms の窓・%MVC・反応の遅れの推定） |
| `finetune_device.py` | Pi / PC | 事前学習モデルを、本人の校正の記録で微調整して ONNX に書き出す |
| `live_infer.py` | Pi | リアルタイムの推定と送信（`--send`）。`--replay` で記録を流して確かめる |
| `wifi_link.py` | 両方 | 指令（0〜1000 × 5）を UDP で送る・受け取る部品（19 バイトのパケット） |
| `fake_infer.py` | PC | 推定側の代わりに、決まった形の指令を送る（モーター側の試験用） |
| `cmd_stats.py` | PC | `live_infer.py --log` の記録から、送った指令の分布を集計する |
| `stm32_link.py` | Pi | STM32 へ直接 USB で送るときのフレーム（14 バイト・CRC-8） |
| `make_sim_npz.py` | PC | putEMG から実機と同じ形の記録を作る（実機なしで流れを確かめる） |
| `force5.ino` | Arduino | 指先の力センサー 5 本の読み取り（今はダッシュボードの圧力パネルを使用） |

## モデル

- **CNN + LSTM**（約 16 万パラメータ、ONNX で 621 KB）。150 ms の窓を CNN で 64 次元にまとめ、LSTM（隠れ 128）で時間の流れを追い、指 5 本の力（%MVC）を出す。
- **入力**：前腕の筋電 9ch（単極。putEMG の電極 1〜8・10 と同じ並び）、1000 Hz、20〜450 Hz ＋ 50 Hz ノッチ、本人の校正の記録の大きさで正規化。
- **学習**：① 公開データ putEMG（9 人・約 200 分）で事前学習 → ② 本人の校正の記録で全体を微調整（学習率 ×0.3、最大 5 エポック）。
- **校正の正解は「画面の目標の線」**（力センサーは使わない）。手のない人にも同じやり方で校正できるようにするため。力センサーは精度の採点にだけ使う。
- 事前学習モデル（`base/base_cnnlstm_L_fingers5_s3_ch9.pt`）と、記録・微調整したモデルは、リポジトリに入れていない（個人のデータ・putEMG の利用条件のため）。チームの共有ドライブから取ってくる。

## 結果（被験者 1 名・2 回の装着、学習に使っていない区間で、実際の指先の力との相関 r）

| | 親指 | 人差し指 | 中指 | 薬指 | 小指 | 平均 |
|---|---|---|---|---|---|---|
| 校正前（事前学習のみ） | 0.74 | 0.56 | 0.74 | 0.48 | 0.43 | 0.59 |
| 校正後 | 0.77 | 0.77 | 0.92 | 0.74 | 0.62 | **0.76** |

- 遅れ：筋電 → 指令 約 25 ms（99 % で約 33 ms）、推論 0.8 ms（Raspberry Pi 5）
- 電極を貼り直しても、校正なしで r 0.77（同じ人のモデル）

## 使い方（Pi）

```bash
# 準備（最初だけ）
python3 -m venv ~/emg-env && source ~/emg-env/bin/activate
pip install numpy scipy onnxruntime websockets pyserial torch onnx

# 毎回
sudo iw dev wlan0 set power_save off                       # Wi-Fi の途切れ対策
cd ~/pieeg16-acq-v0.13.0
sudo nohup ./target/release/pieeg16-acq --rate 1000 --gain 6 > ~/acq.log 2>&1 &   # SSH が切れても止まらない
cd ~/emg_live && source ~/emg-env/bin/activate

# 校正（約 7 分。力センサーなしなら --force-src を付けない）
python3 record_calib.py --subject S02 --udp <PCのIP>:5006 [--force-src aux --feedback both]
# 微調整（約 8 分）
nice -n 19 python3 finetune_device.py --base base/base_cnnlstm_L_fingers5_s3_ch9.pt \
    --calib S02_calib_<日時>.npz --chans 1-9 --name S02_target --threads 4
# 推定してモーター側へ送る（最初の 5 秒は力を抜く：ゼロ点合わせ）
python3 live_infer.py bundle/S02_target.npz --tare 5 --udp <PCのIP>:5006 --send <モーター側のIP>:5010
```

- `--rate 1000` 以外では動かない（モデルが 1000 Hz 前提）。
- `--tare 5`：起動時の 5 秒の安静を指ごとの 0 にする。15 %MVC を超えた指があれば「力が入っている」とみて自動でやり直す。
- 指令は「%MVC × 10」（`--full-scale 100`）。倍率・応答カーブ・上限はモーター側で調整する。
- 途中で中断した記録はファイル名を変えるか別のフォルダへ（`*_calib_*.npz` の指定に混ざるため）。

## 安全

- 電極を付けている間、Pi・PiEEG・PC はすべてバッテリーで動かす（充電器・HDMI を抜く）。グラウンドの電極は 100 kΩ を通す。
- 付けるとき：電源を切る → 電極を肌に貼る → 回路につなぐ → 電源を入れる。外すときは逆。
- モーター側とは無線だけでつなぐ（電気的に切り離される）。
- putEMG は CC BY-NC 4.0（Kaczmarek et al., Sensors 2019）。大学のプロジェクト以外に使わない。
