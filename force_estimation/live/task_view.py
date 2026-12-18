"""
【PC 側】校正の指示画面（record_calib.py / record_task.py / live_infer.py から UDP で受け取る）。

  python task_view.py            # ポート 5006 で待つ（ラズパイ側は --udp <この PC の IP>:5006）

画面
  上：いまの指示（大きな文字）と残り秒数
  左：指ごとの棒 = いまの圧力（%MVC）、赤い横線 = いまの目標
  右：指 1〜5 の段 = 赤い線（目標。3 秒先まで見える）と青い線（圧力。2 秒前まで）。縦の黒線 = いま
      いちばん下の段 = 筋電（緑 = 使う ch の平均の強さ、灰 = ch ごとの強さ。どちらも MVC = 100）と、
      赤い線 = 目標（5 本の指のうち一番大きい値）
  → 縦の黒線のところで、青い線を赤い線に重ねるように力を入れる。
     （record_calib.py --feedback emg のときは、指の段の青い線も筋電の強さになる）
必要なもの: pip install matplotlib numpy
"""
import argparse, collections, json, socket, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import font_manager

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=5006)
ap.add_argument("--past", type=float, default=2.0, help="左側に残す秒数")
a = ap.parse_args()

for f in ["Yu Gothic", "Meiryo", "Noto Sans CJK JP", "Hiragino Sans"]:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        pass

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", a.port))
sock.setblocking(False)

FINGERS = ["1 親指", "2 人差し指", "3 中指", "4 薬指", "5 小指"]
FUT, NCH_MAX = 3.0, 16
fig = plt.figure(figsize=(14, 9))
title = fig.text(0.5, 0.94, "ラズパイからの信号を待っています…", ha="center", fontsize=28, weight="bold")
sub = fig.text(0.5, 0.895, "", ha="center", fontsize=15, color="#555")
info = fig.text(0.5, 0.865, "", ha="center", fontsize=11, color="#888")

# 左：棒（圧力）
axb = fig.add_axes([0.05, 0.07, 0.28, 0.75])
bars = axb.bar(range(5), [0] * 5, color="#9aa4ae")
tl = [axb.plot([i - 0.42, i + 0.42], [-10, -10], color="#d1242f", lw=4)[0] for i in range(5)]
axb.set_xticks(range(5), FINGERS, fontsize=11)
axb.set_ylim(0, 110); axb.set_ylabel("圧力 [%MVC]")
for s in ["top", "right"]:
    axb.spines[s].set_visible(False)

# 右：指 5 段 ＋ 筋電 1 段
tg_line, f_line = [], []
rows, h = 6, 0.75 / 6
axes = []
for i in range(rows):
    ax = fig.add_axes([0.42, 0.07 + (rows - 1 - i) * h, 0.55, h * 0.86])
    ax.set_xlim(-a.past, FUT); ax.set_ylim(-5, 110)
    ax.axvline(0, color="#1f2328", lw=1.5)
    ax.set_yticks([0, 50, 100]); ax.tick_params(labelsize=9)
    ax.set_ylabel(FINGERS[i] if i < 5 else "筋電", rotation=0, ha="right", va="center", fontsize=12)
    if i < rows - 1:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("秒（0 = いま。線は右から左へ流れる）")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    tg_line.append(ax.plot([], [], color="#d1242f", lw=3, zorder=3)[0])
    f_line.append(ax.plot([], [], color="#2f81f7" if i < 5 else "#1a7f37", lw=2.2, zorder=4)[0])
    axes.append(ax)
ch_lines = [axes[5].plot([], [], color="#b0b7bf", lw=0.8, zorder=2)[0] for _ in range(NCH_MAX)]
emg_note = axes[5].text(FUT, 104, "", ha="right", va="top", fontsize=9, color="#555")

hist_t = collections.deque(maxlen=400)
hist_f = collections.deque(maxlen=400)
hist_tg = collections.deque(maxlen=400)
hist_e = collections.deque(maxlen=400)
hist_c = collections.deque(maxlen=400)


def update(_):
    m = None
    while True:
        try:
            m = json.loads(sock.recv(65536).decode())
        except (BlockingIOError, ValueError):
            break
    if m is None:
        return
    now = time.time()
    title.set_text(m["text"])
    sub.set_text(f"あと {m['remain']:.1f} 秒　　次：{m['next']}")
    fbk = m.get("feedback", "force")
    label = "指の段の青 = 筋電の強さ" if fbk == "emg" else "指の段の青 = 圧力"
    info.set_text(f"{m['block']}  {m['idx']}/{m['n']}　（{label}・単位：{m['unit']}）")
    title.set_color("#d1242f" if m["kind"] == "mvc" else "#1f2328")
    tg = m["target"]
    cur_tg = [0.0] * 5 if tg is None else tg
    e = m.get("emg")
    ech = m.get("emg_ch") or []
    hist_t.append(now); hist_f.append(m["force"]); hist_tg.append(cur_tg)
    hist_e.append(np.nan if e is None else e)
    hist_c.append((ech + [np.nan] * NCH_MAX)[:NCH_MAX])
    while hist_t and now - hist_t[0] > a.past + 0.2:
        for q in (hist_t, hist_f, hist_tg, hist_e, hist_c):
            q.popleft()
    tp = np.array(hist_t) - now
    F = np.array(hist_f); TG = np.array(hist_tg)
    pv = m.get("preview")
    dt = m.get("preview_dt", 0.1)
    fut_t = np.arange(1, len(pv) + 1) * dt if pv else np.zeros(0)
    for i in range(5):
        bars[i].set_height(max(0, min(110, m["force"][i])))
        y = tg[i] if tg is not None and tg[i] > 0 else -10
        tl[i].set_ydata([y, y])
        on = tg is not None and tg[i] > 0
        bars[i].set_color("#2f81f7" if on else "#9aa4ae")
        f_line[i].set_data(tp, np.clip(F[:, i], -5, 108))
        if pv:
            tg_line[i].set_data(np.r_[tp, 0, fut_t], np.r_[TG[:, i], cur_tg[i], [p[i] for p in pv]])
        else:
            tg_line[i].set_data(tp, TG[:, i])
    # 筋電の段：目標は 5 本のうち一番大きい値
    TGm = TG.max(1)
    if pv:
        tg_line[5].set_data(np.r_[tp, 0, fut_t], np.r_[TGm, max(cur_tg), [max(p) for p in pv]])
    else:
        tg_line[5].set_data(tp, TGm)
    f_line[5].set_data(tp, np.clip(np.array(hist_e, float), -5, 108))
    C = np.array(hist_c, float)
    for j in range(NCH_MAX):
        if j < len(ech):
            ch_lines[j].set_data(tp, np.clip(C[:, j], -5, 108))
        else:
            ch_lines[j].set_data([], [])
    emg_note.set_text("" if e is None else f"緑 = 平均 {e:.0f}　灰 = ch ごと（{m.get('emg_unit', '')}）")


ani = FuncAnimation(fig, update, interval=40, cache_frame_data=False)
plt.show()
