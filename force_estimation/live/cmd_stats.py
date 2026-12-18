"""
live_infer.py --log で保存した記録から、モーターに送った指令（0〜1000）がどのくらいの値まで出ていたかを見る。

  python live_infer.py bundle/S02all_target.npz --replay S02r2_calib_20261217_1611.npz --log cmd_log.npz
  python cmd_stats.py cmd_log.npz                 # 指ごとの最大・分布・上限に当たった割合
  python cmd_stats.py cmd_log.npz --plot          # 時間の流れのグラフも出す（matplotlib が必要）
  python cmd_stats.py cmd_log.npz --cap 200       # 上限 200 で頭打ちになる時間の割合
"""
import argparse
import numpy as np

NAMES = ["親指", "人差し指", "中指", "薬指", "小指"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="live_infer.py --log の .npz")
    ap.add_argument("--cap", type=float, nargs="*", default=[200, 400], help="上限の候補（頭打ちになる割合を出す）")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()

    z = np.load(a.log)
    cmd, t = z["cmd"], z["t"]
    t = (t - t[0]) if len(t) else t
    dur = t[-1] if len(t) else 0
    print(f"{len(cmd)} 回分（{dur:.0f} 秒・20 ms ごと）。値は 0〜1000（= %MVC × 10、--full-scale 100 のとき）\n")
    head = f"{'':8s}{'最大':>6s}{'99%':>6s}{'90%':>6s}{'中央':>6s}{'0 以外の割合':>12s}"
    for c in a.cap:
        head += f"{'>' + str(int(c)) + ' の割合':>12s}"
    print(head)
    for i, n in enumerate(NAMES):
        v = cmd[:, i]
        row = f"{n:8s}{v.max():6.0f}{np.percentile(v, 99):6.0f}{np.percentile(v, 90):6.0f}{np.median(v):6.0f}{(v > 0).mean() * 100:11.0f}%"
        for c in a.cap:
            row += f"{(v > c).mean() * 100:11.1f}%"
        print(row)

    print("\n値の分布（指ごと、全体の時間に対する割合）")
    edges = [0, 1, 100, 200, 300, 400, 600, 800, 1001]
    labels = ["0", "1-99", "100-199", "200-299", "300-399", "400-599", "600-799", "800-1000"]
    print(f"{'':8s}" + "".join(f"{l:>9s}" for l in labels))
    for i, n in enumerate(NAMES):
        h, _ = np.histogram(cmd[:, i], bins=edges)
        print(f"{n:8s}" + "".join(f"{x / len(cmd) * 100:8.1f}%" for x in h))

    if a.plot:
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "IPAexGothic", "Noto Sans CJK JP", "sans-serif"]
        fig, ax = plt.subplots(5, 1, sharex=True, figsize=(12, 8))
        for i, n in enumerate(NAMES):
            ax[i].plot(t, cmd[:, i], lw=0.8)
            for c in a.cap:
                ax[i].axhline(c, ls="--", lw=0.6, color="gray")
            ax[i].set_ylim(0, 1000); ax[i].set_ylabel(n)
        ax[-1].set_xlabel("秒")
        fig.suptitle("モーターに送った指令（0〜1000）。点線 = 上限の候補")
        fig.tight_layout()
        out = a.log.replace(".npz", ".png")
        fig.savefig(out, dpi=120)
        print(f"\nグラフ：{out}")
        plt.show()


if __name__ == "__main__":
    main()
