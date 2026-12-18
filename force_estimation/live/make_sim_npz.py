"""
【PC】putEMG の 1 人分から、record_calib.py と同じ形の .npz を作る（実機なしで流れ全体を確かめる用）。
pretrain_base.py の評価と同じ切り方：校正 = sequential（＋ repeats_long の続き）の先頭 --cal-sec 秒、テスト = repeats_short。
ADS1299 の sinc3 をかけ、選んだ putEMG の電極を PiEEG の ch1, ch2, … に順に入れる。

  （emg_compare フォルダで。base_scripts の esn_putemg.py・personal_compare.py が要る）
  python emg_live/make_sim_npz.py --subject 03 --chans 1,2,3,4,5,6,7,8,10 --cal-sec 240
  → sim_03_cal.npz / sim_03_test.npz
  python emg_live/finetune_device.py --base base/base_cnnlstm_L_fingers5_s3_ch9.pt --calib sim_03_cal.npz --test sim_03_test.npz --chans 1-9
  python emg_live/live_infer.py bundle/<名前>.npz --replay sim_03_test.npz      # 20 ms ごとの推定を通しで
"""
import argparse, glob, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, ".."), os.getcwd()]
import esn_putemg as E
import personal_compare as P


def sessions(root, subj):
    d = {}
    for p in sorted(glob.glob(os.path.join(root, f"emg_force-{subj}-*.hdf5"))):
        task = os.path.basename(p).split("-")[2]
        date = "-".join(os.path.basename(p).split("-")[3:6])
        d.setdefault(date, {})[task] = p
    return [d[k] for k in sorted(d)]


def load(path, chans):
    E.BANDS["_sim"] = chans
    emg, F, T, mvc = E.load(path, "_sim")
    emg = P.ads1299_sinc3(emg)
    rest = T.sum(1) == 0
    base = np.median(F[rest], 0) if rest.sum() > 100 else np.median(F, 0)
    Y10 = (F - base) / mvc * 100
    act = T.max(1)
    sign = np.array([-1.0 if np.corrcoef(Y10[:, i], act)[0, 1] < 0 else 1.0 for i in range(10)])
    M = np.zeros((10, 5))
    for f in range(5):
        M[2 * f:2 * f + 2, f] = 0.5
    return emg, (Y10 * sign) @ M, act


def save(out, emg, Y, nch_dev=16):
    n = len(emg)
    full = np.zeros((n, nch_dev), np.float32); full[:, :emg.shape[1]] = emg
    t = 1.8e9 + np.arange(n) / 1000.0
    k = np.arange(0, n, 5)                                    # 力は 200 Hz（Arduino と同じ）
    np.savez(out, emg=full, t_emg=t, n_emg=np.arange(n), flags=np.zeros(n, np.int32),
             t_force=t[k], force_pct=Y[k].astype(np.float32),
             meta=json.dumps(dict(source="make_sim_npz.py", clock="unix"), ensure_ascii=False))
    print(f"  → {out}（{n / 1000:.0f} 秒）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="putemg_force")
    ap.add_argument("--subject", default="03")
    ap.add_argument("--chans", default="1,2,3,4,5,6,7,8,10", help="putEMG の電極番号（ベースの学習と同じ順）")
    ap.add_argument("--cal-sec", type=float, default=240)
    a = ap.parse_args()
    ch = [int(x) for x in a.chans.split(",")]
    ss = sessions(a.root, a.subject)
    if not ss:
        sys.exit(f"{a.root} に被験者 {a.subject} のデータがありません")
    d = ss[1] if len(ss) > 1 else ss[0]                       # 2 日目（pretrain_base の評価と同じ）
    print(f"被験者 {a.subject}：{', '.join(os.path.basename(p) for p in d.values())}")
    e1, y1, _ = load(d["sequential"], ch)
    if "repeats_long" in d and len(e1) < a.cal_sec * 1000:
        e2, y2, _ = load(d["repeats_long"], ch)
        e1, y1 = np.vstack([e1, e2]), np.vstack([y1, y2])
    k = int(a.cal_sec * 1000)
    save(f"sim_{a.subject}_cal.npz", e1[:k], y1[:k])
    et, yt, _ = load(d["repeats_short"], ch)
    save(f"sim_{a.subject}_test.npz", et, yt)


if __name__ == "__main__":
    main()
