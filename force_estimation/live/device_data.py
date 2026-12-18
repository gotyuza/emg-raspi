"""
実機の記録（record_calib.py の .npz）を、学習（finetune_device.py）で使う形にする。numpy と scipy だけで動く。

  seg, info = load_device("S01_calib_xxx.npz", chans=[1,2,3,4,5,6,7,8,9], bipolar=False, target="fingers5")
  seg["X"]    (N, ch)  フィルタ後の筋電（20〜450 Hz ＋ 50 Hz ノッチ。初期状態は最初の値の定常状態）
  seg["last"] (K,)     20 ms ごとの「窓の最後のサンプル」の位置
  seg["Y"]    (K, 5)   各指の力 [%MVC]（rest の中央値が 0、mvc の最大が 100）
  seg["good"] (K,)     使ってよい窓（欠落・使えない印・力がない区間を除く）

学習と推定で同じ前処理にするため、フィルタの設計（SOS）・窓（150）・ずらし（20）は putEMG の学習と同じ。
"""
import json
import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos

FS, WIN, HOP, NOTCH = 1000, 150, 20, 50
SOS = np.vstack([butter(4, [20, 450], btype="band", fs=FS, output="sos"),
                 tf2sos(*iirnotch(NOTCH, 30, FS))])
BAD_FLAGS = 1 | 2 | 16 | 32 | 256
FINGERS = ["親指", "人差し指", "中指", "薬指", "小指"]


def parse_chans(s):
    """'1-8,10' → [1,2,...,8,10]（PiEEG の ch 番号、1 始まり）"""
    out = []
    for p in str(s).split(","):
        p = p.strip()
        if "-" in p:
            a, b = p.split("-"); out += list(range(int(a), int(b) + 1))
        elif p:
            out.append(int(p))
    return out


def to_bipolar(x):
    """8 ch ごとに隣の電極との差（一周する）。personal_compare.to_bipolar と同じ"""
    n, c = x.shape
    assert c % 8 == 0, "双極は 8 の倍数の ch が必要です"
    g = x.reshape(n, c // 8, 8)
    return (g - np.roll(g, -1, axis=2)).reshape(n, c)


def filt_init(x0, nch):
    """最初の値の定常状態から始める（電極の直流オフセットで大きく振れないように）"""
    return sosfilt_zi(SOS)[:, :, None] * np.asarray(x0, float)[None, None, :]


def seg_times(z):
    """手順の開始・終了を UNIX 時刻に直す（record_calib.py の el = (t - t0) × speed）"""
    segs = json.loads(str(z["segments"])) if "segments" in z else []
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    t0, sp = meta.get("t0"), meta.get("speed", 1.0) or 1.0
    if t0 is None or meta.get("clock") != "unix":
        return segs, None
    return segs, [(t0 + s["start"] / sp, t0 + s["end"] / sp) for s in segs]


def force_percent(z, log=print):
    """指の力を %MVC にする。(t_force, pct (M,5))"""
    if "force_pct" in z:                                  # シミュレーション（make_sim_npz.py）
        return z["t_force"], z["force_pct"].astype(np.float64)
    o = np.argsort(z["t_force"], kind="stable")            # aux（PC 経由）は順番が前後することがある
    t, f = z["t_force"][o], z["force"].astype(np.float64)[o]
    if len(t) < 100:
        raise SystemExit("力センサーの記録がほとんどありません（Arduino がつながっていなかった？）")
    segs, tt = seg_times(z)
    rest, mvc = np.asarray(z["rest_raw"], float), np.asarray(z["mvc_raw"], float)
    if tt:
        # 記録の後で計算し直す：rest = 休みの中央値、mvc = 50 ms 平均の最大（とがった 1 点に引っ張られない）
        fs = np.apply_along_axis(lambda v: np.convolve(v, np.ones(10) / 10, "same"), 0, f)
        r_idx = np.zeros(len(t), bool)
        m_new = np.zeros(5)
        for s, (a, b) in zip(segs, tt):
            w = (t >= a) & (t < b)
            if s["kind"] == "rest" and s["block"] == "rest":
                r_idx |= w
            if s["kind"] == "mvc":
                from_types = {"grip": [1] * 5, "tripod": [1, 1, 1, 0, 0], "pinch": [1, 1, 0, 0, 0],
                              "thumb": [1, 0, 0, 0, 0], "index": [0, 1, 0, 0, 0], "middle": [0, 0, 1, 0, 0],
                              "ringlittle": [0, 0, 0, 1, 1]}
                m = np.array(from_types.get(s.get("type"), [1] * 5), bool)
                if w.any():
                    m_new[m] = np.maximum(m_new[m], fs[w][:, m].max(0))
        if r_idx.sum() > 50:
            rest = np.median(f[r_idx], 0)
        if (m_new > rest + 50).all():
            mvc = m_new
    span = mvc - rest
    for i in range(5):
        if span[i] < 50:
            log(f"※ {FINGERS[i]} の MVC が小さすぎます（{span[i]:.0f}）。この指の力は使えません")
    pct = (f - rest) / np.maximum(span, 1) * 100
    pct[:, span < 50] = np.nan
    return t, pct


def has_force(z):
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    if "force_pct" in z:
        return True
    return meta.get("force_src") != "none" and "force" in z and len(z["force"]) >= 100


def target_labels(z, tl, X, last, max_lag=1.0, log=print):
    """力センサーがないとき：正解 = 画面の目標の線（人の反応の遅れだけ後ろにずらす）。
    遅れは、筋電の大きさと目標の線がいちばんよく合うずらし方を 0〜max_lag 秒で探して決める。
    MVC（思い切り）の区間は目標がないので学習に使わない。"""
    segs, tt = seg_times(z)
    tb, tg = z["t_blk"], z["target"].astype(np.float64)
    cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X.astype(np.float64) ** 2, 0)])
    lo = np.clip(last + 1 - 100, 0, None)
    env = np.sqrt((cs[last + 1] - cs[lo]) / (last + 1 - lo)[:, None]).mean(1)
    tmax = tg.max(1)
    best, lag = -2.0, 0.3
    for L in np.arange(0, max_lag + 1e-9, 0.02):
        g = np.interp(tl - L, tb, tmax, left=0, right=0)
        if g.std() < 1e-6:
            continue
        r = np.corrcoef(env, g)[0, 1]
        if r > best:
            best, lag = r, float(L)
    lag = max(0.0, lag - 0.05)                         # 筋電の大きさは直近 100 ms の平均なので、その中心の 50 ms 分を戻す
    Y = np.stack([np.interp(tl - lag, tb, tg[:, i], left=0, right=0) for i in range(5)], 1)
    ok = (tl - lag >= tb[0]) & (tl <= tb[-1])
    if tt:
        for sg, (a, b) in zip(segs, tt):
            if sg["kind"] in ("mvc", "free"):
                ok &= ~((tl >= a) & (tl < b + lag + 0.5))
    log(f"  正解 = 目標の線（力センサーなし）。反応の遅れ {lag * 1000:.0f} ms（筋電の大きさと目標の線の相関 {best:.2f}）")
    if best < 0.2:
        log("  ※ 筋電の大きさと目標の線がほとんど合っていません。電極・本人の動き（線に合わせて力を入れたか）を確認してください")
    return Y, ok, dict(lag=lag, env_corr=best)


def load_device(path, chans, bipolar=False, target="fingers5", label="auto", log=print):
    z = dict(np.load(path, allow_pickle=True))
    idx = np.asarray(chans) - 1
    emg = z["emg"][:, idx].astype(np.float64)
    t = z["t_emg"]
    n = z["n_emg"] if "n_emg" in z else np.arange(len(t))
    fl = z["flags"] if "flags" in z else np.zeros(len(t), int)
    if bipolar:
        emg = to_bipolar(emg)
    X = sosfilt(SOS, emg, axis=0, zi=filt_init(emg[0], emg.shape[1]))[0].astype(np.float32)
    last = np.arange(WIN, len(X) + 1, HOP) - 1
    # 使えないサンプル：印の付いたもの・欠落の直後（窓が欠落をまたぐ）
    bad = (fl & BAD_FLAGS) != 0
    gap = np.r_[False, np.diff(n) != 1]
    badc = np.cumsum(bad | gap)
    win_bad = badc[last] - np.r_[0, badc][last - WIN + 1] > 0
    tl = t[last]
    use_force = has_force(z) if label == "auto" else label == "force"
    if not use_force and "t_blk" not in z:
        if not has_force(z):
            raise SystemExit(f"{path} には目標の線も力の記録もありません")
        log("  （この記録には目標の線がないので、力を正解にします）")
        use_force = True
    extra = {}
    if use_force:
        tf, pct = force_percent(z, log)
        Y = np.stack([np.interp(tl, tf, pct[:, i]) for i in range(5)], 1)
        good = ~win_bad & (tl >= tf[0]) & (tl <= tf[-1]) & np.isfinite(Y).all(1)
    else:
        Y, ok, extra = target_labels(z, tl, X, last, log=log)
        good = ~win_bad & ok
    good[:WIN // HOP + 25] = False                          # フィルタの立ち上がり（学習の WASHOUT と同じ 25 ステップ以上）
    Y = np.nan_to_num(Y)
    if target == "grip":
        Y = Y.mean(1, keepdims=True)
    info = dict(label="force" if use_force else "target", **extra, sec=len(X) / FS, windows=len(last), good=int(good.sum()), bad_samples=int(bad.sum()),
                gaps=int(gap.sum()), rms_uv=[round(float(v), 1) for v in np.sqrt((X[len(X) // 10:] ** 2).mean(0))],
                dc_mv=[round(float(v), 1) for v in emg.mean(0) / 1000])
    log(f"{path}: {info['sec']:.0f} 秒・{len(chans)}ch{'（双極）' if bipolar else ''}・使える窓 {info['good']}/{info['windows']}"
        f"・欠落 {info['gaps']}・使えない印 {info['bad_samples']}")
    log(f"  RMS[µV] {info['rms_uv']}")
    log(f"  直流[mV] {info['dc_mv']}")
    for i in range(Y.shape[1]):
        log(f"  {FINGERS[i] if Y.shape[1] == 5 else '握る強さ'}: {'力' if use_force else '目標'}の範囲 {np.percentile(Y[good, i], 1):5.1f}〜{np.percentile(Y[good, i], 99):5.1f} %MVC")
    return dict(X=X, last=last, Y=Y.astype(np.float32), good=good, t=tl), info
