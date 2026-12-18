"""
【ラズパイ または PC（GPU）】putEMG で学習したベース（base_*.pt）を、その日の校正の記録で微調整し、
live_infer.py で使う「バンドル」（.onnx ＋ .npz）を書き出す。torch・numpy・scipy だけで動く（pandas 不要）。

  # 9ch 単極（本番）
  python3 finetune_device.py --base base/base_cnnlstm_L_fingers5_s3_ch9.pt --calib S01_calib_xxx.npz --chans 1-9
  # 8ch 肘の双極（予備）
  python3 finetune_device.py --base base/base_cnnlstm_L_fingers5_s3_bp_ch8.pt --calib S01_calib_xxx.npz --chans 1-8
  # 確認用：別の記録で確かめる（シミュレーション make_sim_npz.py の test など）
  python3 finetune_device.py --base ... --calib sim_03_cal.npz --test sim_03_test.npz --chans 1-9

学習の中身は pretrain_base.py の full5 と同じ：全部の重みを 5 エポックまで、学習率 ×0.3、
校正データを 10 秒ごとのかたまりに分けて 5 つに 1 つを選択用、選択用で悪くなったらベースに戻す。
標準化（rsd）は校正データから計算し直す。

出力：<out>/<名前>.onnx と <名前>.npz（rsd・scale・ch・フィルタなど推定に要るものすべて）
"""
import argparse, copy, json, os, sys, time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import device_data as D

SEQ_T, BURN, WASHOUT = 100, 10, 25


class CNNLSTM(nn.Module):          # personal_compare.CNNLSTM と同じ形（重みの名前も同じ）
    kind = "seq_raw"

    def __init__(s, nin, nch, c, h, drop, nout=5):
        super().__init__()
        s.enc = nn.Sequential(
            nn.Conv1d(nch, nch, 15, padding=7, groups=nch, bias=False), nn.BatchNorm1d(nch),
            nn.Conv1d(nch, c, 1, bias=False), nn.BatchNorm1d(c), nn.ELU(),
            nn.Conv1d(c, c, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(c), nn.ELU(),
            nn.Conv1d(c, c, 7, stride=2, padding=3, bias=False), nn.BatchNorm1d(c), nn.ELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop))
        s.rnn = nn.LSTM(c, h, 1, batch_first=True)
        s.out = nn.Linear(h, nout)

    def forward(s, W, state=None):
        B, T = W.shape[:2]
        e = s.enc(W.reshape(B * T, *W.shape[2:])).reshape(B, T, -1)
        y, st = s.rnn(e, state)
        return s.out(y), st


class Step(nn.Module):              # 1 ステップずつ（ONNX 用）：w (1,ch,150), h, c → y, h, c
    def __init__(s, m):
        super().__init__(); s.m = m

    def forward(s, w, h, c):
        e = s.m.enc(w)[:, None, :]
        y, (h2, c2) = s.m.rnn(e, (h, c))
        return s.m.out(y[:, -1]), h2, c2


def view(seg, rsd, mask):
    X = (seg["X"] / rsd).astype(np.float32)
    m = mask.copy(); m[:WASHOUT] = False
    return dict(W=sliding_window_view(X, D.WIN, axis=0), widx=seg["last"] - D.WIN + 1, Y=seg["Y"], m=m)


@torch.no_grad()
def predict(model, v, dev, chunk=2048):
    model.eval()
    e = torch.cat([model.enc(torch.from_numpy(np.ascontiguousarray(v["W"][v["widx"][i:i + chunk]])).to(dev))
                   for i in range(0, len(v["widx"]), chunk)])
    y, _ = model.rnn(e[None])
    return model.out(y)[0].cpu().numpy()


def nrmse(Y, P, scale):
    return float(np.mean(np.sqrt(((Y - P) ** 2).mean(0)) / scale))


def corr_each(Y, P):
    return [float(np.corrcoef(Y[:, i], P[:, i])[0, 1]) if Y[:, i].std() > 1e-6 and P[:, i].std() > 1e-9 else float("nan")
            for i in range(Y.shape[1])]


def split_blocks(n, block=500, every=5):
    block = max(50, min(block, n // 5))
    b = np.arange(n) // block
    val = (b % every) == every - 1
    if not val.any():
        val[int(n * 0.8):] = True
    return ~val, val


def batch(fits, rng, B, scale, dev):
    nfit = np.array([f["m"].sum() for f in fits], float)
    nfit *= np.array([len(f["widx"]) >= SEQ_T for f in fits]) if any(len(f["widx"]) >= SEQ_T for f in fits) else 1
    p = nfit / nfit.sum()
    T = min(SEQ_T, min(len(f["widx"]) for f, w in zip(fits, p) if w > 0))
    W, Y, M = [], [], []
    for _ in range(B):
        f = fits[rng.choice(len(fits), p=p)]
        a = rng.integers(0, len(f["widx"]) - T + 1)
        m = f["m"][a:a + T].copy(); m[:BURN] = False
        W.append(f["W"][f["widx"][a:a + T]]); Y.append(f["Y"][a:a + T]); M.append(m)
    g = lambda x, dt: torch.from_numpy(np.stack(x).astype(dt)).to(dev)
    return g(W, np.float32), g(Y, np.float32) / torch.from_numpy(scale).to(dev), g(M, bool)


def score(model, vals, scale, dev):
    vs = [v for v in vals if v["m"].any()]
    if not vs:
        return np.inf
    return nrmse(np.vstack([v["Y"][v["m"]] for v in vs]),
                 np.vstack([predict(model, v, dev)[v["m"]] * scale for v in vs]), scale)


def finetune(model, fits, vals, scale, lr, wd, epochs, patience, bsz, seed, dev, log=print):
    v0, s0 = score(model, vals, scale, dev), copy.deepcopy(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_fit = sum(f["m"].sum() for f in fits)
    steps = int(np.clip(n_fit / (bsz * SEQ_T) * 2, 20, 400))
    rng = np.random.default_rng(seed)
    best, best_state, bad = v0, s0, 0
    log(f"  微調整前の選択用 NRMSE {v0:.3f}（1 エポック {steps} 回の更新）")
    for ep in range(1, epochs + 1):
        t1 = time.time()
        model.train()
        for _ in range(steps):
            W, Y, M = batch(fits, rng, bsz, scale, dev)
            if not M.any():
                continue
            y, _ = model(W)
            loss = ((y - Y) ** 2)[M].mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = score(model, vals, scale, dev)
        log(f"  エポック {ep}: 選択用 NRMSE {v:.3f}（{time.time() - t1:.1f} 秒）")
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    if best >= v0:
        log(f"  （微調整で選択用が良くならなかったので、ベースのままにしました：{v0:.3f}）")
    return v0, best


def report(name, Y, P, m, scale, names, log=print):
    r = corr_each(Y[m], P[m])
    log(f"  {name}: NRMSE {nrmse(Y[m], P[m], scale):.3f}  r 平均 {np.nanmean(r):.2f}  "
        + "  ".join(f"{n} {x:.2f}" for n, x in zip(names, r)))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="pretrain_base.py の base_*.pt")
    ap.add_argument("--calib", nargs="+", required=True, help="record_calib.py の .npz（複数可）")
    ap.add_argument("--test", nargs="*", default=[], help="確かめるだけの記録（学習に使わない）")
    ap.add_argument("--chans", required=True, help="使う PiEEG の ch（モデルの入力の順。例 1-9 / 1-8）")
    ap.add_argument("--label", choices=["target", "force", "auto"], default="target",
                    help="正解：target = 目標の線（校正。手のない人と同じやり方。既定）/ force = 力センサー（データ収集・比較用）"
                         " / auto = 記録に力があれば force。target でも記録に力があれば、実際の力との相関を確認用に出す")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-mul", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="CPU のとき使うコア数（ラズパイ 5 は 4）")
    ap.add_argument("--cpu", action="store_true", help="GPU があっても CPU で")
    ap.add_argument("--no-tune", action="store_true", help="微調整しない（rsd だけ計算し直す。比べる用）")
    ap.add_argument("--out", default="bundle")
    ap.add_argument("--name", help="書き出す名前（省略時は 被験者_日時）")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    cfg, scale = ck["cfg"], np.asarray(ck["scale"], np.float32)
    chans = D.parse_chans(a.chans)
    bip = bool(cfg.get("bipolar"))
    if cfg.get("long") or cfg.get("both") or cfg.get("car"):
        sys.exit("縦の双極・both・CAR のベースには対応していません（単極か、8ch ごとの横の双極だけ）")
    if len(chans) != cfg["nch"]:
        sys.exit(f"ベースは {cfg['nch']}ch です。--chans の数（{len(chans)}）を合わせてください")
    if not cfg.get("sinc3"):
        print("※ このベースは --sinc3 なしで学習しています（実機の 1000 SPS の特性とずれます）")
    nout = int(cfg["nout"]); names = list(cfg.get("names") or D.FINGERS)[:nout]
    model = CNNLSTM(cfg["nin"], cfg["nch"], **cfg["spec"], drop=cfg["drop"], nout=nout)
    model.load_state_dict(ck["state_dict"]); model.to(dev)
    print(f"ベース {os.path.basename(a.base)}：{cfg['nch']}ch{'（双極）' if bip else '（単極）'}・出力 {names}・"
          f"putEMG の電極 {cfg.get('chans')} ↔ PiEEG ch {chans}・{dev}")

    segs = [D.load_device(p, chans, bip, cfg["target"], a.label)[0] for p in a.calib]
    fsegs = []                                              # 確認用：目標で学習しても、力の記録があれば実際の力で採点する
    if a.label == "target":
        for p in a.calib:
            if D.has_force(dict(np.load(p, allow_pickle=True))):
                print("（確認用に、同じ記録の実際の力も読み込みます）")
                fsegs.append(D.load_device(p, chans, bip, cfg["target"], "force")[0])
            else:
                fsegs.append(None)
    X = np.vstack([s["X"] for s in segs])
    rsd = X.std(0) + 1e-8                                   # 標準化は校正データだけで（putEMG の評価と同じ）
    fits, vals = [], []
    for s in segs:
        fm, vm = split_blocks(len(s["last"]))
        fits.append(view(s, rsd, fm & s["good"])); vals.append(view(s, rsd, vm & s["good"]))
    tests = [view(s, rsd, s["good"]) for s in (D.load_device(p, chans, bip, cfg["target"], "auto")[0] for p in a.test)]
    fvals = [view(f, rsd, split_blocks(len(f["last"]))[1] & f["good"]) for f in fsegs if f is not None]
    groups = [("選択用", vals)] + ([("選択用（実際の力で採点）", fvals)] if fvals else []) + \
             [(f"テスト{i + 1}", [t]) for i, t in enumerate(tests)]

    print("\n[微調整の前（ベースのまま・rsd だけ校正データから）]")
    before = {}
    for nm, vs in groups:
        for v in vs:
            before[nm] = report(nm, v["Y"], predict(model, v, dev) * scale, v["m"], scale, names)
    t0 = time.time()
    if not a.no_tune:
        print(f"\n[微調整] 校正 {sum(f['m'].sum() for f in fits) * D.HOP / 1000:.0f} 秒分（選択用 {sum(v['m'].sum() for v in vals) * D.HOP / 1000:.0f} 秒）")
        finetune(model, fits, vals, scale, cfg["hp"]["lr"] * a.lr_mul, cfg["hp"]["wd"], a.epochs, a.patience,
                 a.batch, a.seed, dev)
    tsec = time.time() - t0
    print(f"\n[微調整の後]（{tsec:.1f} 秒）")
    after = {}
    for nm, vs in groups:
        for v in vs:
            after[nm] = report(nm, v["Y"], predict(model, v, dev) * scale, v["m"], scale, names)

    # ---------------------------------------------------------------- 書き出し
    os.makedirs(a.out, exist_ok=True)
    subj = os.path.basename(a.calib[0]).split("_")[0]
    name = a.name or f"{subj}_{datetime.now().strftime('%Y%m%d_%H%M')}"
    model = model.cpu().eval()
    Lr, Hh = model.rnn.num_layers, model.rnn.hidden_size
    onnx_path = os.path.join(a.out, name + ".onnx")
    args = (torch.zeros(1, cfg["nch"], D.WIN), torch.zeros(Lr, 1, Hh), torch.zeros(Lr, 1, Hh))
    kw = dict(input_names=["w", "h", "c"], output_names=["y", "h_out", "c_out"], opset_version=17)
    try:
        torch.onnx.export(Step(model).eval(), args, onnx_path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(Step(model).eval(), args, onnx_path, **kw)
    torch.save(dict(state_dict=model.state_dict(), cfg=cfg, scale=scale, rsd=rsd, chans=chans), os.path.join(a.out, name + ".pt"))
    meta = dict(base=os.path.basename(a.base), calib=[os.path.basename(p) for p in a.calib], epochs=a.epochs,
                tune_sec=round(tsec, 1), before=before, after=after, created=datetime.now().isoformat(timespec="seconds"))
    np.savez(os.path.join(a.out, name + ".npz"), kind="cnnlstm", onnx=name + ".onnx", sos=D.SOS, win=D.WIN, hop=D.HOP,
             fs=D.FS, rsd=rsd.astype(np.float32), scale=scale, chans=np.array(chans), bipolar=bip, nout=nout,
             names=np.array(names), layers=Lr, hidden=Hh, cfg=json.dumps(cfg, ensure_ascii=False),
             meta=json.dumps(meta, ensure_ascii=False))
    # 確認用：ONNX と torch が同じ答えを出すか
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        w = np.random.default_rng(0).normal(size=(1, cfg["nch"], D.WIN)).astype(np.float32)
        h = np.zeros((Lr, 1, Hh), np.float32)
        y1 = s.run(None, {"w": w, "h": h, "c": h})[0]
        with torch.no_grad():
            y2 = Step(model)(torch.from_numpy(w), torch.from_numpy(h), torch.from_numpy(h))[0].numpy()
        print(f"ONNX と torch の差：最大 {np.abs(y1 - y2).max():.2e}")
    except ImportError:
        print("※ onnxruntime がないので ONNX の確認を飛ばしました")
    print(f"\n書き出し：{a.out}/{name}.npz（＋ .onnx / .pt）")
    print(f"次：python3 live_infer.py {a.out}/{name}.npz --udp <PCのIP>:5006")


if __name__ == "__main__":
    main()
