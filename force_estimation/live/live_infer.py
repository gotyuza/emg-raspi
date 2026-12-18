"""
【ラズパイ】リアルタイム推定：pieeg16-acq の筋電 → 20 ms ごとに指 5 本の力 [%MVC] → STM32 へ指令（0〜1000）。
必要なもの: numpy, scipy, onnxruntime, websockets（STM32 に送るなら pyserial）
モーターを別のラズパイにつなぐときは --send <そのラズパイの IP>:5010（向こうで motor_bridge.py を動かす）

  # 推定して画面（PC の task_view.py）に出すだけ（まずこれで確かめる）
  python3 live_infer.py bundle/S01_xxx.npz --udp <PCのIP>:5006
  # STM32 にも送る（複数の板なら並べる。'-' は送るバイト列の表示だけ）
  python3 live_infer.py bundle/S01_xxx.npz --udp <PCのIP>:5006 --stm32 /dev/serial/by-id/usb-STMicro...
  # 記録した .npz を流して確かめる（PC でも動く。実機なし）
  python3 live_infer.py bundle/S01_xxx.npz --replay S01_calib_xxx.npz
  python3 live_infer.py bundle/S01_xxx.npz --replay sim_03_test.npz --realtime

流れ（20 ms ごと）
  受け取った筋電（µV）→ 使う ch を選ぶ（双極のモデルなら隣との差）→ フィルタ（状態を持ち越す。最初の値の定常状態から）
  → 直近 150 ms ÷ rsd → ONNX（CNN → LSTM の状態 h, c を持ち越す）→ × scale = %MVC
  → 0 未満を 0 に・なめらかに（指数移動平均）・小さい値を 0（不感帯）→ 指令 = %MVC ÷ --full-scale × 1000

安全側の動き
  ・欠落が 0.2 秒を超えた・データが 0.1 秒来ない → 脱力（mode 0）を送り、フィルタと LSTM の状態を初めからやり直す
  ・起動直後・やり直しの直後 0.65 秒は指令 0（フィルタと LSTM が落ち着くまで）
  ・Ctrl+C で止めると、脱力を 3 回送ってから終わる
"""
import argparse, json, os, socket, sys, time
import numpy as np
from scipy.signal import sosfilt, sosfilt_zi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p16ws import Stream, Block, BAD_FLAGS

WASHOUT = 25
TARE_NAMES = ["親指", "人差し指", "中指", "薬指", "小指"]


class Estimator:
    def __init__(self, bundle, threads=1):
        import onnxruntime as ort
        B = dict(np.load(bundle, allow_pickle=True))
        self.B = B
        self.idx = np.asarray(B["chans"]) - 1
        self.bip = bool(B["bipolar"])
        self.sos, self.win, self.hop = B["sos"], int(B["win"]), int(B["hop"])
        self.fs = int(B["fs"])
        self.rsd = B["rsd"].astype(np.float64)
        self.scale = B["scale"].astype(np.float32)
        self.nout = int(B["nout"])
        self.names = [str(x) for x in B["names"]]
        self.nch = len(self.idx)
        L, H = int(B["layers"]), int(B["hidden"])
        self.h0 = np.zeros((L, 1, H), np.float32)
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(os.path.join(os.path.dirname(bundle), str(B["onnx"])), so,
                                         providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.zi = None
        self.buf = np.zeros((0, self.nch))
        self.pending = 0
        self.seen = 0
        self.h = self.c = self.h0
        self.last_raw = None

    def _select(self, uv):
        x = uv[:, self.idx]
        if self.bip:
            g = x.reshape(len(x), -1, 8)
            x = (g - np.roll(g, -1, axis=2)).reshape(len(x), -1)
        return x

    def push(self, uv, fill=0):
        """uv (k,16) µV。fill = 直前に欠けたサンプル数（直前の値で埋めて時間をそろえる）。
        戻り値：このまとまりで出た推定のリスト [(何サンプル目か, %MVC (nout,), 推論 ms)]"""
        x = self._select(uv)
        if fill and self.last_raw is not None:
            x = np.vstack([np.repeat(self.last_raw[None], fill, 0), x])
        self.last_raw = x[-1].copy()
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos)[:, :, None] * x[0][None, None, :]
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        self.buf = np.vstack([self.buf, y])
        self.pending += len(y)
        out = []
        while self.pending >= self.hop:
            end = len(self.buf) - (self.pending - self.hop)
            self.pending -= self.hop
            self.seen += self.hop
            if end < self.win:
                continue
            w = (self.buf[end - self.win:end] / self.rsd).T[None].astype(np.float32)
            t1 = time.perf_counter()
            p, self.h, self.c = self.sess.run(None, {"w": w, "h": self.h, "c": self.c})
            ms = (time.perf_counter() - t1) * 1000
            out.append((self.seen, p[0] * self.scale, ms))
        self.buf = self.buf[-(self.win + self.pending):]
        return out

    @property
    def warm(self):
        return self.seen >= self.win + WASHOUT * self.hop


def replay_source(path, realtime):
    z = np.load(path, allow_pickle=True)
    emg, t = z["emg"].astype(np.float64), z["t_emg"]
    n = z["n_emg"] if "n_emg" in z else np.arange(len(emg))
    fl = z["flags"] if "flags" in z else np.zeros(len(emg), int)
    t_start, w0 = t[0], time.time()
    for i in range(0, len(emg), 20):
        if realtime:
            dt = (t[min(i + 19, len(t) - 1)] - t_start) - (time.time() - w0)
            if dt > 0:
                time.sleep(dt)
        yield Block(t=t[i:i + 20], n=n[i:i + 20], flags=fl[i:i + 20], uv=emg[i:i + 20])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", help="finetune_device.py の .npz")
    ap.add_argument("--ws", default="ws://127.0.0.1:1616")
    ap.add_argument("--token")
    ap.add_argument("--replay", help="記録した .npz を流す（record_calib.py / make_sim_npz.py の形）")
    ap.add_argument("--realtime", action="store_true", help="--replay を実時間で流す")
    ap.add_argument("--stm32", nargs="*", default=[], help="STM32 のポート（複数可。'-' は表示だけ）")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--udp", help="task_view.py の PC の IP:ポート（棒 = 推定）")
    ap.add_argument("--send", help="モーター側のラズパイの IP:ポート（motor_bridge.py に無線で送る。例 192.168.4.1:5010）")
    ap.add_argument("--alpha", type=float, default=0.35, help="なめらかさ（1 = そのまま。小さいほどなめらかで遅れる）")
    ap.add_argument("--deadband", type=float, default=5.0, help="これ未満の %%MVC は 0 にする")
    ap.add_argument("--tare", type=float, default=0.0, help="ゼロ点合わせ：始めのこの秒数は力を抜いてもらい、そのときの値を 0 とする（0 = しない）")
    ap.add_argument("--tare-max", type=float, default=15.0, help="ゼロ点がこれ（%%MVC）を超えた指があれば、力が入っていたとみてやり直す")
    ap.add_argument("--tare-pct", type=float, default=90.0, help="ゼロ点に使う値（脱力中の推定値の何パーセント点。大きいほど安静時のゆれで動きにくい）")
    ap.add_argument("--full-scale", type=float, default=100.0, help="この %%MVC で指令 1000（最大）")
    ap.add_argument("--fingers", default="1,2,3,4,5", help="動かす指（1=親指〜5=小指）。ほかは 0 を送る")
    ap.add_argument("--max-gap", type=int, default=200, help="これを超える欠落（サンプル）でやり直す")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log", help="推定の記録を .npz に保存")
    a = ap.parse_args()

    est = Estimator(a.bundle, a.threads)
    meta = json.loads(str(est.B["meta"])) if "meta" in est.B else {}
    print(f"モデル {os.path.basename(a.bundle)}：PiEEG ch {[int(x) for x in est.idx + 1]}{'（双極）' if est.bip else ''}・出力 {est.names}")
    if meta.get("after"):
        print(f"  校正の選択用での r：{meta['after'].get('選択用')}")
    use = np.zeros(5, bool); use[[int(x) - 1 for x in a.fingers.split(",")]] = True

    link = None
    if a.stm32:
        from stm32_link import Link
        link = Link(a.stm32, a.baud, verbose=False)
    sock = dest = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))

    remote = None
    if a.send:
        from wifi_link import Sender
        remote = Sender(a.send)
        print(f"モーター側へ送ります：{a.send}（20 ms ごと・0〜1000）")

    if a.replay:
        src = replay_source(a.replay, a.realtime)
        print(f"再生：{a.replay}{'（実時間）' if a.realtime else '（できるだけ速く）'}")
    else:
        st = Stream(a.ws, batch=20, token=a.token)
        if not st.connected.wait(10):
            sys.exit(f"{a.ws} につながりません")
        time.sleep(0.5)
        if st.rate and int(st.rate) != int(est.B["fs"]):
            sys.exit(f"pieeg16-acq が {st.rate} SPS です。--rate {int(est.B['fs'])} で起動し直してください")
        src = st.blocks(timeout=0.1)
        print("推定を始めます（Ctrl+C で止める・止めると脱力を送る）")

    ema = np.zeros(5)
    base = np.zeros(5)                                # ゼロ点（%MVC）
    tare_n = int(round(a.tare / (est.hop / est.fs))) if a.tare > 0 else 0
    tare_buf = []
    tare_try = 0
    if tare_n:
        print(f"ゼロ点合わせ：始めの {a.tare:.0f} 秒は、腕を置いて手の力を抜いたままにしてください（その間モーターは脱力）")
    last_n, t_rep, n_rep = None, time.time(), 0
    lat, inf_ms, resets, gaps, bad = [], [], 0, 0, 0
    log_t, log_p, log_cmd = [], [], []
    try:
        for blk in src:
            now = time.time()
            if blk is None:                                     # 0.1 秒データが来ない
                if link:
                    link.release()
                if remote:
                    remote.release()
                if est.seen:
                    print("※ 筋電が届きません → 脱力・やり直し"); est.reset(); resets += 1; last_n = None
                continue
            fill = 0
            if last_n is not None and blk.n[0] != last_n + 1:
                miss = int(blk.n[0] - last_n - 1)
                gaps += miss
                if miss > a.max_gap or miss < 0:
                    est.reset(); resets += 1
                    if link:
                        link.release()
                    if remote:
                        remote.release()
                else:
                    fill = miss
            last_n = int(blk.n[-1])
            bad += int(((blk.flags & BAD_FLAGS) != 0).sum())
            for k_s, p, ms in est.push(blk.uv, fill):
                p5 = np.repeat(p, 5) if est.nout == 1 else p
                p5 = np.clip(p5, 0, 150)
                taring = False
                if tare_n and est.warm and len(tare_buf) < tare_n:     # ゼロ点合わせの間：値を集めるだけ（モーターは脱力）
                    tare_buf.append(p5.copy())
                    taring = True
                    if len(tare_buf) == tare_n:
                        cand = np.percentile(np.array(tare_buf), a.tare_pct, axis=0)
                        txt = "  ".join(f"{TARE_NAMES[i]} {cand[i]:.1f}" for i in range(5))
                        high = [TARE_NAMES[i] for i in range(5) if cand[i] > a.tare_max]
                        tare_try += 1
                        if high and tare_try < 3:
                            print(f"ゼロ点（候補）：{txt} %MVC → {'・'.join(high)}に力が入っているようです。"
                                  f"腕を机に置き、指をどこにも触れずに力を抜いてください。もう一度 {a.tare:.0f} 秒測ります", flush=True)
                            tare_buf = []
                        else:
                            base = np.minimum(cand, a.tare_max)
                            if high:
                                print(f"※ 3 回とも {'・'.join(high)}が {a.tare_max:.0f} %MVC を超えました。{a.tare_max:.0f} までだけ差し引きます"
                                      "（姿勢・電極を見直すか、--tare-max を上げてください）", flush=True)
                            print("ゼロ点：" + "  ".join(f"{TARE_NAMES[i]} {base[i]:.1f}" for i in range(5))
                                  + " %MVC を 0 にします。始めます", flush=True)
                            ema = np.zeros(5)
                p5 = np.clip((p5 - base) / (1.0 - base / 100.0), 0, 150)   # ゼロ点を引き、100 %MVC はそのまま 100 に
                ema = a.alpha * p5 + (1 - a.alpha) * ema
                out = np.where(ema < a.deadband, 0.0, ema) * use
                warm = est.warm and not taring
                if taring:
                    out = np.zeros(5)
                cmd = np.clip(out / a.full_scale, 0, 1) * 1000 if warm else np.zeros(5)
                if link:
                    link.send(cmd, mode=1 if warm else 0)
                if remote:
                    remote.send(cmd, mode=1 if warm else 0)
                inf_ms.append(ms)
                if not a.replay:
                    lat.append((time.time() - blk.t[-1]) * 1000)
                if a.log or a.replay:
                    log_t.append(blk.t[-1]); log_p.append(p5); log_cmd.append(cmd)
                if sock:
                    msg = dict(text=(f"ゼロ点合わせ中：力を抜いて（あと {max(0, tare_n - len(tare_buf)) * est.hop / est.fs:.0f} 秒）" if taring else "推定（棒）" + ("" if warm else "：準備中")), block="live", kind="live", idx=0, n=0,
                               remain=0, next="", target=None, force=[round(float(v), 1) for v in out], unit="%MVC")
                    try:
                        sock.sendto(json.dumps(msg, ensure_ascii=False).encode(), dest)
                    except OSError:
                        pass
            n_rep += len(blk.n)
            if not a.replay and now - t_rep >= 2.0:
                lp = np.percentile(lat, [50, 99]) if lat else [0, 0]
                ip = np.percentile(inf_ms, [50, 99]) if inf_ms else [0, 0]
                print(f"  {n_rep / (now - t_rep):5.0f} Hz・遅れ {lp[0]:4.0f}/{lp[1]:4.0f} ms（中央/99%）・推論 {ip[0]:4.1f}/{ip[1]:4.1f} ms"
                      f"・欠落 {gaps}・印 {bad}・やり直し {resets}  | " + " ".join(f"{v:5.1f}" for v in ema), flush=True)
                t_rep, n_rep, lat, inf_ms, gaps, bad = now, 0, [], [], 0, 0
    except KeyboardInterrupt:
        print("止めます")
    finally:
        if link:
            link.close()
        if remote:
            remote.close()
        if not a.replay:
            st.close()
    if a.replay and log_p:
        P = np.array(log_p); T = np.array(log_t)
        print(f"推定 {len(P)} 回・推論 中央 {np.median(inf_ms):.2f} ms / 99% {np.percentile(inf_ms, 99):.2f} ms")
        try:
            import device_data as D
            z = dict(np.load(a.replay, allow_pickle=True))
            tf, pct = D.force_percent(z, log=lambda *x: None)
            Y = np.stack([np.interp(T, tf, pct[:, i]) for i in range(5)], 1)
            k = np.isfinite(Y).all(1); k[:WASHOUT + 8] = False
            r = [np.corrcoef(Y[k, i], P[k, i])[0, 1] for i in range(5)]
            print("実際の力との相関 r（なめらか処理の前）：" + "  ".join(f"{D.FINGERS[i]} {r[i]:.2f}" for i in range(5))
                  + f"  平均 {np.nanmean(r):.2f}")
        except Exception as e:
            print(f"（力の記録がないので相関は出しません：{type(e).__name__}）")
    if a.log and log_p:
        np.savez(a.log, t=np.array(log_t), pred=np.array(log_p), cmd=np.array(log_cmd))
        print(f"保存：{a.log}")


if __name__ == "__main__":
    main()
