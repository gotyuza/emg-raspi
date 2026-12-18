"""
【ラズパイ側】校正用の記録。pieeg16-acq（WebSocket）から筋電を受け取り、Arduino（force5.ino）の指先の力と
同じ時計（UNIX 時刻）で一緒に保存する。手順と画面（task_view.py）は record_task.py と同じ。

準備
  1) pieeg16-acq を 1000 SPS・ゲイン 6 で起動しておく（学習データの sinc3 は 1000 SPS 用）
       sudo ./target/release/pieeg16-acq --rate 1000 --gain 6
     ※ --serial は付けない（Arduino はこのスクリプトが直接読む）
  2) PC で task_view.py を起動（ポート 5006）
  3) python3 record_calib.py --subject S01 --udp <PCのIP>:5006

既定の手順：rest 10 秒 → mvc 約 110 秒 → calib × 3 回（約 5 分）＝ 約 7 分
保存：<subject>_calib_<日時>.npz（record_task.py とほぼ同じ形。emg は 16ch すべて µV）
  emg (N,16) µV / t_emg (N,) UNIX 秒 / n_emg (N,) 連番 / flags (N,)
  force (M,5) 0〜16383 / t_force (M,) UNIX 秒 / force_seq (M,)
  t_blk, target (K,5) %MVC, seg (K,) / segments (json) / rest_raw, mvc_raw / meta (json)

動作確認（基板なし）：python3 record_calib.py --subject TEST --mock-force --ws ws://127.0.0.1:1616
  （pieeg16-acq を --sim で起動しておくと、筋電もシミュレータの値で通しで試せる）
安全：電極を付けている間は、ラズパイ・PC・OP07 の電源をすべて電池で動かす。
"""
import argparse, bisect, json, multiprocessing as mp, os, socket, sys, time
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from record_task import build, target_of, TYPES, FINGERS       # 手順・目標は record_task.py と共通
from p16ws import Stream, BAD_FLAGS
import device_data as D


PREVIEW_SEC, PREVIEW_DT = 3.0, 0.1


def future_targets(segs, starts, el, speed):
    """今から PREVIEW_SEC 秒先までの目標（画面に「これから来る線」を出す用）。(30, 5) %MVC"""
    out = []
    for k in range(1, int(PREVIEW_SEC / PREVIEW_DT) + 1):
        e = el + k * PREVIEW_DT * speed
        i = bisect.bisect_right(starts, e) - 1
        if i >= len(segs) or e >= segs[-1]["end"]:
            out.append([0.0] * 5); continue
        tg = target_of(segs[i], e - segs[i]["start"])
        out.append([0.0] * 5 if tg is None else [round(float(v), 1) for v in tg])
    return out


class EmgLevel:
    """本人に見せる「筋電の強さ」：使う ch をフィルタし、直近 100 ms の RMS を ch で平均する。
    rest の中央値を 0 にする。100 は「いまの動作に対応する MVC」の最大（300 ms でならす）：
    親指だけの動作なら親指の MVC、握るなら握る MVC。1 本の指だけ動かすと筋電の平均はあまり上がらないので、
    全部の指の MVC を 100 にすると 1 本指の目標に届かないため。"""
    PARTS = {"grip": ["grip"], "thumb": ["thumb"], "index": ["index"], "middle": ["middle"],
             "ringlittle": ["ringlittle"], "tripod": ["thumb", "index", "middle"], "pinch": ["thumb", "index"]}

    def __init__(self, chans, win=100):
        self.idx = np.asarray(chans) - 1
        self.zi, self.buf, self.win = None, None, win
        self.rest, self.mvc, self.sm = [], {}, 0.0
        self.ch_rest, self.ch_sm, self.ch_top, self.ch_pct = [], None, None, np.zeros(len(self.idx))

    def push(self, uv):
        x = uv[:, self.idx].astype(np.float64)
        if self.zi is None:
            self.zi = D.filt_init(x[0], x.shape[1])
            self.buf = np.zeros((self.win, x.shape[1]))
        y, self.zi = D.sosfilt(D.SOS, x, axis=0, zi=self.zi)
        self.buf = np.vstack([self.buf, y ** 2])[-self.win:]

    def level(self, sg):
        kind, block, typ = sg["kind"], sg["block"], sg.get("type")
        ch = np.sqrt(self.buf.mean(0))
        lv = float(ch.mean())
        self.ch_sm = ch.copy() if self.ch_sm is None else self.ch_sm + (ch - self.ch_sm) * 0.07
        if kind == "rest" and block == "rest":
            self.ch_rest.append(ch)
        if kind == "mvc":
            self.ch_top = self.ch_sm.copy() if self.ch_top is None else np.maximum(self.ch_top, self.ch_sm)
        c0 = np.median(self.ch_rest, 0) if self.ch_rest else np.zeros_like(ch)
        ctop = self.ch_top if self.ch_top is not None else np.maximum(self.ch_sm * 1.2, c0 * 3 + 1)
        self.ch_pct = (self.ch_sm - c0) / np.maximum(ctop - c0, 1e-6) * 100     # 画面用に約 300 ms でならした値
        self.sm += (lv - self.sm) * 0.07                  # 約 300 ms でならす（mvc の最大用）
        if kind == "rest" and block == "rest":
            self.rest.append(lv)
        if kind == "mvc" and typ:
            self.mvc[typ] = max(self.mvc.get(typ, 0.0), self.sm)
        r0 = float(np.median(self.rest)) if self.rest else 0.0
        ok = {k: v for k, v in self.mvc.items() if v > r0 * 1.5}
        parts = [ok[p] for p in self.PARTS.get(typ, []) if p in ok]
        if parts:
            top = float(np.mean(parts))
        elif ok:
            top = max(ok.values())
        else:
            top = max(self.sm * 1.2, r0 * 3, 1.0)
        return lv, (lv - r0) / max(top - r0, 1e-6) * 100, bool(ok)


def force_worker(port, mock, latest, mock_target, stop, out_path):
    """Arduino（force5.ino：番号,A0..A4）を読み、UNIX 時刻を付ける（筋電の t_unix と同じ時計）"""
    rows = []
    if mock:
        rng, seq, f = np.random.default_rng(1), 0, np.zeros(5)
        while not stop.is_set():
            time.sleep(0.005)
            goal = np.array(mock_target[:]) / 100 * 12000 + 600
            f += (goal - f) * 0.08
            v = np.clip(f + rng.normal(0, 40, 5), 0, 16383).astype(int)
            t = time.time(); rows.append((t, seq, *v)); seq += 1
            latest[:] = [t, *v]
    else:
        import serial
        s = serial.Serial(port, 115200, timeout=0.2)
        time.sleep(0.5); s.reset_input_buffer()
        while not stop.is_set():
            line = s.readline()
            t = time.time()
            try:
                p = [int(x) for x in line.decode().strip().split(",")]
            except ValueError:
                continue
            if len(p) != 6:
                continue
            rows.append((t, *p))
            latest[:] = [t, *p[1:]]
        s.close()
    np.save(out_path, np.array(rows, dtype=np.float64).reshape(-1, 7))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--blocks", nargs="+", default=["rest", "mvc", "calib"])
    ap.add_argument("--calib-reps", type=int, default=3, help="校正ブロックの回数（3 → 校正の動作 約 5 分）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ws", default="ws://127.0.0.1:1616")
    ap.add_argument("--token", help="pieeg16-acq を --token 付きで起動したとき")
    ap.add_argument("--p16", action="store_true", help="Pi 側でも .p16 を記録する（予備。マーカー付き）")
    ap.add_argument("--port", default="/dev/ttyACM0", help="Arduino の USB の場所（/dev/serial/by-id/... が確実）")
    ap.add_argument("--udp", help="task_view.py の PC の IP:ポート")
    ap.add_argument("--force-src", choices=["none", "serial", "aux"], default="none",
                    help="none = 力センサーなし（校正の既定。手のない人と同じ。画面には筋電の強さを出す）/ "
                         "serial = Arduino を Pi に / aux = PC の Arduino をダッシュボード 0.13 経由（データ収集・確認用）")
    ap.add_argument("--feedback", choices=["auto", "both", "emg", "force"], default="auto",
                    help="本人の画面：both = 指ごとに圧力（青）と目標（赤）＋ いちばん下に筋電の段 / emg = 指の段も筋電の強さ"
                         "（手のない人と同じ）/ force = 圧力だけ / auto = 力センサーがあれば both、なければ emg")
    ap.add_argument("--chans", default="1-9", help="画面に出す筋電の強さに使う ch（モデルと同じ ch）")
    ap.add_argument("--mock-force", action="store_true", help="Arduino なしで動作確認")
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()

    segs = build(a.blocks, a.seed, a.calib_reps)
    total = segs[-1]["end"]
    starts = [s["start"] for s in segs]
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out = f"{a.subject}_calib_{stamp}.npz"
    print(f"手順 {len(segs)} 個・合計 {total / 60:.1f} 分（{' → '.join(a.blocks)}、calib × {a.calib_reps}）→ {out}")

    latest, mock_target, stop = mp.Array("d", 6), mp.Array("d", 5), mp.Event()
    ftmp = f".{a.subject}_force_tmp.npy"
    aux_rows = []
    if a.force_src == "serial":
        fp = mp.Process(target=force_worker, args=(a.port, a.mock_force, latest, mock_target, stop, ftmp), daemon=True)
        fp.start()
    else:
        fp = None

    def on_aux(m):
        """ダッシュボード 0.13 の圧力（aux）。t は Pi の時計に換算済みの UNIX 秒、v は 5 個の値"""
        x = m.get("aux") if isinstance(m, dict) else None
        if not isinstance(x, dict) or a.force_src != "aux":
            return
        v, t = x.get("v"), x.get("t")
        if not isinstance(v, list) or len(v) < 5 or t is None:
            return
        aux_rows.append((float(t), len(aux_rows), *[float(q) for q in v[:5]]))
        latest[:] = [float(t), *[float(q) for q in v[:5]]]

    st = Stream(a.ws, batch=20, token=a.token, on_json=on_aux)
    if not st.connected.wait(10):
        stop.set(); sys.exit(f"{a.ws} につながりません。pieeg16-acq が動いているか確認してください")
    time.sleep(1.0)
    rate = st.rate
    print(f"接続しました（{rate} SPS）")
    if rate and int(rate) != 1000:
        print("※ 1000 SPS ではありません。モデルは 1000 SPS（ADS1299 の sinc3 込み）で学習しています。"
              "pieeg16-acq を --rate 1000 で起動し直してください"); stop.set(); sys.exit(1)
    if latest[0] == 0 and a.force_src != "none":
        print("※ まだ Arduino から値が届いていません（--port を確認。届けば自動で使います）")
    if a.p16:
        st.send({"cmd": "rec_start", "name": f"{a.subject}_calib", "note": out})

    sock = dest = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        sock, dest = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))

    N = int(total / a.speed * 1000) + 10000
    emg = np.zeros((N, 16), np.float32); t_emg = np.zeros(N); n_emg = np.zeros(N, np.int64); fl = np.zeros(N, np.int32)
    K = N // 20 + 10
    t_blk = np.zeros(K); target = np.zeros((K, 5), np.float32); seg_blk = np.full(K, -1, np.int16)
    rest_vals, mvc_raw = [], np.zeros(5)
    lev = EmgLevel(D.parse_chans(a.chans))
    fb = a.feedback if a.feedback != "auto" else ("emg" if a.force_src == "none" else "both")
    nolf = a.force_src == "none" or fb == "emg"
    fscale = 5000.0 if a.force_src == "aux" else 16383.0     # MVC が取れる前の仮の目盛り（aux は mV）
    if a.force_src == "none" and a.feedback == "force":
        sys.exit("力センサーなし（--force-src none）では --feedback force は使えません")
    emg_lv = np.zeros(K, np.float32)
    if nolf:
        print(("力センサーなし：" if a.force_src == "none" else "力センサーは記録するが、画面には筋電の強さを出す："
               ) + "本人は赤い線に合わせて力を入れる。画面の青い線は筋電の強さ（使う ch の平均）")
    else:
        print("画面：指ごとに圧力（青）と目標（赤）、いちばん下の段に筋電（緑 = 平均、灰 = ch ごと）")
    n = kb = 0
    t0 = None
    cur, last_send, t_rep, n_rep, bad_rep, gap_rep = -1, 0.0, time.time(), 0, 0, 0
    print("開始。PC の画面の指示に従ってください（Ctrl+C で中断・保存）")
    try:
        for blk in st.blocks():
            if blk is None:
                print("※ 筋電が 1 秒以上届いていません"); continue
            k = len(blk.n)
            if n + k > N:
                break
            if n and blk.n[0] != n_emg[n - 1] + 1:
                gap_rep += int(blk.n[0] - n_emg[n - 1] - 1)
            emg[n:n + k] = blk.uv; t_emg[n:n + k] = blk.t; n_emg[n:n + k] = blk.n; fl[n:n + k] = blk.flags
            bad_rep += int((blk.flags & BAD_FLAGS != 0).sum())
            n0, n = n, n + k
            lev.push(blk.uv)
            if t0 is None:
                t0 = blk.t[0]
            for i_s in range(n0, n):                      # 20 サンプルごとに 1 回
                if (i_s + 1) % 20:
                    continue
                now = t_emg[i_s]
                el = (now - t0) * a.speed
                if el >= total:
                    raise StopIteration
                i = bisect.bisect_right(starts, el) - 1
                sg = segs[i]
                tg = target_of(sg, el - sg["start"])
                lv, lv_pct, have_emg_mvc = lev.level(sg)
                t_blk[kb] = now; seg_blk[kb] = i; target[kb] = tg if tg is not None else 0; emg_lv[kb] = lv; kb += 1
                raw = np.array(latest[1:])
                if sg["kind"] == "rest" and sg["block"] == "rest" and latest[0] > 0:
                    rest_vals.append(raw)
                if sg["kind"] == "mvc":
                    m = np.array(TYPES[sg["type"]][1], bool)
                    mvc_raw[m] = np.maximum(mvc_raw[m], raw[m])
                r0 = np.median(rest_vals, 0) if rest_vals else np.zeros(5)
                have_mvc = bool((mvc_raw > r0 + 50).all())
                pct = (raw - r0) / np.maximum(mvc_raw - r0, 1) * 100 if have_mvc else raw / fscale * 100
                if nolf:
                    pct, have_mvc = np.full(5, lv_pct), have_emg_mvc
                if a.mock_force:
                    mock_target[:] = list(tg if tg is not None else (np.full(5, 60.0) if sg["kind"] in ("mvc", "free") else np.zeros(5)))
                if i != cur:
                    cur = i
                    print(f"  [{el / 60:4.1f} 分] {sg['block']:5s} {i + 1:3d}/{len(segs)}  {sg['text']}", flush=True)
                    if a.p16:
                        st.send({"cmd": "marker", "label": f"{i}:{sg['block']}:{sg.get('type', sg['kind'])}"})
                wall = time.time()
                if sock and wall - last_send > 0.05:
                    last_send = wall
                    nxt = segs[i + 1]["text"] if i + 1 < len(segs) else "終わり"
                    msg = dict(text=sg["text"], block=sg["block"], kind=sg["kind"], idx=i + 1, n=len(segs),
                               remain=round((sg["end"] - el) / a.speed, 1), next=nxt,
                               target=None if tg is None else [round(float(v), 1) for v in tg],
                               force=[round(float(v), 1) for v in pct], unit=("筋電の強さ（MVC=100）" if have_mvc else "筋電の強さ（仮の目盛り）") if nolf
                               else ("%MVC" if have_mvc else "生の値の%"), feedback="emg" if nolf else fb,
                               emg=round(float(lv_pct), 1), emg_ch=[round(float(v), 1) for v in lev.ch_pct],
                               emg_unit="MVC=100" if have_emg_mvc else "仮の目盛り",
                               preview=future_targets(segs, starts, el, a.speed), preview_dt=PREVIEW_DT)
                    try:
                        sock.sendto(json.dumps(msg, ensure_ascii=False).encode(), dest)
                    except OSError:
                        pass
                if wall - t_rep >= 5.0:
                    got = n - n_rep
                    print(f"    筋電 {got / (wall - t_rep):5.0f} Hz・欠落 {gap_rep}・使えない印 {bad_rep}  " +
                          (f"筋電の強さ {lv_pct:5.0f} %（{lv:6.1f} µV）  " if nolf else
                           f"力 {' '.join(f'{v:5.0f}' for v in pct)} ({'%MVC' if have_mvc else '生%'})  ") +
                          f"遅れ {1000 * (wall - now):4.0f} ms", flush=True)
                    t_rep, n_rep, bad_rep, gap_rep = wall, n, 0, 0
    except StopIteration:
        pass
    except KeyboardInterrupt:
        print("中断しました。ここまでを保存します")
    finally:
        if a.p16:
            st.send({"cmd": "rec_stop"}); time.sleep(0.3)
        st.close()
        stop.set()
        if fp is not None:
            fp.join(timeout=5)
            try:
                f = np.load(ftmp); os.remove(ftmp)
            except (OSError, ValueError):
                f = np.zeros((0, 7))
        else:
            f = np.array(aux_rows, dtype=np.float64).reshape(-1, 7)
        r0 = np.median(rest_vals, 0) if rest_vals else np.zeros(5)
        meta = dict(subject=a.subject, blocks=a.blocks, calib_reps=a.calib_reps, seed=a.seed, rate=rate,
                    ws=a.ws, speed=a.speed, feedback="emg" if nolf else fb, mock_force=a.mock_force, started=stamp, t0=t0, clock="unix",
                    force_src=a.force_src, fingers=FINGERS, force_pins="A0..A4 = 親指..小指", source="record_calib.py")
        np.savez(out, emg=emg[:n], t_emg=t_emg[:n], n_emg=n_emg[:n], flags=fl[:n],
                 force=f[:, 2:7].astype(np.float32), t_force=f[:, 0], force_seq=f[:, 1].astype(np.int64),
                 t_blk=t_blk[:kb], target=target[:kb], seg=seg_blk[:kb], emg_level=emg_lv[:kb],
                 segments=json.dumps(segs, ensure_ascii=False), rest_raw=r0, mvc_raw=mvc_raw,
                 meta=json.dumps(meta, ensure_ascii=False))
        dur = t_emg[n - 1] - t_emg[0] if n > 1 else 0
        miss = int(n_emg[n - 1] - n_emg[0] + 1 - n) if n > 1 else 0
        print(f"保存しました: {out}  筋電 {n} サンプル（{dur:.1f} 秒・欠落 {miss}）・力 {len(f)} 行")
        if a.force_src != "none" and not (mvc_raw > r0 + 50).all():
            print("※ MVC が取れていない指があります（力センサーの配線・--port を確認）")


if __name__ == "__main__":
    main()
