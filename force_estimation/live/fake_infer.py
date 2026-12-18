"""
【推定側の代わり】推論結果の代わりに、決まった形の指令（0〜1000 ×5）を Wi-Fi（UDP）でモーター側へ送る。
モーター側（hand_bridge.py / motor_bridge.py）から見ると、live_infer.py --send とまったく同じパケット。
必要なのは wifi_link.py だけ（numpy などは不要。Windows でも動く）。

  python fake_infer.py <モーター側のIP> --pattern seq  --max 300      # 指 1→5 を 1 本ずつ 0→300→0（おすすめの最初の試験）
  python fake_infer.py <IP> --pattern grip --max 300                  # 5 本そろって 0→300→0（握る）
  python fake_infer.py <IP> --pattern wave --max 300                  # 5 本を少しずつずらして上下
  python fake_infer.py <IP> --pattern hold --finger 2 --value 200     # 人差し指だけ 200 を出し続ける
  python fake_infer.py <IP> --pattern seq --fingers 2                 # 試す指を限定（つないでいる指だけ）
  python fake_infer.py <IP> --pattern grip --drop 5                   # 5 秒ごとに 0.6 秒送るのを止める（途切れたときの保持→緩めの確認）
  python fake_infer.py <IP> --pattern seq --relax 2                   # 山と山の間に 2 秒の脱力（mode 0）をはさむ

止めるとき：Ctrl+C（脱力 mode 0 を 3 回送ってから終わる）
"""
import argparse, math, sys, time

from wifi_link import Sender, PORT

NAMES = ["親指", "人差し指", "中指", "薬指", "小指"]


def tri(u):
    """0→1→0（u は 0〜1）"""
    return 1.0 - abs(2.0 * (u % 1.0) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host", help="モーター側（hand_bridge.py を動かしている機械）の IP")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--pattern", choices=["seq", "grip", "wave", "hold"], default="seq")
    ap.add_argument("--max", type=float, default=300, help="山の高さ（0〜1000）")
    ap.add_argument("--period", type=float, default=4.0, help="1 つの山（0→max→0）の秒数")
    ap.add_argument("--fingers", default="1,2,3,4,5", help="動かす指（1=親指〜5=小指）。ほかは 0")
    ap.add_argument("--finger", type=int, help="--pattern hold の指（1〜5。省略すると --fingers の全部）")
    ap.add_argument("--value", type=float, default=200, help="--pattern hold の値")
    ap.add_argument("--relax", type=float, default=0.0, help="山と山の間に脱力（mode 0）を送る秒数")
    ap.add_argument("--drop", type=float, default=0.0, help="この秒数ごとに --drop-len 秒だけ送るのを止める（途切れの試験）")
    ap.add_argument("--drop-len", type=float, default=0.6)
    ap.add_argument("--hz", type=float, default=50.0, help="送る頻度（推定側と同じ 50）")
    ap.add_argument("--sec", type=float, default=0.0, help="この秒数で終わる（0 = Ctrl+C まで）")
    a = ap.parse_args()

    use = [int(x) - 1 for x in a.fingers.split(",") if x.strip()]
    if not use or min(use) < 0 or max(use) > 4:
        sys.exit("--fingers は 1〜5 の番号をカンマ区切りで")
    if not 0 <= a.max <= 1000 or not 0 <= a.value <= 1000:
        sys.exit("--max / --value は 0〜1000")
    if a.pattern == "hold" and a.finger:
        use = [a.finger - 1]

    s = Sender(f"{a.host}:{a.port}")
    print(f"{a.host}:{a.port} へ {a.hz:.0f} 回/秒で送ります・形 {a.pattern}・最大 {a.max:.0f}・指 {[NAMES[i] for i in use]}"
          + (f"・{a.drop:.0f} 秒ごとに {a.drop_len} 秒途切れさせる" if a.drop else "") + "（Ctrl+C で止める）")
    dt = 1.0 / a.hz
    t0 = nxt = time.monotonic()
    last_print, dropping_prev = 0.0, False
    cyc = a.period + a.relax                       # 山 1 つ＋脱力
    try:
        while True:
            now = time.monotonic()
            el = now - t0
            if a.sec and el > a.sec:
                break
            cmd, mode = [0.0] * 5, 1
            if a.pattern == "hold":
                for i in use:
                    cmd[i] = a.value
            else:
                k, u = int(el // cyc), (el % cyc)
                in_relax = u >= a.period
                if in_relax:
                    mode = 0
                elif a.pattern == "seq":                    # 1 本ずつ順番に
                    cmd[use[k % len(use)]] = a.max * tri(u / a.period)
                elif a.pattern == "grip":                   # そろって
                    for i in use:
                        cmd[i] = a.max * tri(u / a.period)
                else:                                       # wave：少しずつずらす
                    for j, i in enumerate(use):
                        cmd[i] = a.max * tri(el / a.period + j / max(len(use), 1))
            dropping = a.drop > 0 and (el % a.drop) > (a.drop - a.drop_len)
            if dropping != dropping_prev:
                print("  ・・・ 送るのを止めています（途切れの試験）" if dropping else "  ▶ 再開", flush=True)
                dropping_prev = dropping
            if not dropping:
                s.send(cmd, mode)
            if now - last_print >= 0.5:
                last_print = now
                print(f"  {el:6.1f} 秒  mode {mode}  " + "  ".join(f"{NAMES[i]} {cmd[i]:4.0f}" for i in range(5)), flush=True)
            nxt += dt
            time.sleep(max(0.0, nxt - time.monotonic()))
    except KeyboardInterrupt:
        pass
    print("止めます（脱力を送ります）")
    s.close()


if __name__ == "__main__":
    main()
