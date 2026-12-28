"""できた動画の全コマを数値で調べる。Claude は動画を再生して見られないので、止め絵の一覧では見落とす一瞬の乱れをここで見つける。
  python tools/check_video.py projects/<名前>/out/<名前>.mp4 [計画のコマ数 [場面の最初のコマ ...]]
場面の最初のコマ(2 つ目の場面から)を渡さないと、切り替わりを画の変わり方から推定する。推定では、発射の光や大きな踏み込みも切り替わりに見えるので、flow.py は計画の番号を渡す。"""
import pathlib, subprocess, sys
import pc, say
import numpy as np
W, H = 480, 270


def read(path):
    r = subprocess.run([pc.tool("ffmpeg"), "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f",
            "rawvideo", "-"],
        stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, H, W).astype(np.float32)


def cuts(D):
    """場面の切り替わり(番号は切り替わった後のコマ)。D[i] = コマ i と i+1 の差。前後 6 コマのふだんの差より飛び抜けて大きい所。"""
    out = []
    for i in range(1, len(D) - 1):
        near = np.r_[D[max(0, i - 6):i - 1], D[i + 1:i + 7]]
        if D[i] > 4 and D[i] >= D[max(0, i - 3):i + 4].max() and D[i] > 2.2 * np.median(near):
            out.append(i + 2)
    return out


def judge(V, want=None, first=()):
    """V = [コマ, 高さ, 幅] の明るさ。返り値 = [(合格, 調べたこと, 説明, 疑わしいコマ)]。"""
    n = len(V)
    D = np.abs(np.diff(V, axis=0)).mean((1, 2))
    S = np.abs(np.diff(V, axis=2)).mean((1, 2))
    C = [c for c in first or cuts(D) if 4 < c < n]
    out = []
    # コマ x が、コマ a から b へ寄った割合(0 = a のまま, 1 = b と同じ)
    def share(x, a, b):
        A, B = V[a - 1], V[b - 1]
        return float(((V[x - 1] - A) * (B - A)).sum() / max(((B - A) ** 2).sum(), 1e-9))
    if want: out.append((n == want, "コマ数が計画どおり", f"{n} / {want}", []))
    bad = [i + 1 for i in range(n) if V[i].std() < 3]
    out.append((not bad, "何も写っていないコマが無い", str(bad or ""), bad))
    if first:
        bad = [c for c in C if D[c - 2] < D[max(0, c - 5):c + 2].max()
            or D[c - 2] < 1.5 * np.median(np.r_[D[max(0, c - 8):c - 3], D[c - 1:c + 5]])]
        out.append((not bad, "計画どおりのコマで場面が切り替わる",
                f"{len(first)} か所" + (f"  切り替わっていないコマ {bad}" if bad else ""), bad))
    # ぶれが次の場面のカメラまで拾うと、直前の 1 コマだけ流れた画になる。鮮明さが前のコマより落ち、次の場面へ寄った分だけ前のコマとの差も増える
    # (実測: 流れた画は 鮮明さ .18〜.88・寄った割合 .26〜.74、正常な画は .93 以上・.19 以下。重なった画は share が .5 前後、正常な画は .14 以下)
    bad = [c - 1 for c in C if S[c - 2] < .91 * S[c - 3] and D[c - 3] - D[c - 4] > .22 * D[c - 2] or first and share(c - 1, c - 2, c) > .25]
    out.append((not bad, "場面の切り替わりの直前に、次の場面が混ざっていない",
            f"切り替わり {C}" + (f"  混ざったコマ {bad}" if bad else ""), bad))
    if first:
        bad = [c for c in C if share(c, c + 1, c - 1) > .25]
        out.append((not bad, "場面の最初のコマに、前の場面が混ざっていない", f"混ざったコマ {bad}" if bad else "", bad))
    # 前後のコマどうしは似ているのに、自分だけ違う = ちらつき
    bad = [(i + 1, round(float(min(D[i - 1], D[i])), 1)) for i in range(1, n - 1) if min(D[i - 1], D[i]) > 3
        and min(D[i - 1], D[i]) > 2 * np.abs(V[i + 1] - V[i - 1]).mean()]
    out.append((not bad, "1 コマだけのちらつきが無い", str(bad or ""), [f for f, _ in bad]))
    return out


if __name__ == "__main__":
    v, A = pathlib.Path(sys.argv[1]), read(sys.argv[1])
    q = judge(A, *([int(sys.argv[2])] if len(sys.argv) > 2 else []), first=[int(v) for v in sys.argv[3:]])
    [print(f"{'OK ' if ok else 'NG '} {name} {text}") for ok, name, text, _ in q]
    if F := sorted({f + i for *_, B in q for f in B for i in (-1, 0, 1) if 0 < f + i <= len(A)})[:15]:  # 疑わしいコマを、前後のコマと並べる
        r = subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("sheet.py")), str(v.with_name("ng.jpg")),
                "--cols", "3", "--h",
                "360", f"{v}#{','.join(map(str, F))}"], capture_output=True, encoding="utf8", errors="replace")
        print(f"見る: {v.with_name('ng.jpg')}" if r.returncode == 0 else r.stderr[-400:])
    done = sum(not ok for ok, *_ in q)
    print(f"不合格 {done}")
    sys.exit(done > 0)
