"""handfit.py — 原画に写っている手の形(手首に対する向き・指の曲げ・親指)を、関節の px から解く。numpy と scipy だけで動く。
  python tools/handfit.py projects/<名>            rig.HANDS に書いた手を全部解いて表示する。値を rig.py か parts/ に写す
rig.py に書くもの:
  HANDS = dict(wrist_L=dict(w=.225, neck=.036, turn=(0, 0, -60),        # w=手のひらの幅 m, neck=手首の軸から手のひらの上の端まで(hand(neck=)), turn=手首の座標での手の向きの目安(X, Y, Z の順に回す °。手の甲が +X)
       px=dict(index=[付け根, 第2関節, 第1関節, 指先], middle=…, ring=…, little=…, thumb=[付け根, 関節, 関節, 指先]),        # 見えない点は None
       bar=.027))        # 動きの中で、同じ指の形のまま半径 .027m の棒を握るとき。4 本の指に棒がそろって触れるように解き、棒が通る所(手首の座標)も出す
1 枚の絵なので奥行きは決まらない。骨の長さ(tools/grasp.py の BONE)を固定し、「楽な曲げ角」からのずれを小さく保って解く。関節は人の指が曲がる範囲に限る。"""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from comp import scale
from grasp import BONE, NAMES, hook, rot

mov = lambda *v: np.block([[np.eye(3), np.array(v, float)[:, None]], [np.zeros((1, 3)), 1]])
EASY = dict(index=(20, 40, 22), middle=(26, 45, 26), ring=(32, 48, 28), little=(36, 50, 30))
LIM = ((-20, 90), (0, 105), (0, 75))


def bones(w, pose, spread, thumb, fingers=4):
    """手の座標での、指ごとの関節の点(付け根から指先まで)。hand.py の hand() と同じ式。"""
    s, d, N = w / .084 / 1000, .30 * w, NAMES[fingers]
    n = len(N)
    out = {}
    for i, k in enumerate(N):
        M = mov(0, (i - (n - 1) / 2) * w / n, -BONE[k][0] * s * (1.0 if n == 4 else 1.02) - .02 * w) @ rot(spread[i], "X")
        q = [M[:3, 3]]
        for l, c in zip(BONE[k][1:], pose[i]):
            M = M @ rot(c, "Y") @ mov(0, 0, -l * s)
            q.append(M[:3, 3])
        out[k] = np.array(q)
    M = mov(-d * .10, -w * .44, -BONE["middle"][0] * s * .22) @ rot(thumb[4], "Y") @ rot(-thumb[0], "X") @ rot(thumb[1], "Z")
    q = [M[:3, 3]]
    for j, l in enumerate(BONE["thumb"]):
        M = M @ rot((0, thumb[2], thumb[3])[j], "X") @ mov(0, 0, -l * s)
        q.append(M[:3, 3])
    out["thumb"] = np.array(q)
    return out


def solve(rig, joint, H):
    """→ dict(turn, pose, spread, thumb, rms, err)。"""
    from scipy.optimize import least_squares
    from lens import Lens
    V, S, w, N = Lens(rig, joint), scale(rig, joint.split("_")[0]), H["w"], NAMES[H.get("fingers", 4)]
    n = len(N)
    Z = np.array(H["turn"], float)
    P = H["px"]
    T0 = np.array((30, 10, 15, 20, 0.0))
    E = np.array([EASY[k] for k in N], float)
    bar = H.get("bar")
    S0 = np.array([(i - (n - 1) / 2) * 3.0 for i in range(n)])

    def parts(v): return v[:3], v[3:3 + 3 * n].reshape(n, 3), v[3 + 3 * n:3 + 4 * n], v[-5:]

    def world(v):
        r, p, s, t = parts(v)
        M = rot(r[2], "Z") @ rot(r[1], "Y") @ rot(r[0], "X") @ mov(0, 0, -H.get("neck", 0))
        return {k: q @ M[:3, :3].T + M[:3, 3] for k, q in bones(w, p, s, t, len(N)).items()}

    def res(v, full=False):
        r, p, s, t = parts(v)
        X = world(v)
        e = {k: np.array([V.px(X[k][i] / S)[0] - q for i, q in enumerate(P[k]) if q is not None]) for k in P}
        if full: return e
        return np.r_[np.concatenate([q.ravel() for q in e.values()]) / 1.5, (r - Z) / 12, ((p - E) / 25).ravel(),
            (p[:, 2] - .6 * p[:, 1]) / 12, (np.diff(p[:, 0]) - 5) / 12, *([hook(w, p, s, bar, fingers=n)[2] / .003] if bar else []),
            (s - S0) / 2, (t - T0) / (25, 40, 20, 20, 40)]
    lo = np.r_[Z - 40, np.tile([a for a, _ in LIM], n), S0 - 12, (-20, -90, -10, -10, -60)]
    hi = np.r_[Z + 40, np.tile([b for _, b in LIM], n), S0 + 12, (70, 90, 60, 80, 60)]
    b = least_squares(res, np.r_[Z, E.ravel(), S0, T0], bounds=(lo, hi))
    e = res(b.x, True)
    r, p, s, t = parts(b.x)
    a = np.concatenate([np.linalg.norm(q, axis=1) for q in e.values()])
    if bar:
        M = rot(r[2], "Z") @ rot(r[1], "Y") @ rot(r[0], "X")
        c, u, m = hook(w, p, s, bar, fingers=n)
        hold = M[:3, :3] @ (c - (0, 0, H.get("neck", 0))), M[:3, :3] @ u, m
    return dict(hold=hold if bar else None, turn=r, pose=p, spread=s, thumb=t, rms=float(np.sqrt((a ** 2).mean())),
        err={k: np.linalg.norm(q, axis=1).round(1).tolist() for k, q in e.items()})


if __name__ == "__main__":
    from fit import load
    rig = load(pathlib.Path(sys.argv[1]))
    f = lambda v: "(" + ", ".join(f"{q:.0f}" for q in v) + ")"
    for j, H in rig.HANDS.items():
        g = solve(rig, j, H)
        print(f"{j}: ずれ RMS {g['rms']:.1f}px  {g['err']}\n  turn={f(g['turn'])}, pose=({', '.join(f(q) for q in g['pose'])}), spread={f(g['spread'])}, thumb={f(g['thumb'])}" + (f"\n  棒が通る所 {g['hold'][0].round(3).tolist()} 向き {g['hold'][1].round(3).tolist()} 指ごとのずれ {(g['hold'][2] * 1000).round(0).tolist()}mm"
                if g["hold"] else ""))
