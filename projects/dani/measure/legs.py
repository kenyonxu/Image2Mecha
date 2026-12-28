"""6 本の脚の骨格の寸法(付け根の位置・ももの長さ・ピンの位置)を、読み取った点から、脚の角度と一緒に解く。答えは表示するだけ。rig.py の HIPS・KNEE・PIN に書く。  python projects/dani/measure/legs.py
ひざは、黒い球(ももの端の口に収まる)の中心で回る。ふたとすねの覆いを留める横のピンは、球の中心から PIN だけ外・下にある。ピンを関節の中心だと思うと、ももと球の間にすき間ができる。
足は床に平ら。ももの付け根は左右対称。姿勢そのものは tools/silfit.py が解く(flow.py fit)。"""
import pathlib, sys
H = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(H.parents[2] / "tools"), str(H.parent), str(H)]
import say
import numpy as np
import points, rig
from angle import local
from photos import Photos
from scipy.optimize import least_squares

S = Photos(H.parent, posed=True)
UV = {**points.P, **points.EXTRA}
LEGS = [f + s for s in "LR" for f in "fmr"]
# 重さ: ピンと球は 1.5。すねの中心線は、丸い物の見た目の真ん中なので軽く。箱の角は点が多いので軽く
HEAVY = dict(piv=1.5, ball=1.5, sh=.6, box=.4)
OBS = {k: [(n, j[1:].split("_")[0], np.array(x, float), c, np.array(uv, float), next((w for h, w in HEAVY.items() if n.startswith(h)), 1.0))
        for n, (j, x) in rig.PHOTO_MARKS.items() if j[0] == k[0] and j[-2:] == "_" + k[1] and j[1:5] in ("hip_", "knee", "ankl")
        for c, uv in UV.get(n, {}).items()]
    for k in LEGS}
SD = dict(f=(12, 12, 15), m=(12, 25, 15), r=(12, 30, 20))  # 付け根の角度(上下・ひねり・開き)の、立ち姿からの離れの目安 °
G0 = dict(hip=np.array([rig.HIPS[f] for f in "fmr"], float), knee=1.0, pin=np.array(rig.PIN[1:], float))


def limb(k, v, g):
    """v = 付け根 3・ひざ 1・足の向き 1。→ {knee, ankle: 行列}, 足首の角度"""
    s = np.array((1 if k[1] == "L" else -1, 1, 1))
    h = local(g["hip"]["fmr".index(k[0])] * s, v[:3])
    n = h @ local(np.array(rig.KNEE) * g["knee"], (v[3], 0, 0))
    a = n @ local(np.add((0, *g["pin"]), np.subtract(rig.ANKLE, rig.PIN)), (0, 0, 0))
    f = local(a[:3, 3], (0, 0, v[4]))
    return dict(hip=h, knee=n, ankle=f), n[:3, :3].T @ f[:3, :3]


def miss(k, v, g):
    M, _ = limb(k, v, g)
    out = []
    for n, j, x, c, uv, w in OBS[k]:
        if n[:3] in ("piv", "shF", "shM", "shB"): x = x + np.r_[0, g["pin"] - G0["pin"]]
        out.append(S.px(c, (M[j] @ np.r_[x, 1])[:3])[0] - uv)
    return np.array(out), M


def start(k):
    s = 1 if k[1] == "L" else -1
    return np.array([0, 0, s * rig.YAW[k[0]], 0, s * rig.YAW[k[0]]], float)


def cost(k, v, g):
    e, M = miss(k, v, g)
    e = e * np.array([o[5] for o in OBS[k]])[:, None] / 5
    r = np.linalg.norm(e, axis=1, keepdims=True)
    e = e * np.sqrt(2 * (np.sqrt(1 + r ** 2) - 1)) / np.maximum(r, 1e-9)  # 読み違いに引きずられない
    d = v - start(k)
    return np.r_[e.ravel(), (M["ankle"][2, 3] - rig.ANKLE_H) * 2000, d[:3] / SD[k[0]], d[3] / 15, d[4] / 25]


def show(V, g):
    for k in LEGS:
        e, M = miss(k, V[k], g)
        print(f"  {k} 角度 {np.round(V[k], 1).tolist()}  球 {M['knee'][:3, 3].round(3).tolist()}  " + " ".join(f"{o[0][:-2]}@{o[3][0]}({a:.0f},{b:.0f})"
                for o, (a, b) in zip(OBS[k], e)))
    e = np.concatenate([miss(k, V[k], g)[0] for k in LEGS])
    print(f"  全部の点の RMS {np.sqrt((e ** 2).sum(1).mean()):.1f}px")


def solve(k, g):
    return min((least_squares(lambda v: cost(k, v, g), start(k) + (0, t, 0, 0, 0)) for t in (-15, 0, 15)), key=lambda r: r.cost).x


if __name__ == "__main__":
    V = {k: solve(k, G0) for k in LEGS}
    print("いまの寸法")
    show(V, G0)
    un = lambda v: (dict(hip=G0["hip"] + v[:9].reshape(3, 3), knee=G0["knee"] + v[9], pin=G0["pin"] + v[10:12]),
        {k: v[12 + 5 * i:17 + 5 * i] for i, k in enumerate(LEGS)})

    def all_(v):
        g, q = un(v)
        return np.r_[np.concatenate([cost(k, q[k], g) for k in LEGS]), v[:9] / .05, v[9] / .05, v[10:12] / .03]
    r = least_squares(all_, np.r_[np.zeros(12), np.concatenate([V[k] for k in LEGS])], x_scale="jac", max_nfev=60)
    g, V = un(r.x)
    print("寸法も解いた答え: 付け根", {f: h.round(3).tolist() for f, h in zip("fmr", g["hip"])}, "ももの長さ",
        round(float(np.linalg.norm(rig.KNEE) * g["knee"]), 3),
        "ピン", g["pin"].round(3).tolist())
    show(V, g)
