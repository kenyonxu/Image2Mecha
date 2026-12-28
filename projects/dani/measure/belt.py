"""弾帯の中心線を、2 枚の写真の線から 3D の曲線に解く。線の上のどこが同じ点かは決めなくてよい。上体の座標(左の図)の制御点を出す。parts/head.py の belt_ が使う。  python projects/dani/measure/belt.py"""
import pathlib, sys
import numpy as np
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H.parents[2] / "tools"))
import say
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from angle import world
from fit import load
from photos import Photos
LINES = dict(L=dict(quater=((795, 770), (812, 800), (832, 840), (845, 880), (845, 915), (830, 935), (795, 950), (745, 965),
            (710, 975), (680, 988)),
        side=((1262, 888), (1300, 884), (1340, 880), (1368, 884), (1352, 905), (1340, 925), (1322, 952))),
    R=dict(quater=((398, 824), (350, 826), (300, 826), (262, 846), (275, 875), (305, 895), (338, 924)),
        side=((915, 830), (895, 850), (885, 880), (884, 910), (888, 945), (930, 945), (975, 925), (1020, 930), (1055, 955))))
X0 = np.array([(.46, -2.02, -.06), (.62, -2.06, -.13), (.76, -2.16, -.20), (.82, -2.40, -.20), (.74, -2.70, -.17), (.60, -2.96, -.165)])


def dense(p, n=60):
    p = np.asarray(p, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.c_[tuple(np.interp(np.linspace(0, s[-1], n), s, c) for c in p.T)]


def curve(C, n=80):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    return CubicSpline(s, C)(np.linspace(0, s[-1], n))


def solve(sides):
    rig, V = load(H.parent), Photos(H.parent, posed=True)
    W = world(rig.joints(), rig.PHOTO)["head"]
    L = [(1 if s == "L" else -1, c, dense(p)) for s in sides for c, p in LINES[s].items()]

    def res(v):
        C = v.reshape(-1, 3)
        Q = curve(C)
        e = []
        for g, c, p in L:
            X = np.c_[(Q + rig.B2L) * (g, 1, 1), np.ones(len(Q))] @ W.T
            u = V.px(c, X[:, :3])
            d = np.linalg.norm(p[:, None] - u[None], axis=2)
            e += [d.min(1), d.min(0) * .7, u[[0, -1]].ravel() * .3 - p[[0, -1]].ravel() * .3]
        return np.r_[np.concatenate(e), (np.diff(C, n=2, axis=0) * 12).ravel(), ((C - X0) * 6).ravel()]
    r = least_squares(res, X0.ravel(), loss="soft_l1", f_scale=6)
    n = sum(60 for _ in L)
    e = res(r.x)
    k, out = 0, []
    for g, c, p in L:
        out.append(f"{'L' if g > 0 else 'R'}@{c} {np.sqrt((e[k:k + 60] ** 2).mean()):.1f}px")
        k += 144
    print(sides, "  ".join(out), "\n  ", [tuple(q) for q in r.x.reshape(-1, 3).round(3).tolist()])


for s in ("L", "R", "LR"): solve(s)
