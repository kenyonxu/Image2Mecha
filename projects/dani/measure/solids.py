"""写真の輪郭から、球の中心と太さを解き、上体(頭と円盤)の点を、前下がりに傾けた座標で書き出す。  python projects/dani/measure/solids.py"""
import math, pathlib, sys
import numpy as np
from scipy.optimize import least_squares
H = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(H.parents[1] / "tools"), str(H)]
import say
from photos import Photos
from rig import TILT
V = Photos(H)
Q = dict(ball1=(dict(quater=[(874, 633), (887, 673.6), (884, 714), (872, 740)], side=[(756, 801), (732, 825), (721.6, 861.5), (729, 904),
                (741, 928)]), (0, 1.7), .4), ball2=(dict(quater=[(963, 521)], side=[(592, 774), (623, 777), (663, 769), (692, 755)]),
        (1.1, 2.7), .55))
C = {}
for n, (out, c, r) in Q.items():
    R = [V.lens(p)(q) for p, L in out.items() for q in L]
    o, d = np.array([a for a, _ in R]), np.array([b for _, b in R])
    e = lambda v: np.linalg.norm(np.cross(np.r_[0, v[:2]] - o, d), axis=1) - v[2]
    s = least_squares(lambda v: np.r_[e(v) / .01, (v - np.r_[c, r]) * .1], np.r_[c, r], loss="soft_l1")
    C[n] = s.x
    print(f"{n}: 中心 y {s.x[0]:.3f} z {s.x[1]:.3f}  半径 {s.x[2]:.3f}  残り {np.abs(e(s.x)).max() * 1000:.0f}mm")
t = math.radians(TILT)
o = C["ball2"][:2]
print("上体の座標(原点 = 球 2 の中心。後ろ +y, 上 +z)")
for n, p in list(V.X.items()) + [(k, np.r_[0, v[:2]]) for k, v in C.items()]:
    if n[:3] in ("toe", "piv", "sla") or n.endswith("_R"): continue
    y, z = p[1] - o[0], p[2] - o[1]
    print(f"  {n:10} {p[0]:6.3f} {y * math.cos(t) + z * math.sin(t):7.3f} {z * math.cos(t) - y * math.sin(t):7.3f}")
