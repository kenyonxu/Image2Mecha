"""写真の px の視線を、わかっている平面へ落として寸法を読む。import して使う:
  up("quater", px, "z", .46)    上体の座標(原点 = 球 2 の中心、TILT だけ前下がり)で、その軸の値が .46 の面との交点
  wd("side", px, "x", -.7)      世界の座標で同じこと
  grid(図の左上, 倍率)(px…)      拡大図の位置 → 写真の px"""
import pathlib, sys
import numpy as np
H = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(H.parents[1] / "tools"), str(H)]
import say
from angle import eul
from photos import Photos
from rig import TILT
V = Photos(H)
B2 = np.array((0, 1.103, 2.689))
R = eul((TILT, 0, 0))  # 上体の座標 → 世界
AX = dict(x=0, y=1, z=2)


def wd(photo, px, ax, v):
    out = []
    for p in np.atleast_2d(px):
        o, d = V.lens(photo)(p)
        i = AX[ax]
        out.append(o + d * ((v - o[i]) / d[i]))
    return np.array(out).round(3)


def up(photo, px, ax, v):
    out = []
    for p in np.atleast_2d(px):
        o, d = V.lens(photo)(p)
        o, d, i = (o - B2) @ R, d @ R, AX[ax]
        out.append(o + d * ((v - o[i]) / d[i]))
    return np.array(out).round(3)


def grid(x0, y0, k): return lambda *p: [(x0 + x / k, y0 + y / k) for x, y in p]


def circle(P):
    P = np.array(P)
    s = np.linalg.lstsq(np.c_[2 * P, np.ones(len(P))], (P ** 2).sum(1), rcond=None)[0]
    r = np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)
    return f"中心 {s[:2].round(3).tolist()} 半径 {r:.3f} 残り {np.abs(np.linalg.norm(P - s[:2], axis=1) - r).max():.3f}"
