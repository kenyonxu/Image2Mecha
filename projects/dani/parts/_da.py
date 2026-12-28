"""dani の部品の共通の道具。曲面の道具は tools/surf.py。"""
from surf import *
import rig
X = np.array((1., 0, 0))


def box(P, a, b, c, d, e, f, mat, ch=.008):
    return P.add(Billet.box(a, b, c, d, e, f).geo(c=ch, r=ch * .6), mat)


def hull(P, V, mat, ch=.008):
    return P.add(Billet.hull([tuple(v) for v in V]).geo(c=ch, r=ch * .6), mat)


def mush(P, o, d, r, mat="dark", h=.02, slot=0.0):
    """丸頭のボルト。まわりに暗い座ぐりの輪。slot = マイナスの溝の長さ。"""
    lathe(P, [(-.03, 0), (-.03, r * 1.22), (.0015, r * 1.22, .001), (.0015, 0)], "hole", o, d, 28)
    lathe(P, [(-.03, 0), (-.03, r, .002), (h * .45, r, h * .3), (h, r * .5, .002), (h, 0)], mat, o, d, 28)
    if slot:
        M = np.array(aim(d, o))
        P.add(Billet.box(-slot, slot, -r * .11, r * .11, h * .8, h * 1.12).geo(r=.001), "hole", M)


def ovals(st, n=48, p=2.3):
    """断面 [(中心, 横の向き, 縦の向き, 横幅, 上, 下)] の輪。上下で高さの違う超楕円。p が大きいほど四角い。"""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    f = lambda v: np.sign(v) * np.abs(v) ** (2 / p)
    return [np.asarray(o) + np.outer(f(c) * w, x) + np.outer(np.where(s > 0, f(s) * u, f(s) * d), z) for o, x, z, w, u, d in st]


def smooth(T, n):
    """寸法表 T(1 列目 = 軸の位置)を、なめらかに n 段へ。"""
    T = np.array(T, float)
    t = np.linspace(T[0, 0], T[-1, 0], n)
    return np.c_[t, curve(T[:, 0], T[:, 1:])(t)]
