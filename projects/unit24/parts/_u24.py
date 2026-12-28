"""unit24 の部品で共通に使うもの: 色の見分け方と、よく使う形。"""
from blocks import AXL, BAK, DN, FWD, IN, OUT, UP, Box, metric
from forge import *
from drape import *
from hardware import *
import rig
from comp import scale, true
from lens import Lens
from pattern import Pattern
ACC = nearest({None: [(150, 148, 151), (120, 118, 122), (98, 96, 100), (84, 82, 84), (72, 70, 69), (60, 58, 58), (45, 44, 44),
            (34, 33, 33)], "steel": [(170, 160, 152), (194, 185, 178)], "white": [(214, 208, 204), (235, 232, 230)],
        "yellow": [(170, 145, 90), (125, 108, 72)], "beige": [(205, 188, 165), (222, 206, 184)]})


def ring_mark(P, p, d, r, w=.006, up=.0014, mat="white", n=40):
    """面に塗った輪。p=中心へ向かう点, d=面へ向かう向き。"""
    q, m = P.ray(p, d)
    M = np.array(aim(m, q + m * up))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    X = np.concatenate([np.c_[np.cos(t) * a, np.sin(t) * a, np.zeros(n)] for a in (r - w / 2, r + w / 2)])
    P.add(Geo(X, [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], np.tile((0., 0, 1), (2 * n, 1))), mat, M)
