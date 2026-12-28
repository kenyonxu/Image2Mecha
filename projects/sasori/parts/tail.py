"""尾: 黒い球が 3 つ続き、くら形の装甲が 2 枚。原点は球の中心。(前後, 上下) の寸法は、球の中心からの値。"""
from _sa import *
# 装甲の角 (x, y, z): 前の縁 = 中心・折れ目・下、後ろの縁 = 同じ順。環 2 の実測。環 1 は同じ形を 10.3° 前へ倒した物(残り 3cm)
FRONT = ((0, -.601, .432), (.54, -.535, .247), (.62, -.105, -.070))
BACK = ((0, -.146, .741), (.54, -.085, .617), (.64, .135, .197))


def edge(T, n=14):
    """中心から折れ目まではゆるい弧、折れ目の先はまっすぐ。"""
    a, b, c = (np.array(q, float) for q in T)
    A = []
    for t in np.linspace(0, 1, n):
        A.append(np.r_[b[0] * t, a[1:] + (b - a)[1:] * t ** 2.2])
    B = [b + (c - b) * t for t in np.linspace(0, 1, n)]
    k = .10  # 折れ目の角の丸み
    m = [A[-2] * (1 - q) + b * q for q in (.5, .85)] + [b * (1 - q) + B[1] * q for q in (.15, .5)]
    H = np.array(A[:-1] + m + B[1:])
    return np.r_[(H * (-1, 1, 1))[:0:-1], H]


def saddle(P):
    F, B = edge(FRONT), edge(BACK)
    G = np.stack([F * (1 - t) + B * t for t in np.r_[0, .04, np.linspace(.12, .88, 8), .96, 1]])
    P.add(plate(G, .055, up=lambda G: G, soft=8), "cream")
    with P.pair():  # 垂れ板: 装甲の下の縁に蝶番で付く
        f, b = np.array(FRONT[2]), np.array(BACK[2])
        q = lambda t: f + (b - f) * t
        d, e = np.array((.70, .425, -.330)), np.array((.715, .345, -.460))
        a0, a1 = q(.20) + (.004, -.02, .03), q(.80) + (.004, -.02, .03)
        n = unit(np.cross(a1 - a0, e - a0))
        n = n if n[0] > 0 else -n
        x = unit(a1 - a0)
        M = np.array(basis(x, n, a0))
        L = lambda p: ((np.asarray(p) - a0) @ M[:3, 0], (np.asarray(p) - a0) @ M[:3, 1])
        P.add(skin([(*L(p), .012) for p in ((a0, a1, d, e)
                    if np.linalg.det(np.array((np.subtract(L(a1), L(a0)), np.subtract(L(d), L(a0))))) > 0 else (e, d, a1, a0))], t=.05,
            c=.008, r=.005), "cream", off(M, .012))
        rod(P, q(.14) - (.028, 0, 0), q(.86) - (.028, 0, 0), .028, "ball")


def orb(P, r=.549):
    P.add(ball(r, n=80), "ball")


def link1(P):
    orb(P)
    d = unit((0, .702, .265))
    lathe(P, [(-.012, .54), (-.012, .553, .002), (.012, .553, .002), (.012, .54)], "ball", (0, 0, 0), d, 80)
    k = len(P.items)
    saddle(P)
    for g, _ in P.items[k:]: g.at(Matrix.Rotation(math.radians(-10.3), 4, "X"))


def link2(P):
    orb(P)
    lathe(P, [(-.012, .54), (-.012, .553, .002), (.012, .553, .002), (.012, .54)], "ball", (0, 0, 0), unit((0, .625, .647)), 80)
    saddle(P)
