"""unit44 の部品で共通に使うもの: 色の見分け方と、よく使う形。unit24 の _u24.py と同じ書き方。"""
import contextlib
import blocks
from angle import ccw
from blocks import AXL, BAK, FWD, IN, OUT, UP, metric
from forge import *
from drape import *
from hardware import *
import rig
from comp import moved, scale
from lens import Lens
from pattern import Pattern
NOLINE.update({"cyan", "blue", "amber", "ember", "red", "yellow"})  # 灯と印には輪郭線を付けない
ACC = nearest({None: [(225, 204, 184), (205, 182, 160), (184, 158, 138), (150, 124, 102), (128, 106, 85), (100, 80, 64)],
        "iron": [(122, 117, 124), (104, 100, 106), (88, 85, 88)], "iron_d": [(66, 63, 66), (48, 45, 47), (32, 30, 31)],
        "white": [(240, 234, 230)]})


def big(V, x0, y0, x1, y1, lo=160):
    """型紙の、範囲の中の主要な板(広さ lo px² 以上)だけ。"""
    return [p for p in V.within(x0, y0, x1, y1) if p.area >= lo]


def Box(P, S, mat="sand"): return blocks.Box(P, S, mat)


@contextlib.contextmanager
def alone(P, M=None):
    """この中で足した物だけを、ボルト・溝・印の光線の当たり先にする(別の部位に当たって浮くのを防ぐ)。終わりに行列 M で動かす。"""
    k = len(P.items)
    old = P.__dict__.get("ray")
    P.ray = lambda o, d, only=None: Part.ray(P, o, d, only or [g for g, _ in P.items[k:]])
    try:
        with P.moved(np.eye(4) if M is None else M): yield
    finally:
        P.__dict__.pop("ray", None)
        if old: P.ray = old


def real(j):
    """関節 j の部品を実寸(m)で書くための換算。幅・奥行き・高さの倍率が違う部位でも、円や手がつぶれない。metric と組で使う。"""
    k, *c = rig.SHEETS[j]
    return Sheet(tuple(k * scale(rig, j)), *c)


def mlens(j):
    """metric の中で使う、原画の Lens。"""
    V = Lens(rig, j)
    V.seat(V.B @ np.diag((*(1 / scale(rig, j.split("_")[0])), 1.0)))
    return V


class Flat(Lens):
    """四面図を真っすぐ見る Lens。点は図の px(front は (x, z)、side と inner は (奥行き, z))。plate / groove / bolts / decal を、図の px のまま左右両方に付けるときに使う。"""
    def __init__(s, S, view="front"):
        s.S, s.v, s.mpp = S, view, float(np.sqrt(S.kx * S.kz) if view == "front" else np.sqrt(S.ky * S.kz))
    def __call__(s, p):
        a, b = float(p[0]), float(p[1])
        S = s.S
        return (np.array((S.X(a), -3.0, S.Z(b))), np.array((0., 1, 0))) if s.v == "front" else (np.array((3.0, S.Y(a), S.Z(b))),
            np.array((-1., 0, 0))) if s.v == "side" else (np.array((-3.0, S.Y(a), S.Z(b))),
            np.array((1., 0, 0))) if s.v == "inner" else (np.array((S.X(a), 3.0, S.Z(b))), np.array((0., -1, 0)))


class Low(Lens):
    """原画の px を d だけ下へずらして写す Lens。左右の絵の食い違いの中間に置いた部品へ、片側の絵の線を合わせて描くときに使う。"""
    def __init__(s, V, d):
        s.__dict__.update(V.__dict__)
        s.V, s.d = V, d
    def __call__(s, p): return s.V((p[0], p[1] + s.d))


def recess(P, V, pts, frame="gun", only=None, w=.010, up=.004):
    """原画(か図)の輪郭どおりの、枠の付いた黒い穴。"""
    g, M = V.plate(P, pts, frame, up=up, c=.002, r=.001, f=.004, only=only)
    if g is None: return None, None
    M, Q = V.flat(P, pts, only) if only else (M, np.array([(V.on(M[:3, 2], M[:3, 3], p)[0] - M[:3, 3]) @ M[:3, :2] for p in pts]))
    q = inset(np.array(Q), w)
    P.add(skin([(*a, .003) for a in q], t=.01, c=0, r=.0008), "ink", off(M, up + .0012))
    return M, q


def offsets(chain):
    """関節の鎖の、先頭から見た位置を図の倍率で返す(部品を 1 つの図に並べて見るとき用)。"""
    J = {n: (p, np.array(o, float)) for n, p, o in rig.joints()}
    b = scale(rig, chain[0].split("_")[0])
    return [sum((J[n][1] for n in chain[1:i + 1]), np.zeros(3)) / b for i in range(len(chain))]


def tag(P, V, pts, mat, up=.004, c=.001, t=.012, only=None):
    """原画(か図)の px の輪郭どおりの、ごく小さい板・灯・印。V.plate は角の丸めが一定なので、2cm より小さい物はこちらで作る。"""
    from drape import chip
    try: M, Q = V.flat(P, pts, only)
    except Miss as e:
        MISSES.append(f"tag: {e}")
        print("MISS", MISSES[-1])
        return None
    return P.add(chip(ccw(Q), t + up, c), mat, off(M, up))


def along(P, V, y, pts, t, mat, c=.010):
    """原画の輪郭 pts の塊を、奥行き y(m)の所から視線に沿って t(m)延ばして置く。V.block を y の面で使うと、斜めから見たとき奥へ延びたぶん輪郭がずれるので、奥の小物はこちら。"""
    q = np.mean(pts, 0)
    d = V(q)[1]
    return P.add(V.block((d, V.on("y", y, q)[0]), pts, t).geo(c=c), mat)


def tidy(g):
    """角までの距離 D が、広い面のどの頂点でも 0 のまま(内側に頂点がない)だと、面の全体が「角」として塗装はげ・明るい縁の扱いになる。そういう面の頂点は、面の中とみなす。"""
    for f in g.F:
        i = list(f)
        X = g.V[i]
        if len(i) < 3 or g.D[i].max() > .004: continue
        e = np.linalg.norm(np.roll(X, -1, 0) - X, axis=1)
        a = np.linalg.norm(sum(np.cross(X[k] - X[0], X[k + 1] - X[0]) for k in range(1, len(i) - 1))) / 2
        if a / max(e.max(), 1e-9) > .024: g.D[i] = .012
    return g


if not hasattr(Billet, "_raw"):  # forge の geo() の出口に tidy を挟む(この機体の中だけ)
    Billet._raw, Solid._raw = Billet.geo, Solid.geo
    Billet.geo = lambda s, *a, **k: tidy(s._raw(*a, **k))
    Solid.geo = lambda s, *a, **k: tidy(s._raw(*a, **k))
