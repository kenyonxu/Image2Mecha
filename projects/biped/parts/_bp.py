"""biped の部品で共通に使う、原画の px で形を書く窓口。
面(平面)を 1 つ決めると、原画の輪郭の px がそのまま部品の輪郭になる(tools/lens.py の逆投影)。中心の部品は、左右両方の px を渡すと、平均した左右対称の形になる。
平面は ("x", .72) か (法線, 通る点)。長さは部品座標の m。丸い物の半径だけは実寸の m(幅・奥行き・高さの倍率が違っても真円になるように割り戻す)。"""
from forge import *
from drape import *
from hardware import *
import rig
from angle import ccw, level
from comp import scale, true
from lens import Lens
# 光線の向き: 前から / 後ろから / 左の外から
FW, BK, LX = (0, 1, 0), (0, -1, 0), (-1, 0, 0)
A_ = np.array


class Shot:
    def __init__(s, P, joint, part=None):
        s.P, s.V, s.k = P, Lens(rig, joint, part), scale(rig, joint.split("_")[0])

    def plane(s, pl):
        """平面の (カメラを向いた法線, 通る点)。"""
        i = "xyz".index(pl[0]) if isinstance(pl[0], str) else None
        n, c = (np.eye(3)[i], np.eye(3)[i] * pl[1]) if i is not None else (unit(pl[0]), A_(pl[1], float))
        return (n if n @ s.V((627, 627))[1] < 0 else -n), c

    def frame(s, pl):
        """平面の座標系(z=外向き, x=水平, y=上)。"""
        return level(*s.plane(pl))

    def on(s, pl, *px):
        n, c = s.plane(pl)
        return s.V.on(n, c, *px)

    def two(s, pl, *rows):
        """[(+x 側の px, -x 側の px)] → 左右を平均した +x 側の点。"""
        return (s.on(pl, *[a for a, _ in rows]) + s.on(pl, *[b for _, b in rows]) * (-1, 1, 1)) / 2

    def twin(s, *rows): return A_([s.V.twin(a, b)[0] for a, b in rows])

    def deep(s, *rows):
        """[(左の px, 右の px)] → 左の視線の上の点。左の見え方はそのままで、奥行きだけを右の絵で決める。"""
        return A_([s.V.deep(a, b)[0] for a, b in rows])

    # ---- 塊
    def add(s, q, m="cream", c=.012, r=.005, cuts=()):
        for n, p in cuts: q = q.cut(n, p)
        return s.P.add(q.geo(c=c, r=r), m)

    def block(s, pl, px, t, m="cream", c=.012, r=.005, front=0.0, cuts=()):
        """原画の輪郭を平面 pl に写し、奥へ t の厚みを付けた塊。front=手前へ出す量。"""
        return s.add(s.V.block(s.plane(pl), px, t, front), m, c, r, cuts)

    def tint(s, g, n, m, p=None, deg=8):
        """塊 g の、向き n の平らな面だけ色を m に変える(p=その面の上の点)。deg=50 なら、その面を囲む 45° の面取りも。"""
        return s.P.tint(g, n, m, p, deg)

    def hull(s, pts, m="cream", c=.012, r=.005, cuts=(), flat=.007):
        return s.add(Billet.hull(pts, flat), m, c, r, cuts)

    # ---- 板
    def plate(s, pl, px, t=.04, m="cream", c=.012, r=.005, f=.010, grow=0.0, up=0.0, holes=(), warp=None, hole_r=.004):
        """平面 pl の上の板(px か、平面上の 3D の点)。grow=輪郭を外へ広げる量(px が面取りの内側の線のとき)。holes=板の座標の輪郭。返り値=(形, 座標系)。"""
        M = s.frame(pl)
        X = A_(px, float)
        X = s.on(pl, *px) if X.shape[1] == 2 else X
        Q = (X - M[:3, 3]) @ M[:3, :2]
        Q = inset(ccw(Q), -grow) if grow else Q
        g = skin([(*q, f) for q in Q], t=t, c=c, r=r, holes=holes, hole_r=hole_r)
        return s.P.add(g.warp(warp) if warp else g, m, off(M, up)), M

    def saddle(s, pl, k, *px):
        """平面 pl を対角にねじった面(高さ = k × 横 × 縦。原点は pl の通る点)の上の、px の位置。上と下で外向きの角度が違う面に使う。"""
        M = s.frame(pl)
        X = []
        for p in px:
            o, d = s.V(p)
            a, b = (o - M[:3, 3]) @ M[:3, :3], d @ M[:3, :3]
            h = -a[2] / b[2]
            for _ in range(12):
                q = a + b * h
                h += (k * q[0] * q[1] - q[2]) / b[2]
            X.append(o + d * h)
        return A_(X)

    def twist(s, pl, k, px, t=.05, m="cream", c=.012, r=.005, f=.010):
        """ねじった面 saddle の上の、原画の左の輪郭どおりの板。"""
        M = s.frame(pl)
        Q = (s.saddle(pl, k, *px) - M[:3, 3]) @ M[:3, :2]
        return s.P.add(skin([(*q, f) for q in ccw(Q)], t=t, c=c,
                r=r).warp(lambda W: np.c_[W[:, :2], W[:, 2] + k * W[:, 0] * W[:, 1]]), m, M)

    def bend(s, B, px, t=.05, m="cream", c=.012, r=.005, f=.010, up=0.0, holes=(), grow=0.0):
        """曲げ板 B(forge.Bend)の上の、原画の輪郭どおりの板。原画に写っていない側の点は ("s", 曲げに沿った長さ, 高さ) で書く。holes=px の輪郭。返り値=形。"""
        Q = B.uv(s.V, *px)
        Q = inset(ccw(Q), -grow) if grow else Q
        return s.P.add(B.panel([(*q, f) for q in Q], t=t, c=c, r=r, up=up, holes=[[(*q, f) for q in B.uv(s.V, *h)] for h in holes]), m)

    def shell(s, fn, M, px, t=.045, m="cream", c=.010, r=.004, f=.012, up=0.0, h=.03, holes=()):
        """曲がった殻 fn(forge.hood, forge.Cup など)の上の板。輪郭は型紙の座標 [(u, v[, 角丸])]。長い辺は h ごとに刻まれて、曲面に沿う。"""
        g = skin([(*q, f)[:3] for q in px], t=t, c=c, r=r, h=h, holes=holes, lines=getattr(fn, "folds", ()),
            edges=getattr(fn, "edges", ())).at(np.array(Matrix.Translation((0, 0, up)))).warp(fn)
        g.W = hollow(g)
        return s.P.add(g, m, M)

    def rule(s, fn, M, uv, w=.005, m="ink", up=.0008, step=.012):
        """曲がった面 fn の上に、型紙の折れ線 [(u, v)] どおりの細い線を引く。"""
        A = A_(uv, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        k = int(d[-1] / step) + 2
        X = np.stack([np.interp(np.linspace(0, d[-1], k), d, A[:, i]) for i in (0, 1)], 1)
        t = unit(np.gradient(X, axis=0))
        n = np.c_[-t[:, 1], t[:, 0]] * w / 2
        return s.P.add(Geo(np.c_[np.r_[X + n, X - n], np.full(2 * k, up)], [(i, k + i, k + i + 1, i + 1) for i in range(k - 1)],
                np.tile((0., 0, 1), (2 * k, 1))).warp(fn), m, M)

    # ---- 丸い物
    def g(s, d):
        """軸 d の回転体の、断面の倍率。"""
        z = s.k * unit(d)
        return math.sqrt(np.prod(s.k) / np.linalg.norm(z))

    def turn(s, p, d, prof, m="steel_d", n=48):
        """点 p から向き d へ伸びる回転体。prof=[(軸方向 m, 半径 実寸 m, 丸め m)]。"""
        g = s.g(d)
        return s.P.add(turned([(a, b / g, *(f or [.004])) for a, b, *f in prof], n), m, true(s.k, aim(unit(d), p)))

    def rod(s, a, b, r, m="gun", n=20, f=.004):
        a, b = A_(a, float), A_(b, float)
        L = float(np.linalg.norm(b - a))
        return s.turn(a, b - a, [(0, 0), (0, r, f), (L, r, f), (L, 0)], m, n)

    # ---- 細部(原画の px)
    def lines(s, *L, w=.007, only=None, mat="ink"):
        for l in L: s.P.groove(l, s.V, w=w, mat=mat, only=only)

    def dots(s, px, r=.012, only=None): s.P.bolts(px, s.V, r, only=only)

    def mark(s, q, m="white", only=None, step=.02): s.P.decal(q, s.V, m, step=step, only=only)


def mirror(X):
    """+x 側の点の列(上の中央から下の中央へ)に、-x 側をつないだ左右対称の輪郭。"""
    X = A_(X, float)
    return np.r_[X, (X * (-1, 1, 1))[::-1]]
