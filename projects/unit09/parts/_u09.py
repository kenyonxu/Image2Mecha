"""unit09 の部品で共通に使うもの。
白い装甲は「芯の立体」と「板」の 2 段で作る: 芯(暗い色)を凸の塊で書き、図の分割線で切り分けた板を、芯より lift だけ外へふくらませた同じ塊から切り出す。
板どうしのすき間から芯が見えるので、原画の細い黒い分割線がそのまま形になる。折れ目をまたぐ板も、芯と同じ面で折れる。"""
from forge import *
from drape import *
from hardware import *
import rig
from angle import ccw
from blocks import AXL
from comp import moved
from lens import Lens
NOR = dict(front=(0, -1, 0), side=(1, 0, 0), inner=(-1, 0, 0), back=(0, 1, 0), top=(0, 0, 1))


if not hasattr(Billet, "_raw"):
    Billet._raw, Solid._raw = Billet.geo, Solid.geo
    Billet.geo = lambda s, *a, **k: crisp(Billet._raw(s, *a, **k))
    Solid.geo = lambda s, *a, **k: crisp(Solid._raw(s, *a, **k))


def grow(q, d):
    """凸の塊を、全部の面で d だけ外へふくらませる。"""
    return Billet([(n, e + d) for n, e in q.P])


def solid(q):
    """凸の塊 → すき間のない(多様体の)立体。面ごとに計算した頂点のわずかな食い違いを、凸包を取り直して消す。"""
    return q if isinstance(q, Solid) else Solid.wrap(np.concatenate(q.faces()))


def pack(pts, tol=9.0):
    """点の集まりを包む凸の塊。向きの差が tol° より小さい面どうしは 1 枚の平面にまとめる(細かい三角の折れ目をなくし、板金らしい広い面にする)。"""
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in np.asarray(pts, float)]
    bmesh.ops.convex_hull(bm, input=vs)
    bm.normal_update()
    F = sorted(((f.calc_area(), np.array(f.normal), np.array(f.calc_center_median())) for f in bm.faces if f.calc_area() > 1e-9),
        key=lambda t: -t[0])
    bm.free()
    C = []
    for a, n, c in F:
        g = max(C, key=lambda g: unit(g[0]) @ n, default=None)
        if g is None or unit(g[0]) @ n < math.cos(math.radians(tol)): C.append([a * n, [(a, c)]])
        else:
            g[0] = g[0] + a * n
            g[1].append((a, c))
    while len(C) > 4:  # まとめた後でも近すぎる組があれば、近い順にまとめる
        N = np.array([unit(g[0]) for g in C])
        D = N @ N.T - 2 * np.eye(len(C))
        i, j = np.unravel_index(D.argmax(), D.shape)
        if D[i, j] < math.cos(math.radians(tol)): break
        C[i] = [C[i][0] + C[j][0], C[i][1] + C[j][1]]
        del C[j]
    return Billet([(unit(n), sum(a * (c @ unit(n)) for a, c in m) / sum(a for a, _ in m)) for n, m in C])


def strap(path, side, w, t, c=.004, step=.012):
    """曲がった帯板。path=中心線の点(m, なめらかにつなぐ), side=各点での幅の向き(1 つなら共通), w=幅(1 つか各点), t=厚み。角は c で落とす。"""
    X = spline(path, step)
    n = len(X)
    u = np.linspace(0, 1, len(path))
    v = np.linspace(0, 1, n)
    T = unit(np.gradient(X, axis=0))
    S = np.atleast_2d(np.asarray(side, float))
    S = np.stack([np.interp(v, np.linspace(0, 1, len(S)), S[:, i]) for i in range(3)], 1) if len(S) > 1 else np.repeat(S, n, 0)
    S = unit(S - T * (S * T).sum(1, keepdims=True))
    N = np.cross(T, S)
    W = np.interp(v, u, np.broadcast_to(w, len(path))) / 2
    h = t / 2
    V = []
    for i in range(n):
        V += [X[i] + S[i] * a + N[i] * b for a, b in ((W[i] - c, h), (W[i], h - c), (W[i], c - h), (W[i] - c, -h), (c - W[i], -h),
                (-W[i], c - h), (-W[i], h - c), (c - W[i], h))]
    F = [(8 * i + j, 8 * i + (j + 1) % 8, 8 * i + 8 + (j + 1) % 8, 8 * i + 8 + j) for i in range(n - 1)
        for j in range(8)] + [tuple(range(8))[::-1], tuple(range(8 * n - 8, 8 * n))]
    g = Geo(V, F)
    a = g.V[list(F[0])]
    if np.cross(a[1] - a[0], a[2] - a[0]) @ (a.mean(0) - X[0]) < 0: g = Geo(V, [f[::-1] for f in F])
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in g.V]
    [bm.faces.new([vs[i] for i in f]) for f in g.F]
    bm.normal_update()
    bmesh.ops.split_edges(bm, edges=[e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .35])
    bm.verts.index_update()
    g = Geo([v.co for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    return g


def along(P, L, a, b, only=None):
    """原画の px a→b の線を面に落とし、その線を縦(y)にした座標系と、線の長さ m を返す。斜めの灯などを置く。"""
    (X, n), (Y, m) = (P.ray(tuple(map(float, q)), L, only) for q in (a, b))
    n = unit(n + m)
    y = Y - X
    y = y - n * (y @ n)
    h = float(np.linalg.norm(y))
    y = y / h
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(y, n), y, n, (X + Y) / 2
    return M, h


def drum(p, axis, r, lo, hi, n=20):
    """丸い棒の立体(くり抜き用)。"""
    t = np.arange(n) * 2 * math.pi / n
    return Billet.prism([(r * math.cos(a), r * math.sin(a)) for a in t], lo, hi, np.array(aim(unit(axis), p)))


class Box:
    """部品 1 つを図の px で書く窓口。S=図の換算(Sheet), P=部品, back=背面図の (中心 x, 正面図との高さの差), top=上面図の (中心 x, 原点の y, 奥行きの倍率)。"""
    def __init__(s, P, S, back=None, top=None):
        s.P, s.S, s.bk, s.tp = P, S, back, top
    # ---- 図の px → 部品座標
    def at(s, view, q, d=4.0):
        """視点 view の px → その視点の手前 d m の点。"""
        S = s.S
        x, z = q[:2]
        if view == "front": return np.array((S.X(x), -d, S.Z(z)))
        if view in ("side", "inner"): return np.array((d if view == "side" else -d, S.Y(x), S.Z(z)))
        if view == "back": return np.array((-(x - s.bk[0]) * S.kx, d, S.Z(z - s.bk[1])))
        return np.array(((x - s.tp[0]) * S.kx, (s.tp[1] - z) * S.ky / s.tp[2], d))
    def far(s, view, pts): return [s.at(view, q) for q in pts]
    def face(s, view, poly, lo=-4.0, hi=4.0, gap=0.0):
        """視点 view の輪郭を、奥行き lo..hi(その視点の外向きが +, m)に押し出した立体。gap=輪郭を内へ寄せる量。"""
        n = np.array(NOR[view], float)
        r = np.array(dict(front=(1, 0, 0), side=(0, 1, 0), inner=(0, 1, 0), back=(-1, 0, 0), top=(1, 0, 0))[view], float)
        M = basis(r, n)
        A = [np.linalg.inv(M) @ np.r_[s.at(view, q, 0), 1] for q in poly]
        L = ccw(np.array([a[:2] for a in A]))
        return Solid.extrude(inset(L, gap) if gap else L, lo, hi, M)
    # ---- 塊
    def add(s, q, m="slate", c=.010, r=.004): return s.P.add(q.geo(c=c, r=r), m)
    def hull(s, pts, x=None, tol=9.0):
        """[(中心からの幅, 側面 y, 図の z)] を左右対称に包む凸の塊。x=中心線の px(省略時は原点)。"""
        x = s.S.cx if x is None else x
        return pack([s.S.p(x + g * a, y, z) for a, y, z in pts for g in ((1, -1) if a else (1,))], tol)
    def lump(s, pts, tol=9.0):
        """[(正面 x, 側面 y, 図の z)] を包む凸の塊(片側だけの物)。"""
        return pack([s.S.p(*q) for q in pts], tol)
    def one(s, pts, tol=9.0):
        """[(中心からの幅, 側面 y, 図の z)] を包む凸の塊(片側だけの物)。"""
        return s.lump([(s.S.cx + w, y, z) for w, y, z in pts], tol)
    def slab(s, poly, x0, x1): return slab(s.S, poly, x0, x1)
    def box(s, *a): return s.S.box(*a)
    # ---- 装甲
    def armor(s, q, plates, view="side", depth=.014, gap=.0075, core="core", c=.007, r=.003, sub=(), lo=-4.0, hi=4.0, mat="shell"):
        """外の面が q(凸の塊)になる装甲。depth だけ奥の芯(暗い色)の上に、視点 view の輪郭の列 plates で切り分けた板を並べる。
        plates の要素は 輪郭 か (輪郭, dict(lift=板だけの出っぱり, mat=, sub=, view=, lo=, hi=))。sub=削る立体の列。返り値=板の形。"""
        out = []
        if core: s.P.add(grow(q, -depth).geo(c=0, r=.003), core)
        for p in plates:
            o = {}
            if len(p) == 2 and isinstance(p[1], dict): p, o = p
            v = o.get("view", view)
            g = solid(grow(q, o.get("lift", 0))) & s.face(v, p, o.get("lo", lo), o.get("hi", hi), o.get("gap", gap) / 2)
            for u in (*sub, *o.get("sub", ())): g = g - solid(u)
            out.append(s.P.add(g.geo(c=o.get("c", c), r=r), o.get("mat", mat)))
        return out
    # ---- 丸い物
    def axle(s, x, y, z, prof, m="steel", side=1, n=40):
        """左右の軸に立つ円盤。(x, y, z)=根元の px, prof=[(軸方向 px, 半径 px, 丸め px)]。side=-1 なら内側へ向かう。"""
        k = s.S.ky
        return s.P.add(turned([(a * k, b * k, (f[0] if f else 1) * k) for a, b, *f in prof], n), m, AXL(s.S.p(x, y, z), side))
    def wheel(s, x, y, z, r, w, side=1, mats=("steel_d", "steel", "gun"), n=44):
        """原画の関節の円盤: 太い縁・真ちゅうの細い輪・段の付いた皿・中心の軸。x=根元の px, r=半径 px, w=厚み px。"""
        a = s.axle
        a(x, y, z, [(0, 0), (0, r, 1), (w * .62, r, 1.2), (w * .72, r * .90, .8), (w * .72, 0)], mats[0], side, n)
        a(x, y, z, [(w * .70, r * .885, .2), (w * .76, r * .885, .3), (w * .76, r * .83, .2), (w * .70, 0)], "brass", side, n)
        a(x, y, z, [(w * .70, 0), (w * .70, r * .82, .4), (w * .92, r * .74, 1), (w * .92, r * .52, .6), (w * .78, r * .47, .5),
                (w * .78, 0)], mats[1], side, n)
        a(x, y, z, [(w * .76, 0), (w * .76, r * .40, .4), (w, r * .34, .8), (w, r * .13, .3), (w * .9, r * .11, 0), (w * .9, 0)],
            mats[2], side, n)
    def rod(s, a, b, r, m="gun", n=20, f=.12):
        """px の 2 点(x, y, z)を結ぶ丸棒。r は px。"""
        a, b = s.S.p(*a), s.S.p(*b)
        d = b - a
        L = float(np.linalg.norm(d))
        q = r * s.S.ky
        return s.P.add(turned([(0, 0), (0, q, f * q), (L, q, f * q), (L, 0)], n), m, aim(d / L, a))
    # ---- 細部(面に光線を飛ばして載せる)。view は図の視点の名前か、Lens(点を原画の px として読む)
    def _at(s, view, pts):
        return ([tuple(map(float, q)) for q in pts], view) if callable(view) else (s.far(view, pts), -np.array(NOR[view], float))
    def seam(s, view, *lines, w=.0065, only=None, mat="ink", step=.02, up=.0009):
        """折れ線を面に落とした細い溝。面から外れる所・段で飛ぶ所では切る。"""
        st = step / getattr(view, "mpp", 1.0)
        for l in lines:
            Q, d = s._at(view, l)
            R, run = [], []
            for p in pace(Q, st):
                e = d(p)[1] if callable(d) else d
                try: h = s.P.ray(p, d, only)
                except Miss: h = None
                if h is None or -(h[1] @ e) < .12 or (run and np.linalg.norm(h[0] - run[-1][0]) > .05):
                    R.append(run)
                    run = []
                if h is not None and -(h[1] @ e) >= .12: run.append(h)
            for r in R + [run]:
                if len(r) < 3: continue
                s.P.add(ribbon([h[0] for h in r], [h[1] for h in r], w, up), mat)
    def dots(s, view, pts, r=.010, only=None):
        Q, d = s._at(view, pts)
        s.P.bolts(Q, d, r, only=only)
    def mark(s, view, quad, mat="mark", only=None, step=.02):
        Q, d = s._at(view, quad)
        s.P.decal(Q, d, mat, only=only, step=step)
    def slits(s, view, *ps, mat="ink", only=None):
        """原画の黒い小さな切れ込み。(中心 x, 中心 y, 長さ, 太さ, 傾き°[画面で右から時計回り])"""
        for x, y, l, w, a in ps:
            a = math.radians(a)
            u, v = np.array((math.cos(a), math.sin(a))) * l / 2, np.array((-math.sin(a), math.cos(a))) * w / 2
            c = np.array((x, y), float)
            s.mark(view, [c - u - v, c + u - v, c + u + v, c - u + v], mat, only, .012)
    def text(s, view, t, p, h, mat="mark", up=(0, 0, 1), only=None, squeeze=1.0, font="bahnschrift.ttf"):
        Q, d = ([tuple(map(float, p))], view) if callable(view) else ([s.at(view, p, 3.0)], -np.array(NOR[view], float))
        s.P.text(t, Q[0], d, h, up, mat, font, only=only, squeeze=squeeze)
    def spot(s, view, p, d=0.0, tilt=None, only=None):
        """px p の所の面に立つ座標系(z=面の外向き, x=図の右)。灯や取っ手を置く。"""
        if callable(view): M = np.array(view.at(s.P, tuple(map(float, p)), d, only))
        else:
            q, n = s.P.ray(s.at(view, p), -np.array(NOR[view], float), only)
            r = np.array(dict(front=(1, 0, 0), side=(0, 1, 0), inner=(0, -1, 0), back=(-1, 0, 0), top=(1, 0, 0))[view], float)
            M = np.array(basis(r, n, q + n * d))
        if tilt:
            a = math.radians(tilt)
            M = M @ np.array([[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        return M
    def L_plate(s, L, poly, mat, only=None, up=.0012):
        """原画の px の輪郭どおりの薄い板(黒い窓・灯のくぼみ)。"""
        return L.plate(s.P, [tuple(map(float, q)) for q in poly], mat, up=up, c=.0006, r=.0003, f=.004, only=only)[0]
    def emblem(s, view, T, a, e, only=None, w=.12, mat="mark"):
        """機体の印: 縦長の三角の枠・中の小さな三角・下の斜めの 2 本線。T=頂点, a, e=左下と右下(view の px)。"""
        T, a, e = (np.array(q, float) for q in (T, a, e))
        h = np.linalg.norm((a + e) / 2 - T)
        c = (T + a + e) / 3
        A = (T, a, e)
        B = [q + (c - q) * w * 2.1 for q in A]
        for i in range(3):
            j = (i + 1) % 3
            s.mark(view, [A[i], A[j], B[j], B[i]], mat, only, .012)
        d = np.array((0, h * .17)) if (T[1] < a[1]) else np.array((0, -h * .17))
        for i in (1, 2):
            q = d * (i + .25)
            s.mark(view, [a + q, e + q, e + q + d * .5, a + q + d * .5], mat, only, .012)
