"""drape.py — 型紙(tools/pattern.py)を、基準の立体に張る。洋裁の立体裁断と同じ順で作る。
  1. 人台   図の輪郭から基準の立体を作る。Solid.views は、正面・側面・上面の輪郭をそれぞれ押し出して重なる所を残す(視体積)
  2. 型紙   Dress が、各視点から正面に見える面だけに、その視点の図の板を張る。平らな所は厚みのある板に、折れ目をまたぐ板は線(溝)にする
  3. 仕立て 分割線は溝、丸い小片はボルト、色の違う小片は塗り・灯にする。どれも光線を飛ばして面に正確に載せる
図の px → m の換算は、部品の VIEWS(四面図の中で原点が写る px と m/px)をそのまま使う。"""
import math
import bpy, bmesh
import numpy as np
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree
from forge import EDGE, FRONT, GAP, LEFT, TOP, Billet, Geo, _faces_ok, _fill, _inside, bevel, inner_ring, inset, merge, pace, ribbon, skin, sound, turned, unit, weld
from angle import AX, ccw, signed
from pattern import area, neat


# ---------------------------------------------------------------- 1. 人台
class Solid:
    """へこみもある塊。足し引き(+ - &)は Blender の Boolean(MANIFOLD)で計算する。Billet も混ぜて使える。"""
    def __init__(s, V, F):
        s.V, s.F = np.asarray(V, float), [tuple(f) for f in F]

    @staticmethod
    def of(b):
        """Billet → Solid。"""
        if isinstance(b, Solid):
            return b
        bm = b.mesh()
        # 面ごとに計算した頂点のわずかな食い違いで、閉じなかった。凸の塊なので、包み直せば閉じる
        if any(len(e.link_faces) != 2 for e in bm.edges):
            X = np.array([v.co for v in bm.verts])
            bm.free()
            return Solid.wrap(X)
        return Solid.take(bm)

    @staticmethod
    def wrap(X):
        """点を包む凸の塊。0.1mm より近い点は 1 つに、ほぼ平らな境目は 1 枚の面にする。"""
        bm = bmesh.new()
        r = bmesh.ops.convex_hull(bm, input=[bm.verts.new(X[i]) for i in np.unique(np.round(X, 4), axis=0, return_index=True)[1]])
        bmesh.ops.delete(bm, geom=list({v for v in r["geom_interior"] + r["geom_unused"] if isinstance(v, bmesh.types.BMVert)
                    and v.is_valid}), context="VERTS")
        bmesh.ops.dissolve_limit(bm, angle_limit=.004, verts=bm.verts, edges=bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return Solid.take(bm)

    @staticmethod
    def take(bm):
        """bmesh → Solid(bmesh は捨てる)。"""
        bm.verts.index_update()
        r = Solid([v.co for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        return r

    def mesh(s):
        """bmesh にする。同じ面が 2 つあれば、1 つだけ残す。"""
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in s.V]
        for f in s.F:
            try: bm.faces.new([vs[i] for i in f])
            except ValueError: pass
        return bm

    @staticmethod
    def extrude(poly, lo, hi, M=None):
        """輪郭(へこみ可)を、座標系 M の z=lo..hi に押し出す。"""
        P = ccw(np.array([q[:2] for q in poly], float))
        n = len(P)
        V = np.concatenate([np.c_[P, np.full(n, lo)], np.c_[P, np.full(n, hi)]])
        F = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        if M is not None:
            M = np.array(M)
            V = V @ M[:3, :3].T + M[:3, 3]
        return Solid(V, F)

    @staticmethod
    def views(S, front=None, side=None, top=None, big=9.0):
        """図の px で書いた輪郭の重なり。S = Sheet。"""
        R = []
        if front is not None:
            R.append(Solid.extrude([q[:2] for q in S.front(front)], -big, big, FRONT))
        if side is not None: R.append(Solid.extrude([q[:2] for q in S.side(side)], -big, big, LEFT))
        if top is not None:
            R.append(Solid.extrude([(S.X(q[0]), S.Y(q[1])) for q in top], -big, big, TOP))
        r = R[0]
        for q in R[1:]: r = r & q
        return r

    def _op(s, o, kind):
        o = Solid.of(o)
        A = []
        for q in (s, o):
            me = bpy.data.meshes.new("_s")
            me.from_pydata(q.V.tolist(), [], q.F)
            me.update()
            ob = bpy.data.objects.new("_s", me)
            bpy.context.scene.collection.objects.link(ob)
            A.append(ob)
        m = A[0].modifiers.new("b", "BOOLEAN")
        m.operation = kind
        m.object = A[1]
        m.solver = "MANIFOLD"
        bpy.context.view_layer.update()
        e = A[0].evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = e.to_mesh()
        r = Solid([v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
        e.to_mesh_clear()
        for ob in A:
            d = ob.data
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(d)
        if not len(r.V):
            raise ValueError(f"Boolean {kind} の結果が空")
        return r
    def __and__(s, o): return s._op(o, "INTERSECT")
    def __add__(s, o): return s._op(o, "UNION")
    def __sub__(s, o): return s._op(o, "DIFFERENCE")

    def cut(s, n, p, big=20.0):
        """平面で切り落とす(n の側を捨てる)。"""
        n = unit(n)
        c = n @ np.asarray(p, float)
        return s & Billet([(n, c)] + [(a, big) for a in np.r_[np.eye(3), -np.eye(3)]])

    def at(s, M):
        M = np.array(M)
        return Solid(s.V @ M[:3, :3].T + M[:3, 3], s.F if np.linalg.det(M[:3, :3]) > 0 else [f[::-1] for f in s.F])

    def geo(s, c=0, r=EDGE, seg=2):
        """c=面取り, r=角の丸め。へこんだ角は丸めだけ。"""
        return sound(lambda c, r: s._geo(c, r, seg), s.V, c, r)

    def _geo(s, c, r, seg):
        bm = s.mesh()
        weld(bm, 2e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.dissolve_limit(bm, angle_limit=.02, verts=bm.verts, edges=bm.edges)
        for a in (c, .3, 1, True), (r, .15, seg):
            if a[0] and bevel(bm, *a):
                weld(bm)
                bm.normal_update()
        ok = _faces_ok(bm)
        # 穴のある平らな面は、穴どうしを結ぶ辺で割れている。その辺の両端の近くを「角から遠い」頂点で割り、塗装はげが面の真ん中を横切らないようにする
        for e in [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) < .02 and e.calc_length() > .05]:
            p, q = e.verts
            L = e.calc_length()
            k, v = bmesh.utils.edge_split(e, p, .016 / L)
            k = next(x for x in v.link_edges if x.other_vert(v) is q)
            bmesh.utils.edge_split(k, q, .016 / k.calc_length())
        inner_ring(bm, .016, .3, .022)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        n = len(bm.verts)
        D = np.zeros(n)
        for v in bm.verts:  # 角にある頂点は 0、内側の輪の頂点は .016 = 塗装はげは角だけに出る
            D[v.index] = .016 if all(e.calc_face_angle(0) < .02 for e in v.link_edges) else 0
        g = Geo([v.co for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces], None, D)
        bm.free()
        return g, ok


def slab(S, poly, x0, x1):
    """側面図の px 輪郭を、正面図の x0..x1 に押し出した塊。凸なら Billet、へこみがあれば Solid。どちらも .cut(向き, 点) と .geo(c=, r=) が使える。"""
    try:
        return S.prism(poly, x0, x1)
    except ValueError:
        return Solid.extrude([q[:2] for q in S.side(poly)], S.X(x0), S.X(x1), LEFT)


# ---------------------------------------------------------------- 2. 型紙を張る
def chip(poly, t, c):
    """小さい板。外周と面取りだけの軽い形(上面が z=0、厚み t)。"""
    P = np.asarray(poly, float)
    n = len(P)
    Q = inset(P, c)
    if signed(Q) < .25 * signed(P) or not _inside(Q, [P]).all():
        Q = P.mean(0) + (P - P.mean(0)) * .82
    V = np.concatenate([np.c_[P, np.full(n, -t)], np.c_[P, np.full(n, -c)], np.c_[Q, np.zeros(n)]])
    F = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in (0, 1) for i in range(n)]
    for f in geometry.tessellate_polygon([[Vector((*q, 0)) for q in Q]]):
        a, b, c_ = Q[list(f)]
        k = (b - a)[0] * (c_ - a)[1] - (b - a)[1] * (c_ - a)[0]
        if abs(k) > 1e-10: F.append(tuple(2 * n + i for i in (f if k > 0 else f[::-1])))
    return Geo(V, F, None, np.r_[np.full(2 * n, .004), np.full(n, .02)])


class Frame:
    """1 つの視点: 図の px と、部品座標の行き来。inner = 側面図を鏡写しにして、内側(-X)の面に使う。"""
    def __init__(s, v, px, k):
        s.v = v
        s.r, s.u = (np.array(a, float) for a in AX["side" if v == "inner" else v])
        s.z = np.cross(s.r, s.u) * (-1 if v == "inner" else 1)
        s.o = np.array(px, float)
        s.k = np.broadcast_to(k, 2).astype(float)
    def uv(s, p):
        p = np.atleast_2d(np.asarray(p, float))
        return np.c_[(p[:, 0] - s.o[0]) * s.k[0], (s.o[1] - p[:, 1]) * s.k[1]]
    def pt(s, uv, d=0.0):
        uv = np.atleast_2d(uv)
        return uv[:, :1] * s.r + uv[:, 1:2] * s.u + np.reshape(d, (-1, 1)) * s.z
    def px(s, X):
        X = np.atleast_2d(X)
        return np.c_[s.o[0] + X @ s.r / s.k[0], s.o[1] - X @ s.u / s.k[1]]


def regions(g):
    """面を、折れ目(5°以上)で囲まれた平らな領域にまとめる。(面ごとの領域の幅 m = 面積/長さ, 角の線分 [(端, 端)])。"""
    a, b, f = g.corners()
    k, X = len(g.F), g.V
    c = np.cross(X[a], X[b])
    N = np.stack([np.bincount(f, c[:, i], k) for i in range(3)], 1) / 2
    A = np.linalg.norm(N, axis=1)
    N = unit(N)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    o = np.lexsort((hi, lo))
    p = np.flatnonzero((lo[o][1:] == lo[o][:-1]) & (hi[o][1:] == hi[o][:-1]))
    i, j = o[p], o[p + 1]
    fi, fj = f[i], f[j]
    cs = (N[fi] * N[fj]).sum(1)
    flat = cs > math.cos(math.radians(5))
    lab = np.arange(k)
    while True:  # 同じ平面の隣どうしへ、小さい番号を伝える
        m = np.minimum(lab[fi[flat]], lab[fj[flat]])
        q = lab.copy()
        np.minimum.at(q, fi[flat], m)
        np.minimum.at(q, fj[flat], m)
        q = q[q]
        if (q == lab).all(): break
        lab = q
    area_ = np.bincount(lab, A, k)
    C = X[a]
    fl = lab[f]
    big = np.zeros(k)
    for ax in np.r_[np.eye(3), unit(np.array([(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)], float))]:
        t = C @ ax
        h = np.full(k, -9e9)
        l = np.full(k, 9e9)
        np.maximum.at(h, fl, t)
        np.minimum.at(l, fl, t)
        big = np.maximum(big, h - l)
    return (area_ / np.maximum(big, 1e-9))[lab], np.stack([X[lo[i][~flat]], X[hi[i][~flat]]], 1)


class Dress:
    """型紙を立体に張る係。
      D = Dress(P, T, VIEWS, [基準の Geo ...], accent=nearest({None: 地の色, "steel": [...], "white": [...]}))
      D.clad("side", [12, 15, 18])        番号の板を張る。D.clad("side", D.T.side.within(x0, y0, x1, y1)) なら範囲の中を全部
    ・base の面のうち、その視点がいちばん正面に近い面だけに張る(views=張る予定の視点。となりの視点の持ち分に重ねない)
    ・板の材質は、下にある基準の立体のもの。accent が材質名を返す色(白帯・鉄色・灯など)だけは、そちらにする
    ・基準の立体の角と重なる線は彫らない。面取りのような細い面(幅 slim 未満)には板を張らない"""
    def __init__(s, P, T, VIEWS, base, views=None, steep=.60, accent=None, slim=.045):
        s.P, s.T = P, T
        s.base = merge([g.copy() for g in base])
        s.tree = BVHTree.FromPolygons(s.base.V.tolist(), s.base.F)
        s.F = {v: Frame(v, q[0], q[1]) for v, q in VIEWS.items() if v in AX}
        at = {id(g): (i, m) for i, (g, m) in enumerate(P.items)}
        s.start = min([at[id(g)][0] for g in base if id(g) in at] or [len(P.items)])
        s.mats = [at.get(id(g), (0, "slate"))[1] for g in base]
        s.whose = np.repeat(np.arange(len(base)), [len(g.F) for g in base])
        s.accent = accent
        w, s.ridge = regions(s.base)
        s.slim = w < slim
        if "side" in s.F: s.F["inner"] = Frame("inner", *VIEWS["side"][:2])
        s.V = {v: getattr(T, "side" if v == "inner" else v) for v in s.F}
        s.steep = steep
        s.own, s.done = {}, {}
        s.views = [v for v in (views or s.F) if v in s.F]
        s.count = dict(板=0, 線=0, ボルト=0, 塗り=0)

    def hit(s, f, uv, tree=None):
        """視点 f から uv(m) の所の面。(奥行き, 法線, 面の番号) か None。"""
        o = f.pt(uv, 30.0)[0]
        h = (tree or s.tree).ray_cast(Vector(o), Vector(-f.z))
        return None if h[0] is None else (float(np.dot(h[0], f.z)), np.array(h[1]), h[2])

    def owner(s, v, ids, q=2):
        """視点 v の、板 ids がある所を q px おきに調べる: 奥行き・持ち分(その視点がいちばん正面に近い面か)・面の傾き。"""
        f, V = s.F[v], s.V[v]
        k = V.up * q
        m = V.mask(ids)
        g = m[k // 2::k, k // 2::k]
        J, I = np.nonzero(g)
        d = np.full(g.shape, np.nan)
        n = np.zeros((*g.shape, 3))
        s.idx = np.full(g.shape, -1)
        X = V.box[0] + (np.arange(g.shape[1]) + .5) * q
        Y = V.box[1] + (np.arange(g.shape[0]) + .5) * q
        O = f.pt(f.uv(np.c_[X[I], Y[J]]), 30.0).tolist() if len(I) else []
        c = s.tree.ray_cast
        z = tuple(-f.z)
        H = [c(o, z) for o in O]
        ok = np.array([h[0] is not None for h in H], bool)
        if ok.any():
            d[J[ok], I[ok]] = 30.0 - np.array([h[3] for h in H if h[0] is not None])
            n[J[ok], I[ok]] = np.array([h[1] for h in H if h[0] is not None])
            s.idx[J[ok], I[ok]] = [h[2] for h in H if h[0] is not None]
        Z = np.array([s.F[w].z for w in s.views])
        me = s.views.index(v)
        c = n @ Z.T
        c[..., me] += .03
        own = (c.argmax(-1) == me) & (n @ f.z > s.steep) & ~np.isnan(d)
        up = np.kron(own, np.ones((k, k), bool))
        M = np.zeros(V.L.shape, bool)
        h_, w_ = min(M.shape[0], up.shape[0]), min(M.shape[1], up.shape[1])
        M[:h_, :w_] = up[:h_, :w_]
        s.own = (d, own, M & m, X, Y, k)
        return s.own

    def under(s, m, at):
        """マスク m の下にある基準の立体: (面積の多い順の材質, 細い面に載っている割合)。"""
        d, own, _, X, Y, k = s.own
        j, i = np.nonzero(m)
        j, i = (j + at[0]) // k, (i + at[1]) // k
        g = (j < own.shape[0]) & (i < own.shape[1])
        q = s.idx[j[g], i[g]]
        q = q[q >= 0]
        if not len(q): return None, 1.0
        return s.mats[int(np.bincount(s.whose[q]).argmax())], float(s.slim[q].mean())

    def flat(s, v, m, at=(0, 0), tol=.0035):
        """マスク m(番号画像の at から始まる一部)の範囲の面が平らなら (法線, 面上の 1 点)。折れ目をまたぐなら None。"""
        d, own, _, X, Y, k = s.own
        V = s.V[v]
        f = s.F[v]
        j, i = np.nonzero(m)
        j, i = (j + at[0]) // k, (i + at[1]) // k
        u = np.unique(j * own.shape[1] + i)
        j, i = u // own.shape[1], u % own.shape[1]
        g = (j < own.shape[0])
        j, i = j[g], i[g]
        g = own[j, i]
        j, i = j[g], i[g]
        if len(j) < 5:  # 小さい板は、中心の 1 点で向きを決める
            y, x = np.nonzero(m)
            c = len(x) // 2
            p = f.uv(((x[c] + at[1]) / V.up + V.box[0], (y[c] + at[0]) / V.up + V.box[1]))
            h = s.hit(f, p)
            return None if h is None or h[1] @ f.z < .3 else (h[1], f.pt(p, h[0])[0])
        uv = f.uv(np.c_[X[i], Y[j]])
        A = np.c_[uv, np.ones(len(uv))]
        z = d[j, i]
        c, *_ = np.linalg.lstsq(A, z, rcond=None)
        e = np.abs(A @ c - z)
        keep = e <= max(tol, np.percentile(e, 88))
        if keep.sum() > 3:
            c, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
            e = np.abs(A @ c - z)
        return None if np.percentile(e, 90) > tol else (unit(f.z - c[0] * f.r - c[1] * f.u), f.pt([(0, 0)], c[2])[0])

    def clad(s, v, plates, mat=None, lift=.010, t=.05, c=.008, gap=GAP * .8, least=55, wide=3.2, thin=.0022, fold=400, line="seam",
        lines=False, dots=True, eps=1.7, big=.02, paint=("white", "yellow", "lamp"), keep=.93, slim=.5):
        """視点 v の板を張る。plates=板か番号の並び。mat=材質名(None なら下の立体の材質と accent)か rgb→材質名 の関数(None を返した板は張らない)。lift=基準の面からの出っぱり(数か 板→数 の関数), t=厚み, least=これより小さい板(px²)、wide=これより細い板(内接円の半径 px)は張らない。thin=板の輪郭線の太さ m、fold=折れ目をまたぐ板を溝として残す大きさ(px²)。paint=塗りとして扱う材質名(面に薄く貼る)。slim=細い面(面取り)に載っている割合がこれを超える板は張らない。eps=輪郭のがたつきをならす幅 px(小さい板ほど細かく)。"""
        f, V = s.F[v], s.V[v]
        plates = [V[p] if isinstance(p, (int, np.integer)) else p for p in plates]
        own = s.owner(v, plates)[2]
        out = []
        kk = float(np.sqrt(f.k.prod()))
        tot = np.bincount(V.L.ravel())
        hit = np.bincount(V.L.ravel(), own.ravel(), len(tot))
        for p in plates:
            fr = hit[p.id] / max(1, tot[p.id])
            if (v, p.id) in s.done or fr < .15: continue
            y0, x0, y1, x1 = V.span(p.id)
            m = (V.L[y0:y1, x0:x1] == p.id) & own[y0:y1, x0:x1]
            bm, narrow = s.under(m, (y0, x0))
            m_ = (mat(p.rgb) if callable(mat) else mat) if mat is not None else ((s.accent and s.accent(p.rgb)) or bm)
            if m_ is None or (m_ not in paint and (p.area < least or fr * p.area < least or p.wide < wide or narrow > slim)):
                continue
            e_ = eps * min(1, (p.area / 500) ** .35)
            polys = [neat(q, e_, V.dirs) for q in ([p.poly] if fr > keep else V.shape(m, least=least, at=(y0, x0)))]
            pl = s.flat(v, m, (y0, x0))
            s.done[v, p.id] = 1
            for poly in polys:
                uv = ccw(f.uv(poly))
                if m_ in paint:
                    s.paint(f, uv, m_)
                    continue
                if pl is None:  # 折れ目をまたぐ板は、輪郭を溝として彫る(小さいものは省く)
                    if p.area > fold: s.etch(f, np.r_[uv, uv[:1]], s.tree, line)
                    out.append(None)
                    continue
                n, o = pl
                up = (lift(p) if callable(lift) else lift)
                z = ((o - f.pt(uv)) @ n) / (f.z @ n)
                W = f.pt(uv, z)
                x = unit(f.r - n * (f.r @ n))
                y = np.cross(n, x)
                L = ccw(np.c_[(W - o) @ x, (W - o) @ y])
                A = area(L)
                rr = 2 * A / max(np.linalg.norm(np.roll(L, -1, 0) - L, axis=1).sum(), 1e-9)
                try: Q = inset(L, min(gap / 2, .22 * rr))
                except Exception: Q = L
                cc = min(c, .30 * rr)
                g = None
                if A > big:
                    try:
                        g = skin([(*q, .006) for q in Q], t=t, c=cc, r=min(.005, cc * .5), h=.10, K=3)
                    except (ValueError, IndexError): g = None
                g = g or chip(Q, t, cc)
                g.W = np.full(len(g.V), thin)
                M = np.eye(4)
                M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, n, o + n * up
                s.P.add(g, m_, M)
                s.count["板"] += 1
                out.append(g)
                tr = g.tree()
                if lines:
                    for l in p.lines: s.etch(f, f.uv(l), tr, line)
                if dots:
                    for q in p.dots: s.bolt(f, q, tr, kk)
        return out

    # ------------------------------------------------------------ 3. 仕立て
    def etch(s, f, uv, tree, mat="seam", w=.0048, up=.0009, step=.02, near=.018, short=.045):
        """図の折れ線を面に投影した細い溝。面から外れた所と、段で飛ぶ所と、基準の立体の角に沿う所(角までの距離 near 以内で平行)では切る。切れて short m より短くなった線は、傷に見えるので彫らない。"""
        P, run, R = pace(uv, step), [], []
        Q = np.array(P)
        t2 = unit(np.gradient(Q, axis=0)) if len(Q) > 1 else np.zeros((len(Q), 2))
        on = np.zeros(len(Q), bool)
        if len(s.ridge) and mat != "ink":
            a = np.stack([s.ridge[:, 0] @ f.r, s.ridge[:, 0] @ f.u], 1)
            b = np.stack([s.ridge[:, 1] @ f.r, s.ridge[:, 1] @ f.u], 1)
            d = b - a
            l = np.linalg.norm(d, axis=1)
            g = l > .015
            a, d, l = a[g], d[g], l[g]
            w_ = np.clip(((Q[:, None] - a) * d).sum(-1) / (l * l), 0, 1)
            on = ((np.linalg.norm(Q[:, None] - a - w_[..., None] * d,
                        axis=-1) < near) & (np.abs((t2[:, None] * d).sum(-1)) / l > .90)).any(1) if len(a) else on
        for p, skip in zip(P, on):
            h = None if skip else s.hit(f, p, tree)
            if h is None or h[1] @ f.z < .25 or (run and abs(h[0] - run[-1][1]) > .02 + 2 * np.linalg.norm(p - run[-1][0])):
                R.append(run)
                run = []
            if h is not None and h[1] @ f.z >= .25: run.append((p, h[0], h[1]))
        for r in R + [run]:
            if len(r) < 2: continue
            X = np.array([f.pt(p, d)[0] for p, d, _ in r])
            N = np.array([n for *_, n in r])
            e = np.linalg.norm(np.diff(X, axis=0), axis=1)
            X, N = X[np.r_[True, e > 1e-5]], N[np.r_[True, e > 1e-5]]
            if len(X) < 2 or e.sum() < short: continue
            s.P.add(ribbon(X, N, w, up), mat)
            s.count["線"] += 1

    def bolt(s, f, q, tree, k, hi=.03):
        h = s.hit(f, f.uv(q[:2]), tree)
        if h is None or h[1] @ f.z < .4: return
        from forge import aim
        r = float(np.clip(q[2] * k, .006, hi))
        M = aim(h[1], f.pt(f.uv(q[:2]), h[0])[0])
        s.P.add(turned([(-.004, r * 1.2, 0), (.0012, r * 1.2, .001), (.0012, r * .86, 0), (.0008, r * .84, 0), (.0008, 0, 0)], n=16, K=1),
            "ink", M)
        s.P.add(turned([(.0008, r * .72, 0), (.0034, r * .66, .0015), (.0036, r * .30, 0), (.0022, r * .28, 0), (.0022, 0, 0)], n=12, K=1),
            "bolt", M)
        s.count["ボルト"] += 1

    def paint(s, f, uv, mat, up=.0014, h=.03, tree=None):
        """図の輪郭を、そのまま面に塗る(白帯・印・灯)。"""
        Q = np.asarray(uv, float)
        G = _fill([Q], h, .3 * h)
        n = len(Q)
        res = geometry.delaunay_2d_cdt([Vector(p) for p in (np.concatenate([Q, G]) if len(G) else Q)], [(i, (i + 1) % n) for i in range(n)],
            [], 0, 1e-7, True)
        W = np.array([tuple(v) for v in res[0]])
        T = [t for t in res[2] if _inside(W[list(t)].mean(0)[None], [Q])[0]]
        H = [s.hit(f, p, tree or s.top()) for p in W]
        ok = [h is not None for h in H]
        if not any(ok): return
        T = [t for t in T if all(ok[i] for i in t) and np.ptp([H[i][0] for i in t]) < .03]
        if not T: return
        V = np.array([f.pt(p, h[0] if h else 0)[0] + (h[1] if h else f.z) * up for p, h in zip(W, H)])
        N = np.array([h[1] if h else f.z for h in H])
        used = sorted({i for t in T for i in t})
        mp = {i: j for j, i in enumerate(used)}
        g = Geo(V[used], [tuple(mp[i] for i in t) for t in T], N[used])
        a, b, c = g.V[list(g.F[0])]
        g.F = g.F if np.cross(b - a, c - a) @ g.N[g.F[0][0]] > 0 else [t[::-1] for t in g.F]
        s.P.add(g, mat)
        s.count["塗り"] += 1

    def top(s):
        """この部品にいま張ってある物すべて(基準の立体を含む)を当たり先にする。前に組んだ別の部品は含めない。"""
        k = len(s.P.items)
        if getattr(s, "_top", (None,))[0] != k:
            q = merge([g for g, _ in s.P.items[s.start:]] + [s.base])
            s._top = (k, BVHTree.FromPolygons(q.V.tolist(), q.F))
        return s._top[1]


def nearest(palette):
    """色 → いちばん近い材質名。palette = {材質名(または None): [rgb, ...]}。明るさより色味の差を重く見る。"""
    N, C = [], []
    for n, L in palette.items():
        for c in L:
            N.append(n)
            C.append(c)
    C = np.array(C, float)
    f = lambda c: np.stack([c.mean(-1) * .8, (c[..., 0] - c[..., 2]) * 1.6, (c[..., 0] + c[..., 2] - 2 * c[..., 1]) * 1.6], -1)
    K = f(C)
    return lambda rgb: N[int(np.linalg.norm(K - f(np.asarray(rgb, float)), axis=1).argmin())]
