"""forge.py — 規則と計算で形を決める造形ライブラリ(Blender 5.3)。

考え方
  自動車   先に 1 枚の「元の曲面」を決め、そこから部品を切り出す。だから隣り合う板の張りは必ずつながる(Geo.warp)。
           角の丸めは円弧でなく超楕円(n=2.5)。平面とのつなぎ目で曲率が 0 になり、映り込みが折れない(G2 連続)。
           すき間は全身で同じ幅。ボルトは縁から直径の 1.5 倍以上内側。
  工法     skin=プレス外板 / Billet=削り出し / turned=旋盤 / tube,hose=配管 / band=織物 / stitches=縫い目
  服飾     分割線は型紙。布は糸のピッチ(m)で織り目を決め、縁は必ず折り返して縫う。

座標は関節ごとのローカル(前 -Y, 上 +Z, 機体の左 +X, m)。法線は式から直接求めて焼き込む。"""
import contextlib, functools, itertools, math
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Vector, geometry
from mathutils.bvhtree import BVHTree
import pc
from angle import ccw, signed

G2 = 2.5  # 超楕円の指数。2=円弧(曲率が不連続)。2 より大きいと平面へ曲率 0 でつながる
GAP = .010  # 外板のすき間。原画の線幅 約2.8px × 3.6mm/px
EDGE = .007  # 角の丸めの大きさ(角からの距離)
CHAMFER = .022  # 面取り幅。原画の外板の縁 約6px
LINE = .0065  # 輪郭線の太さ m。部品を外へふくらませて裏返した黒い殻で描く(0 で線なし)
NOLINE = {"ink", "seam", "bolt", "white", "thread", "lens", "lens_hot", "net", "lamp", "glass"}  # 線を付けない材質
rng = np.random.default_rng(7)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pace(pts, step):
    """折れ線を、step 以下の間隔の点の列にする。"""
    P = [np.array(pts[0], float)]
    for a, b in zip(pts, pts[1:]):
        a, b = np.array(a, float), np.array(b, float)
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        P += [a + (b - a) * i / k for i in range(1, k + 1)]
    return P


# ---------------------------------------------------------------- 入れ物
class Geo:
    """V 頂点, F 面, N 法線(nan=面積加重で自動), D 角までの距離(塗装はげ用), T 工程座標 m(織り目・挽き目用)"""
    def __init__(s, V, F, N=None, D=None, T=None):
        s.V = np.asarray(V, float).reshape(-1, 3)
        k = len(s.V)
        s.F = [tuple(map(int, f)) for f in F]
        s.N = np.full((k, 3), np.nan) if N is None else unit(np.asarray(N, float).reshape(-1, 3))
        s.D = np.ones(k) if D is None else np.asarray(D, float).reshape(-1)
        s.T = np.zeros((k, 2)) if T is None else np.asarray(T, float).reshape(-1, 2)

    def warp(s, fn, e=1e-4):
        """空間変形。法線は変形のヤコビ行列の逆転置で正確に移す。大きな多角形は、曲がると裏返ることがある。先に tri か slices で割る。"""
        has = ~np.isnan(s.N[:, 0])
        if has.any():
            J = np.stack([(fn(s.V + e * np.eye(3)[i]) - fn(s.V - e * np.eye(3)[i])) / (2 * e) for i in range(3)], -1)
            s.N[has] = unit(np.einsum("nji,nj->ni", np.linalg.inv(J[has]), s.N[has]))
        s.V = fn(s.V)
        s._tree = None
        return s

    def at(s, M):
        """行列 M で配置。"""
        s._tree = None
        M = np.array(M)
        R = M[:3, :3]
        s.V = s.V @ R.T + M[:3, 3]
        s.N = unit(s.N @ np.linalg.inv(R))
        if np.linalg.det(R) < 0:
            s.F = [f[::-1] for f in s.F]
        if s.word: s.word = s.word[0], unit(R @ s.word[1])
        return s

    def copy(s):
        g = Geo(s.V.copy(), s.F, s.N.copy(), s.D.copy(), s.T.copy())
        g.W, g.Q = s.W, s.Q
        return g.like(s)

    def like(s, g):
        """形のほかの札(文字・左右で違える理由・書いた行)を、g から引き継ぐ。"""
        s.word, s.odd, s.src = g.word, g.odd, g.src
        return s

    def flip(s):
        """左右の鏡写し。文字は、読める向きのまま反対側へ移す。"""
        g = s.copy().at(np.diag((-1., 1, 1, 1)))
        if g.word:
            x = g.word[1]
            M = np.eye(4)
            M[:3, :3] -= 2 * np.outer(x, x)
            M[:3, 3] = x * (x @ (g.V.min(0) + g.V.max(0)))
            g.at(M)
        return g

    _tree = None
    W = None  # 輪郭線の太さの上限(頂点ごと, m)。細かい段のある回転体が決める
    Q = None  # 面ごとの材質の上書き {面の番号: 材質}。Part.tint が書く
    word = None  # 文字なら (文, 読む向き)。Part.text が書く
    odd = ""  # 左右で違えてある理由。Part.odd が書く
    src = "?"  # 部品を足した行。who.py が調べるときに書く

    def tree(s):
        """光線を当てるための探索木。形を動かすまで使い回す。"""
        if s._tree is None:
            s._tree = BVHTree.FromPolygons(s.V.tolist(), s.F)
        return s._tree

    def loops(s):
        """面を (頂点番号を並べた配列, 面ごとの頂点数) にする。"""
        return np.fromiter(itertools.chain.from_iterable(s.F), np.int64), np.fromiter(map(len, s.F), np.int64, len(s.F))

    def corners(s):
        """面の隅ごとの (頂点番号, その面の次の隅の頂点番号, 面の番号)。"""
        L, n = s.loops()
        st, j = np.repeat(np.cumsum(n) - n, n), np.arange(len(L)) + 1
        return L, L[np.where(j - st < np.repeat(n, n), j, st)], np.repeat(np.arange(len(n)), n)

    def normals(s):
        """自動の頂点は、面積で重み付けした法線にする(広い面の映り込みが角に引っ張られない)。"""
        N = s.N.copy()
        bad = np.isnan(N[:, 0])
        if bad.any():
            A = np.zeros_like(s.V)
            L, n = s.loops()
            st = np.r_[0, np.cumsum(n)[:-1]]
            for k in np.unique(n):
                f = L[st[n == k][:, None] + np.arange(k)]
                p = s.V[f]
                c = np.cross(p[:, 1:-1] - p[:, :1], p[:, 2:] - p[:, :1]).sum(1)
                c *= np.linalg.norm(c, axis=1, keepdims=True) ** .5
                for a in range(3):
                    A[:, a] += np.bincount(f.ravel(), np.repeat(c[:, a], k), len(A))
            N[bad] = unit(A)[bad]
        return N


def agree(g, N):
    """頂点ごとに、頂点法線と、まわりの面の法線との内積の最小値。1 に近いほど素直な面、0 に近いほど折れ目がとがっている。"""
    L, X, f = g.corners()
    c = np.cross(g.V[L], g.V[X])
    C = unit(np.stack([np.bincount(f, c[:, i], len(g.F)) for i in range(3)], 1))
    big = np.linalg.norm(g.V[X] - g.V[L], axis=1) > 0
    m = np.ones(len(g.V))
    np.minimum.at(m, L[big], (C[f] * N[L]).sum(1)[big])
    return m


def hollow(g, k=.5, slope=.25):
    """へこんだ角で、輪郭線の殻が裏返らない太さ(頂点ごと。Geo.W に入れる)。面の頂点を法線の向きへ w ふくらませて、面の向きが反対になる w を求め、その k 倍までにする。そこから離れるにつれて、距離の slope 倍ずつ太くする(太さが急に変わると、殻が傾いて表に出る)。"""
    N = g.normals()
    L, n = g.loops()
    st = np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    m = np.repeat(n, n)
    j = np.arange(len(L)) - st
    I = L, L[st + (j + 1) % m], L[st + (j - 1) % m]
    (e, f), (p, q) = ([X[i] - X[L] for i in I[1:]] for X in (g.V, N))
    o = np.cross(e, f)
    c, b, a = ((x * o).sum(1) for x in (o, np.cross(p, f) + np.cross(e, q), np.cross(p, q)))
    r = b * b - 4 * a * c
    d = np.sqrt(np.maximum(r, 0)) - b
    w = np.where((r >= 0) & (c > 1e-16) & (d > 1e-12), 2 * c / np.maximum(d, 1e-12), 1.0)
    W = np.ones(len(g.V))  # 面の向き c + b*w + a*w² が 0 になる、いちばん小さい w
    for i in I: np.minimum.at(W, i, k * w)
    W = np.maximum(W, 2e-4)
    l = slope * np.linalg.norm(e, axis=1)
    for _ in range(30):
        u = W.copy()
        np.minimum.at(W, L, u[I[1]] + l)
        np.minimum.at(W, I[1], u[L] + l)
    return W


def merge(gs):
    V, F, k = [], [], 0
    for g in gs:
        V.append(g.V)
        F += [tuple(i + k for i in f) for f in g.F]
        k += len(g.V)
    return Geo(np.concatenate(V), F, np.concatenate([g.N for g in gs]), np.concatenate([g.D for g in gs]),
        np.concatenate([g.T for g in gs]))


def _bm(g):
    """Geo → bmesh。角までの距離 D を頂点の層 "D" に持たせる。"""
    bm = bmesh.new()
    d = bm.verts.layers.float.new("D")
    vs = [bm.verts.new(p) for p in g.V]
    for v, a in zip(vs, g.D): v[d] = a
    for f in g.F:
        try: bm.faces.new([vs[i] for i in f])
        except ValueError: pass  # まったく同じ面の重なり
    return bm, d


def _geo_of(bm, d):
    bm.verts.index_update()
    r = Geo([v.co for v in bm.verts], [[v.index for v in f.verts] for f in bm.faces], None, [v[d] for v in bm.verts])
    bm.free()
    return r


def crisp(g, lo=.007, hi=.158, thin=.0045):
    """浅い折れ目(0.4〜9°)と、丸めの付かなかった広い面どうしの辺で頂点を分け、面ごとに平らに光らせる。Billet の丸めは 9° 未満の折れ目を飛ばすので、そのままだと法線がならされて、平らな板に明暗のむらが出る。"""
    bm, d = _bm(g)
    bm.normal_update()
    wide = {f: 2 * f.calc_area() > thin * f.calc_perimeter() for f in bm.faces}
    bmesh.ops.split_edges(bm, edges=[e for e in bm.edges if len(e.link_faces) == 2
            and (lo < e.calc_face_angle(0) < hi or (e.calc_face_angle(0) >= hi and wide[e.link_faces[0]] and wide[e.link_faces[1]]))])
    return _geo_of(bm, d)


def slices(g, zs, ax=2):
    """高さ zs の水平な線で、面を輪切りにする(形は変えない)。なめらかに反らせる変形(warp)の前に呼ぶ。ax=0, 1 なら x, y の値で切る。"""
    bm, d = _bm(g)
    n = np.eye(3)[ax]
    for z in zs:
        bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), plane_co=n * z, plane_no=n)
    return _geo_of(bm, d)


def half(g, side=1):
    """形 g の、x が side の側(+1 = 機体の左)の半分だけを残し、x = 0 の面で鏡写しにしてつなぐ。法線・角までの距離・織り目の座標・材質の上書きも引き継ぐ。"""
    bm = bmesh.new()
    v, f = bm.verts.layers, bm.faces.layers
    D, W, N, T, Q = v.float.new("D"), v.float.new("W"), v.float_vector.new("N"), v.float_vector.new("T"), f.int.new("Q")
    names = sorted(set((g.Q or {}).values()))
    vs = [bm.verts.new(p) for p in g.V]
    for i, q in enumerate(vs):
        q[D], q[W], q[N], q[T] = g.D[i], 1 if g.W is None else g.W[i], g.N[i], (*g.T[i], 0)
    for i, a in enumerate(g.F):
        try:
            bm.faces.new([vs[j] for j in a])[Q] = names.index(g.Q[i]) + 1 if g.Q and i in g.Q else 0
        except ValueError: pass  # まったく同じ面の重なり
    bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-5, plane_co=(0, 0, 0), plane_no=(side, 0, 0),
        clear_inner=True)
    bm.normal_update()
    bm.verts.index_update()
    L = list(bm.verts)
    k = len(L)
    X, n = np.array([q.co for q in L]).reshape(-1, 3), np.array([q[N] for q in L]).reshape(-1, 3)
    mid = np.abs(X[:, 0]) < 2e-5
    X[mid, 0] = 0
    soft = mid & np.array([all(abs(a.normal.x) < .0035 for a in q.link_faces) and not abs(q[N].x) > .02 for q in L], bool)
    n[soft, 0] = 0  # まん中で平らにつながる頂点は共有し、折れる所は分けて角を立てる
    to = np.where(soft, np.arange(k), k + np.cumsum(~soft) - 1)
    F = [tuple(q.index for q in a.verts) for a in bm.faces]
    q = [a[Q] for a in bm.faces]
    d, w, t = np.array([a[D] for a in L]), np.array([a[W] for a in L]), np.array([a[T][:2] for a in L]).reshape(-1, 2)
    bm.free()
    m = np.array((-1.0, 1, 1))
    e = ~soft
    r = Geo(np.r_[X, X[e] * m], F + [tuple(int(to[i]) for i in a[::-1]) for a in F], np.r_[n, n[e] * m], np.r_[d, d[e]], np.r_[t, t[e]])
    r.W = None if g.W is None else np.r_[w, w[e]]
    r.Q = {i: names[c - 1] for i, c in enumerate(q + q) if c} or None
    return r.like(g)


def tri(g):
    """4 角形以上の面を 3 角形に割る。平らでなくなる変形(warp)の前に呼ぶと、面が折れても裏返らない。"""
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in g.V]
    bm.verts.index_update()
    keep, big = [], []
    for f in g.F:
        if len(f) < 4:
            keep.append(tuple(f))
            continue
        try: big.append(bm.faces.new([vs[i] for i in f]))
        except ValueError: keep.append(tuple(f))
    bm.normal_update()
    bmesh.ops.triangulate(bm, faces=big)
    g.F = keep + [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    g._tree = None
    return g


def same(g, tol=5e-4):
    """x = 0 の面について、もともと左右対称な形か。"""
    t = g.tree()
    return all(t.find_nearest(v)[3] < tol for v in (g.V * (-1, 1, 1)).tolist())


class Miss(ValueError):
    pass


def _skip(fn):
    """ボルト・溝・印が面を外したら、その 1 個だけ飛ばして記録する(MISSES。検査で 0 件を確認する)。"""
    @functools.wraps(fn)
    def w(s, *a, **k):
        n = len(s.items)
        try:
            return fn(s, *a, **k)
        except Miss as e:
            del s.items[n:]
            MISSES.append(f"{fn.__name__}: {e}")
            print("MISS", MISSES[-1])
    return w


MISSES = []


class Part:
    """1 つの関節に付く部品の集まり。最後に build() で 1 オブジェクトへまとめる。mirror=True で左右反転。"""
    def __init__(s, joint, mats, mirror=False):
        s.joint, s.mats, s.mirror, s.items = joint, mats, mirror, []

    def add(s, geo, mat, M=None):
        if M is not None:
            geo.at(M)
        s.items.append((geo, mat))
        return geo

    def tint(s, geo, n, mat, p=None, deg=8.0):
        """足した部品 geo の、外向きの方向が n に近い(deg 度以内)平らな面だけ、材質を mat に変える。p を渡すと、その点を通る面だけ。面取りと角の丸めはもとの色で残る。原画で影の色に塗られた斜面や、上と横で色の違う箱を、薄い板を重ねずに 1 つの塊で作る。"""
        n, lim, Q = unit(n), math.cos(math.radians(deg)), dict(geo.Q or {})
        k = len(Q)
        for i, f in enumerate(geo.F):
            x = geo.V[list(f)]
            c = np.cross(x[1:-1] - x[0], x[2:] - x[0]).sum(0)
            if c @ n > lim * np.linalg.norm(c) and (p is None or abs((x.mean(0) - p) @ n) < .004):
                Q[i] = mat
        if len(Q) == k:
            raise ValueError(f"{s.joint.name} に、{np.round(n, 2).tolist()} を向いた面がない(tint {mat})")
        geo.Q = Q
        return geo

    @contextlib.contextmanager
    def pair(s):
        """この中で足した部品を左右反転して複製する。片側の資料から両側を作る。"""
        k = len(s.items)
        yield
        s.items += [(g.flip(), m) for g, m in s.items[k:]]

    @contextlib.contextmanager
    def even(s, side=1):
        """この中で足した部品を、x = 0 の面について左右対称にそろえる(胸・腰・頭のような、まん中の関節に使う)。原画でよく見えている側 side(+1 = 機体の左)の物だけを残して、反対側へ鏡写しにする。まん中をまたぐ物は、その側の半分を写してつなぐ。ボルトや印のような小さな物は、まん中へ寄せる。わざと左右で違える物は、中で odd に入れておくと、そのまま残る。"""
        k = len(s.items)
        yield
        L, s.items[k:] = s.items[k:], []
        for g, m in L:
            a, b = sorted((side * g.V[:, 0].min(), side * g.V[:, 0].max()))
            w, c, small = b - a, (a + b) / 2, bool(g.word) or np.ptp(g.V, axis=0).max() < .035
            if g.odd or w < 1e-4 > abs(c): new = [g]
            elif a > -1e-4 or (small and c > .25 * w): new = [g, g.flip()]
            elif b < 1e-4 or (small and c < -.25 * w): new = []
            else:
                if small:
                    M = np.eye(4)
                    M[0, 3] = -c * side
                    g.at(M)
                new = [g if g.word or same(g, .0015 if small else 5e-4) else half(g, side)]
            s.items += [(q, m) for q in new]

    @contextlib.contextmanager
    def odd(s, why):
        """この中で足した部品は、わざと左右で違える。why = その理由(「右肩だけの白い帯」など、デザイン画のどこがそうなっているか)。tools/sides.py は、理由の無い違いを不合格にする。"""
        k = len(s.items)
        yield
        for g, _ in s.items[k:]: g.odd = why

    @contextlib.contextmanager
    def moved(s, M):
        """この中で足した部品を、終わりにまとめて行列 M で動かす(原画に合わせた位置・倍率。comp.moved が作る)。"""
        k = len(s.items)
        yield
        for g, _ in s.items[k:]: g.at(M)

    def ray(s, o, d, only=None):
        """点 o から方向 d へ光線を飛ばし、最初に当たる (位置, 法線)。ボルトや印を面に正確に載せるため。d に lens.Lens を渡すと、o を原画の px として読む(bolts, groove, decal, text も同じ)。"""
        q = f"原画 ({o[0]:.0f},{o[1]:.0f})" if callable(d) else None
        if callable(d): o, d = d(o)
        o, d = Vector(o), Vector(d)
        hit = [h for h in (g.tree().ray_cast(o, d) for g in (only or [g for g, _ in s.items])) if h[0] is not None]
        p, n, _, _ = min(hit, key=lambda h: h[3]) if hit else (None,) * 4
        if p is None:
            raise Miss(f"{s.joint.name} {q or np.round(o, 3).tolist()} から {np.round(d, 2).tolist()} 向きの面がない")
        n = np.array(n)
        return np.array(p), n if n @ np.asarray(d) < 0 else -n

    def bolts(s, pts, d, r=.012, style="sink", only=None):
        """pts の各点から d 方向の面にボルトを付ける。r=座ぐりの半径。向き(六角の角度)は現物同様ばらばら。"""
        for o in pts:
            s._bolt(o, d, r, style, only)

    @_skip
    def _bolt(s, o, d, r, style, only):
        if True:
            p, n = s.ray(o, d, only)
            M = np.array(aim(n, p) @ Matrix.Rotation(rng.uniform(0, 6), 4, "Z"))
            if style == "sink":
                s.add(turned([(-.004, r * 1.25, 0), (.0012, r * 1.25, .001), (.0015, r * .80, .001), (.0008, r * .78, 0), (.0008, 0, 0)],
                        n=20), "ink", M)
                s.add(turned([(.0008, r * .66, 0), (.0035, r * .62, .002), (.0040, r * .32, .001), (.0032, 0, 0)], n=16), "bolt", M)
                s.add(turned([(.0036, r * .30, 0), (.0043, r * .30, 0), (.0043, 0, 0)], n=6), "ink", M)
            else:
                s.add(turned([(-.004, r, 0), (r * .5, r * .95, r * .3), (r * .55, r * .4, .001), (r * .3, r * .38, 0), (r * .3, 0, 0)],
                        n=6), "steel", M)

    @_skip
    def groove(s, pts, d, w=.007, mat="ink", up=.0008, step=.02, only=None):
        """折れ線 pts を d 方向の面に投影した細い溝。板を分けるほどでない分割線に使う。面から外れた所と、奥の面へ飛ぶ所では切り、残りは描く(外れたことは MISSES に残る)。"""
        R, bad = [[]], None
        for p in pace(pts, step / getattr(d, "mpp", 1.0)):
            try: h = s.ray(p, d, only)
            except Miss as e:
                bad = bad or e
                R.append([])
                continue
            if callable(d) and R[-1] and np.linalg.norm(h[0] - R[-1][-1][0]) > .09:
                bad = bad or f"{s.joint.name} 原画 {np.round(pts[0]).astype(int).tolist()} からの溝が、奥の面へ飛んでいる"
                R.append([])
            R[-1].append(h)
        for r in (r for r in R if len(r) > 1):
            s.add(ribbon([h[0] for h in r], [h[1] for h in r], w, up), mat)
        if bad:
            MISSES.append(f"groove: {bad}")
            print("MISS", MISSES[-1])

    @_skip
    def decal(s, quad, d, mat, up=.0011, step=.03, only=None):
        """四隅 quad を d 方向の面に貼り付けた薄い印。原画の px で書いたとき、かすめる角度の面では長方形に整える(Lens.clean)。"""
        q = np.array(d.clean(s, quad, only) if hasattr(d, "clean") else quad, float)
        step = step / getattr(d, "mpp", 1.0)
        nu = max(1, int(np.linalg.norm(q[1] - q[0]) / step))
        nv = max(1, int(np.linalg.norm(q[3] - q[0]) / step))
        V, N = [], []
        for j in range(nv + 1):
            for i in range(nu + 1):
                u, v = i / nu, j / nv
                p, n = s.ray((q[0] * (1 - u) + q[1] * u) * (1 - v) + (q[3] * (1 - u) + q[2] * u) * v, d, only)
                V.append(p + n * up)
                N.append(n)
        w = nu + 1
        F = [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i) for j in range(nv) for i in range(nu)]
        V = np.array(V)
        c = np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][3]] - V[F[0][0]])
        s.add(Geo(V, F if c @ N[0] > 0 else [f[::-1] for f in F], N), mat)

    @_skip
    def text(s, t, p, d, h, up=(0, 0, 1), mat="white", font="bahnschrift.ttf", only=None, lift=.0014, step=.03, squeeze=1.0):
        """文字を面に塗る。p=文字の中心へ向かう点, d=見る向き(面へ向かう), h=文字の高さ m, up=文字の上。右側の部品でも正しく読める向きにする。"""
        c = bpy.data.curves.new("_t", "FONT")
        c.body = t
        if f := pc.face(font): c.font = bpy.data.fonts.load(f, check_existing=True)
        else:
            print(f"フォント {font} がこの PC に無いので、「{t}」を Blender の標準の文字で書いた(文字の形だけが違う)")
        c.align_x = "CENTER"
        c.resolution_u = 4
        o = bpy.data.objects.new("_t", c)
        bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.update()
        me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bpy.data.objects.remove(o)
        bpy.data.curves.remove(c)
        bm = bmesh.new()
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        X = np.array([v.co for v in bm.verts])
        lo, hi = X.min(0), X.max(0)
        k = h / (hi[1] - lo[1])
        bmesh.ops.triangulate(bm, faces=bm.faces)
        for _ in range(6):  # 曲面に沿うように、長い辺を刻む
            E = [e for e in bm.edges if e.calc_length() * k > step * 1.5]
            if not E: break
            bmesh.ops.subdivide_edges(bm, edges=E, cuts=1)
            bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.verts.index_update()
        Q = (np.array([v.co for v in bm.verts])[:, :2] - (lo + hi)[:2] / 2) * k * (squeeze, 1)
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        bm.free()
        p, d = (lambda o, e: (o + e * .5, e))(*d(p)) if callable(d) else (p, unit(d))
        y = unit(np.asarray(up, float) - d * (np.asarray(up, float) @ d))
        x = np.cross(d, y) * (-1 if s.mirror else 1)
        H = [s.ray(np.asarray(p, float) - d * .5 + x * a + y * b, d, only) for a, b in Q]
        V = np.array([a + n * lift for a, n in H])
        N = np.array([n for _, n in H])
        a, b, c = V[list(F[0])]
        F = F if np.cross(b - a, c - a) @ N[F[0][0]] > 0 else [q[::-1] for q in F]
        s.add(Geo(V, F, N), mat).word = t, x

    def pack(s):
        """部品全部を、メッシュ 2 つ(本体と輪郭線の殻)ぶんの配列にまとめる。"""
        used = sorted({m for g, b in s.items for m in (b, *(g.Q or {}).values())})
        gs = [g for g, _ in s.items]
        V, L, n = s._join([g.V for g in gs], gs)
        T = np.concatenate([g.T for g in gs])
        d = dict(used=np.array(used), V=V, L=L, n=n, mat=np.concatenate([[used.index((g.Q or {}).get(i, m)) for i in range(len(g.F))] if g.Q
                    else np.full(len(g.F), used.index(m)) for g, m in s.items]).astype(np.int32),
            dist=np.concatenate([g.D for g in gs]).astype(np.float32), st=np.c_[T, np.zeros(len(T))].astype(np.float32),
            N=(np.concatenate([g.normals() for g in gs]) * ((-1, 1, 1) if s.mirror else 1)).astype(np.float32))
        if LINE and "line" in s.mats:
            q = s._line()
            if q: d |= dict(zip(("lV", "lL", "ln"), q))
        return d

    def build(s, d=None):
        """1 オブジェクトにする。d = pack() の結果(使い回すとき)。"""
        if d is None:
            if not s.items:
                return None
            d = s.pack()
        me = s._mesh("_mesh", d["V"], d["L"], d["n"], [s.mats[str(m)] for m in d["used"]])
        me.polygons.foreach_set("material_index", d["mat"])
        a = me.attributes.new("dist", "FLOAT", "POINT")
        a.data.foreach_set("value", d["dist"])
        a = me.attributes.new("st", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", d["st"].ravel())
        me.normals_split_custom_set_from_vertices(d["N"])
        o = bpy.data.objects.new(s.joint.name + "_geo", me)
        bpy.context.scene.collection.objects.link(o)
        if hasattr(s.joint, "hold"): s.joint.hold(o)  # 関節(ボーン)に付ける。部品 1 つだけの試し描きでは、ただの親子
        else: o.parent = s.joint
        if "lV" in d:
            me = s._mesh("_line", d["lV"], d["lL"], d["ln"], [s.mats["line"]])
            q = bpy.data.objects.new(s.joint.name + "_line", me)
            bpy.context.scene.collection.objects.link(q)
            q.parent = o
            q.visible_shadow = False
        return o

    def _join(s, Vs, gs, flip=False):
        """部品ごとの頂点・面を 1 つの配列(頂点, 面の頂点番号, 面ごとの頂点数)に詰める。flip=面を裏返す。"""
        V = np.concatenate(Vs).astype(np.float32)
        k = np.r_[0, np.cumsum([len(v) for v in Vs])[:-1]]
        Q = [g.loops() for g in gs]
        L = np.concatenate([a + b for (a, _), b in zip(Q, k)])
        n = np.concatenate([q[1] for q in Q])
        st = np.r_[0, np.cumsum(n)[:-1]]
        if s.mirror:
            V[:, 0] *= -1
        if s.mirror != flip:  # 各面の頂点の順を逆にする
            L = L[np.repeat(st + n - 1, n) - (np.arange(len(L)) - np.repeat(st, n))]
        return V, L.astype(np.int32), n.astype(np.int32)

    def _mesh(s, tail, V, L, n, mats):
        me = bpy.data.meshes.new(s.joint.name + tail)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.ravel())
        me.loops.add(len(L))
        me.loops.foreach_set("vertex_index", L)
        me.polygons.add(len(n))
        me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(n)[:-1]].astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(n), bool))
        for m in mats:
            me.materials.append(m)
        me.update(calc_edges=True)
        if me.validate():
            print("壊れた面を直した:", me.name)
        return me

    def _line(s):
        """輪郭線の殻。表から見える面は消え、縁の外側だけが黒く残る。小さい部品ほど細くする。"""
        gs = [g for g, m in s.items if m not in NOLINE]
        if not gs:
            return None
        V = []
        for g in gs:  # 同じ位置の頂点(折れ目)は法線を平均し、殻に割れ目を作らない
            N = g.normals()
            q = np.round(g.V * 1e5).astype(np.int64) + (1 << 20)
            _, i = np.unique((q[:, 0] << 42) + (q[:, 1] << 21) + q[:, 2], return_inverse=True)
            A = unit(np.stack([np.bincount(i, N[:, a]) for a in range(3)], 1))[i]
            w = np.clip(.022 * np.linalg.norm(np.ptp(g.V, axis=0)), .35 * LINE, LINE)
            w = w if g.W is None else np.minimum(w, g.W)
            w = w * np.clip(agree(g, N) / .5, 0, 1)
            # 折れ目で頂点を分けてある形だけ、角の分を伸ばす
            V.append(g.V + A * (w / np.where(np.isnan(g.N[:, 0]), 1, np.clip((A * N).sum(1), .6, 1)))[:, None])
        return s._join(V, gs, True)


# ---------------------------------------------------------------- 向き
def basis(x, z, o=(0, 0, 0)):
    """外向き z・横 x の座標系。"""
    z = unit(z)
    x = np.asarray(x, float)
    x = unit(x - z * (x @ z))
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, o
    return M


FRONT = basis((1, 0, 0), (0, -1, 0))
LEFT = basis((0, 1, 0), (1, 0, 0))
BACK = basis((-1, 0, 0), (0, 1, 0))
TOP = basis((1, 0, 0), (0, 0, 1))
BOTTOM = basis((1, 0, 0), (0, 0, -1))
RIGHT = basis((0, -1, 0), (-1, 0, 0))


def ribbon(X, N, w, up=0.0):
    """点の列 X(面の外向き N)に沿って、面から up だけ浮いた幅 w の帯。溝や線を描く。"""
    X, N = np.array(X), np.array(N)
    e = unit(np.cross(N, unit(np.gradient(X, axis=0)))) * w / 2
    k = len(X)
    return Geo(np.concatenate([X + e + N * up, X - e + N * up]), [(i, k + i, k + i + 1, i + 1) for i in range(k - 1)],
        np.concatenate([N, N]))


def aim(z, o=(0, 0, 0)):
    z = Vector(np.asarray(z, float))
    return Matrix.Translation(Vector(np.asarray(o, float))) @ z.to_track_quat("Z", "Y").to_matrix().to_4x4()


def off(M, d):
    """座標系 M を外向きに d だけずらす。"""
    M = np.array(M).copy()
    M[:3, 3] += M[:3, 2] * d
    return M


# ---------------------------------------------------------------- 2D の輪郭
def fillet(A, B, C, f, K):
    """角 B を、角から f 離れた所から始まる超楕円で丸める。点と進行方向を返す。"""
    a, c = unit(np.subtract(A, B)), unit(np.subtract(C, B))
    th = np.linspace(0, math.pi / 2, K + 1)
    u, v = 1 - np.sin(th) ** (2 / G2), 1 - np.cos(th) ** (2 / G2)
    P = np.asarray(B, float) + f * (u[:, None] * a + v[:, None] * c)
    return P, unit(-((1 - v) ** (G2 - 1))[:, None] * a + ((1 - u) ** (G2 - 1))[:, None] * c)


def _edges(P):
    d = unit(np.roll(P, -1, 0) - P)
    return d, np.c_[d[:, 1], -d[:, 0]]


def inset(P, e):
    """反時計回りの多角形を内側へ e だけ平行移動。e を角ごとの配列にすると、辺の途中で幅が変わる。"""
    _, n = _edges(P)
    m = np.roll(n, 1, 0)
    return P - np.reshape(e, (-1, 1)) * (m + n) / np.maximum(1 + (m * n).sum(1, keepdims=True), .25)


def outset(Q, e, n=12):
    """内側の線 Q(面取りの折れ目など)と幅 e(角ごとの配列も可)から、inset(P, e) = Q になる外の輪郭 P を返す。"""
    P = Q = np.asarray(Q, float)
    for _ in range(n): P = Q + (P - inset(P, e))
    return P


def ring(P, f, e, K, segs):
    """e だけ内側の輪郭を(e は数か、角ごとの配列)、どの e でも同じ頂点数で返す(点, 外向き法線)。f=0 の角は点列のまま(弧やベルトの途中の点)。"""
    d, n = _edges(P)
    m = np.roll(n, 1, 0)
    dp = np.roll(d, 1, 0)
    Q = inset(P, e)
    k = len(P)
    out, nor = [], []
    raw = f < 1e-6
    turn = np.arctan2(dp[:, 0] * d[:, 1] - dp[:, 1] * d[:, 0], (dp * d).sum(1))
    L = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
    fe = np.maximum(f - e * np.tan(turn / 2), .3 * f + 5e-5)
    fe = np.where(raw, 0, np.minimum(fe, .48 * np.minimum(L, np.roll(L, 1))))
    for i in range(k):
        if raw[i]:
            p = Q[i:i + 1]
            out.append(Q[i])
            nor.append(unit(m[i] + n[i]))
        else:
            p, t = fillet(Q[i - 1], Q[i], Q[(i + 1) % k], fe[i], K)
            out += list(p)
            nor += [(b[1], -b[0]) for b in t]
        a, b = p[-1], Q[(i + 1) % k] - d[i] * fe[(i + 1) % k]
        for j in range(1, segs[i]):
            out.append(a + (b - a) * j / segs[i])
            nor.append(n[i])
    return np.array(out), np.array(nor)


def arc(a, b, c, n=10, p=2.1):
    """a から c へ、角 b に寄せた楕円弧の点列。隣の辺より大きな丸みはこれで書く。座標は px でも m でもよい。"""
    t = np.linspace(0, math.pi / 2, n + 1)
    u, v = np.cos(t) ** (2 / p), np.sin(t) ** (2 / p)
    a, b, c = (np.asarray(q[:2], float) for q in (a, b, c))
    X = a + (c - b) * (1 - u)[:, None] + (b - a) * v[:, None]
    return [(x, y, None) for x, y in X]


def profile(pts, K=3, dense=False):
    """断面の折れ線 [(a, b, 丸め)] → 点・左向き法線・道のり・角からの距離。dense なら直線部の途中にも点を置く。"""
    P = np.array([p[:2] for p in pts], float)
    f = [p[2] if len(p) > 2 else 0 for p in pts]
    k = len(P)
    X, N, D = [P[0]], [], []
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    t0 = unit(P[1] - P[0])
    N.append((-t0[1], t0[0]))
    D.append(min(.05, seg[0]))
    for i in range(1, k - 1):
        r = min(f[i], .45 * seg[i - 1], .45 * seg[i])
        if r < 1e-5:
            for t in (unit(P[i] - P[i - 1]), unit(P[i + 1] - P[i])):
                X.append(P[i])
                N.append((-t[1], t[0]))
                D.append(0)
        else:
            p, t = fillet(P[i - 1], P[i], P[i + 1], r, K)
            X += list(p)
            N += [(-b[1], b[0]) for b in t]
            D += [0] * len(p)
    t1 = unit(P[-1] - P[-2])
    X.append(P[-1])
    N.append((-t1[1], t1[0]))
    D.append(min(.05, seg[-1]))
    X, N, D = np.array(X), np.array(N), np.array(D, float)
    if dense:
        x, n, d = [X[0]], [N[0]], [D[0]]
        for i in range(1, len(X)):
            l = np.linalg.norm(X[i] - X[i - 1])
            if l > .012 and N[i] @ N[i - 1] > .9999:
                m = min(.03, l * .3)
                for a in (m / l, 1 - m / l):
                    x.append(X[i - 1] + (X[i] - X[i - 1]) * a)
                    n.append(N[i])
                    d.append(m)
            x.append(X[i])
            n.append(N[i])
            d.append(D[i])
        X, N, D = np.array(x), np.array(n), np.array(d)
    return X, N, np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))], D


def belt(cs, n=72):
    """円 (x, y, r) の集まりを、共通接線で包んだ輪郭。リンク板やカバーの基本形。"""
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    P = np.concatenate([np.c_[x + r * np.cos(th), y + r * np.sin(th)] for x, y, r in cs])
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    def half(Q):
        h = []
        for p in Q:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 1e-12:
                h.pop()
            h.append(tuple(p))
        return h
    a, b = half(P), half(P[::-1])
    return [(x, y, None) for x, y in a[:-1] + b[:-1]]


def circle(x, y, r, n=28):
    return [(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n), None) for i in range(n)]


def slot(x, y, w, h, f=None):
    f = min(w, h) * .5 if f is None else f
    return [(x - w / 2, y - h / 2, f), (x + w / 2, y - h / 2, f), (x + w / 2, y + h / 2, f), (x - w / 2, y + h / 2, f)]


def sym(half):
    """右半分(x>=0 を下から上へ)の輪郭を左右対称に閉じる。"""
    return list(half) + [(-x, y, *r) for x, y, *r in reversed(half) if x > 1e-9]


def _inside(p, polys):
    c = np.zeros(len(p), bool)
    for P in polys:
        a, b = P, np.roll(P, -1, 0)
        for (x0, y0), (x1, y1) in zip(a, b):
            if y0 != y1:
                c ^= ((y0 > p[:, 1]) != (y1 > p[:, 1])) & (p[:, 0] < (x1 - x0) * (p[:, 1] - y0) / (y1 - y0) + x0)
    return c


def _dist(p, polys, loop=True):
    """点から折れ線までの距離。loop=False なら、開いた線として測る。"""
    d = np.full(len(p), 9.0)
    for P in polys:
        a, b = (P, np.roll(P, -1, 0)) if loop else (P[:-1], P[1:])
        u = b - a
        t = np.clip(((p[:, None] - a) * u).sum(-1) / np.maximum((u * u).sum(-1), 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(p[:, None] - a - t[..., None] * u, axis=-1).min(1))
    return d


def _simple(P):
    """閉じた折れ線が自分と交わらないか。"""
    P = P[np.linalg.norm(np.roll(P, -1, 0) - P, axis=1) > 1e-6]
    A, B = P, np.roll(P, -1, 0)
    k = len(P)
    side = lambda a, b, c: (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    a, b, c, d = A[:, None], B[:, None], A[None], B[None]
    x = (side(a, b, c) * side(a, b, d) < -1e-16) & (side(c, d, a) * side(c, d, b) < -1e-16)
    i, j = np.nonzero(x)
    return not ((np.abs(i - j) > 1) & (np.abs(i - j) < k - 1)).any()


# ---------------------------------------------------------------- プレス外板
def skin(outline, t=.05, c=CHAMFER, r=EDGE, holes=(), h=.05, K=4, hole_r=.006, step=None, lines=(), edges=()):
    """輪郭 [(x, y, 角丸[, 面取りの幅の倍率])] の外板。表面が z=0、厚み t だけ -z へ。c=面取り(幅、または (幅, 深さ)。0 なら丸めだけ)。4 つ目の数を書いた角では、面取りの幅がその倍率になる(となりの角まで一定の割合で変わる)。このときは面取りの途中にも頂点を置くので、塗装のはげは縁の近くだけに出る。holes は輪郭の配列。
    step=(幅, 深さ) で縁に一段低い帯を付ける。lines=板の途中の折り目 [(点の列)]。この線に沿って(輪郭を横切る所にも)頂点と辺を置くので、あとの warp がここで板を折っても、角がぼけない。edges=そのうち、板の縁と同じように塗装がはげる線。細くて面取りが入らない輪郭では、面取りと丸めを交差しなくなるまで自動で縮める。"""
    outline = _notch(outline, lines, (c[0] if isinstance(c, tuple) else c) + 2.2 * r) if len(lines) else outline
    for i in range(9):
        g = _skin(outline, t, c, r, holes, h, K, hole_r, step, lines, edges)
        if g is not None:
            return g
        c, r, hole_r = (tuple(v * .72 for v in c) if isinstance(c, tuple) else c * .72), r * .72, hole_r * .72
        step = step and (step[0] * .72, step[1])
    raise ValueError(f"輪郭が細すぎるか交差している: {np.round([q[:2] for q in outline][:4], 3).tolist()} …")


def _notch(outline, lines, e, near=.004):
    """輪郭が線 lines を横切る所に、頂点を足す。すぐそば(near 以内)に曲線の途中の頂点があれば、それを動かす。角の丸みの中と、輪郭を e だけ内側へ寄せたときに角が動いてくる範囲には足さない。"""
    out = []
    A, B = (np.concatenate(q) for q in zip(*((l[:-1], l[1:]) for l in (np.asarray(l, float) for l in lines))))
    D = B - A
    P = np.array([q[:2] for q in outline], float)
    X = np.roll(P, -1, 0)
    P, X = (P, X) if (P[:, 0] * X[:, 1] - X[:, 0] * P[:, 1]).sum() > 0 else (P * (1, -1), X * (1, -1))
    d = unit(X - P)
    b = np.roll(d, 1, 0)
    W = [q[3] if len(q) > 3 else 1.0 for q in outline]
    keep = [max(q[2], .3 * q[2] + e * k * w) if len(q) > 2 and q[2] else 0
        for q, w, k in zip([(*q[:3], .01)[:3] for q in outline], W,
            np.tan(np.arctan2(b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0], (b * d).sum(1)) / 2))]
    for q, n, f, g, wa, wb in zip(outline, [*outline[1:], outline[0]], keep, [*keep[1:], keep[0]], W, [*W[1:], W[0]]):
        a, b = np.array(q[:2], float), np.array(n[:2], float)
        L = float(np.linalg.norm(b - a))
        out.append(list(q))
        if L < 1e-6: continue
        u = (b - a) / L
        w = A - a
        k = u[0] * D[:, 1] - u[1] * D[:, 0]
        k = np.where(np.abs(k) < 1e-12, np.inf, k)
        x, y = (w[:, 0] * D[:, 1] - w[:, 1] * D[:, 0]) / k, (w[:, 0] * u[1] - w[:, 1] * u[0]) / k
        m = min(near, L / 2)
        for i, d in enumerate(sorted({round(float(v), 5) for v in x[(y >= 0) & (y <= 1) & (x >= f) & (x <= L - g)]})):
            v = [*(a + u * d), None, wa + (wb - wa) * d / L]
            if i == 0 and not f and d < m: out[-1] = v
            elif g or L - d > m: out.append(v)
    return out


def _fill(polys, h, gap):
    """輪郭 polys の中に置く、間隔 h の格子点。輪郭から gap より近い点は除く。"""
    (x0, y0), (x1, y1) = polys[0].min(0), polys[0].max(0)
    G = np.stack(np.meshgrid(np.arange(x0 + h / 2, x1, h), np.arange(y0 + h / 2, y1, h)), -1).reshape(-1, 2)
    return G[_inside(G, polys) & (_dist(G, polys) > gap)] if len(G) else G


def _skin(outline, t, c, r, holes, h, K, hole_r, step, lines, edges):
    def prep(o):
        P = np.array([q[:2] for q in o], float)
        f = np.array([(q[2] or 0) if len(q) > 2 else .01 for q in o], float)
        w = np.array([q[3] if len(q) > 3 else 1. for q in o], float)
        if signed(P) < 0:
            P, f, w = P[::-1], f[::-1], w[::-1]
        return P, f, w, K, [max(1, int(np.ceil(l / h))) for l in np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)]
    c, cz = c if isinstance(c, tuple) else (c, c)
    pr = [(0, -t, 0), (0, -cz, r), (c, 0, r), (c + 2.2 * r, 0, 0)] if c else [(0, -t, 0), (0, 0, r), (2.2 * r, 0, 0)]
    if step:
        w, dz = step
        pr = [(0, -t, 0), (0, -c - dz, r), (c, -dz, r), (c + w, -dz, r * .5), (c + w + dz, 0, r * .6), (c + w + dz + 2 * r, 0, 0)]
    V, N, F, D, loops, k = [], [], [], [], [], 0
    def rim(o, pr, sg):
        nonlocal k
        P, f, w, kk, segs = prep(o)
        X, M, _, dd = profile(pr, dense=len(o[0]) > 3)
        m = 0
        first = k
        for (e, z), (ne, nz), dv in zip(X, M, dd):
            p, n = ring(P, f, sg * e * w, kk, segs)
            m = len(p)
            V.append(np.c_[p, np.full(m, z)])
            N.append(np.c_[-ne * sg * n, np.full(m, nz)])
            D.append(np.full(m, dv))
            k += m
        for j in range(len(X) - 1):
            for i in range(m):
                q = (first + j * m + i, first + j * m + (i + 1) % m, first + (j + 1) * m + (i + 1) % m, first + (j + 1) * m + i)
                F.append(q if sg > 0 else q[::-1])
        loops.append((k - m, p, first, m))
    rim(outline, pr, 1)
    for o in holes:
        rim(o, [(0, -t, 0), (0, 0, hole_r), (2.2 * hole_r, 0, 0)], -1)
    # 面の内側: 縁の輪郭 + 格子点を制約付きドロネーで三角形にする
    polys = [l[1] for l in loops]
    if not all(_simple(p) for p in polys) or (len(polys) > 1 and not _inside(np.concatenate(polys[1:]), polys[:1]).all()):
        return None
    G = _fill(polys, h, .45 * h)
    fold = []
    for l in lines:  # 折り目の線のうち、縁の面取りより内側の区間
        l = np.asarray(l, float)
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        x = np.linspace(0, a[-1], int(a[-1] / min(h, .02)) + 2)
        l = np.stack([np.interp(x, a, l[:, i]) for i in (0, 1)], 1)
        ok = _inside(l, polys) & (_dist(l, polys) > .006)
        fold += [q for q in np.split(l, np.nonzero(np.diff(ok.astype(int)))[0] + 1) if len(q) > 1
            and _inside(q[len(q) // 2][None], polys)[0] and _dist(q[len(q) // 2][None], polys)[0] > .006]
    if fold and len(G): G = G[_dist(G, fold, False) > .45 * h]
    B = np.concatenate(polys)
    idx = np.concatenate([np.arange(l[0], l[0] + l[3]) for l in loops])
    E, s0 = [], 0
    for l in loops:
        E += [(s0 + i, s0 + (i + 1) % l[3]) for i in range(l[3])]
        s0 += l[3]
    for q in fold:  # 線の両端は、いちばん近い縁の頂点につなぐ
        E += [(s0 + i, s0 + i + 1) for i in range(len(q) - 1)]
        for i in (0, len(q) - 1):
            e = np.linalg.norm(B - q[i], axis=1)
            j = int(e.argmin())
            E += [(j, s0 + i)] if e[j] < h else []
        s0 += len(q)
    pts = np.concatenate([B, *fold, G])
    res = geometry.delaunay_2d_cdt([Vector(p) for p in pts], E, [], 0, 1e-7, True)
    W = np.array([tuple(v) for v in res[0]])
    src = [q[0] if q else -1 for q in res[3]]
    T3 = np.array([f for f in res[2] if len(f) == 3])
    T3 = T3[_inside(W[T3].mean(1), polys)]
    q = W[T3]
    e = np.linalg.norm(q - np.roll(q, 1, 1), axis=2).max(1)
    u, w = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    T3 = T3[np.abs(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) > 3e-6 * e]
    gid = {}  # 縁の 3 点が一直線に並んだ、面積の無い三角形は捨てる
    def vid(i):
        o = src[i]
        if 0 <= o < len(B):
            return idx[o]
        if i not in gid:
            gid[i] = k + len(gid)
        return gid[i]
    tri = [tuple(vid(i) for i in f) for f in T3]
    if gid:
        g = W[list(gid)]
        V.append(np.c_[g, np.zeros(len(g))])
        N.append(np.tile((0., 0, 1), (len(g), 1)))
        D.append(np.minimum(_dist(g, polys), _dist(g, edges, False)) if len(edges) else _dist(g, polys))
        k += len(g)
    F += tri
    V, N, D = np.concatenate(V), np.concatenate(N), np.concatenate(D)
    # 裏面
    b = sorted({i for f in tri for i in f})
    mp = {i: k + j for j, i in enumerate(b)}
    Vb = V[b].copy()
    Vb[:, 2] = -t
    V = np.concatenate([V, Vb])
    N = np.concatenate([N, np.tile((0., 0, -1), (len(b), 1))])
    D = np.r_[D, np.ones(len(b))]
    if any(st + i not in mp for st, _, _, m in loops for i in range(m)): return None  # 縁が折り返していて、三角形に使われない頂点がある
    F += [tuple(mp[i] for i in f[::-1]) for f in tri]
    for li, (st, _, first, m) in enumerate(loops):
        for i in range(m):
            q = (mp[st + i], mp[st + (i + 1) % m], first + (i + 1) % m, first + i)
            F.append(q if li == 0 else q[::-1])
    return Geo(V, F, N, D, V[:, :2])


def crown(Rx, Ry=None, c=(0, 0)):
    """外板に張りを付ける(z 方向の放物面)。R は曲率半径 m。同じ crown を隣の板にも使えば必ずつながる。"""
    Ry = Ry or Rx
    def fn(V):
        V = V.copy()
        V[:, 2] -= (V[:, 0] - c[0]) ** 2 / (2 * Rx) + (V[:, 1] - c[1]) ** 2 / (2 * Ry)
        return V
    return fn


def rim(outline, w, depth, soft=.3):
    """輪郭から幅 w の帯を、縁に向かって depth だけ落とす。盾やヘルメットの縁の回り込み。soft=折れ目のなめらかさ(w に対する比)。depth は V→落とす量 の関数でもよい。
    分割した板すべてに同じものを掛けると、縁の面が板をまたいでつながる。"""
    P = np.array([p[:2] for p in outline], float)
    f = [p[2] if len(p) > 2 and p[2] else 0 for p in outline]
    if signed(P) < 0:
        P, f = P[::-1], f[::-1]
    Q, _ = ring(P, np.array(f, float), 0, 10, [1] * len(P))
    def fn(V):
        d = _dist(V[:, :2], [Q]) * np.where(_inside(V[:, :2], [Q]), 1, -1)
        u = 1 - d / w
        V = V.copy()
        V[:, 2] -= (depth(V) if callable(depth) else depth) * .5 * (u + np.sqrt(u * u + soft * soft * .25))
        return V
    return fn


def power_crown(ax, ay, bx, by, nx=3.0, ny=2.5, c=(0, 0)):
    """中央は平ら、端に近いほど強く落ちる張り。中心から (bx, by) の位置で (ax, ay) だけ落ちる。"""
    def fn(V):
        V = V.copy()
        V[:, 2] -= ax * np.abs((V[:, 0] - c[0]) / bx) ** nx + ay * np.abs((V[:, 1] - c[1]) / by) ** ny
        return V
    return fn


def dome(rx, ry, rz, p=2.35):
    """平面の型紙(極を中心とする等距離図法)を超楕円体に張る。ヘルメット形の殻。p=2 で楕円体、大きいほど四角い。型紙の輪郭は dome_rim で作る。"""
    R0 = (rx + ry + rz) / 3
    def fn(V):
        rho = np.maximum(np.hypot(V[:, 0], V[:, 1]), 1e-9)
        t = rho / R0
        w = (np.abs(np.sin(t)) ** p + np.abs(np.cos(t)) ** p) ** (-1 / p)
        q = np.sin(t) * w / rho
        z = V[:, 2]
        return np.stack([V[:, 0] * q * (rx + z), V[:, 1] * q * (ry + z), np.cos(t) * w * (rz + z)], 1)
    return fn


def dome_rim(rows, rx, ry, rz, step=10, p=2.35):
    """すその線 [(方位°, 中心からの高さ, 角丸)] → dome の型紙の輪郭。方位 0=正面(-Y)、90=機体の左(+X)。同じ高さの区間は円弧に沿って刻む。"""
    R0 = (rx + ry + rz) / 3
    out = []
    for i, (a, z, f) in enumerate(rows):
        b, zb, _ = rows[(i + 1) % len(rows)]
        b = b + 360 if b < a else b
        k = max(1, int((b - a) / step))
        for j in range(k):
            u = a + (b - a) * j / k
            c = np.clip((z + (zb - z) * j / k) / rz, -1, 1)
            t = math.atan2((1 - abs(c) ** p) ** (1 / p), c) * R0
            out.append((t * math.sin(math.radians(u)), -t * math.cos(math.radians(u)), f if j == 0 else None))
    return out


def hood(x0, rx, R, p=2.1):
    """平面の型紙 (s, a) を「筒＋片側だけ丸めた端」に巻く。s=軸に沿った長さ, a=周方向の長さ(正面 -Y が 0、上が +)。x0 までが半径 R の筒、その先は横半径 rx の楕円体で閉じる。肩当て・ひざ当ての殻。
    型紙の座標は hood_uv(軸位置 x, 角度°) で作る。"""
    L = (rx + R) / 2
    def fn(V):
        t = np.maximum(V[:, 0] - x0, 0) / L
        w = (np.abs(np.sin(t)) ** p + np.abs(np.cos(t)) ** p) ** (-1 / p)
        r = (R + V[:, 2]) * np.cos(t) * w
        x = np.where(V[:, 0] > x0, x0 + (rx + V[:, 2]) * np.sin(t) * w, V[:, 0])
        a = V[:, 1] / R
        return np.stack([x, -r * np.cos(a), r * np.sin(a)], 1)
    fn.uv = lambda x, deg: (x if x <= x0 else x0 + L * float(np.interp((x - x0) / rx, *_arcs(p))), math.radians(deg) * R)
    return fn


class Cup:
    """深絞りの殻。なだらかな底 w = cap(u, v) のまわりを、線 line で折り返して縁の壁を立てた、1 枚ものの外板。肩当て・ヘルメット・カバーなど、面と縁がひと続きの物に使う。fn として warp や shell に渡す。
    型紙は平らな (u, v)。線の内側は、底を真正面から見た形そのまま。hood や dome と違って極が無いので、切れ込みや窓の直線がまっすぐ写る。線の外側は、線からの距離が壁の深さになる。脚・切れ込み・壁の下の縁を、1 本の輪郭で書ける。
    line=折り目の点の列(外側が左になる向きの、外へふくらんだ線。開いた線でよいが、輪郭の外まで延ばしておく)  r=折り目の丸み  draft=壁の開き(抜き勾配。深さ 1 に対する比)
    厚みは、底でも壁でも一定。wall(off) は、同じ線を off だけ外へ広げた、壁だけの面。外に重ねる板や、裏の骨に使う。folds と edges は、skin の lines と edges に渡す線(縁の折り目と、線の角から壁を縦に走る折り目)。"""
    def __init__(s, line, cap, r=.012, draft=0.0, n=600):
        P = np.asarray(line, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        t = np.linspace(0, d[-1], n)
        s.P = np.stack([np.interp(t, d, P[:, i]) for i in (0, 1)], 1)
        s.T = unit(np.gradient(s.P, axis=0))
        s.N = np.c_[-s.T[:, 1], s.T[:, 0]]
        g = t[1]
        s.K = np.maximum(-(np.gradient(s.T, g, axis=0) * s.N).sum(1), 0)
        s.s, s.cap, s.r, s.draft = t - d[-1] / 2, cap, r, draft
        w = int(.05 / g)
        # 裏側へ厚みを付ける向き。きつい角の裏で面が交差しないように、ならしておく
        s.I = unit(np.stack([np.convolve(np.pad(s.N[:, i], w, "edge"), np.ones(2 * w + 1) / (2 * w + 1), "valid") for i in (0, 1)], 1))
        k = np.flatnonzero(s.K > 1 / .06)
        # 線の角(曲がりの半径 6cm 未満で、11° より大きく曲がる所)。曲がる角度を 4 等分した位置
        s.bends = [float(np.interp(a, np.cumsum(s.K[q]), s.s[q])) for q in np.split(k, np.flatnonzero(np.diff(k) > 3) + 1) if len(q) > 2
            and s.K[q].sum() * g > .2 for a in np.linspace(0, s.K[q].sum(), 5)]

    def at(s, x, *A): return [np.stack([np.interp(x, s.s, a[:, i]) for i in (0, 1)], 1) for a in A]

    def near(s, Q):
        """型紙の点 → (折り目のいちばん近い点の道のり, 折り目からの距離(外が +))。"""
        A = s.P[:-1]
        D = s.P[1:] - A
        t = np.clip(((Q[:, None] - A) * D).sum(2) / (D * D).sum(1), 0, 1)
        e = Q[:, None] - A - t[..., None] * D
        i = (e * e).sum(2).argmin(1)
        k = np.arange(len(Q))
        x = s.s[i] + (s.s[i + 1] - s.s[i]) * t[k, i]
        e = e[k, i]
        o = (e * s.N[i]).sum(1) > 0
        for _ in range(8):  # 外側では、角の近くの点が 1 点に集まらないように、線をなめらかな曲線とみなして解き直す
            P, T, N = s.at(x[o], s.P, s.T, s.N)
            q = Q[o] - P
            x[o] = np.clip(x[o] + (q * T).sum(1) / (1 + np.interp(x[o], s.s, s.K) * np.maximum((q * N).sum(1), 0)), s.s[0], s.s[-1])
        P, = s.at(x, s.P)
        return x, np.linalg.norm(Q - P, axis=1) * np.where(o, 1, -1)

    def low(s, q, d):
        """底を、面に垂直に d だけ下げた高さ。"""
        f, (u, v), h = s.cap, q.T, 1e-4
        return f(u, v) - d * np.sqrt(1 + ((f(u + h, v) - f(u - h, v)) / (2 * h)) ** 2 + ((f(u, v + h) - f(u, v - h)) / (2 * h)) ** 2)

    def __call__(s, V):
        Q, d = V[:, :2], -V[:, 2]
        x, e = s.near(Q)
        c, n, k = s.at(x, s.P, s.N, s.I)
        m = np.maximum(s.r, d + .004)
        th = np.clip((e + m) / (2 * m), 0, 1) * math.pi / 2
        b = c - d[:, None] * k
        top = s.cap(*c.T)  # 折り目は半径 r の丸み。裏側(d > 0)では、その分だけ角がきつくなる
        q = np.where((e < -m)[:, None], Q, c + np.where(e > m, s.draft * (e - m), m * np.sin(th) - m)[:,
                None] * n - (d * np.sin(th))[:, None] * k)
        return np.c_[q, np.where(e > m, top - e, s.low(q, d) - (s.low(b, d) - top + m) * (1 - np.cos(th)))]

    def wall(s, off=0.0, taper=0.0, w0=0.0):
        """壁だけの面の fn。型紙は (高さ w, 折り目に沿った道のり。真ん中が 0)。折り目を off + taper*(w0 - w) だけ外へ広げた筒。"""
        def fn(V):
            P, N, I = s.at(V[:, 1], s.P, s.N, s.I)
            return np.c_[P + (off + taper * (w0 - V[:, 0]) + np.maximum(V[:, 2], 0))[:, None] * unit(N) + np.minimum(V[:, 2], 0)[:,
                    None] * unit(I), V[:, 0]]
        fn.folds = [np.array(((-2.0, x), (2.0, x))) for x in s.bends]
        return fn

    def lay(s, w, x):
        """壁の上の点(高さ w, 道のり x)の、型紙の (u, v)。"""
        P, N = s.at([x], s.P, s.N)
        return P[0] + unit(N[0]) * (float(s.cap(*P[0])) - w)

    edges = property(lambda s: [s.P])

    @property
    def folds(s):
        P, N = s.at(np.array(s.bends), s.P, s.N) if s.bends else ((), ())
        return [s.P + s.N * e for e in s.r * np.array((-3.5, -2, -1, -.5, 0, .5, 1, 2, 3.5))] + [p + n * np.array(((s.r * 1.5,), (.4,)))
            for p, n in zip(P, N)]


def _arcs(p):
    t = np.linspace(0, math.pi / 2, 400)
    w = (np.abs(np.sin(t)) ** p + np.abs(np.cos(t)) ** p) ** (-1 / p)
    return np.sin(t) * w, t


def roll(R, axis="y", c=0.0):
    """平らな板を半径 R の円筒に巻く。面内の長さは変わらない(板金の曲げ = 可展面)。axis は円筒の軸。"""
    i, = [0] if axis == "y" else [1]
    def fn(V):
        V = V.copy()
        a = (V[:, i] - c) / R
        q = R + V[:, 2]
        V[:, i] = c + q * np.sin(a)
        V[:, 2] = q * np.cos(a) - R
        return V
    return fn


class Bend:
    """板金を、鉛直な曲げ線で順に折った面(可展面)。path=[(x, y, 曲げ半径)] は、上から見た折れ線。進む向きの右側が表。角の丸い箱の前面から側面へ、1 枚でつながる外板に使う。
    型紙の座標は (曲げに沿った長さ s, 高さ z, 表への厚み)。  uv(V, px …) が原画の px を面に落とした型紙の点(("s", s, z) と書いた点は、型紙の座標のまま)、panel(…) が曲げ終わった板。
    lean=(dx, dy): 面全体の傾き。高さ z の所が (dx, dy)*z だけずれる。"""
    def __init__(s, path, step=12, lean=(0, 0)):
        s.lean = np.array((*lean, 0.0))
        P = [np.array(p[:2], float) for p in path]
        R = [p[2] if len(p) > 2 else 0.0 for p in path]
        s.seg, a, l = [], P[0], 0.0  # (s の始まり, 終わり, 始点 か 中心, 向き か 始めの角度, 曲げ半径 か None, 回る向き)
        for i in range(1, len(P)):
            u = unit(P[i] - P[i - 1])
            if i + 1 < len(P) and R[i] > 0:
                v = unit(P[i + 1] - P[i])
                th = math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
                g = 1 if th > 0 else -1
                t = R[i] * math.tan(abs(th) / 2)
                b = P[i] - u * t
                L = float(np.linalg.norm(b - a))
                s.seg.append((l, l + L, a, u, None, 0))
                l += L
                c = b + g * R[i] * np.array((-u[1], u[0]))
                q = b - c
                s.seg.append((l, l + R[i] * abs(th), c, math.atan2(q[1], q[0]), R[i], g))
                l += R[i] * abs(th)
                a = P[i] + v * t
            else:
                L = float(np.linalg.norm(P[i] - a))
                s.seg.append((l, l + L, a, u, None, 0))
                l += L
                a = P[i]
        s.L = l
        s.cuts = sorted({round(float(x), 5) for q in s.seg if q[4]
                for x in np.linspace(q[0], q[1], max(2, int(abs(q[1] - q[0]) / q[4] / math.radians(step)) + 2))} | {round(q[1], 5)
                for q in s.seg[:-1]})
        d = np.array([0.0, *s.cuts, l])
        s.line = np.c_[d, s(np.c_[d, d * 0, d * 0])[:, :2]]

    def __call__(s, V, up=0.0):
        V = np.asarray(V, float)
        O = np.zeros_like(V)
        O[:, 2] = V[:, 1]
        w = V[:, 2] + up
        e = np.array([q[1] for q in s.seg[:-1]])
        k = np.searchsorted(e, V[:, 0])
        for i, (a, b, c, d, r, g) in enumerate(s.seg):
            m = k == i
            if r is None: O[m, :2] = c + np.outer(V[m, 0] - a, d) + np.outer(w[m], (d[1], -d[0]))
            else:
                th = d + g * (V[m, 0] - a) / r
                q = np.maximum(r + g * w[m], r * .02)
                O[m, :2] = c + np.stack([np.cos(th), np.sin(th)], 1) * q[:, None]
        return O + V[:, 1:2] * s.lean

    def uv(s, V, *px):
        """原画の px(Lens の視線)を面に落とした、型紙の点 (s, z)。"""
        out = []
        A, B = s.line[:-1], s.line[1:]
        D = B[:, 1:] - A[:, 1:]
        ext = np.zeros((len(A), 2))
        ext[0, 0], ext[-1, 1] = .4, .4
        for p in px:
            if isinstance(p[0], str):
                out.append(p[1:3])
                continue
            o, d = V(p)
            o, d = o - s.lean * o[2], d - s.lean * d[2]
            den = d[0] * D[:, 1] - d[1] * D[:, 0]
            w = A[:, 1:] - o[:2]
            t = (w[:, 0] * D[:, 1] - w[:, 1] * D[:, 0]) / den
            u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
            n = np.linalg.norm(D, axis=1)
            face = d[0] * D[:, 1] - d[1] * D[:, 0] < 0
            miss = np.where(face, np.maximum(np.maximum(-ext[:, 0] - u * n, u * n - n - ext[:, 1]), 0), np.inf)
            i = int(np.argmin(np.where(miss < 1e-6, t, 1e3 + miss * 1e3)))  # 角の丸みで輪郭がわずかに外れた px は、見えるいちばん端に寄せる
            if miss[i] > .05:
                raise ValueError(f"px {tuple(p[:2])} の視線は、この曲げ板の表に当たらない(いちばん近い所で {miss[i]:.3f}m 外)")
            u = np.clip(u, -ext[:, 0] / n, 1 + ext[:, 1] / n)
            t = np.where(miss[i] > 1e-6, ((A[:, 1:] + D * u[:, None] - o[:2]) @ d[:2]) / (d[:2] @ d[:2]), t)
            out.append((A[i, 0] + (B[i, 0] - A[i, 0]) * u[i], o[2] + d[2] * t[i]))
        return np.array(out)

    def panel(s, Q, t=.04, c=CHAMFER, r=EDGE, f=.010, up=0.0, holes=(), **kw):
        """型紙の輪郭 Q=[(s, z[, 角丸])] の板を切り出して曲げる。"""
        g = skin([(q[0], q[1], q[2] if len(q) > 2 else f) for q in Q], t=t, c=c, r=r, holes=holes, **kw)
        return tri(slices(g, s.cuts, 0)).warp(lambda V: s(V, up))


def fold(g, p, n, deg, r=.02, step=12):
    """平らな板 g(skin の形)を、型紙の点 p を通る線で折る。n=線に直角な、折れていく側の向き。そちら側が裏(-z)へ deg° 回る。斜めの折り目も書ける。
    折り返しの先にまた折り返しがあるときは、外側から順に折る。r=表の曲げ半径。板の厚みより大きくする(小さいと、裏がつぶれる)。"""
    n = unit(np.asarray(n, float))
    th = math.radians(deg)
    l = r * th
    R = np.eye(4)
    R[:2, 0], R[:2, 1], R[:2, 3] = n, (-n[1], n[0]), np.asarray(p[:2], float) - n * l / 2
    def bend(V):
        x, z = V[:, 0], V[:, 2]
        f = np.clip(x / l, 0, 1) * th
        q = np.where(x > 0, np.maximum(r + z, r * .02), r + z)
        e = np.minimum(x, 0) + np.maximum(x - l, 0)
        return np.c_[q * np.sin(f) + e * np.cos(f), V[:, 1], q * np.cos(f) - r - e * np.sin(f)]
    g = tri(slices(g.at(np.linalg.inv(R)), np.linspace(0, l, int(deg / step) + 2), 0)).warp(bend).at(R)
    g.W = hollow(g)
    return g


# ---------------------------------------------------------------- 削り出し
def sound(make, V, c, r, slack=2e-3):
    """面取り c・丸め r の形 make(c, r) → (形, 面が全部おもてを向いているか) を作り、破綻がなければ返す。面取りは角を削るだけなので、元の大きさ V からはみ出したら計算の破綻(ほぼ平行な辺の角で、頂点が遠くへ飛ぶ)。
    薄い所に広すぎる面取りをすると、面の輪郭が自分と交わって裏返る。どちらの場合も、起きなくなるまで c と r を小さくして作り直す。"""
    V = np.asarray(V, float)
    lo, hi = V.min(0) - slack, V.max(0) + slack
    for k in (1, .8, .6, .4, .2, 0):
        g, ok = make(c * k, r * k)
        if ok and np.isfinite(g.V).all() and (g.V >= lo).all() and (g.V <= hi).all(): return g
    return g


def _faces_ok(bm):
    """辺が 5 本以上の面(へこんでいることがある)が、自分と交わっていないか。"""
    bm.normal_update()
    for f in bm.faces:
        if len(f.verts) > 4 and f.calc_area() > 1e-6:
            P = np.array([v.co for v in f.verts])
            d = np.roll(P, -1, 0) - P
            if not _upright(P, d, np.array(f.normal)): return False
    return True


def inner_ring(bm, w, ratio, least):
    """広い面の内側に一回り小さい輪を足す。角までの距離(塗装はげ・こすれ用)が面の真ん中まで 0 のまま補間されるのを防ぐ。
    輪の幅は、どの辺も裏返らない範囲(辺の長さ ÷ 両端の角の半分の余接の和)に収め、できる多角形が裏返らない(へこんだ面で輪どうしがぶつからない)ことも、足す前に確かめる。だめなら幅を狭め、それでもだめなら、縁から離れた点を置いて割り直す。"""
    bm.normal_update()
    for f in list(bm.faces):
        a, q = f.calc_area(), f.calc_perimeter() / 2
        thin = a <= least * q
        if thin and len(f.verts) < 6: continue
        P = np.array([v.co for v in f.verts])
        n = np.array(f.normal)
        d = np.roll(P, -1, 0) - P
        if thin:  # 輪は要らないが、角の多い細い面は、そのままだと三角形に割るとき裏返ることがある
            if not _upright(P, d, n): _split(bm, f, P, n)
            continue
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        d = d / L[:, None]
        e = np.roll(d, 1, 0)
        t = np.arctan2(np.cross(e, d) @ n, (e * d).sum(1))
        g = np.tan(np.clip(t, -3.0, 3.0) / 2)
        s = g + np.roll(g, -1)
        m = s > 1e-6
        lim = (L[m] / s[m]).min() if m.any() else 9.0  # 曲がり角 t の角の、内角の半分の余接 = tan(t/2)
        k = min(w, ratio * a / q, .7 * lim)
        A, B = np.cross(n, e), np.cross(n, d)
        o = (A + B) / np.maximum(1 + (A * B).sum(1), .02)[:, None]
        while k > .002 and not _upright(P + o * k, d, n): k *= .6
        if k > .002:
            bmesh.ops.inset_individual(bm, faces=[f], thickness=k, depth=0, use_even_offset=True)
        elif not _split(bm, f, P, n, w) and not _upright(P, d, n): _split(bm, f, P, n)


def _split(bm, f, P, n, w=0.0):
    """面 f(角 P, 法線 n)を三角形に割り直す(ドロネー分割。針のように細い所があっても裏返らない)。w があれば、縁から w 離れた点を縁に沿って置いてから割る(輪を足せない込み入った面で、塗装はげが真ん中を横切らないように)。縁の頂点は増えないので、隣の面とのつながりは変わらない。割れたら True。"""
    M = np.array(aim(Vector(n), Vector(P[0])))
    Q = (P - M[:3, 3]) @ M[:3, :2]
    k = len(Q)
    keep = []
    if w:
        d = np.roll(Q, -1, 0) - Q
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        u = d / L[:, None]
        X = []
        for q, l, t in zip(Q, L, u):
            X += [q + t * (l * (i + .5) / max(1, round(l / .06))) + np.array((-t[1], t[0])) * w for i in range(max(1, round(l / .06)))]
        X = np.array(X)
        a = np.clip(((X[:, None] - Q) * u).sum(2), 0, L)
        far = np.linalg.norm(X[:, None] - Q - a[..., None] * u, axis=2).min(1) > .8 * w
        for x in X[far & _inside(X, [Q])]:
            if all(np.hypot(*(x - y)) > .5 * w for y in keep): keep.append(x)
        if not keep: return False
    V, _, T, _, _, _ = geometry.delaunay_2d_cdt([Vector(q) for q in [*Q, *keep]], [(i, (i + 1) % k) for i in range(k)],
        [list(range(k))], 1, 1e-6)
    if len(V) != k + len(keep): return False  # 縁どうしが交わる。元のまま使う
    vs = list(f.verts) + [bm.verts.new(M[:3, :2] @ np.array(v) + M[:3, 3]) for v in V[k:]]
    bm.faces.remove(f)
    for t in T:
        try: bm.faces.new([vs[i] for i in t])
        except ValueError: pass
    bm.normal_update()
    return True


def _upright(Q, d, n):
    """多角形 Q(もとの辺の向き d, 法線 n)が、どこも裏返っていないか。辺の向きが保たれ、Blender が三角形に割っても全部おもてを向くこと。右側の部品は鏡写し(頂点は逆順)で割り方が変わるので、両方を見る。"""
    if (((np.roll(Q, -1, 0) - Q) * d).sum(1) <= 0).any(): return False
    a0 = float(np.cross(Q, np.roll(Q, -1, 0)).sum(0) @ n)
    b = bmesh.new()
    X = np.r_[Q, (Q * (-1, 1, 1))[::-1]]
    k = len(Q)
    v = [b.verts.new(q) for q in X]
    b.verts.index_update()
    b.faces.new(v[:k])
    b.faces.new(v[k:])
    b.normal_update()
    T = np.array([[l.vert.index for l in t] for t in b.calc_loop_triangles()])
    b.free()
    c = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    r = T[:, 0] >= k
    c = (c * np.where(r[:, None], (-1, 1, 1), 1)) @ n
    # 座標は倍精度の X で計算する(bmesh の座標は単精度で、まっすぐな辺の上の点を裏返りと間違える)
    return bool((c > -1e-9).all() and all(abs(c[q].sum() - a0) < 1e-6 + .002 * abs(a0) for q in (r, ~r)))


def weld(bm, d=1e-5):
    """d(m)より近い頂点を 1 つにし、つぶれた面を消す。"""
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=d)
    bmesh.ops.dissolve_degenerate(bm, dist=d, edges=bm.edges)


def bevel(bm, w, lo, seg=1, convex=False):
    """折れ目が lo(rad)より大きい辺を、幅 w で削る。seg=1 は平らな面取り、2 以上は超楕円の丸め。convex=True は出っ張った角だけ。削る辺があったか、を返す。"""
    E = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > lo and (not convex or e.is_convex)]
    if E:
        bmesh.ops.bevel(bm, geom=E, offset=w, offset_type="OFFSET", segments=seg, affect="EDGES", clamp_overlap=True,
            **({} if seg == 1 else dict(profile=2 ** (-2 / G2))))
    return bool(E)


class Billet:
    """平面 n・x <= d の共通部分としての凸ブロック。cut=面取り, split=継ぎ目で 2 部品に分ける。"""
    def __init__(s, planes):
        s.P = [(unit(n), float(d)) for n, d in planes]

    @staticmethod
    def box(x0, x1, y0, y1, z0, z1):
        return Billet([((1, 0, 0), x1), ((-1, 0, 0), -x0), ((0, 1, 0), y1), ((0, -1, 0), -y0), ((0, 0, 1), z1), ((0, 0, -1), -z0)])

    @staticmethod
    def prism(poly, lo, hi, M=None, c=0.0, c_lo=None):
        """凸多角形 poly を z=lo..hi に押し出す。c=表側の面取り, c_lo=裏側。M で向きを与える。"""
        P = ccw(np.array([p[:2] for p in poly], float))
        d, n = _edges(P)
        w = np.roll(d, -1, 0)
        z = d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0]
        if (z < -1e-3).any():
            raise ValueError(f"Billet.prism は凸多角形だけ。へこんだ角: {np.round(np.roll(P, -1, 0)[z < -1e-3], 3).tolist()}")
        c_lo = c if c_lo is None else c_lo
        L = [((0, 0, 1), hi), ((0, 0, -1), -lo)]
        for p, m in zip(P, n):
            L.append(((*m, 0), p @ m))
            for q, z, sg in ((c, hi, 1), (c_lo, lo, -1)):
                if q:
                    a = unit((*m, sg))
                    L.append((a, a @ np.array((*(p - m * q), z))))
        b = Billet(L)
        return b.at(M) if M is not None else b

    @staticmethod
    def hull(pts, flat=.007, turn=16):
        """点の集まりを包む凸ブロック。丸い座から四角い台へつなぐ台座など、上下で形が違う塊や、原画から測った角を結ぶ装甲に使う。
        測った点には 1〜2px の読み取り誤差があり、1 枚の面のつもりの 4 点が同じ平面に載らず、三角形の折れ目ができる。そこで、隣り合う面を、点からのずれが flat m・向きの差が turn 度に収まる範囲で、誤差の小さい組から順に 1 枚の平面へまとめる。"""
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in np.asarray(pts, float)]
        bmesh.ops.convex_hull(bm, input=vs)
        bm.normal_update()
        bm.verts.index_update()
        bm.faces.index_update()
        V = np.array([v.co for v in bm.verts])
        C = {f.index: (np.array(f.normal) * f.calc_area(), {v.index for v in f.verts}) for f in bm.faces if f.calc_area() > 1e-8}
        ad = {i: set() for i in C}
        for e in bm.edges:
            k = [f.index for f in e.link_faces if f.index in C]
            if len(k) == 2:
                ad[k[0]].add(k[1])
                ad[k[1]].add(k[0])
        bm.free()
        lim = math.cos(math.radians(turn))

        def cost(i, j):
            n = unit(C[i][0] + C[j][0])
            h = V[list(C[i][1] | C[j][1])] @ n
            return (h.max() - h.min()) / 2 if min(n @ unit(C[i][0]), n @ unit(C[j][0])) > lim else 9
        W = {(i, j): cost(i, j) for i in ad for j in ad[i] if i < j}
        while W:
            (i, j), w = min(W.items(), key=lambda q: q[1])
            if w > max(flat, 1e-6): break
            C[i] = (C[i][0] + C[j][0], C[i][1] | C[j][1])
            ad[i] = (ad[i] | ad[j]) - {i, j}
            W = {k: v for k, v in W.items() if i not in k and j not in k}
            for k in ad.pop(j):
                ad[k].discard(j)
                if k != i: ad[k].add(i)
            del C[j]
            W |= {(min(i, k), max(i, k)): cost(i, k) for k in ad[i]}
        L = []
        for N, v in C.values():
            n = unit(N)
            h = V[list(v)] @ n
            L.append((n, (h.max() + h.min()) / 2))
        return Billet(L)

    def at(s, M):
        M = np.array(M)
        R, o = M[:3, :3], M[:3, 3]
        return Billet([(R @ n, d + (R @ n) @ o) for n, d in s.P])

    def cut(s, n, p):
        n = unit(n)
        return Billet(s.P + [(n, n @ np.asarray(p, float))])

    def split(s, n, p, gap=GAP):
        n = unit(n)
        d = n @ np.asarray(p, float)
        return Billet(s.P + [(n, d - gap / 2)]), Billet(s.P + [(-n, -d - gap / 2)])

    def faces(s, big=20.0):
        """立方体を平面で順に切って多面体を求める。"""
        q = big * np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
        L = [q[list(i)] for i in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
        for n, d in s.P:
            new, rim = [], []
            for f in L:
                h = f @ n - d
                o = []
                for i in range(len(f)):
                    j = (i + 1) % len(f)
                    if h[i] <= 1e-9:
                        o.append(f[i])
                        if abs(h[i]) <= 1e-9:
                            rim.append(f[i])
                    if (h[i] > 1e-9 and h[j] < -1e-9) or (h[i] < -1e-9 and h[j] > 1e-9):
                        x = f[i] + (f[j] - f[i]) * h[i] / (h[i] - h[j])
                        o.append(x)
                        rim.append(x)
                if len(o) > 2:
                    new.append(np.array(o))
            if rim and any((f @ n - d > 1e-9).any() for f in L):
                u = np.unique(np.round(np.array(rim), 7), axis=0)
                if len(u) > 2:
                    c = u.mean(0)
                    a = unit(np.cross(n, (1, 0, 0) if abs(n[0]) < .8 else (0, 1, 0)))
                    b = np.cross(n, a)
                    new.append(u[np.argsort(np.arctan2((u - c) @ b, (u - c) @ a))])
            L = new
        return L

    def geo(s, r=EDGE, seg=2, h=None, c=0):
        """r=角の丸め。c=全部の角に付ける面取り。h を与えると広い面を格子に割る(後で warp で張りを付けるため)。"""
        return sound(lambda c, r: s._geo(r, seg, h, c), np.concatenate(s.faces()), c, r)

    def mesh(s):
        """面をつないだ bmesh。"""
        bm = bmesh.new()
        for f in s.faces():
            bm.faces.new([bm.verts.new(p) for p in f])
        weld(bm)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return bm

    def _geo(s, r, seg, h, c):
        bm, pl = s.mesh(), s.P
        if c:
            bevel(bm, c, .3)
            weld(bm)
            bm.normal_update()
            pl = [(np.array(f.normal), float(f.normal.dot(f.calc_center_median()))) for f in bm.faces if f.calc_area() > 1e-7]
        if h:
            X = np.array([v.co for v in bm.verts])
            for ax in range(3):
                u = np.unique(np.round(X[:, ax], 4))
                u = u[np.r_[True, np.diff(u) > 1e-3]]
                for a, b in zip(u, u[1:]):
                    k = int((b - a) / h)
                    for i in range(1, k + 1):
                        co = np.zeros(3)
                        co[ax] = a + (b - a) * i / (k + 1)
                        no = np.zeros(3)
                        no[ax] = 1
                        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-6, plane_co=co, plane_no=no)
        if r: bevel(bm, r, .15, seg)
        ok = _faces_ok(bm)
        inner_ring(bm, .018, .36, .028)
        bm.verts.index_update()
        V = np.array([v.co for v in bm.verts])
        F = [tuple(v.index for v in f.verts) for f in bm.faces]
        bm.free()
        n = np.array([p[0] for p in pl])
        sl = np.array([p[1] for p in pl]) - V @ n.T
        i = sl.argmin(1)
        sn = np.sqrt(np.maximum(1 - (n[i] @ n.T) ** 2, 1e-6))
        q = np.where(np.abs(n[i] @ n.T) > .999, 9, sl / sn)
        q[np.arange(len(V)), i] = 9
        return Geo(V, F, None, np.clip(q.min(1), 0, 9)), ok


def swell(half, R, c=(0, 0, 0)):
    """ブロック全体の元の曲面。各面が半径 R で張り、角は動かない。分割した部品すべてに同じものを掛ける。"""
    H, c = np.asarray(half, float), np.asarray(c, float)
    R = np.broadcast_to(R, 3).astype(float)
    def fn(V):
        q = V - c
        s2 = np.maximum(H ** 2 - q ** 2, -.3 * H ** 2)
        return c + q * (1 + np.stack([(s2.sum(1) - s2[:, i]) / (2 * R[i] * H[i]) for i in range(3)], 1))
    return fn


# ---------------------------------------------------------------- 旋盤・配管・布
def turned(pts, n=48, K=3, a0=0.0, a1=None):
    """断面 [(軸方向, 半径, 丸め)] を +z 軸まわりに回す。外側が進行方向の左になる順(手前から先端へ)で書く。a0,a1 で部分円(rad)。"""
    X, N, S, D = profile([p if len(p) > 2 else (*p, .004) for p in pts], K, True)
    full = a1 is None
    m = n if full else n + 1
    th = a0 + (2 * math.pi if full else a1 - a0) * np.arange(m) / n
    co, si = np.cos(th), np.sin(th)
    R = max(X[:, 1].max(), 1e-3)
    V = np.stack([np.outer(X[:, 1], co), np.outer(X[:, 1], si), np.repeat(X[:, :1], m, 1)], -1).reshape(-1, 3)
    Q = np.stack([np.outer(N[:, 1], co), np.outer(N[:, 1], si), np.repeat(N[:, :1], m, 1)], -1).reshape(-1, 3)
    F = [(j * m + i, j * m + (i + 1) % m, (j + 1) * m + (i + 1) % m, (j + 1) * m + i) for j in range(len(X) - 1) for i in range(n)
        if np.linalg.norm(X[j + 1] - X[j]) > 1e-9]
    g = Geo(V, F, Q, np.repeat(D, m), np.stack([np.tile(th * R, len(X)), np.repeat(S, m)], -1))
    # 近く(2cm 以内)の段が自分より高い所では、線の殻をその高さの半分までに抑える(殻と段の面がぶつかってちらつくのを防ぐ)
    q = X[None] - X[:, None]
    h = (q * N[:, None]).sum(-1)
    l = np.abs(q[..., 0] * N[:, None, 1] - q[..., 1] * N[:, None, 0])
    h[(l > .02) | (h < 4e-4)] = 1
    g.W = np.repeat(np.maximum(h.min(1) * .5, 2e-4), m)
    return g


def disc(r, w, steps=(), f=.008, n=48):
    """関節の円盤。原点が内側の面、+z が外向き。steps=[(半径比, 段の高さ)] で同心の段を付ける。"""
    p = [(0, r * .96, 0), (.002, r, f), (w, r, f)]
    z = w
    for q, dz in steps:
        p += [(z, r * q, f * .5), (z + dz, r * q - abs(dz) * .4, f * .5)]
        z += dz
    return turned(p + [(z, 0, 0)], n)


def tube(path, r, n=16, closed=False, cap=True):
    """path に沿う管。r は一定か、点ごとの半径。"""
    P = np.asarray(path, float)
    k = len(P)
    r = np.broadcast_to(r, k).astype(float)
    t = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0))
    u = unit(np.cross(t[0], (0, 0, 1) if abs(t[0][2]) < .9 else (1, 0, 0)))
    U = [u]
    for i in range(1, k):  # ねじれない座標系(平行移動)
        u = unit(u - t[i] * (u @ t[i]))
        U.append(u)
    U = np.array(U)
    W = np.cross(t, U)
    th = 2 * math.pi * np.arange(n) / n
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    dr = np.gradient(r, np.maximum(s, 1e-9)) if k > 2 and not np.allclose(r, r[0]) else np.zeros(k)
    ring_ = np.cos(th)[None, :, None] * U[:, None] + np.sin(th)[None, :, None] * W[:, None]
    V = (P[:, None] + ring_ * r[:, None, None]).reshape(-1, 3)
    N = (ring_ - dr[:, None, None] * t[:, None]).reshape(-1, 3)
    F = [(j * n + i, j * n + (i + 1) % n, ((j + 1) % k) * n + (i + 1) % n, ((j + 1) % k) * n + i) for j in range(k if closed else k - 1)
        for i in range(n)]
    g = Geo(V, F, N, None, np.stack([np.tile(th * r.max(), k), np.repeat(s, n)], -1))
    if closed or not cap:
        return g
    return merge([g, Geo(V[:n], [tuple(range(n))[::-1]], np.tile(-t[0], (n, 1))), Geo(V[-n:], [tuple(range(n))], np.tile(t[-1], (n, 1)))])


def spline(pts, step=.01):
    """点を通るなめらかな曲線(弦長パラメータの Catmull-Rom)を等間隔 step で刻む。"""
    P = np.asarray(pts, float)
    P = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]
    out = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1:i + 3]
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        w = np.linalg.norm(c - b)
        m0 = (c - a) / (np.linalg.norm(c - b) + np.linalg.norm(b - a)) * w
        m1 = (d - b) / (np.linalg.norm(d - c) + w) * w
        out.append((2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * m0 + (3 * t ** 2 - 2 * t ** 3) * c + (t ** 3 - t ** 2) * m1)
    Q = np.concatenate(out + [P[-2:-1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    u = np.linspace(0, s[-1], max(3, int(s[-1] / step) + 1))
    return np.stack([np.interp(u, s, Q[:, i]) for i in range(3)], 1)


def hose(pts, r, pitch=.022, depth=.14, n=16):
    """蛇腹ホース。山の間隔 pitch、谷の深さは半径比 depth。1 山を 6 分割。"""
    P = spline(pts, pitch / 6)
    s = np.arange(len(P))
    return tube(P, r * (1 - depth * (.5 - .5 * np.cos(s * math.pi / 3)) ** 2), n)


def stitches(path, normals, pitch=.012, r=.0016, fill=.68):
    """縫い目。1 針ずつの短い糸。pitch=針目, fill=表に出る糸の割合。糸は両端で布に沈む。"""
    P = np.asarray(path, float)
    N = np.asarray(normals, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out = []
    k = max(1, int(s[-1] / pitch))
    f = lambda A, x: np.stack([np.interp(x, s, A[:, i]) for i in range(3)], 1)
    for i in range(k):
        x = (i + np.linspace(.5 - fill / 2, .5 + fill / 2, 5)) * s[-1] / k
        h = np.array([-.6, .7, 1, .7, -.6])[:, None] * r
        out.append(tube(f(P, x) + unit(f(N, x)) * h, r, 6))
    return merge(out)


def _f(q, k):
    return 3 * k if len(q) < 3 else None if q[2] is None else q[2] * k


class Sheet:
    """図面の px 座標をそのまま設計値に使うための換算。k=m/px(軸ごとに変えてよい)、(cx, cy, cz)=原点に置く (正面図の x, 側面図の x, 図の y)。"""
    def __init__(s, k, cx, cy, cz):
        s.kx, s.ky, s.kz = np.broadcast_to(k, 3).astype(float)
        s.cx, s.cy, s.cz = cx, cy, cz
    def X(s, x): return (x - s.cx) * s.kx
    def Y(s, y): return (y - s.cy) * s.ky
    def Z(s, z): return (s.cz - z) * s.kz
    def p(s, x, y, z): return np.array((s.X(x), s.Y(y), s.Z(z)))
    def front(s, o, dx=0): return [(s.X(q[0] + dx), s.Z(q[1]), _f(q, s.kx)) for q in o]
    def side(s, o): return [(s.Y(q[0]), s.Z(q[1]), _f(q, s.ky)) for q in o]
    def half(s, o):
        """中心線からの距離で書いた右半分(下から上へ)→ 左右対称の輪郭。"""
        return sym(s.front(o, s.cx))
    def at(s, view, d):
        """view(FRONT/BACK/LEFT…)の面を、px 座標 d の深さに置く。"""
        v = {id(FRONT): lambda: -s.Y(d), id(BACK): lambda: s.Y(d), id(LEFT): lambda: s.X(d), id(RIGHT): lambda: -s.X(d),
            id(TOP): lambda: s.Z(d), id(BOTTOM): lambda: -s.Z(d)}[id(view)]()
        return off(view, v)
    def box(s, x0, x1, y0, y1, z0, z1):
        """px で書いた直方体(z は図の y、上が小さい)。"""
        return Billet.box(s.X(x0), s.X(x1), s.Y(y0), s.Y(y1), s.Z(max(z0, z1)), s.Z(min(z0, z1)))
    def prism(s, poly, x0, x1, c=0, c_lo=None):
        """側面図の凸多角形を X 方向 x0..x1 に押し出す。"""
        return Billet.prism([q[:2] for q in s.side(poly)], s.X(x0), s.X(x1), LEFT, c * s.ky, None if c_lo is None else c_lo * s.ky)
    def rev(s, pts, f=1.5, n=48, k=None, **kw):
        """px で書いた断面の回転体。"""
        k = k or s.ky
        return turned([(p[0] * k, p[1] * k, (p[2] if len(p) > 2 else f) * k) for p in pts], n, **kw)
