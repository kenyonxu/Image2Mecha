"""pattern.py — 四面図の線画から「型紙」を起こす。板の輪郭・板の中の分割線・ボルトを、目で読まずに画素から測って px 座標で返す。
  python tools/pattern.py projects/<名前> [図 ...] [--redo]      → measure/<図>.json .npz と、番号入りの地図 out/pattern/<図>_<視点>.jpg(図を省くと全部。art=原画そのもの)
  既になぞった図は、地図だけ描き直す(番号が変わると部品のコードが壊れるため)。図を差し替えたときだけ --redo
部品側では  T = Pattern(__file__, "leg")  として、T.side[12](番号)や T.side.at(x, y)(その px を含む板)、T.side.union([12, 15])(つないだ輪郭)で使う。立体に張るのは tools/drape.py。

決め方
  線     まわりより細く暗い所(閉じ演算との差)。暗い色の板でも効くように、まわりの明るさに対する割合で測る
  板     まず分水嶺(ウォーターシェッド)で細かく割り、境目の線がいちばん薄い組から順につなぐ。境目全体の平均で判断するので、線が途切れていても漏れない。隣の板とは線の中心で接する
  角     輪郭を折れ線にしたあと、辺ごとに直線を最小二乗で引き直し、隣の直線との交点を角にする"""
import json, math, pathlib, sys
import numpy as np
import pc
from angle import signed
VIEWS = ("front", "side", "back", "top")


# ---------------------------------------------------------------- 使う側(Blender の中でも動くよう numpy だけ)
class Plate:
    """型紙 1 枚。poly=輪郭 [(x, y)], holes, lines=中の分割線, dots=ボルト [(x, y, r)], rgb=色, area=px²。"""
    def __init__(s, i, d):
        s.id = i
        s.__dict__.update(d)
        s.poly = np.array(d["poly"], float)
        s.c = np.array(d["c"], float)
    def box(s):
        return (*s.poly.min(0), *s.poly.max(0))


class View:
    """1 つの視点。L=番号の画像(up 倍の細かさ)。"""
    def __init__(s, d, L):
        s.box = d["box"]
        s.up = d["up"]
        s.dirs = d.get("dirs", ())
        s.L = L
        s.P = {int(k): Plate(int(k), v) for k, v in d["plates"].items()}
        s.outline = [np.array(p, float) for p in d["outline"]]
    def __getitem__(s, i):
        return s.P[i]
    def __iter__(s):
        return iter(s.P.values())
    def at(s, x, y):
        """px (x, y) を含む板。"""
        i = int(s.L[int((y - s.box[1]) * s.up), int((x - s.box[0]) * s.up)])
        if not i:
            raise KeyError(f"({x}, {y}) に板がない")
        return s.P[i]
    def within(s, x0, y0, x1, y1, lo=0, hi=1e9, skip=()):
        """中心が四角の中にある、面積 lo〜hi(px²)の板。"""
        return [p for p in s if x0 <= p.c[0] <= x1 and y0 <= p.c[1] <= y1 and lo <= p.area <= hi and p.id not in skip]
    def mask(s, ids):
        t = np.zeros(int(s.L.max()) + 1, bool)
        t[[i if isinstance(i, (int, np.integer)) else i.id for i in ids]] = True
        return t[s.L]
    def span(s, i):
        """番号 i の板がある範囲(番号画像の y0, x0, y1, x1)。"""
        if not hasattr(s, "_span"):
            y, x = np.nonzero(s.L)
            l = s.L[y, x]
            n = int(s.L.max()) + 1
            R = np.array([[1 << 30, 1 << 30, 0, 0]] * n)
            np.minimum.at(R[:, 0], l, y)
            np.minimum.at(R[:, 1], l, x)
            np.maximum.at(R[:, 2], l, y + 1)
            np.maximum.at(R[:, 3], l, x + 1)
            s._span = R.tolist()
        return s._span[i]
    def shape(s, m, eps=1.2, least=20, at=(0, 0)):
        """マスク(番号画像の at から始まる一部)→ 輪郭 px の並び(大きい順)。"""
        return [(polygon(r, eps * s.up, s.up, s.dirs) + (at[1], at[0])) / s.up + s.box[:2]
            for r in sorted(rings(tidy(m, round(1.3 * s.up))), key=area, reverse=True) if area(r) > least * s.up ** 2]
    def union(s, ids, eps=1.6, close=0):
        """板をつないだ外周の輪郭 px。close=この px 幅までの切れ込みを埋める。"""
        m = s.mask(ids)
        k = int(close * s.up)
        if k:
            m = np.pad(m, k + 1)
            m = ~grow(~grow(m, k), k)
            m = m[k + 1:-k - 1, k + 1:-k - 1]
        return s.shape(m, eps)[0]
    def join(s, ids, close=2.0):
        """板を何枚かつないで、新しい 1 枚にする(文字や印で穴のあいた板をふさぐ、細かく割れすぎた板をまとめる)。返り値の板は clad にそのまま渡せる。close=つなぎ目の線を埋める幅 px。同じ組は 1 回だけつなぎ、2 回目からは(左右で同じ関数を使うときなど)前の板を返す。"""
        key = (tuple(ids), close)
        memo = s.__dict__.setdefault("_joined", {})
        if key in memo: return memo[key]
        Q = [s.P[i] for i in ids]
        m = np.pad(s.mask(ids), 2 * s.up)
        k = max(1, int(close * s.up))
        m = ~grow(~grow(m, k), k)
        m = m[2 * s.up:-2 * s.up, 2 * s.up:-2 * s.up]
        m &= np.isin(s.L, [0, *ids])
        n = int(s.L.max()) + 1
        s.L = np.where(m, n, s.L)
        s.__dict__.pop("_span", None)
        w = np.array([q.area for q in Q], float)
        y, x = np.nonzero(m)
        s.P[n] = Plate(n, dict(poly=s.shape(m)[0], c=(x.mean() / s.up + s.box[0], y.mean() / s.up + s.box[1]),
                area=float(m.sum() / s.up ** 2), rgb=[int(v) for v in np.average([q.rgb for q in Q], axis=0, weights=w)],
                wide=max(q.wide for q in Q), lines=[l for q in Q for l in q.lines], dots=[d for q in Q for d in q.dots], holes=[]))
        memo[key] = s.P[n]
        return s.P[n]
    def disc(s, ids):
        """丸い板(の集まり)の (中心 x, 中心 y, 半径) px。面積と重心から。"""
        y, x = np.nonzero(s.mask(ids))
        return x.mean() / s.up + s.box[0], y.mean() / s.up + s.box[1], math.sqrt(len(x) / math.pi) / s.up


def grow(m, k):
    """マスクを k 画素太らせる(八角形に近い形で)。"""
    for i in range(k):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        if i % 2:
            n[1:, 1:] |= m[:-1, :-1]
            n[:-1, 1:] |= m[1:, :-1]
            n[1:, :-1] |= m[:-1, 1:]
            n[:-1, :-1] |= m[1:, 1:]
        m = n
    return m


class Pattern:
    def __init__(s, src, name):
        p = pathlib.Path(src).resolve()
        p = next(q for q in (p, *p.parents) if (q / "refs").exists())
        s.name = name
        s.file = p / "measure" / f"{name}.json"
        J = json.load(open(s.file, encoding="utf8"))
        Z = np.load(p / "measure" / f"{name}.npz")
        for v, d in J["views"].items():
            setattr(s, v, View(d, Z[v]))


def inside(P, p):
    a, b = P, np.roll(P, -1, 0)
    k = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    return bool(np.count_nonzero(p[0] < (b[k, 0] - a[k, 0]) * (p[1] - a[k, 1]) / (b[k, 1] - a[k, 1]) + a[k, 0]) % 2)


# ---------------------------------------------------------------- 測る側
def split(im):
    """2x2 の図を 4 つの視点に切る。余白のいちばん広い所で切る。返り値 = {視点: (x0, y0, x1, y1)}。"""
    from compare import mask_ref
    m = mask_ref(im)
    h, w = m.shape
    def cut(p):
        n = len(p)
        lo, hi = int(n * .30), int(n * .70)
        q = np.flatnonzero(p[lo:hi] == 0) + lo
        if not len(q):
            return int(lo + np.argmin(p[lo:hi]))
        g = np.split(q, np.flatnonzero(np.diff(q) > 1) + 1)
        b = max(g, key=len)
        return int((b[0] + b[-1]) // 2)
    y = cut(m.sum(1))
    out = {}
    for (a, b), names in (((0, y), VIEWS[:2]), ((y, h), VIEWS[2:])):
        x = cut(m[a:b].sum(0))
        for (u, v), n in (((0, x), names[0]), ((x, w), names[1])):
            q = m[a:b, u:v]
            r, c = np.flatnonzero(q.any(1)), np.flatnonzero(q.any(0))
            out[n] = (max(0, u + c[0] - 6), max(0, a + r[0] - 6), min(w, u + c[-1] + 7), min(h, a + r[-1] + 7))
    return out


def strength(g, up):
    """線らしさ(0〜1)。細く暗い筋と、色の段差の大きい方。"""
    from scipy import ndimage as ni
    L = g.mean(-1)
    L = ni.gaussian_filter(L, .35 * up)
    k = 2 * round(2.3 * up) + 1
    cl = ni.grey_closing(L, size=(k, k))
    ridge = (cl - L) / (cl + 22)
    G = np.max([ni.gaussian_gradient_magnitude(g[..., i], .75 * up) for i in range(3)], 0) * up
    step = G / (ni.maximum_filter(L, size=int(3 * up)) + 40)
    return np.clip(ridge, 0, 1), np.clip(step * 1.15, 0, 1)


def thin(m):
    """細線化(Zhang-Suen)。"""
    m = np.pad(m.astype(np.uint8), 1)
    while True:
        n = 0
        for k in (0, 1):
            p = [np.roll(m, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            B = sum(p)
            A = sum((p[i] == 0) & (p[(i + 1) % 8] == 1) for i in range(8))
            c = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0) if k == 0 else (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            d = (m == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            n += d.sum()
            m[d] = 0
        if not n:
            return m[1:-1, 1:-1].astype(bool)


def paths(sk):
    """細線の画素 → 折れ線(枝ごと)。"""
    P = {tuple(p) for p in np.argwhere(sk)}
    N8 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    def nb(p):
        q = [(p[0] + a, p[1] + b) for a, b in N8 if (p[0] + a, p[1] + b) in P]
        o = [r for r in q if abs(r[0] - p[0]) + abs(r[1] - p[1]) == 1]
        return o + [r for r in q if abs(r[0] - p[0]) + abs(r[1] - p[1]) == 2
            and not any(abs(r[0] - s[0]) + abs(r[1] - s[1]) == 1 for s in o)]
    deg = {p: len(nb(p)) for p in P}
    used, out = set(), []
    def walk(a, b):
        L = [a, b]
        used.add(frozenset((a, b)))
        while deg[L[-1]] == 2:
            n = [q for q in nb(L[-1]) if q != L[-2]]
            if not n or frozenset((L[-1], n[0])) in used:
                break
            used.add(frozenset((L[-1], n[0])))
            L.append(n[0])
        return L
    for p in sorted(P, key=lambda q: deg[q] == 2):
        for q in nb(p):
            if frozenset((p, q)) not in used and (deg[p] != 2 or p not in {x for L in out for x in L[1:-1]}):
                out.append(walk(p, q))
    return [np.array(L, float)[:, ::-1] for L in out]


def rdp(P, e):
    """折れ線の間引き(Douglas-Peucker)。残す点の番号。"""
    keep = {0, len(P) - 1}
    st = [(0, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2:
            continue
        d = P[b] - P[a]
        n = np.linalg.norm(d)
        q = P[a + 1:b] - P[a]
        h = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / n if n > 1e-9 else np.linalg.norm(q, axis=1)
        i = int(h.argmax())
        if h[i] > e:
            i += a + 1
            keep.add(i)
            st += [(a, i), (i, b)]
    return sorted(keep)


def rings(m):
    """マスクの縁を画素の境目に沿ってたどった輪(外周は反時計回り、穴は逆)。"""
    q = np.pad(m, 1)
    nxt = {}
    def put(a, b):
        nxt.setdefault(a, []).append(b)
    for y, x in np.argwhere(q[1:, :] & ~q[:-1, :]): put((x, y + 1), (x + 1, y + 1))
    for y, x in np.argwhere(q[:-1, :] & ~q[1:, :]): put((x + 1, y + 1), (x, y + 1))
    for y, x in np.argwhere(q[:, 1:] & ~q[:, :-1]): put((x + 1, y + 1), (x + 1, y))
    for y, x in np.argwhere(q[:, :-1] & ~q[:, 1:]): put((x + 1, y), (x + 1, y + 1))
    out = []
    while nxt:
        a = next(iter(nxt))
        L = [a]
        p = None
        while True:
            c = nxt[a]
            if len(c) > 1 and p is not None:  # 角だけで接する所: 右に曲がって別の輪にしない
                d = (a[0] - p[0], a[1] - p[1])
                c.sort(key=lambda b: d[0] * (b[1] - a[1]) - d[1] * (b[0] - a[0]))
            b = c.pop(0)
            if not c:
                del nxt[a]
            p, a = a, b
            if a == L[0]:
                break
            L.append(a)
        out.append(np.array(L, float) - 1)
    return out


def polygon(R, e, sigma, dirs=(), snap=5.0):
    """画素の輪 → 角のはっきりした多角形。辺ごとに直線を当て直し、交点を角にする。dirs(角度° の並び)から snap° 以内の辺は、その向きにそろえる。"""
    if len(R) < 8:
        return R
    k = int(3 * sigma + 1)
    w = np.exp(-.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    q = R[np.arange(-k, len(R) + k) % len(R)]
    S = np.stack([np.convolve(q[:, i], w, "valid") for i in range(2)], 1)
    far = int(np.linalg.norm(S - S.mean(0), axis=1).argmax())
    S = np.roll(S, -far, 0)
    C = np.r_[S, S[:1]]
    I = rdp(C, e)
    if len(I) < 4:
        return S[::max(1, len(S) // 6)]
    L = []
    for a, b in zip(I, I[1:]):
        k = max(1, int((b - a) * .16))
        q = C[a + k:b - k + 1] if b - a > 6 else C[a:b + 1]
        c = q.mean(0)
        u = np.linalg.svd(q - c)[2][0] if len(q) > 2 else (q[-1] - q[0]) / max(np.linalg.norm(q[-1] - q[0]), 1e-9)
        l = np.linalg.norm(C[b] - C[a])
        if len(dirs):
            t = math.degrees(math.atan2(u[1], u[0]))
            d = (np.asarray(dirs) - t + 90) % 180 - 90
            i = int(np.abs(d).argmin())
            if abs(d[i]) < snap + 8 * max(0, 1 - l / (14 * e)):  # 短い辺ほど向きの誤差が大きいので、広めにそろえる
                t = math.radians(t + d[i])
                u = np.array((math.cos(t), math.sin(t)))
        L.append((c, u, l))
    # 向きのそろった隣どうしの辺は 1 本にする
    M = [L[0]]
    J = [I[0]]
    for i in range(1, len(L)):
        (c, u, l), (d, v, m) = M[-1], L[i]
        if abs(u @ v) > .9995 and abs((d - c) @ (-u[1], u[0])) < 1.1 * e:
            M[-1] = ((c * l + d * m) / (l + m), u, l + m)
        else:
            M.append(L[i])
            J.append(I[i])
    if len(M) > 3 and abs(M[0][1] @ M[-1][1]) > .9995 and abs((M[-1][0] - M[0][0]) @ (-M[0][1][1], M[0][1][0])) < 1.1 * e:
        M.pop()
        J[0] = J.pop()
    if len(M) > 2: L, I = M, J
    out = []
    for i in range(len(L)):
        (c, u, _), (d, v, _) = L[i - 1], L[i]
        x = u[0] * v[1] - u[1] * v[0]
        p = C[I[i]]
        if abs(x) > .17:
            t = ((d - c)[0] * v[1] - (d - c)[1] * v[0]) / x
            q = c + u * t
            p = q if np.linalg.norm(q - p) < 3.2 * e else p
        out.append(p)
    P = np.array(out)
    for _ in range(4):  # ごく短い辺は、両隣の辺を延ばした交点に置き換える。まっすぐな途中の点も消す
        n = len(P)
        if n < 5:
            break
        l = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        i = int(l.argmin())
        if l[i] > 2.2 * e:
            break
        a, b, c, d = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
        u, v = b - a, d - c
        x = u[0] * v[1] - u[1] * v[0]
        q = (b + c) / 2
        if abs(x) > .12 * np.linalg.norm(u) * np.linalg.norm(v):
            t = ((c - a)[0] * v[1] - (c - a)[1] * v[0]) / x
            r = a + u * t
            q = r if np.linalg.norm(r - q) < 3 * e else q
        P[i] = q
        P = np.delete(P, (i + 1) % n, 0)
    a, b = P - np.roll(P, 1, 0), np.roll(P, -1, 0) - P
    k = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > .06 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return P[k] if k.sum() > 2 else P


def neat(P, e, dirs=(), up=3):
    """多角形の小さながたつき(e px 以下)をならし、辺を主な方向にそろえる。なぞりの揺れを、定規で引いた線に直す。"""
    P = np.asarray(P, float)
    d = np.roll(P, -1, 0) - P
    l = np.linalg.norm(d, axis=1)
    R = np.concatenate([a + u * (np.arange(max(1, int(k * up))) / max(1, int(k * up)))[:, None] for a, u, k in zip(P, d, l)]) * up
    Q = polygon(R, e * up, .6 * up, dirs) / up
    return Q if len(Q) > 2 and .8 < area(Q) / max(area(P), 1e-9) < 1.25 else P


def tidy(m, r):
    """細いひげと切れ込みを取る(r 画素の開いて閉じる)。細い帯で消えてしまうものは元のまま。"""
    q = np.pad(m, r + 2)
    o = grow(~grow(~q, r), r)
    o = o if o.sum() > .60 * m.sum() else q
    o = ~grow(~grow(o, r), r)
    return o[r + 2:-r - 2, r + 2:-r - 2]


def headings(polys, least, n=7, near=9):
    """長い辺の向きを長さで重み付けして数え、主な方向(°, 0〜180)を n 個まで選ぶ。水平・垂直は必ず入れる。"""
    H = np.zeros(180)
    for P in polys:
        d = np.roll(P, -1, 0) - P
        l = np.linalg.norm(d, axis=1)
        k = l > least
        np.add.at(H, np.round(np.degrees(np.arctan2(d[k, 1], d[k, 0]))).astype(int) % 180, l[k] ** 1.3)
    w = np.exp(-.5 * (np.arange(-6, 7) / 2.0) ** 2)
    S = np.convolve(np.r_[H[-6:], H, H[:6]], w, "valid")
    D = [0.0, 90.0]
    S[[i % 180 for c in (0, 90) for i in range(c - near + 3, c + near - 2)]] = 0
    for _ in range(n):
        i = int(S.argmax())
        if S[i] < .02 * H.sum(): break
        j = np.arange(i - 3, i + 4)
        h = H[j % 180]
        D.append(float((j * h).sum() / max(h.sum(), 1e-9) % 180))
        S[np.arange(i - near, i + near + 1) % 180] = 0
    return D


def area(P):
    """多角形の広さ。"""
    return abs(signed(P))


def borders(W, e):
    """隣り合う小片の組ごとの (線の強さの合計, 接する画素数)。"""
    I, J, S = [], [], []
    for a, b, x, y in ((W[:, :-1], W[:, 1:], e[:, :-1], e[:, 1:]), (W[:-1], W[1:], e[:-1], e[1:])):
        k = (a != b) & (a > 0) & (b > 0)
        I.append(np.minimum(a[k], b[k]))
        J.append(np.maximum(a[k], b[k]))
        S.append(np.maximum(x[k], y[k]))
    I, J, S = map(np.concatenate, (I, J, S))
    n = int(W.max()) + 1
    q, i = np.unique(I.astype(np.int64) * n + J, return_inverse=True)
    w = np.bincount(i)
    v = np.bincount(i, S)
    N = [dict() for _ in range(n)]
    for k, c, z in zip(q.tolist(), w.tolist(), v.tolist()):
        a, b = divmod(k, n)
        N[a][b] = N[b][a] = (z, c)
    return N


def join(W, E, t, cap=.30):
    """細かく割った小片を、境目の線が薄い組から順につなぐ。境目の濃さ = 接している画素での線の強さの平均(上限 cap)。t より濃い境目だけが残る。"""
    import heapq
    N = borders(W, np.minimum(E, cap))
    n = len(N)
    H = [(z / c, a, b) for a in range(n) for b, (z, c) in N[a].items() if a < b]
    heapq.heapify(H)
    up = list(range(n))
    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x
    while H:
        m, a, b = heapq.heappop(H)
        if m > t:
            break
        if up[a] != a or up[b] != b or b not in N[a] or abs(N[a][b][0] / N[a][b][1] - m) > 1e-12:
            continue
        if len(N[a]) < len(N[b]):
            a, b = b, a
        up[b] = a
        del N[a][b]
        for c, (z, k) in N[b].items():
            if c != a:
                z0, k0 = N[a].get(c, (0, 0))
                r = (z + z0, k + k0)
                N[a][c] = N[c][a] = r
                del N[c][b]
                heapq.heappush(H, (r[0] / r[1], min(a, c), max(a, c)))
        N[b] = {}
    return np.array([find(i) for i in range(n)])[W]


def slivers(W, E, r):
    """内側に半径 r の円が入らない細い帯(面取りの光の筋など)を、境目のいちばん薄い隣へ含める。"""
    from scipy import ndimage as ni
    for _ in range(3):
        edge = np.zeros(W.shape, bool)
        edge[:, 1:] |= W[:, 1:] != W[:, :-1]
        edge[1:] |= W[1:] != W[:-1]
        n = int(W.max()) + 1
        R = ni.maximum(ni.distance_transform_edt(~edge), W, range(n))
        A = np.bincount(W.ravel(), minlength=n)
        N = borders(W, E)
        up = np.arange(n)
        hit = 0
        for i in np.argsort(A):
            if i and A[i] and R[i] < r and N[i]:
                j = min(N[i], key=lambda k: N[i][k][0] / N[i][k][1] - .12 * min(1, N[i][k][1] / A[i] ** .5 / 4))
                j = up[j]
                if j != i:
                    up[up == i] = j
                    hit += 1
        W = up[W]
        if not hit:
            break
    return W


def trace(im, box, up=3, line=.105, small=9, eps=.8, fg=None):
    """1 つの視点を型紙に分ける。line=線とみなす濃さ, small=これより小さい板(px²)は隣に含める, eps=輪郭の許容誤差 px。"""
    from PIL import Image
    from scipy import ndimage as ni
    from compare import mask_ref
    x0, y0, x1, y1 = box
    c = im.crop(box)
    if fg is None:  # 白い紙の図。囲まれた白(腕と胴の間など)も背景
        fg = mask_ref(c)
        white = np.asarray(c).min(-1) > 238
        lb, k = ni.label(white)
        fg &= ~np.isin(lb, 1 + np.flatnonzero(ni.sum(white, lb, range(1, k + 1)) > 60))
    fg = np.kron(fg, np.ones((up, up), bool))
    g = np.asarray(c.resize((c.width * up, c.height * up), Image.LANCZOS)).astype(float)
    r, s = strength(g, up)
    E = np.maximum(r, s)
    E[~fg] = 0
    rim = fg & ~ni.binary_erosion(fg, iterations=up)
    E[rim] = np.maximum(E[rim], .5)
    q = ni.gaussian_filter(E, .5 * up)
    low = (q == ni.minimum_filter(q, size=2 * up + 1)) & fg & ~rim
    mk, n = ni.label(low, np.ones((3, 3)))
    mk = mk.astype(np.int32)
    mk[~fg] = -1
    W = ni.watershed_ift((np.clip(E, 0, 1) * 65000).astype(np.uint16), mk)
    W[~fg | (W < 0)] = 0
    W = slivers(join(W, E, line), E, 1.25 * up)
    W = np.unique(W, return_inverse=True)[1].reshape(W.shape) if (W == 0).any() else W
    n = int(W.max())
    # ごく小さい板は、いちばん長く接する隣へ
    A = np.bincount(W.ravel(), minlength=n + 1)
    dots = []
    for i in np.argsort(A):
        if i and 0 < A[i] < 46 * up * up:
            m = W == i
            q = np.argwhere(m)
            c_ = q.mean(0)
            w_, h_ = np.ptp(q[:, 1]) + 1, np.ptp(q[:, 0]) + 1
            b = ni.binary_dilation(m, iterations=1) & ~m & (W > 0)
            nb = np.bincount(W[b])
            if not len(nb) or not nb.any():
                continue
            j = int(nb.argmax())
            alone = nb[j] > .86 * nb.sum()
            if alone and A[i] > .62 * w_ * h_ and max(w_, h_) < 1.5 * min(w_, h_):  # 1 枚の板に囲まれた丸い小片 = ボルト
                dots.append((c_[1], c_[0], (w_ + h_) / 4))
                W[m] = j
            elif A[i] < small * up * up:
                W[m] = j
    # 板の中に残った線: 分割線と黒い点
    edge = np.zeros_like(W, bool)
    edge[:, 1:] |= W[:, 1:] != W[:, :-1]
    edge[1:] |= W[1:] != W[:-1]
    d = ni.distance_transform_edt(~edge)
    ink = (r > line * 1.25) & (W > 0) & (d > 1.9 * up)
    for x, y, q in dots:  # ボルトの分は線にしない
        yy, xx = np.ogrid[:ink.shape[0], :ink.shape[1]]
        ink &= (xx - x) ** 2 + (yy - y) ** 2 > (q + 1.6 * up) ** 2
    lb, k = ni.label(ink, np.ones((3, 3)))
    L = []
    for i, sl in enumerate(ni.find_objects(lb), 1):
        m = lb[sl] == i
        h_, w_ = m.shape
        if max(h_, w_) < 5.2 * up:
            if m.sum() > 1.6 * up * up and max(h_, w_) < 1.7 * min(h_, w_) + up:
                dots.append((sl[1].start + w_ / 2, sl[0].start + h_ / 2, max(h_, w_) / 2 + .3 * up))
            continue
        for p in paths(thin(m)):
            if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > 7.5 * up:
                p = p + (sl[1].start + .5, sl[0].start + .5)
                L.append(p[rdp(p, 1.2 * up)])
    f = lambda p: np.round(np.asarray(p) / up + (x0, y0), 2)
    out, big = {}, []
    own = lambda p: W[min(W.shape[0] - 1, int(p[1])), min(W.shape[1] - 1, int(p[0]))]
    e = 1.15 * up
    first = {}
    for i, sl in zip(range(1, W.max() + 1), ni.find_objects(W)):
        if sl is None:
            continue
        m = W[sl] == i
        o = np.array((sl[1].start, sl[0].start))
        R = sorted(rings(tidy(m, round(1.3 * up))), key=area, reverse=True)
        first[i] = (sl, m, o, R)
        if area(R[0]) > 40 * up * up: big.append(polygon(R[0], e, up))
    dirs = headings(big, 7 * up)
    for i, (sl, m, o, R) in first.items():
        P = polygon(R[0] + o, e, up, dirs)
        cy, cx = np.argwhere(m).mean(0)
        dt = ni.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        py, px = np.unravel_index(dt.argmax(), dt.shape)
        q = ni.binary_erosion(m, iterations=up) if m.sum() > 60 * up * up else m
        q = q if q.any() else m
        out[i] = dict(poly=f(P).tolist(), holes=[f(polygon(h + o, e, up, dirs)).tolist() for h in R[1:] if area(h) > small * up * up],
            c=f(np.array((px, py)) + o + .5).tolist(), area=round(float(m.sum()) / up / up, 1), wide=round(float(dt.max()) / up, 2),
            rgb=np.median(g[sl][q], 0).round().astype(int).tolist(), lines=[], dots=[])
    for l in L:
        i = np.bincount([own(p) for p in (l[:-1] + l[1:]) / 2]).argmax()
        if i in out: out[i]["lines"].append(f(l).tolist())
    for x, y, q in dots:
        i = own((x, y))
        if i in out: out[i]["dots"].append([*f((x, y)).tolist(), round(float(q) / up, 2)])
    order = sorted(out, key=lambda i: (round(out[i]["c"][1] / 24), out[i]["c"][0]))
    mp = np.zeros(int(W.max()) + 1, np.uint16)
    mp[order] = np.arange(1, len(order) + 1)
    # 番号は、上から下・左から右の順に付け直す(描き直しても大きくは変わらない)
    full = [f(polygon(h, eps * up, .8 * up)).tolist() for h in sorted(rings(fg), key=area, reverse=True) if area(h) > 30 * up * up]
    return dict(box=list(map(int, box)), up=up, dirs=[round(d, 1) for d in dirs], plates={k: out[i] for k, i in enumerate(order, 1)},
        outline=full), mp[W]


def picture(im, D, k=3.2):
    """番号入りの地図。赤=板の輪郭, 青=分割線, 緑=ボルト。"""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = D["box"]
    k = min(k, 1900 / max(x1 - x0, y1 - y0))
    c = im.crop(D["box"]).resize((round((x1 - x0) * k), round((y1 - y0) * k)), Image.LANCZOS)
    c = Image.blend(c, Image.new("RGB", c.size, "white"), .35)
    d = ImageDraw.Draw(c)
    t = lambda p: tuple((np.asarray(p) - (x0, y0)) * k)
    for p in D["plates"].values():
        for q in [p["poly"], *p["holes"]]:
            d.line([t(a) for a in q + q[:1]], fill=(230, 40, 30), width=1)
        for l in p["lines"]:
            d.line([t(a) for a in l], fill=(20, 60, 235), width=2)
        for x, y, r in p["dots"]:
            a, b = t((x - r, y - r)), t((x + r, y + r))
            d.ellipse((*a, *b), outline=(0, 140, 40), width=2)
    for i, p in D["plates"].items():
        r = p["area"] ** .5
        if r > 5.5:  # 小さすぎる板の番号は書かない(混み合って読めなくなる)
            F = pc.font(12 if r < 11 else 15 if r < 26 else 20, "arialbd.ttf")
            a = t(p["c"])
            s = str(i)
            w = d.textlength(s, F)
            d.text((a[0] - w / 2, a[1] - F.size / 2), s, fill=(140, 0, 170), font=F, stroke_width=2, stroke_fill="white")
    m = 34
    o = Image.new("RGB", (c.width + m, c.height + 16), "white")
    o.paste(c, (m, 16))
    d = ImageDraw.Draw(o)
    F = pc.font(12, "arial.ttf")
    for v in range((x0 // 10 + 1) * 10, x1, 10):  # 目盛り = 図の px
        X = m + (v - x0) * k
        b = v % 50 == 0
        d.line((X, 16 - (6 if b else 3), X, 16), fill="black")
        b and (d.text((X - 10, 0), str(v), "black", F), d.line((X, 16, X, o.height), fill=(200, 200, 215)))
    for v in range((y0 // 10 + 1) * 10, y1, 10):
        Y = 16 + (v - y0) * k
        b = v % 50 == 0
        d.line((m - (6 if b else 3), Y, m, Y), fill="black")
        b and (d.text((1, Y - 7), str(v), "black", F), d.line((m, Y, o.width, Y), fill=(200, 200, 215)))
    return o


def job(proj, n):
    """1 つの図をなぞる仕事の並び。[(視点, trace の引数)]"""
    from PIL import Image
    if n == "art":  # 原画。背景は cutout.py の mask.png で外す
        im = Image.open(proj / "refs/original.png").convert("RGB")
        m = np.asarray(Image.open(proj / "refs/mask.png").convert("L")) > 127
        y, x = np.nonzero(m)
        b = (max(0, x.min() - 6), max(0, y.min() - 6), min(im.width, x.max() + 7), min(im.height, y.max() + 7))
        return im, {"art": (b, 2, m[b[1]:b[3], b[0]:b[2]])}
    im = Image.open(proj / "refs" / n / "views.png").convert("RGB")
    return im, {v: (b, 3, None) for v, b in split(im).items()}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    redo = "--redo" in sys.argv
    A = [a for a in sys.argv[1:] if a != "--redo"]
    proj = pathlib.Path(A[0]).resolve()
    o = proj / "out/pattern"
    o.mkdir(parents=True, exist_ok=True)
    (proj / "measure").mkdir(exist_ok=True)
    names = A[1:] or [p.parent.name for p in sorted(proj.glob("refs/*/views.png"))] + ["art"] * (proj / "refs/mask.png").exists()
    with ProcessPoolExecutor(12) as ex:
        jobs = {}
        for n in names:
            im, B = job(proj, n)
            old = proj / "measure" / f"{n}.json"
            jobs[n] = (im, json.load(open(old, encoding="utf8"))["views"] if old.exists() and not redo
                else {v: ex.submit(trace, im, b, up, fg=fg) for v, (b, up, fg) in B.items()})
        for n, (im, F) in jobs.items():
            if any(hasattr(f, "result") for f in F.values()):
                R = {v: f.result() for v, f in F.items()}
                F = {v: r[0] for v, r in R.items()}
                np.savez_compressed(proj / "measure" / f"{n}.npz", **{v: r[1] for v, r in R.items()})
                json.dump(dict(size=im.size, views=F), open(proj / "measure" / f"{n}.json", "w", encoding="utf8"), separators=(",", ":"))
            for v, D in F.items():
                picture(im, D).save(o / f"{n}_{v}.jpg", quality=90)
                P = D["plates"].values()
                print(f"{n:7} {v:6} 範囲 {D['box']}  板 {len(P)}  分割線 {sum(len(p['lines']) for p in P)}  ボルト {sum(len(p['dots']) for p in P)}")
