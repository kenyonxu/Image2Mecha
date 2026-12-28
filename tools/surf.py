"""曲面の道具。面は、断面の輪(loft)か、縦横の格子(plate)で書く。どちらも寸法表(写真の測量など)から直接作る。使い方の見本は projects/sasori/parts と projects/dani/parts。"""
from curve import curve
from forge import *
from mathutils import kdtree
Y, Z = np.array((0., 1, 0)), np.array((0., 0, 1))


def near(A, Q):
    """点 Q ごとの、点の集まり A までの距離。"""
    k = kdtree.KDTree(len(A))
    for i, p in enumerate(A): k.insert(p, i)
    k.balance()
    return np.array([k.find(q)[2] for q in Q])


def volume(V, F):
    s = 0.0
    for f in F:
        a = V[f[0]]
        for i in range(1, len(f) - 1): s += a @ np.cross(V[f[i]], V[f[i + 1]])
    return s


def loft(rings, caps=(True, True), crease=()):
    """同じ点数の輪をつないだ閉じた塊。crease = 折れ目の輪の番号(塗装のはげが出る所)。caps = 両端のふた(座標を渡すと、そこを扇の中心にする)。"""
    R = np.asarray(rings, float)
    m, n = R.shape[:2]
    V = R.reshape(-1, 3)
    F = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(n)]
    for j, on in ((0, caps[0]), (m - 1, caps[1])):
        if on:
            c = len(V)
            V = np.concatenate([V, (R[j].mean(0) if on is True else np.asarray(on, float))[None]])
            F += [(j * n + (i + 1) % n, j * n + i, c) if not j else (j * n + i, j * n + (i + 1) % n, c) for i in range(n)]
    if volume(V, F) < 0: F = [f[::-1] for f in F]
    D = np.ones(len(V))
    if len(crease): D = near(np.concatenate([R[j] for j in crease]), V)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=2).mean(1))]
    T = np.stack([np.tile(np.arange(n) / n * 2, m), np.repeat(s, n)], -1)
    return Geo(V, F, None, D, np.r_[T, np.zeros((len(V) - len(T), 2))])


def circle3(c, d, rx, ry=None, n=56, x=(1, 0, 0)):
    """中心 c、向き d の輪。横は x の向き。"""
    d = unit(d)
    x = unit(np.asarray(x, float) - d * (np.asarray(x, float) @ d))
    y, a = np.cross(d, x), np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.asarray(c) + np.outer(np.cos(a) * rx, x) + np.outer(np.sin(a) * (rx if ry is None else ry), y)


def sweep(st, step=.03, ends=(.012, .012), n=56):
    """節 [(中心, 向き, 太さ[, 奥行きの太さ])] をなめらかにつないだ、曲がった回転体。ends = 両端の角の丸み。"""
    A = np.array([np.r_[np.asarray(q[0], float), unit(q[1]), q[2], q[3] if len(q) > 3 else q[2]] for q in st])
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A[:, :3], axis=0), axis=1))]
    u = np.linspace(0, t[-1], max(3, int(t[-1] / step) + 1))
    B = curve(t, A)(u)
    R = []
    for e, q, s in ((ends[0], B[0], 1), (ends[1], B[-1], -1)):
        L = [circle3(q[:3] + unit(q[3:6]) * s * e * (1 - math.cos(a)), q[3:6], q[6] - e * (1 - math.sin(a)),
                q[7] - e * (1 - math.sin(a)), n)
            for a in np.linspace(0, math.pi / 2, 4)]
        R.append(L)
    mid = [circle3(q[:3], q[3:6], q[6], q[7], n) for q, w in zip(B, u) if ends[0] * 1.5 < w < t[-1] - ends[1] * 1.5]
    return loft(R[0] + mid + R[1][::-1])


def plate(G, t, keep=None, wrap=False, up=None, soft=0, back=None):
    """格子 G(行, 列, 3)を表の面にした、厚み t の板。keep = 残すます目(行-1, 列-1 か、wrap なら 行-1, 列)。wrap = 列が輪になる。up = 表の側の点を返す関数(省くと格子の向きのまま)。soft = 折れた角の裏をならす回数。back = 裏の面の格子(球のように、式で書ける物)。"""
    G = np.asarray(G, float)
    m, n = G.shape[:2]
    a = np.gradient(G, axis=0)
    b = (np.roll(G, -1, 1) - np.roll(G, 1, 1)) if wrap else np.gradient(G, axis=1)
    N = np.cross(b, a)
    s = np.linalg.norm(N, axis=2)
    for j, i in np.argwhere(s < 1e-9): N[j, i] = N[min(max(j, 1), m - 2)].mean(0)
    N = unit(N)
    if up is not None and (N * (np.asarray(up) if not callable(up) else up(G))).sum(-1).mean() < 0:
        N, G = -N, G
    w = n if wrap else n - 1
    keep = np.ones((m - 1, w), bool) if keep is None else keep
    B = N.copy()  # 裏の面をずらす向き。角の丸みが厚みより小さい所で裏の面が折り重ならないように、縁の面取りを除いてならす
    if m > 4: B[:2], B[-2:] = B[2], B[-3]
    for _ in range(soft):
        q = np.roll(B, 1, 1) + np.roll(B, -1, 1)
        if not wrap: q[:, 0], q[:, -1] = 2 * B[:, 0], 2 * B[:, -1]
        B = unit(B * 2 + q)
    O, I = G.reshape(-1, 3), (G - B * t if back is None else np.asarray(back, float)).reshape(-1, 3)
    C = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m - 1) for i in range(w) if keep[j, i]]
    j, i = np.argwhere(keep)[len(C) // 2]
    q = C[len(C) // 2]
    if np.cross(O[q[1]] - O[q[0]], O[q[3]] - O[q[0]]) @ N[j, i] < 0: C = [f[::-1] for f in C]
    E = {}
    for f in C:
        for k in range(4): E[f[k], f[(k + 1) % 4]] = 1
    edge = [e for e in E if e[::-1] not in E and np.linalg.norm(O[e[0]] - O[e[1]]) > 1e-9]
    k = len(O)
    V, F = [O, I], C + [tuple(v + k for v in f[::-1]) for f in C]
    c = 2 * k
    for p, r in edge:
        V.append(np.array((O[p], I[p], I[r], O[r])))
        F.append((c, c + 1, c + 2, c + 3))
        c += 4
    V = np.concatenate(V)
    M = np.r_[N.reshape(-1, 3), -N.reshape(-1, 3), np.full((c - 2 * k, 3), np.nan)]
    D = np.r_[near([O[v] for e in edge for v in e], O), np.ones(k), np.zeros(c - 2 * k) + .004] if edge else np.ones(c)
    u = np.unique(np.concatenate([np.array(f) for f in F]))  # 抜いたます目にだけ使われていた点を捨てる
    at = np.zeros(len(V), int)
    at[u] = np.arange(len(u))
    V, F = V[u], [tuple(int(at[i]) for i in f) for f in F]
    return Geo(V, F, M[u], D[u], np.c_[V[:, 0] + V[:, 1], V[:, 2]])


def ball(r, c=(0, 0, 0), lo=-90, hi=90, n=64, d=(0, 0, 1)):
    """球(緯度 lo〜hi)。d = 極の向き。"""
    a = np.radians(np.linspace(lo, hi, max(4, int((hi - lo) / 5))))
    X, N = np.stack([r * np.sin(a), r * np.cos(a)], 1), None
    R = np.stack([circle3(np.array((0, 0, z)), Z, max(q, 1e-5), n=n) for z, q in X])
    g = loft(R)
    return g.at(aim(d, c))


def lathe(P, pts, mat, o, d, n=48):
    """断面 [(軸方向, 半径[, 丸め])] を、点 o から向き d へ回す。"""
    return P.add(turned(pts, n), mat, aim(d, o))


def rod(P, a, b, r, mat, f=.4, n=20):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    e = min(r * f, L / 3)
    return P.add(turned([(0, 0), (0, r, e), (L, r, e), (L, 0)], n), mat, aim(b - a, a))
