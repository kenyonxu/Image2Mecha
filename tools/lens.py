"""lens.py — 原画の px を、部品の座標の視線に変える(写真測量の逆投影)。原画に描かれた線・ボルト・印・ふたを、そのまま部品の面へ写すために使う。numpy だけで動く。
  from lens import Lens
  V = Lens(rig, "chest")                       # 右側の関節なら、左の座標で答える(左右反転ずみ)。部位の中で書くときは Lens(rig, "chest", "snout")
  P.groove([(490, 399), (547, 399)], V)        # 溝。Part の bolts / groove / decal / text / ray は、向き d の代わりに Lens を渡すと、点を原画の px として読む
  V.plate(P, [(u, v), ...], "slate", up=.006)  # 原画の輪郭どおりの薄い板を、その下の面に沿って載せる
  M = V.at(P, (u, v))                          # 面の上の座標系(z=外向き, x=横)。handle や vent を置く
  V.on("x", .31, (u, v), ...)                  # 平面 x=.31(部品座標 m)との交点
  V.tile(P, (u, v), .10, .05)                  # 真横に近い角度で見えるふたや溝: 中心だけ px で読み、機体の軸に平行な長方形にする(四隅の px を返す)
  V.block(("x", .31), [(u, v), ...], .20)      # 原画の輪郭を平面 x=.31 に写し、奥へ .20m の厚みを付けた塊。見える輪郭がそのまま原画に重なる
姿勢は原画に合わせたときの rig.POSE を使うので、動かしたあとの形は変わらない。"""
import numpy as np
from angle import axes, eye, level, signed, square, world
from comp import moved, scale


def least(f, v, n=40):
    """小さな最小二乗(レーベンバーグ・マルカート法。Blender の Python に scipy が無いため)。→ (解, 残りの 2 乗和)。"""
    v = np.array(v, float)
    e = f(v)
    lam = 1e-3
    for _ in range(n):
        J = np.stack([(f(v + h) - e) / 1e-6 for h in np.eye(len(v)) * 1e-6], 1)
        A = J.T @ J
        for _ in range(9):
            d = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), J.T @ e)
            q = f(v + d)
            if q @ q < e @ e:
                v, e, lam = v + d, q, lam / 5
                break
            lam *= 5
        else: break
        if np.abs(d).max() < 1e-9: break
    return v, float(e @ e)


def edge(twin, L, R, n=500):
    """線どうしの三角測量。同じ縁が、左の絵では折れ線 L、右の絵では折れ線 R に見えているとき、L の各点に、R の上で視線のすき間がいちばん小さい点を組にする。線の上のどこが同じ点かを、目で決めなくてよい。twin=左右の px → (3D の点, すき間) の関数(Lens.twin など)。返り値 = [(3D の点, 組になった右の px, すき間 m)]。
    すき間が残る所は、右では隠れているか、別の縁を組にしている。左右の同じ点を結ぶ向き(ほぼ水平)に延びた線では、組が決まらない。"""
    R = np.asarray(R, float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]
    u = np.linspace(0, t[-1], n)
    Q = np.stack([np.interp(u, t, R[:, i]) for i in (0, 1)], 1)
    out = []
    for a in L:
        q = [(*twin(a, b), b) for b in Q]
        X, g, b = min(q, key=lambda h: h[1])
        out.append((X, b, g))
    return out


class Lens:
    def __init__(s, rig, joint, part=None):
        s.q, s.W = rig.FIT["camera"], rig.FIT["size"]
        s.R, s.D = axes(s.q), 1 / s.q[6]
        B = world(rig.joints(), rig.POSE)[joint] @ np.diag((*(scale(rig,
                    joint.split("_")[0]) * ((-1 if joint.endswith("_R") else 1), 1, 1)), 1.0))
        s.seat(B @ moved(rig, part) if part else B)

    def seat(s, B):
        """答えの座標を、B(その座標 → 世界の行列)に決める。"""
        s.B, s.I = B, np.linalg.inv(B)
        s.eye = s._l(eye(s.q))
        s.near = max(0.0, np.linalg.norm(s.eye) - 4.0)
        s.mpp = 1 / (s.q[3] * np.cbrt(abs(np.linalg.det(B[:3, :3]))))  # px 1 個ぶんの長さ(部品座標 m)

    def _l(s, X): return s.I[:3, :3] @ X + s.I[:3, 3]

    def __call__(s, p):
        """px → 部品座標の (視線の途中の点, 向き)。"""
        u, v = (p[0] - s.W / 2) / s.q[3], (s.W / 2 - p[1]) / s.q[3]
        d = s.I[:3, :3] @ (s.R.T @ np.array((u, v, -s.D)))
        d = d / np.linalg.norm(d)
        return s.eye + d * s.near, d

    def px(s, X):
        """部品座標(m) → 原画の px。"""
        c = (np.atleast_2d(X) @ s.B[:3, :3].T + s.B[:3, 3] - (0, 0, 2)) @ s.R.T
        w = s.q[3] / (1 - c[:, 2] * s.q[6])
        return np.c_[s.W / 2 + (c[:, 0] + s.q[4]) * w, s.W / 2 - (c[:, 1] + s.q[5]) * w]

    def on(s, ax, val, *pts):
        """平面(部品座標の軸 ax=val m、または (法線, 通る点))との交点。"""
        n, c = (np.eye(3)["xyz".index(ax)], np.full(3, val)) if isinstance(ax, str) else (np.asarray(ax, float), np.asarray(val, float))
        out = []
        for p in pts:
            o, d = s(p)
            out.append(o + d * ((c - o) @ n) / (d @ n))
        return np.array(out)

    def deep(s, a, b):
        """twin と同じ左右の px から、左の px a の視線の上の点(右の px b の視線にいちばん近い所)と、すき間 m を返す。左の見え方を 1px も変えずに、奥行きだけを右の絵で決めるときに使う。"""
        x, y = s._rays(a, b)
        return x, float(np.linalg.norm(x - y))

    def _rays(s, a, b):
        g = np.array((-1.0, 1, 1))
        (o, d), (p, e) = s(a), s(b)
        p, e = p * g, e * g
        t = np.linalg.lstsq(np.stack([d, -e], 1), p - o, rcond=None)[0]
        return o + d * t[0], p + e * t[1]

    def twin(s, a, b):
        """左右対称な部位の同じ点が、機体の左側(+x)では px a、右側では px b に写っているとき、その 3D の位置(+x 側)と、2 本の視線のすき間 m を返す。左右対称な物は、1 枚の絵でも 2 方向から撮った写真と同じに扱える。"""
        x, y = s._rays(a, b)
        return (x + y) / 2, float(np.linalg.norm(x - y))

    def unwrap(s, fn, M, box, *pts, n=70, tol=6.0):
        """曲がった板(forge.hood, roll など warp に渡す関数 fn を、行列 M で置いた面)の上の、原画の px → 平らな型紙の座標 (u, v)。box=(u0, u1, v0, v1) は探す範囲。
        見えている側の格子点から始めて、px のずれが無くなるまで寄せる。輪郭の外に出た px は、いちばん近い縁に置く(tol px より遠ければ誤り)。"""
        M = np.asarray(M, float)
        f = lambda Q: fn(np.c_[Q, np.zeros(len(Q))]) @ M[:3, :3].T + M[:3, 3]
        u, v = np.meshgrid(np.linspace(box[0], box[1], n), np.linspace(box[2], box[3], n))
        G = np.c_[u.ravel(), v.ravel()]
        e = 1e-4
        X = f(G)
        N = np.cross(f(G + (e, 0)) - X, f(G + (0, e)) - X) * np.sign(np.linalg.det(M[:3, :3]))
        G, X = (A[(N @ s((s.W / 2, s.W / 2))[1]) < 0] for A in (G, X))
        P = s.px(X)
        out = []
        for p in pts:
            i = int(np.argmin(((P - p[:2]) ** 2).sum(1)))
            q, best = G[i], (float(np.linalg.norm(P[i] - p[:2])), G[i])
            for _ in range(12):
                a = s.px(f(np.array([q, q + (e, 0), q + (0, e)])))
                d = np.asarray(p[:2], float) - a[0]
                J = (a[1:] - a[0]).T / e
                q = np.clip(q + np.clip(np.linalg.lstsq(J.T @ J + 1e-3 * np.trace(J.T @ J) * np.eye(2), J.T @ d, rcond=None)[0], -.06, .06),
                    (box[0], box[2]), (box[1], box[3]))
                r = float(np.linalg.norm(s.px(f(q[None]))[0] - p[:2]))
                if r < best[0]: best = (r, q)
            if best[0] > tol:
                raise ValueError(f"px {tuple(p[:2])} は、この曲面の見える範囲から {best[0]:.1f}px 離れている")
            out.append(best[1])
        return np.array(out)

    def at(s, P, p, up=0.0, only=None):
        """px が当たる面の上の座標系。z=外向き, x=水平に近い向き。"""
        X, n = P.ray(p, s, only)
        return level(n, X + n * up)

    def flat(s, P, pts, only=None):
        """px の多角形を、その下の面に載せる。返り値 = (面の座標系, 2D の点 m)。面は、当たった点の平均の向き。"""
        H = [P.ray(p, s, only) for p in pts]
        X = np.array([h[0] for h in H])
        n = np.mean([h[1] for h in H], 0)
        n /= np.linalg.norm(n)
        c = X.mean(0)
        M = level(n, c)
        Q = (np.array([s.on(n, c, p)[0] for p in pts]) - c) @ M[:3, :2]
        return M, s.oblong(M, Q, pts) if s.graze(n, pts) else Q

    def graze(s, n, pts, low=.35):
        """原画で、四角 pts が法線 n の面をかすめる角度(法線から 70° 以上)で見えているか。"""
        return len(pts) == 4 and hasattr(s, "R") and abs(n @ s(np.mean([p[:2] for p in pts], 0))[1]) < low

    def oblong(s, M, Q, pts):
        """かすめる角度で見えている四角を、面 M の上でいちばん px に合う、同じ面積の長方形に直す。この角度では 1px の読み取り誤差が面の上で 3 倍以上に伸び、真上から見るとひし形になるため。
        辺の向きは、部品の左右の軸(側面なら前後の軸)に近いほうを選ぶ(5° のずれ、縦横の比の 25% のずれを、それぞれ 1px と数える)。"""
        P = np.array([p[:2] for p in pts], float)
        X = np.roll(Q, -1, 0) - Q
        A = signed(Q)
        g = np.sign(A) or 1.0
        e, h = X[0] - X[2], X[1] - X[3]
        k = np.array(((-1, -g), (1, -g), (1, g), (-1, g)))
        t = np.arctan2(e[1], e[0])
        u = M[0, :2] if abs(M[0, 2]) < .7 else M[1, :2]
        t0 = np.arctan2(u[1], u[0])
        t1 = t0 + np.round((t - t0) / (np.pi / 2)) * np.pi / 2
        a, b = np.linalg.norm(e) / 4, np.linalg.norm(h) / 4
        q = np.sqrt(abs(A) / (4 * a * b))
        at = lambda v: (k * (a * q * np.exp(v[2]), b * q * np.exp(-v[2]))) @ np.array(((np.cos(v[3]), np.sin(v[3])),
                (-np.sin(v[3]), np.cos(v[3])))) + v[:2]
        f = lambda v: np.r_[(s.px(M[:3, 3] + at(v) @ M[:3, :2].T) - P).ravel(), np.degrees(v[3] - t1) / 5, v[2] / .25]
        return at(min((least(f, (*Q.mean(0), 0.0, w)) for w in (t, t1)), key=lambda q: q[1])[0])

    def clean(s, P, pts, only=None):
        """四角の px を、かすめる角度のときだけ、長方形になる px に直して返す(decal 用)。"""
        if len(pts) != 4 or not hasattr(s, "R"): return pts
        M, Q = s.flat(P, pts, only)
        return s.px(M[:3, 3] + Q @ M[:3, :2].T) if s.graze(M[:3, 2], pts) else pts

    def tile(s, P, p, w, h, only=None):
        """px p の真下の面に載る、部品の左右の軸(側面なら前後の軸)に平行な長方形(横 w m, 縦 h m)の、四隅の px。真横に近い角度で見えていて、px では形も向きも決まらないふた・溝に使う(原画からは中心だけを読む)。"""
        c, n = P.ray(p, s, only)
        x = square(np.eye(3)[0 if abs(n[0]) < .7 else 1], n)
        y = np.cross(n, x)
        return [tuple(q) for q in s.px(np.array([c + x * w * a + y * h * b for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]))]

    def block(s, plane, pts, t, front=0.0):
        """原画の輪郭 pts(px、へこみ可)を、平面 plane=(軸, 値 m) か (法線, 通る点) に写し、カメラと反対側へ厚み t m を付けた塊(drape.Solid)。"""
        from drape import Solid
        n, c = (np.eye(3)["xyz".index(plane[0])], np.full(3, float(plane[1]))) if isinstance(plane[0],
            str) else (np.asarray(plane[0], float), np.asarray(plane[1], float))
        n = n / np.linalg.norm(n)
        n = n if n @ s(pts[0])[1] < 0 else -n
        X = s.on(n, c, *pts)
        o = X.mean(0)
        M = level(n, o)
        return Solid.extrude((X - o) @ M[:3, :2], -t, front, M)

    def plate(s, P, pts, mat="slate", up=.006, t=.02, c=.003, r=.0015, f=.006, only=None, gap=0.0, holes=()):
        """原画の輪郭 pts(px)どおりの板。up=面からの高さ, gap>0 なら、まわりに黒いすき間を付ける。"""
        from forge import MISSES, Miss, inset, off, skin
        try: M, Q = s.flat(P, pts, only)
        except Miss as e:
            MISSES.append(f"plate: {e}")
            print("MISS", MISSES[-1])
            return None, None
        H = [[(*((s.on(M[:3, 2], M[:3, 3], p)[0] - M[:3, 3]) @ M[:3, :2]), f) for p in h] for h in holes]
        if gap:
            P.add(skin([(*q, f) for q in inset(np.array(Q), -gap)], t=t, c=.0008, r=.0004), "seam", off(M, .0008))
        return P.add(skin([(*q, f) for q in Q], t=t + up, c=c, r=r, holes=H), mat, off(M, up)), M


# python tools/lens.py projects/<名> 関節[:部位] 平面(x=.31 か、図の px で x=262) u,v u,v ...  → 部品座標と図の px
if __name__ == "__main__":
    import sys
    from fit import load
    rig = load(sys.argv[1])
    j, _, b = sys.argv[2].partition(":")
    V = Lens(rig, j, b or None)
    ax, v = sys.argv[3].split("=")
    k, *c = rig.SHEETS[j.split("_")[0]]
    k = np.broadcast_to(k, 3)
    i = "xyz".index(ax)
    g = np.array((1, 1, -1))
    v = float(v) if "." in v else (float(v) - c[i]) * k[i] * g[i]
    for a in sys.argv[4:]:
        X = V.on(ax, v, tuple(map(float, a.split(","))))[0]
        S = X / k * g + c
        print(f"原画({a}) → m ({X[0]:.3f}, {X[1]:.3f}, {X[2]:.3f})   図 px (x {S[0]:.1f}, y {S[1]:.1f}, z {S[2]:.1f})")
