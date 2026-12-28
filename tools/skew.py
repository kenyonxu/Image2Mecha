"""skew.py — 直角のはずの箱が、ひし形に歪んでいないかを調べる。 python tools/skew.py projects/<名> [出す数] [関節,関節]   → 表と、その面を正面から見た図 out/skew.jpg
原画の px を面に下ろして作った箱は、向きや奥行きを間違えていても、原画と同じ向きから見るかぎり合って見える。歪みは真上・真横・正面から見て初めて分かる。
部品(頂点がつながったひとかたまり)の大きな平らな面を拾い、輪郭を 4 角形にまとめて、角の鋭・鈍が交互に並ぶ成分(ひし形)を測る。先細り(台形)は隣り合う角がそろうので数えない。
わざと斜めに切った板も出るので、合否ではなく「見て確かめる一覧」。機械の箱(銃・箱・柱)が出たら、角の px から向きを解き直す(tools/square.py)。"""
import json, pathlib, subprocess, sys
import numpy as np
H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H))
import pc, say
from pattern import area
cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def hull(P):
    """凸の外周(左回り)。"""
    P = np.unique(np.round(P, 6), axis=0)
    def half(Q):
        s = []
        for p in Q:
            while len(s) > 1 and cross(s[-1] - s[-2], p - s[-2]) <= 1e-12: s.pop()
            s.append(p)
        return s[:-1]
    return np.array(half(P) + half(P[::-1])) if len(P) > 2 else P


def quad(P, grow=1.06):
    """凸の輪郭を 4 角形にまとめる: 面取りの短い辺を、足す面積の小さい順に、両隣の辺を延ばして消す。面積が grow 倍を超えて増える形(五角形など、もともと 4 角形でない板)は None。"""
    a0, P = area(P), list(P)
    while len(P) > 4:
        n, best = len(P), None
        for i in range(n):
            a, b, c, d = P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]
            r, s = b - a, c - d
            k = cross(r, s)
            if k >= -1e-12: continue  # 両隣の辺が、外側では交わらない(左回りなので、交わるときは負)
            X = a + cross(d - a, s) / k * r
            w = abs(cross(b - X, c - X)) / 2
            if best is None or w < best[0]: best = (w, i, X)
        if best is None: return None
        _, i, X = best
        P[i] = X
        P.pop((i + 1) % n)
    P = np.array(P)
    return P if len(P) == 4 and a0 > 0 and area(P) < grow * a0 else None


def lean(P):
    """4 角形のひし形の成分 (角度°, 角のずれ)。長方形と、左右のそろった台形は 0。箱の面らしくない形(50° より尖った角や 130° より開いた角がある)も 0。"""
    a, b = np.roll(P, 1, 0) - P, np.roll(P, -1, 0) - P
    t = np.degrees(np.arctan2(np.abs(cross(a, b)), (a * b).sum(1)))
    L = np.linalg.norm(b, axis=1)
    d = abs(t @ (1, -1, 1, -1)) / 4
    return float(d) if 50 < t.min() and t.max() < 130 else 0.0, float(np.tan(np.radians(d)) * min(L[0] + L[2], L[1] + L[3]) / 2)


def mirrored(h, z, x, y, d, tol=.002):
    """面(輪郭 h, 法線 z, 横 x, 縦 y, 原点からの距離 d)が、部品の中心の面 x=0 について左右対称か。対称なら、ひし形に見えても歪みではない。"""
    X = h[:, :1] * x + h[:, 1:] * y + z * d
    return bool(abs(z[0]) < .02 and np.linalg.norm(X[:, None] - X[None] * (-1, 1, 1), axis=2).min(1).max() < tol)


def scan(objs, least=.004, angle=3.0, shift=.005):
    """[dict(joint, at, size, angle, shift, view, mat, face, quad)]。view = ひし形に見える向き(面の法線)。"""
    from loose import roots
    out = []
    for o in objs:
        me = o.data
        n, k = len(me.vertices), len(me.polygons)
        if not k: continue
        g = lambda c, a, d, t: (lambda B: (c.foreach_get(a, B), B)[1])(np.empty(len(c) * d, t))
        V = g(me.vertices, "co", 3, np.float32).reshape(-1, 3).astype(float) * np.array(o.scale)
        N = g(me.polygons, "normal", 3, np.float32).reshape(-1, 3).astype(float)
        A = g(me.polygons, "area", 1, np.float32).astype(float)
        S = g(me.polygons, "loop_start", 1, np.int32)
        L = g(me.loops, "vertex_index", 1, np.int32)
        E = g(me.edges, "vertices", 2, np.int32).reshape(-1, 2)
        mt = g(me.polygons, "material_index", 1, np.int32)
        F = np.repeat(np.arange(k), np.diff(np.r_[S, len(L)]))
        D = (N * V[L[S]]).sum(1)
        R = roots(n, E[:, 0], E[:, 1])
        pr = R[L[S]]
        T = np.bincount(pr, A, n)
        for r in np.flatnonzero(T > least):
            f = np.flatnonzero(pr == r)
            left = np.ones(len(f), bool)
            best = None
            for _ in range(8):  # 大きい順に、同じ平面の面をまとめる
                i = np.where(left, A[f], -1).argmax()
                m = left & (N[f] @ N[f[i]] > .9986) & (np.abs(D[f] - D[f[i]]) < .003)
                s = A[f[m]].sum()
                left &= ~m
                left[i] = False
                if s < .06 * T[r]: break
                z = N[f[i]]
                x = np.cross((0, 0, 1) if abs(z[2]) < .8 else (0, -1, 0), z)
                x /= np.linalg.norm(x)
                y = np.cross(z, x)
                P = V[L[np.isin(F, f[m])]] @ np.c_[x, y]
                h = hull(P)
                q = quad(h) if len(h) > 3 and area(h) < 1.35 * s else None
                if q is None or mirrored(h, z, x, y, D[f[i]]): continue
                a, w = lean(q)
                if a > angle and w > shift and (best is None or w > best[1]): best = (a, w, z, h, q)
            if best:
                P = V[R == r]
                a, w, z, h, q = best
                m = np.bincount(mt[f], A[f]).argmax()
                out.append(dict(joint=o.name.replace("_geo", ""), at=P.mean(0).round(3).tolist(),
                        size=((P.max(0) - P.min(0)) * 100).round(1).tolist(), angle=round(a, 1), shift=round(w, 4),
                        view=z.round(2).tolist(), mat=me.materials[m].name.split(".")[0] if m < len(me.materials) else "",
                        face=h.round(4).tolist(), quad=q.round(4).tolist()))
    return sorted(out, key=lambda d: -d["shift"])


def side(v):
    """面の向き → 言葉。部品の座標で、上 +Z・前 -Y・体の左 +X。"""
    i = max(range(3), key=lambda k: abs(v[k]))
    return (("右", "左"), ("前", "後ろ"), ("真下", "真上"))[i][v[i] > 0] + ("" if abs(v[i]) > .94 else "に近い斜め")


def main(proj, top=24, only=None):
    from PIL import Image, ImageDraw
    proj = pathlib.Path(proj).resolve()
    o = proj / "out" / "skew.json"
    o.parent.mkdir(exist_ok=True)
    r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "skew.py"), "--bl", str(proj), str(o)], capture_output=True, text=True,
        encoding="utf8", errors="replace")
    if "Traceback" in r.stdout + r.stderr or not o.exists(): sys.exit((r.stdout + r.stderr)[-2500:])
    L = json.loads(o.read_text(encoding="utf8"))
    o.unlink()
    seen, K = set(), []
    for d in L:  # 左右で同じ部品は 1 回だけ
        k = (d["joint"].rsplit("_", 1)[0], round(d["shift"], 3), round(d["at"][1], 2), round(d["at"][2], 2))
        if k not in seen and (not only or d["joint"].split("_")[0] in only):
            seen.add(k)
            K.append(d)
    print(f"ひし形に傾いた面を持つ部品 {len(K)} 個(ずれの大きい順)。板をわざと斜めに切った物も含む")
    for i, d in enumerate(K[:top]):
        print(f"{i + 1:3} {d['joint']:9} 位置 {d['at']} 大きさ {d['size']} cm  {d['angle']:4.1f}°  ずれ {d['shift'] * 1000:3.0f}mm  {side(d['view'])}から  {d['mat']}")
    c, n = 200, min(top, len(K))
    im = Image.new("RGB", (c * 9, (c + 34) * -(-max(n, 1) // 9)), "white")
    g = ImageDraw.Draw(im)
    F = pc.font(13)
    for i, d in enumerate(K[:n]):
        x, y = i % 9 * c, i // 9 * (c + 34)
        h, q = np.array(d["face"]), np.array(d["quad"])
        a, b = q.min(0), q.max(0)
        k = (c - 24) / max(b - a)
        f = lambda P: [tuple((p - (a + b) / 2) * k * (1, -1) + (x + c / 2, y + 34 + c / 2)) for p in P]
        g.polygon(f(h), fill=(205, 214, 228), outline=(40, 60, 90))
        q = f(q)
        g.line([*q, q[0]], fill=(220, 60, 40))
        g.text((x + 4, y + 2), f"{i + 1} {d['joint']} {d['angle']}° {d['shift'] * 1000:.0f}mm\n{side(d['view'])} {d['mat']}",
            fill=(150, 0, 0), font=F, spacing=0)
        g.rectangle([x, y, x + c - 1, y + c + 33], outline=(200, 200, 200))
    im.save(proj / "out" / "skew.jpg", quality=90)
    print(f"見る: {proj / 'out' / 'skew.jpg'}")


if __name__ == "__main__":
    if "--bl" in sys.argv:
        proj, o = map(pathlib.Path, sys.argv[sys.argv.index("--bl") + 1:][:2])
        import assemble, bpy
        assemble.load(proj).build("rest")
        o.write_text(json.dumps(scan([q for q in bpy.data.objects if q.name.endswith("_geo")])), encoding="utf8")
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 24, set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None)
