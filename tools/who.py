"""who.py — 部品を、書いた行まで突き止める。3 通りに使う。
  python tools/who.py projects/<名> "340,560; 330,580" [--only elbow,gun] [--deep 3]      原画(作品の絵)の点に写っているのがどの部品か。手前から順に「関節・材質・書いた行・部品の座標・面の向き」
  python tools/who.py projects/<名> --clash gun:wrist_R,elbow_R [--deep 20]               2 つの関節の部品どうしの食い込み。深い順に「深さ mm・両方の書いた行・場所」。手と握り、銃と前腕、装甲と内部など
  python tools/who.py projects/<名> --holes chest,pelvis                                  真横・正面・真上から見て、部品の間を突き抜けて向こうが見える穴。広い順に「面積・部品の座標の範囲・まわりの部品を書いた行」。ホースや脚の間など、抜けていてよい所もある
はみ出した板や、隠れて見えない物、めり込んだ物が、どの行で作った物かがすぐ分かる。右側(_R)の座標は、部品のコードと同じく左の座標で出る。
原画の姿勢(rig.POSE)で調べる。控えは使わず、部品の関数を走らせ直す(--only で関節を絞ると速い)。"""
import argparse, pathlib, subprocess, sys
H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H))
import say


def gather(proj, only, visit):
    """機体を組みながら、関節ごとに visit(関節の名前, [(形, 材質)], Lens) を呼ぶ。形には .src(部品を足した行)が付く。"""
    import numpy as np
    sys.path[:0] = [str(proj), str(proj / "parts")]
    import assemble, forge, rig
    from lens import Lens
    P, add, place = forge.Part, forge.Part.add, assemble.part

    def tagged(s, g, m, M=None):  # 部品を足した行(parts/ の中でいちばん内側の行。_ で始まる共通の道具は飛ばす)
        f = sys._getframe(1)
        own = lambda p: p.parent.name == "parts" and p.name[0] != "_"
        while f and not own(pathlib.Path(f.f_code.co_filename)): f = f.f_back
        g.src = f"{pathlib.Path(f.f_code.co_filename).name}:{f.f_lineno} {f.f_code.co_name}" if f else "?"
        return add(s, g, m, M)

    def part(j, M, fn, scale=1, name=None):
        p = P(j, M, j.name.endswith("_R"))
        forge.rng = np.random.default_rng(7)
        fn(p)
        visit(j.name, p.items, Lens(rig, j.name))
    P.add, assemble.part = tagged, part
    try: assemble.load(proj).build("fit", only=only)
    finally: P.add, assemble.part = add, place  # 続けて機体を組めるように、元へ戻す


def under(v, pts):
    """点に写る部品。"""
    import numpy as np
    from mathutils import Vector
    hits = {}

    def visit(j, items, V):
        for q in pts:
            o, d = V(q)
            for g, m in items:
                x = o
                for _ in range(6):  # 同じ部品の表と裏の両方に当たる。表だけ数える
                    h, n, k, _ = g.tree().ray_cast(Vector(x), Vector(d))
                    if h is None: break
                    if np.dot(n, d) < 0:
                        X = V.B @ (*h, 1)
                        hits.setdefault(q, []).append((float((X[:3] - (0, 0, 2)) @ V.R[2]), j, (g.Q or {}).get(k, m), g.src, np.array(h),
                                np.array(n), np.ptp(g.V, axis=0)))
                        break
                    x = np.array(h) + 1e-4 * np.array(d)
    gather(pathlib.Path(v.proj), set(v.only.split(",")) if v.only else None, visit)
    for q in pts:
        L = sorted(hits.get(q, []), key=lambda h: -h[0])
        print(f"px ({q[0]:g}, {q[1]:g})" + ("  何も無い" if not L else ""))
        for z, j, m, src, h, n, w in L[:v.deep or 3]:
            print(f"  手前 {z - L[0][0]:+.3f}m  {j:10} {m:8} {src:28} 位置 {np.round(h, 3).tolist()} 向き {np.round(n, 2).tolist()} 大きさ {np.round(w * 100, 1).tolist()} cm")


def clash(v):
    """2 つの関節の部品どうしの食い込み。深さ = 相手の中に入った頂点・面の中心が、相手の表面までどれだけあるか。"""
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    A, B = (set(q.split(",")) for q in v.clash.split(":"))
    K = {0: [], 1: []}

    def visit(j, items, V):
        for s, S in ((0, A), (1, B)):
            if j in S or j.split("_")[0] in S:
                for g, m in items:
                    X = g.V @ V.B[:3, :3].T + V.B[:3, 3]
                    K[s].append((j, m, g, X, X.min(0), X.max(0), BVHTree.FromPolygons(X.tolist(), [list(f) for f in g.F]),
                            np.array([X[list(f)].mean(0) for f in g.F]), np.linalg.inv(V.B), np.sign(np.linalg.det(V.B[:3, :3]))))
    gather(pathlib.Path(v.proj), {q.split("_")[0] for q in A | B}, visit)
    L = []

    def deep(a, b):
        """a の点のうち、b の中にある物の深さの最大と、その点。"""
        P = np.r_[a[3], a[7]]
        P = P[((P > b[4]) & (P < b[5])).all(1)]
        best = (0.0, None)
        for p in P:
            h, n, _, d = b[6].find_nearest(Vector(p))
            if h is not None and d > best[0] and (np.array(p) - np.array(h)) @ np.array(n) * b[9] < 0:
                k = 0
                o, u = Vector(p), Vector((.577, .589, .566))  # 本当に中か(光線が表面を奇数回通るか)
                while k < 40:
                    r = b[6].ray_cast(o, u)
                    if r[0] is None: break
                    k += 1
                    o = r[0] + u * 1e-5
                if k % 2: best = (float(d), p)
        return best
    for a in K[0]:
        for b in K[1]:
            if (a[4] < b[5]).all() and (b[4] < a[5]).all() and a[6].overlap(b[6]):
                d, p = max(deep(a, b), deep(b, a), key=lambda q: q[0])
                if d > v.over / 1000: L.append((d, a, b, (a[8] @ (*p, 1))[:3]))
    L.sort(key=lambda q: -q[0])
    print(f"{v.clash} の食い込み({v.over:g}mm より深い物) {len(L)} 組")
    for d, a, b, p in L[:v.deep or 20]:
        print(f"  {d * 1000:4.0f}mm  {a[0]} {a[1]} {a[2].src}  ×  {b[0]} {b[1]} {b[2].src}   {a[0]} の座標 {np.round(p, 3).tolist()}")


def through(items, step=.01):
    """部品の集まりを真横・正面・真上から見て、向こうが見える穴。step おきの光線で影絵を作り、どこにも当たらない所のうち、外の背景とつながっていない所を数える。広い順の [(升の数, 向き, 横の軸, 範囲, 縦の軸, 範囲, まわりの部品)]。"""
    import numpy as np
    from mathutils import Vector
    W = [(g.tree(), g.V.min(0), g.V.max(0), getattr(g, "src", "?")) for g, _ in items]
    lo, hi = np.min([w[1] for w in W], 0), np.max([w[2] for w in W], 0)
    L = []

    def grow(s, free):  # s から、free の升だけを通って届く所
        while True:
            t = s.copy()
            t[1:] |= s[:-1]
            t[:-1] |= s[1:]
            t[:, 1:] |= s[:, :-1]
            t[:, :-1] |= s[:, 1:]
            t &= free
            if (t == s).all(): return s
            s = t
    for ax, name in enumerate(("真横", "正面", "真上")):
        a, b = (i for i in range(3) if i != ax)
        A, B = (np.arange(lo[i] - 2 * step, hi[i] + 3 * step, step) for i in (a, b))
        H = np.zeros((len(A), len(B)), bool)
        d = Vector(-np.eye(3)[ax])
        o = np.zeros(3)
        o[ax] = hi[ax] + 1
        for t, l, h, _ in W:
            for i in np.flatnonzero((A >= l[a]) & (A <= h[a])):
                for k in np.flatnonzero((B >= l[b]) & (B <= h[b]) & ~H[i]):
                    o[a], o[b] = A[i], B[k]
                    H[i, k] = t.ray_cast(Vector(o), d)[0] is not None
        s = np.zeros_like(H)
        s[[0, -1]] = s[:, [0, -1]] = True
        F = ~H & ~grow(s, ~H)
        while F.any():
            s = np.zeros_like(F)
            s[tuple(np.argwhere(F)[0])] = True
            s = grow(s, F)
            F &= ~s
            q = np.argwhere(s)
            r = [(C[q[:, i]].min(), C[q[:, i]].max()) for i, C in enumerate((A, B))]
            L.append((len(q), name, "xyz"[a], r[0], "xyz"[b], r[1],
                    sorted({w[3] for w in W if all(w[1][i] < e[1] + 2 * step and w[2][i] > e[0] - 2 * step for i, e in zip((a, b), r))})))
    return sorted(L, key=lambda q: -q[0])


def holes(v):
    J = set(v.holes.split(","))

    def visit(j, items, V):
        if j not in J: return
        L = through(items)
        print(f"{j} 突き抜けた穴 {len(L)} か所")
        for n, name, a, p, b, q, src in L[:v.deep or 12]:
            print(f"  {n:4} cm²  {name}  {a} {p[0]:.2f}〜{p[1]:.2f}  {b} {q[0]:.2f}〜{q[1]:.2f}   まわり: {', '.join(src[:6])}")
    gather(pathlib.Path(v.proj), {q.split("_")[0] for q in J}, visit)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("proj")
    a.add_argument("px", nargs="?", default="")
    a.add_argument("--only", default="")
    a.add_argument("--deep", type=int, default=0)
    a.add_argument("--clash", default="")
    a.add_argument("--holes", default="")
    a.add_argument("--over", type=float, default=2.0)
    if "--" in sys.argv:
        v = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
        clash(v) if v.clash else holes(v) if v.holes else under(v,
            [tuple(map(float, q.split(","))) for q in v.px.replace(";", " ").split()])
    else:
        v = a.parse_args()
        r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "who.py"), str(pathlib.Path(v.proj).resolve()), v.px,
                f"--only={v.only}", "--deep", str(v.deep), f"--clash={v.clash}", f"--holes={v.holes}", "--over", str(v.over)], text=True,
            encoding="utf8", errors="replace", capture_output=True)
        print((r.stdout + r.stderr).strip())
        sys.exit(r.returncode)
