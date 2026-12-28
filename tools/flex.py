"""flex.py — 動かしたとき、部品どうしが食い込まないかを、部品の行まで突き止める。つながった部品(ももとすね、上腕と前腕など)も、離れた部品(腕と胴、銃と脚など)も調べる。連動する関節(rig.py の LINK)も一緒に動かす。
  python tools/flex.py projects/<名>                                計画した動きの全部で、全部の関節の組を調べる(flow.py anim の検査の 1 つ)
  python tools/flex.py projects/<名> --draw                         見つかった所を、外からいちばんよく見える向きで描く(out/flex.jpg。左 そのまま、右 食い込みの線を赤で)
  python tools/flex.py projects/<名> knee_L 0,20,40,60,75          関節 1 つを、角度(°)ごとに測る。深い順に「深さ mm・両方の書いた行・場所」
  python tools/flex.py projects/<名> knee_L 0,20,40,60,75 --draw   同じ角度で、その関節のまわりだけを横・後ろから描く(out/flex_knee_L.jpg)
  python tools/flex.py projects/<名> --fold                         IK で引ける手足ごとに、伸ばした所から曲げていったときの深さの表と、食い込み始める手前の角度。--draw の画で確かめて、rig.py の IK の fold に書く
不合格 = 原画の姿勢より 3cm を超えて深くなり、しかも、その食い込みの線が外から 4cm 以上見える関節。直し方は、形を逃がす / 間の部品を連動して回す(LINK) / 動きを浅くする。
棒が筒に入る、箱が皿の陰に重なるなど、そう見えて自然な所は、必ず --draw の画で見てから、rig.py に BURY = {"hip": (12, "理由")} と、許す深さ(cm)を書く。離れた部品どうしなら {"wing+pauld": (9, "理由")}。
角度は、関節の曲がる軸(X)の角度。ほかの軸は原画の姿勢のまま。"""
import argparse, hashlib, math, pathlib, pickle, re, subprocess, sys
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import say
ALLOW, SEE, RAYS = .03, .04, 64  # 深さ m, 外から見える線の長さ m, 見えるかを調べる向きの数


class Lump:
    """部品 1 つ。X = 関節の座標での頂点(倍率と左右反転をかけた後), F = 面, src = 書いた行, m = 材質。"""
    def __init__(s, src, m, X, F, flip):
        import numpy as np
        s.src, s.m, s.X, s.F, s.flip = src, m, X, F, flip
        s.C = np.array([X[f].mean(0) for f in F])
        s.at(np.eye(4))

    def at(s, M):
        """行列 M で置く。"""
        import numpy as np
        s.W = s.X @ M[:3, :3].T + M[:3, 3]
        s.P = np.r_[s.W, s.C @ M[:3, :3].T + M[:3, 3]]
        s.lo, s.hi, s._tree = s.W.min(0), s.W.max(0), None
        return s

    @property
    def tree(s):
        from mathutils.bvhtree import BVHTree
        if s._tree is None: s._tree = BVHTree.FromPolygons(s.W.tolist(), s.F)
        return s._tree


def inside(p, b):
    """点 p が、塊 b の中にある深さ m(外なら 0)。いちばん近い面の裏側で、しかも光線が表面を奇数回通るとき、中とみなす。"""
    import numpy as np
    from mathutils import Vector
    h, n, _, d = b.tree.find_nearest(Vector(p))
    if h is None or (np.array(p) - np.array(h)) @ np.array(n) * b.flip >= 0: return 0.0
    k, o, u = 0, Vector(p), Vector((.577, .589, .566))
    while k < 40:
        r = b.tree.ray_cast(o, u)
        if r[0] is None: break
        k += 1
        o = r[0] + u * 1e-5
    return float(d) if k % 2 else 0.0


def deep(a, b):
    """塊 a と b の食い込みの (深さ m, 場所)。相手の中に入った頂点・面の中心から、相手の表面までの距離の最大。"""
    if not a.tree.overlap(b.tree): return 0.0, None
    best = (0.0, None)
    for x, y in ((a, b), (b, a)):
        for p in x.P[((x.P > y.lo) & (x.P < y.hi)).all(1)]:
            d = inside(p, y)
            if d > best[0]: best = d, p
    return best


def grow(A, B, R, over=.002):
    """部品の集まり A(動かさない)に対して、B を R = {見出し: A から見た行列} の順に置いたときの食い込み。見出し "" が原画の姿勢。それより over m 以上深くなる組を、深い順に [(増えた深さ, A の部品, B の部品, {見出し: (深さ, 場所)})] で返す。"""
    import numpy as np
    if not A or not B: return []
    for q in A: q.at(np.eye(4))
    lo, hi, out = np.array([a.lo for a in A]), np.array([a.hi for a in A]), {}
    for k, M in R.items():
        for j, b in enumerate(B):
            b.at(M)
            for i in np.flatnonzero(((lo < b.hi) & (hi > b.lo)).all(1)):
                d, p = deep(A[i], b)
                if d > 5e-4: out.setdefault((i, j), {})[k] = d, p
    L = [(max((v[0] for k, v in r.items() if k), default=0.0) - r.get("", (0,))[0], A[i], B[j], r) for (i, j), r in out.items()]
    return sorted((q for q in L if q[0] > over), key=lambda q: -q[0])


def seam(a, b):
    """塊 a と b の表面が交わる線。[(中点, 長さ m, a の面の外向き, b の面の外向き)]。"""
    import numpy as np
    out = []

    def cross(P, n, c, u):  # 面 P を平面 (n, c) が切る区間(線の向き u での位置)
        h = P @ n - c
        q = np.roll(h, -1)
        k = (h > 0) != (q > 0)
        if not k.any(): return None
        x = P[k] + (np.roll(P, -1, 0)[k] - P[k]) * (h[k] / (h[k] - q[k]))[:, None]
        t = x @ u
        return t.min(), t.max(), x[0]

    def face(q, i):
        P = q.W[q.F[i]]
        r = np.roll(P, -1, 0)
        n = np.cross(P - P[0], r - P[0]).sum(0)
        l = np.linalg.norm(n)
        return (P, n / l, float(n @ P[0] / l)) if l > 1e-10 else None
    for i, j in a.tree.overlap(b.tree):
        f, g = face(a, i), face(b, j)
        if not f or not g: continue
        u = np.cross(f[1], g[1])
        l = np.linalg.norm(u)
        if l < .05: continue  # ほぼ平行な面
        u /= l
        p, q = cross(f[0], g[1], g[2], u), cross(g[0], f[1], f[2], u)
        if p and q and min(p[1], q[1]) - max(p[0], q[0]) > 1e-4:
            lo, hi = max(p[0], q[0]), min(p[1], q[1])
            out.append((p[2] + u * ((lo + hi) / 2 - p[2] @ u), hi - lo, f[1] * a.flip, g[1] * b.flip))
    return out


class Eye:
    """外から見えるかを調べる目。関節ごとに全部の部品を 1 つの網にまとめておき、点から RAYS 方向へ光線を飛ばす。"""
    def __init__(s, D):
        import numpy as np
        from mathutils.bvhtree import BVHTree
        w = np.arange(RAYS) + .5
        z = 1 - 2 * w / RAYS
        t = np.pi * (1 + 5 ** .5) * w
        s.dir = np.c_[np.sqrt(1 - z * z) * np.cos(t), np.sqrt(1 - z * z) * np.sin(t), z]
        s.skin = {}
        for n, L in D.items():
            k = np.cumsum([0] + [len(q.X) for q in L]).tolist()
            if L:
                s.skin[n] = BVHTree.FromPolygons(np.concatenate([q.X for q in L]).tolist(),
                    [[i + o for i in f] for q, o in zip(L, k) for f in q.F])

    def look(s, a, b, M, W, names, most=90):
        """部品 a(関節 names[0])に対して b(関節 names[1])を行列 M に置いたとき、交わりの線のうち、機体の外から見える (長さ m, 向きごとの見える長さ, 見える点)。W = {関節: 世界行列}。どの部品にも当たらずに抜ける向きが 4 つ以上あれば、見えるとみなす。"""
        import numpy as np
        from mathutils import Vector
        a.at(np.eye(4))
        b.at(M)
        L = seam(a, b)
        k = max(1, -(-len(L) // most))
        V = np.zeros(RAYS)
        S, pts = 0.0, []
        A = W[names[0]]
        # 当たりやすい、近くの部品から調べる
        T = [(np.linalg.inv(W[j]) @ A, s.skin[j]) for j in sorted(s.skin, key=lambda j: j not in names)]
        for p, l, u, v in L[::k]:
            o = p + (u + v) / max(np.linalg.norm(u + v), 1e-6) * .004
            F = [i for i in np.flatnonzero((s.dir @ u > .1) & (s.dir @ v > .1))
                if not any(t.ray_cast(Vector(m[:3, :3] @ o + m[:3, 3]), Vector(m[:3, :3] @ s.dir[i]))[0] for m, t in T)]
            if len(F) > 3:
                S += l * k
                V[F] += l * k
                pts.append(p)
        return S, V, pts


def pair(rig, joint):
    """joint を曲げると動く関節の組: [動かない親, joint, joint に連動する関節 …]。"""
    return [{n: p for n, p, _ in rig.joints()}[joint], joint, *(n for n, (a, *_) in getattr(rig, "LINK", {}).items() if a == joint)]


def pose(rig, joint, x):
    """原画の姿勢から、joint の曲がる軸の角度だけを x° にした姿勢(連動する関節も付いてくる)。"""
    from motion import linked
    q = dict(rig.POSE)
    q[joint] = (x, *tuple(q.get(joint, (0, 0, 0)))[1:])
    return linked([q], getattr(rig, "LINK", {}))[0]


def gather(proj, names):
    """関節 names の部品 {関節: [Lump]}。全部の関節を集めたら控え(out/cache/flex.pkl)に取り、形を決めるファイルが変わるまで使い回す。"""
    import numpy as np
    sys.path[:0] = [str(proj), str(proj / "parts")]
    import bones, rig, who
    from angle import world
    T = [n for n, _, _ in rig.joints()]
    h = hashlib.sha1()
    [h.update(f.read_bytes()) for f in [*sorted(H.glob("*.py")), *sorted(proj.glob("*.py")), *sorted(proj.glob("parts/*.py")),
            *sorted(proj.glob("measure/*")), proj / "fit.json"] if f.is_file() and f.name not in ("flex.py", "plan.py", "anim.py")]
    f = proj / "out" / "cache" / "flex.pkl"
    if f.exists():
        try: key, G = pickle.loads(f.read_bytes())
        except Exception: key = None  # 書きかけの控え
        if key == h.hexdigest(): return {n: [Lump(*q) for q in G[n]] for n in names}
    W, G = world(rig.joints(), rig.POSE), {n: [] for n in (T if set(names) >= set(T) - {"root"} else names)}

    def visit(j, items, V):
        if j in G:
            L = np.linalg.inv(W[j]) @ V.B
            s = float(np.sign(np.linalg.det(L[:3, :3])))
            G[j] = [(g.src, m, g.V @ L[:3, :3].T + L[:3, 3], [list(map(int, q)) for q in g.F], s) for g, m in items]
    who.gather(proj, {n.split("_")[0] for n in G}, visit)
    if set(G) == set(T):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps((h.hexdigest(), G)))
    return {n: [Lump(*q) for q in G[n]] for n in names}


def measure(proj, joint, angles, over=2.0, top=20):
    """関節 1 つを、角度ごとに測る。"""
    import numpy as np
    proj = pathlib.Path(proj)
    sys.path.insert(0, str(proj))
    import bones, rig
    from angle import world
    N, x0 = pair(rig, joint), rig.POSE.get(joint, (0,))[0]
    D = gather(proj, N)
    W = {k: world(rig.joints(), pose(rig, joint, x)) for k, x in (("", x0), *((f"{x:g}", x) for x in angles))}
    L = []
    for i, m in enumerate(N):
        for n in N[i + 1:]:
            L += [(*q, m, n) for q in grow(D[m], D[n], {k: np.linalg.inv(w[m]) @ w[n] for k, w in W.items()}, over / 1000)]
    L.sort(key=lambda q: -q[0])
    print(f"{' と '.join(N)}: 原画の姿勢({x0:.1f}°)より {over:g}mm 以上深く食い込む組 {len(L)}   角度 " + " ".join(f"{x:g}°"
            for x in angles))
    mm = lambda r, x: r.get(x, (0,))[0] * 1000
    for _, a, b, r, m, n in L[:top]:
        p = max(r.values(), key=lambda v: v[0])[1]
        print(f"  {' '.join(f'{mm(r, f'{x:g}'):4.0f}' for x in angles)} mm(原画 {mm(r, ''):.0f})  {m} {a.m} {a.src}  ×  {n} {b.m} {b.src}   {m} の座標 {np.round(p, 3).tolist()}")
    return L


def leave(B, a, b, joined):
    """rig.BURY に書いた、許す (深さ cm, 理由)。書き方は、つながった部品なら子の関節の名前、離れた部品どうしなら "wing+pauld"(順は問わない)。_L _R は付けても、付けなくてもよい。"""
    s = lambda n: re.sub(r"_[LR]$", "", n)
    return next((B[k] for k in ((b, s(b)) if joined else (f"{a}+{b}", f"{b}+{a}", f"{s(a)}+{s(b)}", f"{s(b)}+{s(a)}")) if k in B), (0, ""))


def differ(R, I, most, eps):
    """置き方の列 R(0 番が原画の姿勢)のうち、番号 I の中から、互いになるべく違う物を most 個まで選ぶ。残りがどれも、選んだ物から eps 以内になったら止める。違いの大きさ = 位置のずれと、50cm 先でのずれ m。"""
    import numpy as np
    q = np.concatenate([R[:, :3, 3], .5 * R[:, :3, :3].reshape(-1, 9)], 1)
    I = np.asarray(I)
    far = np.linalg.norm(q[I] - q[0], axis=1)
    out = []
    while len(out) < most and len(I) and far.max() > eps:
        out.append(int(I[far.argmax()]))
        far = np.minimum(far, np.linalg.norm(q[I] - q[out[-1]], axis=1))
    return out


def meet(D, W):
    """外形の箱が重なるコマ {(関節, 関節): [W の番号]}。重ならない組は入らない。"""
    import numpy as np
    C = {n: np.array([[c[(k >> i) & 1][i] for i in range(3)] for k in range(8)])
        for n, c in ((n, (np.min([q.X.min(0) for q in L], 0), np.max([q.X.max(0) for q in L], 0))) for n, L in D.items() if L)}
    X = {n: np.array([c @ w[n][:3, :3].T + w[n][:3, 3] for w in W]) for n, c in C.items()}
    lo, hi, N = {n: x.min(1) for n, x in X.items()}, {n: x.max(1) for n, x in X.items()}, list(C)
    return {(a, b): k.tolist() for i, a in enumerate(N) for b in N[i + 1:]
        if len(k := np.flatnonzero(((lo[a] < hi[b]) & (lo[b] < hi[a])).all(1)))}


def motion(proj, out=None):
    """計画した動きの全部で、部品どうしを調べる。つながった部品は、親から見た置き方の違いが大きいコマを 6 つまで、離れた部品は、外形の箱が重なるコマから、5cm より違う置き方を全部(48 まで)選んで測る。out を渡すと、見つかった所を描く。返り値 = 不合格の数。"""
    import numpy as np
    proj = pathlib.Path(proj)
    sys.path.insert(0, str(proj))
    import build, plan, rig
    T = {n: p for n, p, _ in rig.joints()}
    J = build.build("fit")
    plan.B.weigh(J)
    P = plan.frames()[0]
    W, W0 = [plan.B.fk({**rig.POSE, **p}) for p in P], plan.B.fk(rig.POSE)
    D = gather(proj, list(T))
    big = {n: [q for q in L if np.ptp(q.X, axis=0).max() > .06] for n, L in D.items()}
    eye = Eye(D)
    rel = lambda w, a, b: np.linalg.inv(w[a]) @ w[b]
    bad, V = 0, []
    B = getattr(rig, "BURY", {})

    def test(a, b, I, R, joined):
        nonlocal bad
        hit, dark = [], 0.0
        for d, x, y, r in grow(big[a], big[b], {str(i) if i else "": R[i] for i in (0, *I)}, ALLOW)[:16]:
            i = int(max((k for k in r if k), key=lambda k: r[k][0]))
            S, v, pts = eye.look(x, y, R[i], W[i - 1], (a, b))
            if S > SEE: S -= eye.look(x, y, R[0], W0, (a, b))[0]
            if S > SEE: hit.append((S, d, i, x, y, v, pts))
            else: dark = max(dark, d)
        lim, why = leave(B, a, b, joined)
        d = max((q[1] for q in hit), default=0.0) * 100
        ng = d > lim
        bad += ng
        if hit:
            S, _, i, x, y, *_ = max(hit, key=lambda q: q[0])
            V.append((b, a, ng, max(hit, key=lambda q: q[0])))
            print(f"{'NG' if ng else 'OK'}  {a} と {b}  深さ {d:.1f}cm" + (f"(許す深さ {lim:g}cm: {why})" if lim
                    else "") + f"  いちばん見えるのはコマ {plan.F[i - 1]} の {S * 100:.0f}cm: {x.m} {x.src} × {y.m} {y.src}")
        elif dark: print(f"OK  {a} と {b}  奥で {dark * 100:.1f}cm(外から見えない)")

    G = [(a, b) for a, b in dict.fromkeys([(p, n) for n, p in T.items() if p] + [(a, n) for n, (s, *_) in getattr(rig, "LINK", {}).items()
                for a in (s, T[s])]) if a != b]
    print(f"つながった部品どうしの食い込み(動きの中で、原画の姿勢より {ALLOW * 100:g}cm を超えて深くなり、外から見える所)")
    for a, b in G:
        if big[a] and big[b]:
            R = np.array([rel(w, a, b) for w in (W0, *W)])
            test(a, b, differ(R, range(1, len(R)), 6, .02), R, True)
    K = {k: v for k, v in meet(big, W).items() if k not in G and k[::-1] not in G}
    n = 0
    print("離れた部品どうしの食い込み(同じ条件)")
    for (a, b), I in K.items():
        R = np.array([rel(w, a, b) for w in (W0, *W)])
        I = differ(R, [i + 1 for i in I], 48, .05)
        n += len(I)
        test(a, b, I, R, False)
    print(f"調べた組: つながった部品 {len(G)}、離れた部品 {len(K)}(近づくコマを、合わせて {n} とおり)")
    print("不合格", bad)
    if out: show(build.build("fit"), P, W, plan.F, V, R0=eye.dir, out=pathlib.Path(out))
    return bad


def folds(proj, n=16):
    """IK の手足を、伸ばした所から 150° まで曲げていき、つながった部品がどこから食い込むかを測る。食い込み始め = 原画の姿勢より ALLOW か BURY を超え、計画した動きの中のいちばん深い所よりも ALLOW 深い。"""
    import numpy as np
    proj = pathlib.Path(proj)
    sys.path.insert(0, str(proj))
    import build, film, ik, plan, rig
    from motion import linked
    T, LK, BURY = [q[0] for q in rig.joints()], getattr(rig, "LINK", {}), getattr(rig, "BURY", {})
    D = {k: [q for q in v if np.ptp(q.X, axis=0).max() > .06] for k, v in gather(proj, T).items()}
    J = build.build("fit")
    plan.B.weigh(J)
    film.keys(J, plan.frames()[0], np.array(plan.F))
    arm = J["root"].rig
    L = ik.chains(arm)
    M = ik.fk(arm, ik.bones(L), ik.times(arm))
    W0 = plan.B.fk(rig.POSE)
    print("IK の手足を曲げたときの、つながった部品の食い込み(深さ cm。角度は、いちばん伸ばした所から)")

    # ボーンの角度 → 関節の角度
    def angle(j, x):
        a, b = [J[j].channels((t, 0, 0))[0][0] for t in (0, 30)]
        return (math.degrees(x) - a) / (b - a) * 30

    for c in L:
        s = ik.Limb(arm, c | dict(fold=ik.FOLD), M)
        if s.X is None: continue
        k = 1 + (s.gear[0] if s.gear else 0)
        deg = lambda x: math.degrees(abs(x - s.X[0])) * k
        used = s.A[-1][np.argmin(s.dist), 0]
        X = np.linspace(used, s.X[-1], n)
        W = []
        N = [c["root"], *c["mids"]]
        N += [j for j, (a, *_) in LK.items() if a in N[1:]]
        first, rows = n, []
        for x in X:
            q = dict(rig.POSE)
            q |= {j: (angle(j, v), *tuple(q.get(j, (0, 0, 0)))[1:3])
                for j, v in zip(c["mids"], [np.polyval(s.gear, x), x] if s.gear else [x])}
            W.append(plan.B.fk(linked([q], LK)[0]))
        for a, b in ((a, b) for i, a in enumerate(N) for b in N[i + 1:]):
            G = grow(D[a], D[b], {"": np.linalg.inv(W0[a]) @ W0[b]} | {str(i): np.linalg.inv(w[a]) @ w[b] for i, w in enumerate(W)}, .01)
            v = [100 * max([r.get(str(i), (0,))[0] - r.get("", (0,))[0] for *_, r in G] or [0]) for i in range(n)]
            lim = max(ALLOW * 100, BURY.get(b, BURY.get(re.sub("_[LR]$", "", b), (0,)))[0], v[0] + ALLOW * 100)
            first = min([first, *(i for i in range(n) if v[i] > lim)])
            if max(v) > ALLOW * 100:
                rows.append(f"      {a} と {b}: " + " ".join(f"{x:.0f}" for x in v))
        print(f"  {c['name']}  計画では {deg(used):.0f}° まで曲げる。" + (f"食い込み始める手前は {deg(X[max(0, first - 1)]):.0f}°"
                if first < n else f"上限の {deg(X[-1]):.0f}° まで食い込まない") + f"(いまの上限 fold={c['fold']:g})",
            *([" " * 6 + "角度 " + " ".join(f"{deg(x):.0f}" for x in X), *rows] if rows else []), sep="\n")


def show(J, P, W, F, V, R0, out, size=560):
    """見つかった所を、外からいちばんよく見える向きから 2 枚ずつ描く(そのまま / 食い込みの線を赤で)。"""
    import bpy, numpy as np
    from mathutils import Vector
    import bones, studio
    sc = bpy.context.scene
    cam = studio.setup(sc, samples=16)
    cam.data.type = "ORTHO"
    cam.data.clip_start, cam.data.clip_end = 5, 60
    sc.render.resolution_x = sc.render.resolution_y = size
    m = bpy.data.materials.new("seam")
    t = m.node_tree
    t.nodes.clear()
    e, o = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeOutputMaterial")
    e.inputs[0].default_value = (1, 0, 0, 1)
    t.links.new(e.outputs[0], o.inputs[0])
    for k, (b, a, ng, (S, d, i, x, y, v, pts)) in enumerate(V):
        M = W[i - 1][a]
        to = lambda q: np.asarray(q) @ M[:3, :3].T + M[:3, 3]
        D = R0 @ M[:3, :3].T
        n = Vector(D[int((v * (1 - .35 * np.clip(-D[:, 2], 0, 1))).argmax())])
        q = to(pts)
        c = Vector((q.min(0) + q.max(0)) / 2)  # 真下からの向きは選びにくくする
        bones.pose(J, P[i - 1])
        cam.rotation_quaternion = n.to_track_quat("Z", "Y")
        cam.location = c + n * 30
        cam.data.ortho_scale = max(.9, 3 * float(np.linalg.norm(np.ptp(q, axis=0))))
        x.at(np.eye(4))
        y.at(np.linalg.inv(M) @ W[i - 1][b])
        u = bpy.data.curves.new("seam", "CURVE")
        u.dimensions = "3D"
        u.bevel_depth = .004
        u.materials.append(m)
        r = bpy.data.objects.new("seam", u)
        for p, l, f, g in seam(x, y):
            w = np.cross(f, g)
            w *= l / 2 / max(np.linalg.norm(w), 1e-9)
            s = u.splines.new("POLY")
            s.points.add(1)
            s.points.foreach_set("co", [z for h in to([p - w, p + w]) for z in (*h, 1)])
        for h in (0, 1):
            if h: sc.collection.objects.link(r)
            sc.render.filepath = str(out / f"{k:02}_{h}_{b}_コマ{F[i - 1]}_{'NG' if ng else 'OK'}.png")
            bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(r)


def draw(proj, joint, angles, out, views=((90, 0), (-90, 0), (180, 0), (150, 25)), size=620):
    """曲げる関節・その親・連動する関節だけを、角度ごとに描く。親を動かさず、関節の根元を中央に置く。"""
    import numpy as np, bpy
    from mathutils import Vector
    import assemble, studio
    proj = pathlib.Path(proj)
    B = assemble.load(proj)
    import rig
    N = pair(rig, joint)
    for i, x in enumerate(angles):
        q = pose(rig, joint, x)
        J = B.build({**rig.REST, **{n: q[n] for n in N[1:]}}, {n.split("_")[0] for n in N})
        sc = bpy.context.scene
        cam = studio.setup(sc, samples=16)
        cam.data.type = "ORTHO"
        cam.data.clip_start, cam.data.clip_end = 15, 45
        sc.render.resolution_x = sc.render.resolution_y = size
        O = [o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith("_geo")]
        keep = [f"{n}_geo" for n in N]
        X = np.concatenate([np.array([o.matrix_world @ Vector(c) for c in o.bound_box]) for o in O if o.name in keep])
        c = Vector(np.array(J[joint].matrix_world)[:3, 3])
        h = 2.1 * np.abs(X - np.array(c)).max()
        for o in bpy.data.objects:
            o.hide_render = o.type == "MESH" and not any(o.name.startswith(k) for k in N)
        for k, (az, el) in enumerate(views):
            studio.aim(cam, c, az, el)
            cam.data.ortho_scale = h
            sc.render.filepath = str(pathlib.Path(out) / f"{k}_{i:02}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("proj")
    a.add_argument("joint", nargs="?", default="")
    a.add_argument("angles", nargs="?", default="0,20,40,60,75")
    a.add_argument("--draw", action="store_true")
    a.add_argument("--fold", action="store_true")
    a.add_argument("--over", type=float, default=2.0)
    a.add_argument("--top", type=int, default=20)
    a.add_argument("--out")
    a.add_argument("--to", help="(内部用)")
    v = a.parse_args([" " + q if re.match(r"-\d", q) else q
            for q in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])])
    A = [float(x) for x in v.angles.split(",")]  # 負の角度を、オプションと間違えないように
    if "--" in sys.argv:  # Blender の中
        if v.fold:
            folds(v.proj)
            sys.exit()
        if not v.joint: sys.exit(motion(v.proj, v.to) > 0)
        draw(v.proj, v.joint, A, v.to) if v.to else measure(v.proj, v.joint, A, v.over, v.top)
        sys.exit()
    import tempfile
    P = pathlib.Path(v.proj).resolve()
    bl = [sys.executable, str(H / "bl.py"), str(H / "flex.py"), str(P), *([v.joint, v.angles] if v.joint else []),
        *(["--fold"] if v.fold else []), "--over", str(v.over), "--top", str(v.top)]
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([*bl, *(["--to", t] if v.draw else [])], text=True, encoding="utf8", errors="replace", capture_output=True)
        print((r.stdout + r.stderr).strip()[-6000:])
        F = sorted(pathlib.Path(t).glob("*.png"))
        if F:
            o = pathlib.Path(v.out) if v.out else P / "out" / (f"flex_{v.joint}.jpg" if v.joint else "flex.jpg")
            subprocess.run([sys.executable, str(H / "sheet.py"), str(o), "--cols", str(len(A) if v.joint else 6), "--h", "420",
                    *(f"{f}={f'{A[int(f.stem[2:])]:g}°' if v.joint else f.stem[5:].replace('_', ' ')}" for f in F)], check=True,
                stdout=subprocess.DEVNULL)
            print(f"見る: {o}")
    sys.exit(r.returncode)
