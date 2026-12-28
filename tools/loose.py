"""loose.py — どこにも触れていない部品(宙に浮いた物)を見つける。check.py が呼ぶ。1 つだけ調べるとき: python tools/bl.py tools/loose.py projects/<名> [すき間 mm] [--plan 5]
--plan n で、動きの計画(plan.py)から等間隔の n コマを取り出し、動いている途中で部品が離れないかを見る(関節の軸が短いと、曲げたときにだけ離れる)。
面の上に点をまき、1 辺 g の升目に入れる。同じ升に入った部品どうしを「触れている」とつなぎ、いちばん大きいかたまりに届かない物を浮いた部品とする。
外から見えない物(箱の中に丸ごと隠れた軸など)は数えない。返り値 = [dict(joint, at, size, gap, mats)]。"""
import numpy as np


def roots(n, a, b):
    """辺 (a[i], b[i]) でつながる組の番号(0..n-1 のうち最小の番号)。"""
    L = np.arange(n)
    while True:
        x, y = L[a], L[b]
        m = np.minimum(x, y)
        K = L.copy()
        np.minimum.at(K, x, m)
        np.minimum.at(K, y, m)
        while True:
            Q = K[K]
            if (Q == K).all(): break
            K = Q
        if (K == L).all(): return L
        L = K


def gather(objs, h, rng):
    """(点, 部品の番号, 部品ごとの (物体, 材質の番号)), 面積。部品 = 頂点がつながったひとかたまり。"""
    X, I, W, A, base = [], [], [], [], 0
    for o in objs:
        me = o.data
        me.calc_loop_triangles()
        n, t = len(me.vertices), len(me.loop_triangles)
        if not t: continue
        V = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", V)
        M = np.array(o.matrix_world)
        V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        T = np.empty(t * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", T)
        T = T.reshape(-1, 3)
        mt = np.empty(t, np.int32)
        me.loop_triangles.foreach_get("material_index", mt)
        L = roots(n, np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])
        u, k = np.unique(L[T[:, 0]], return_inverse=True)
        a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 2
        c = np.ceil(a / h ** 2).astype(int) + 1
        r = np.repeat(np.arange(t), c)
        p = rng.random((len(r), 2))
        s = p.sum(1) > 1
        p[s] = 1 - p[s]
        q = V[T[r]]
        X.append(np.concatenate([q[:, 0] + (q[:, 1] - q[:, 0]) * p[:, :1] + (q[:, 2] - q[:, 0]) * p[:, 1:], V[T].reshape(-1, 3)]))
        I.append(np.concatenate([k[r], np.repeat(k, 3)]) + base)
        W += [(o, set(np.unique(mt[k == i]).tolist()) if len(u) < 4000 else set()) for i in range(len(u))]
        A.append(np.bincount(k, a, len(u)))
        base += len(u)
    return np.concatenate(X), np.concatenate(I), W, np.concatenate(A)


def touch(X, I, g):
    """同じ升に点が入った部品の組 (a, b)。"""
    a, b = [], []
    for off in (0, .5):  # 升目を半分ずらして 2 回見る(升の境目で隣り合う物も拾う)
        q = np.floor(X / g + off).astype(np.int64) + 100000
        key = (q[:, 0] * 400009 + q[:, 1]) * 400009 + q[:, 2]
        P = np.unique(np.c_[key, I], axis=0)
        s = P[1:, 0] == P[:-1, 0]
        a.append(P[:-1, 1][s])
        b.append(P[1:, 1][s])
    return np.concatenate(a), np.concatenate(b)


def adrift(objs, up, g=.016, least=.04, wide=.025):
    """自分の関節の部品にも、親の関節の部品にも触れず、子の関節の部品だけに支えられている物(大きさ least m 以上、すき間 wide m 以上)。
    例: ももの端のひざの球が、ももから離れて、すねのピンにだけ触れている。全部をまとめて見る find では、つながっていると数えてしまう。up = {関節: 親}。"""
    from mathutils import kdtree
    out, name = [], lambda o: o.name.replace("_geo", "")
    for o in objs:
        X, I, W, A = gather([o, *(q for q in objs if name(q) == up.get(name(o)))], g * .75, np.random.default_rng(3))
        mine = np.array([w[0] is o for w in W])
        L = roots(len(A), *touch(X, I, g))
        main = set(np.unique(L[~mine]).tolist()) | {int(np.bincount(L[mine], A[mine], len(A)).argmax())}
        for r in set(np.unique(L).tolist()) - main:
            Y = X[L[I] == r]
            size = Y.max(0) - Y.min(0)
            if size.max() < least: continue
            Z = X[(L[I] != r) & ((X > Y.min(0) - .3) & (X < Y.max(0) + .3)).all(1)]
            kd = kdtree.KDTree(max(len(Z), 1))
            [kd.insert(p, i) for i, p in enumerate(Z)]
            kd.balance()
            gap = min((kd.find(p)[2] for p in Y[:: max(1, len(Y) // 1500)]), default=9) if len(Z) else 9
            if gap >= wide:
                ids = np.flatnonzero(L == r)
                out.append(dict(joint=name(o), at=Y.mean(0).round(2).tolist(), size=(size * 100).round(1).tolist(),
                        gap=round(gap * 1000), parts=len(ids),
                    mats=sorted({o.data.materials[k].name for i in ids for k in W[i][1] if k < len(o.data.materials)})))
    return sorted(out, key=lambda d: -max(d["size"]))


def find(objs, g=.016, seed=3):
    import bpy
    from mathutils import Vector, kdtree
    X, I, W, A = gather(objs, g * .75, np.random.default_rng(seed))
    n = len(A)
    L = roots(n, *touch(X, I, g))
    S = np.bincount(L, A, n)
    top = int(S.argmax())
    dg = bpy.context.evaluated_depsgraph_get()
    sc = bpy.context.scene
    D = [Vector((x, y, z)).normalized() for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z]
    skip = set()
    while True:  # 升の境目で分かれた物は、実際の距離が g 未満ならつなぎ直す。つながる物が無くなるまで繰り返す
        out, near, m = [], [], L[I]
        for r in np.unique(L):
            if r == top or r in skip: continue
            Y = X[m == r]
            y = Y[np.linspace(0, len(Y) - 1, 10).astype(int)]
            c = Y.mean(0)
            # どの向きにも抜けない = 中に隠れている
            if not any(not sc.ray_cast(dg, Vector(p) + d * .004, d)[0] for p in y for d in D):
                skip.add(r)
                continue
            for w in (.05, .2, 1.0, 9.0):
                Z = X[(m == top) & ((X > Y.min(0) - w) & (X < Y.max(0) + w)).all(1)]
                if len(Z): break
            Z = Z[:: max(1, len(Z) // 40000)]
            kd = kdtree.KDTree(len(Z))
            [kd.insert(p, i) for i, p in enumerate(Z)]
            kd.balance()
            gap = min(kd.find(p)[2] for p in Y[:: max(1, len(Y) // 1500)])
            ids = np.flatnonzero(L == r)
            o = W[ids[0]][0]
            if gap < g:
                near.append(r)
                continue
            out.append(dict(joint=o.name.replace("_geo", ""), at=c.round(2).tolist(), size=((Y.max(0) - Y.min(0)) * 100).round(1).tolist(),
                    gap=round(gap * 1000), parts=len(ids), mats=sorted({o.data.materials[k].name for i in ids for k in W[i][1]
                        if k < len(o.data.materials) and W[i][0] is o})))
        if not near: return sorted(out, key=lambda d: -max(d["size"]))
        L[np.isin(L, near)] = top


def show(L, limit=12):
    for d in L[:limit]:
        print(f"    浮いた部品 {d['joint']} 位置 {d['at']} m  大きさ {d['size']} cm  すき間 {d['gap']} mm  {d['parts']} 個  {' '.join(d['mats'])}")
    if len(L) > limit: print(f"    ほか {len(L) - limit} か所")


if __name__ == "__main__":
    import pathlib, sys
    H = pathlib.Path(__file__).parent
    sys.path[:0] = [str(H)]
    a = sys.argv[sys.argv.index("--") + 1:]
    proj = pathlib.Path(a[0]).resolve()
    import assemble, bpy
    B = assemble.load(proj)
    n = int(a.pop(a.index("--plan") + 1)) if "--plan" in a else 0
    a = [x for x in a if x != "--plan"]
    g = float(a[1]) if len(a) > 1 else 16.0
    J = B.build(pose="fit")
    bpy.context.view_layer.update()
    objs = [o for o in bpy.data.objects if o.name.endswith("_geo")]
    if not n:
        L = find(objs, g / 1000)
        show(L, 40)
        print(("NG  " if L else "OK  ") + f"どこにも触れていない部品 {len(L)} か所(すき間 {g:.0f}mm まではつながっていると見る)")
        K = adrift(objs, {n: p for n, p, _ in B.rig.joints()}, g / 1000)
        show(K, 40)
        print(("NG  " if K
                else "OK  ") + f"自分の関節から離れ、子の関節の部品だけが支えている部品 {len(K)} か所(すき間 25mm 以上)\n不合格 {bool(L) + bool(K)}")
        sys.exit(bool(L or K))
    import plan
    plan.B.weigh(J)
    P, _ = plan.frames()
    bad = 0
    import bones
    for i in np.linspace(0, len(P) - 1, n + 1).astype(int)[:-1]:
        bones.pose(J, P[i])
        bpy.context.view_layer.update()
        L = find(objs, g / 1000)
        bad += bool(L)
        print(("NG  " if L else "OK  ") + f"コマ {plan.F[i]}: 離れた部品 {len(L)} か所")
        show(L, 6)
    print("不合格", bad)
    sys.exit(bad > 0)
