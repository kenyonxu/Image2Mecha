"""sides.py — 左右で違う部品を、書いた行まで突き止める。機体は、デザイン画ではっきり左右が違う所のほかは、左右対称に作る(隠れた側・奥の側は、よく見える側の鏡写し)。
  python tools/sides.py projects/<名>            左右の関節(_L と _R)は互いに、中央の関節(胸・腰・頭)は自分の鏡写しと比べて、相手の無い部品を、書いた行ごとにまとめて出す(flow.py check の検査の 1 つ)
  python tools/sides.py projects/<名> --draw     直立の姿勢で、違う部品に色を付けて描く(out/sides.jpg。赤 = 理由の書かれていない違い、青 = 理由を書いた違い)
わざと左右で違える物は、部品のコードで with P.odd("理由"): の中で足す。関節まるごとなら、rig.py に ASYM = {"gun": "理由"} と書く。どちらにも無い違いが 1 つでも残っていれば不合格。
相手 = 中心の位置と大きさの差が NEAR 以内、形の差(頂点から相手の表面まで)が FORM 以内で、材質が同じ部品。直し方は、まん中の関節なら with P.even():(見えている側の鏡写し)、左右の関節なら if P.mirror の分かれ道をなくす。"""
import argparse, collections, pathlib, subprocess, sys
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import say
NEAR, FORM = .005, .006


def twins(A, B):
    """部品の集まり A の、B の中に相手の無い物の番号。A, B = [(材質と文字, 頂点, 面)]。B の 1 つは、A の 1 つの相手にしかならない。文字は、右側でも読める向きに書くので、同じ文が同じ所にあれば同じとみなす。"""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    box = lambda L: (np.array([(X.min(0) + X.max(0)) / 2 for _, X, _ in L]).reshape(-1, 3),
        np.array([np.ptp(X, axis=0) for _, X, _ in L]).reshape(-1, 3))
    (ca, sa), (cb, sb) = box(A), box(B)
    free, T, out = np.ones(len(B), bool), {}, []

    def gap(p, k, q):  # p の頂点から、q の表面までの、いちばん遠い距離
        if k not in T: T[k] = BVHTree.FromPolygons(q[1].tolist(), q[2])
        return max(T[k].find_nearest(v)[3] for v in p[1].tolist())
    for i, a in enumerate(A):
        d = np.maximum(np.abs(cb - ca[i]).max(1), np.abs(sb - sa[i]).max(1)) if len(B) else np.empty(0)
        k = next((int(j) for j in np.argsort(d) if d[j] < NEAR and free[j] and B[j][0] == a[0]
                and (sa[i].max() < .03 or a[0][0][0] == "「" or max(gap(a, ("b", j), B[j]), gap(B[j], ("a", i), a)) < FORM)), None)
        if k is None: out.append(i)
        else: free[k] = False
    return out


def sort(proj):
    """[(左右の印 L R か空, 関節, 材質, 行, 頂点(関節の座標), 面, 裏返しか, 理由)]。左右で違う部品の全部。もう 1 つの返り値は、同じ形で全部の部品。"""
    import numpy as np
    sys.path[:0] = [str(proj), str(proj / "parts")]
    import rig, who
    from angle import world
    W, G = world(rig.joints(), rig.POSE), {}

    def visit(j, items, V):
        L = np.linalg.inv(W[j]) @ V.B
        G[j] = [(g.src, (*([f"「{g.word[0]}」"] if g.word else []), *sorted({m, *(g.Q or {}).values()})), g.V @ L[:3, :3].T + L[:3, 3], g.F,
                np.linalg.det(L[:3, :3]) < 0, g.odd) for g, m in items]
    who.gather(proj, None, visit)
    S = getattr(rig, "ASYM", {})
    S = S if isinstance(S, dict) else dict.fromkeys(S, "")
    flip = np.array((-1.0, 1, 1))
    odd, every = [], []
    for j, L in G.items():
        n, s = (j[:-2], j[-1]) if j[-2:] in ("_L", "_R") else (j, "")
        every += [(s, j, m, src, X, F, f, why) for src, m, X, F, f, why in L]
        o = G.get(f"{n}_{'R' if s == 'L' else 'L'}", []) if s else L
        for i in twins([q[1:4] for q in L], [(q[1], q[2] * flip, q[3]) for q in o]):
            src, m, X, F, f, why = L[i]
            odd.append((s, j, m, src, X, F, f, S.get(n) or why or ("" if n not in S else "(理由なし)")))
    return odd, every


def table(odd, every):
    """一覧の文と、理由の無い違いの数。"""
    import numpy as np
    G = collections.defaultdict(list)
    bad = [q for q in odd if not q[7]]
    out = [f"部品 {len(every):,} のうち、左右で違う物 {len(odd)}(理由を書いた物 {len(odd) - len(bad)})"]
    for q in odd: G[q[7], (q[1][:-2] if q[0] else q[1]), q[3]].append(q)
    for (why, j, src), L in sorted(G.items(), key=lambda k: (bool(k[0][0]), k[0][1], k[0][2])):
        n = collections.Counter(q[0] for q in L)
        w = max((np.ptp(q[4], axis=0) for q in L), key=lambda s: s.max()) * 100
        side = " ".join(f"{dict(L='左', R='右').get(s, '中央')}{c}" for s, c in sorted(n.items()))
        out.append(f"{'OK' if why else 'NG'}  {j:9}{side:8} いちばん大きい物 {w[0]:.0f}×{w[1]:.0f}×{w[2]:.0f}cm  {'・'.join(sorted({m for q in L for m in q[2]}))}  {src}" + (f"  {why}"
                if why else ""))
    return "\n".join([*out, f"不合格 {len(bad)}"]), len(bad)


def show(odd, every, out, size=900, views=((0, 4), (35, 12), (-35, 12), (180, 8), (90, 4), (-90, 4), (0, 80), (180, 60))):
    """直立の姿勢で、違う部品に色を付けて描く(赤 = 理由なし、青 = 理由あり)。"""
    import bpy, numpy as np
    import assemble, rig, studio
    assemble.reset()
    W = world(rig.joints(), rig.REST)
    sc = bpy.context.scene
    cam = studio.setup(sc, samples=16)
    key = {id(q[4]): bool(q[7]) for q in odd}
    M = {}
    box = []
    for k, c in (("same", (.62, .62, .60)), ("odd", (.80, .02, .02)), ("why", (.05, .20, .75))):
        M[k] = m = bpy.data.materials.new(k)
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (*c, 1)
        b.inputs["Roughness"].default_value = .7
    for s, j, _, _, X, F, f, _ in every:
        Y = X @ W[j][:3, :3].T + W[j][:3, 3]
        box.append((Y.min(0), Y.max(0)))
        me = bpy.data.meshes.new("p")
        me.from_pydata(Y.tolist(), [], [q[::-1] if f else q for q in F])
        me.materials.append(M["same" if id(X) not in key else "why" if key[id(X)] else "odd"])
        sc.collection.objects.link(bpy.data.objects.new("p", me))
    lo, hi = np.min([b[0] for b in box], 0), np.max([b[1] for b in box], 0)
    cam.data.type = "ORTHO"
    cam.data.clip_start, cam.data.clip_end, cam.data.ortho_scale = 5, 90, .93 * float(np.linalg.norm(hi - lo))
    sc.render.resolution_x = sc.render.resolution_y = size
    for i, (az, el) in enumerate(views):
        studio.aim(cam, (lo + hi) / 2, az, el, 40)
        sc.render.filepath = str(out / f"{i:02}_{az:g},{el:g}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("proj")
    a.add_argument("--draw", action="store_true")
    a.add_argument("--out")
    a.add_argument("--to", help="(内部用)")
    if "--" in sys.argv:  # Blender の中
        v = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
        q = sort(pathlib.Path(v.proj))
        (pathlib.Path(v.to) / "list.txt").write_text(table(*q)[0], encoding="utf8")
        show(*q, pathlib.Path(v.to)) if v.draw else None
        sys.exit()
    import tempfile
    v = a.parse_args()
    P = pathlib.Path(v.proj).resolve()
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "sides.py"), str(P), "--to", t, *["--draw"] * v.draw], text=True,
            encoding="utf8", errors="replace", capture_output=True)
        f = pathlib.Path(t) / "list.txt"
        if r.returncode or not f.exists(): sys.exit((r.stdout + r.stderr)[-4000:] or "失敗")
        s = f.read_text(encoding="utf8")
        print(s)
        F = sorted(pathlib.Path(t).glob("*.png"))
        if F:
            o = pathlib.Path(v.out) if v.out else P / "out" / "sides.jpg"
            subprocess.run([sys.executable, str(H / "sheet.py"), str(o), "--cols", "4", "--h", "700", *(f"{f}={f.stem[3:]}" for f in F)],
                check=True, stdout=subprocess.DEVNULL)
            print(f"見る: {o}")
    sys.exit(not s.endswith("不合格 0"))
