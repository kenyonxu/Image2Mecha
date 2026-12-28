"""組み上げた機体の検査。 python tools/bl.py tools/check.py projects/<名前>
  飛ばした部品(MISS) / 足裏の接地 / 面と三角形の裏返り / 面の数 / 部品の重さと重心。左右対称は sides.py が、どこにも触れていない部品は loose.py が、別に調べる"""
import pathlib, sys, warnings
OLD = set()
warnings.simplefilter("always", DeprecationWarning)
warnings.showwarning = lambda m, c, f, l, *a: issubclass(c, DeprecationWarning) and OLD.add(f"{pathlib.Path(f).name}:{l} {m}")
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H)]
import numpy as np
proj = pathlib.Path(sys.argv[sys.argv.index("--") + 1]).resolve()
import assemble
B = assemble.load(proj)
import bpy, forge, motion
from loose import roots
from proof import check, done


def verts(o):
    V = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", V)
    return V.reshape(-1, 3).astype(float)


J = B.build(pose="rest")
G = {o.name[:-4]: o for o in bpy.data.objects if o.name.endswith("_geo")}
check("飛ばしたボルト・溝・印", not forge.MISSES, f"{len(forge.MISSES)} 件")
tot = flip = 0
for o in G.values():
    me = o.data
    k = len(me.polygons)
    A, N, L, S = np.empty(k), np.empty(k * 3), np.empty(k, int), np.empty(k, int)
    me.polygons.foreach_get("area", A)
    me.polygons.foreach_get("normal", N)
    me.polygons.foreach_get("loop_start", S)
    C = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", C)
    C = C.reshape(-1, 3)
    f = (N.reshape(-1, 3) * C[S]).sum(1) < -.2
    tot += A.sum()
    flip += A[f].sum()
check("面の裏返り", flip / tot < .003, f"面積の {flip / tot * 100:.2f}%")
bent, where, out = 0.0, {}, {}
for n, o in G.items():  # 多角形の中で裏返った三角形(へこんだ多角形の割り方の失敗。画では黒いひびに見える)
    me = o.data
    me.calc_loop_triangles()
    k = len(me.loop_triangles)
    T, L, V, C = np.empty(k * 3, np.int32), np.empty(k * 3, np.int32), verts(o), np.empty(len(me.loops) * 3, np.float32)
    me.loop_triangles.foreach_get("vertices", T)
    me.loop_triangles.foreach_get("loops", L)
    me.corner_normals.foreach_get("vector", C)
    a, b, c = V[T.reshape(-1, 3)].transpose(1, 0, 2)
    X = np.cross(b - a, c - a)
    A = np.linalg.norm(X, axis=1) / 2
    h = (X[:, None] * C.reshape(-1, 3)[L.reshape(-1, 3)]).sum(-1).mean(1) / np.maximum(2 * A, 1e-12)
    f = (h < -.5) & (A > 2e-5)
    if f.any():
        bent += A[f].sum()
        where[n] = f"{f.sum()}枚 {V[T.reshape(-1, 3)[f][0]].mean(0).round(2).tolist()}"
    # 閉じた部品なのに体積が負 = 全部の面が内側を向いている(旋盤の断面を逆の順に書いたとき。Blender では気づかず、Unreal では輪郭線の殻が表に出て黒くなる)
    U = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].ravel()[T.reshape(-1, 3)]
    r = roots(U.max() + 1, np.r_[U[:, 0], U[:, 1]], np.r_[U[:, 1], U[:, 2]])[U[:, 0]]
    k, i = np.unique(r, return_inverse=True)
    m = np.stack([np.bincount(i, X[:, j]) for j in range(3)], 1)
    vol, area = np.bincount(i, (a * np.cross(b, c)).sum(1)) / 6, np.bincount(i, A)
    for j in np.flatnonzero((np.linalg.norm(m, axis=1) < 1e-3 * area) & (vol < -1e-3 * area ** 1.5 / 10)):
        out.setdefault(n, []).append(f"{np.ptp(a[i == j], axis=0).round(2).tolist()}m @ {a[i == j].mean(0).round(2).tolist()}")
check("裏返った三角形", bent < 1e-3, f"{bent * 1e4:.1f}cm² " + "  ".join(f"{k}: {v}" for k, v in list(where.items())[:6]))
check("内側を向いた部品", not out, f"{sum(map(len, out.values()))} 個 " + "  ".join(f"{k}: 大きさ・位置 {v[0]}"
        for k, v in list(out.items())[:8]))
print(f"面の数 {sum(len(o.data.polygons) for o in G.values()):,}  表面積 {tot:.0f}m²")
rig = B.rig
FEET = getattr(rig, "FEET", ["ankle_L", "ankle_R"])  # 床に着く関節(4 脚などは rig.py に書く)
name = lambda n: n.replace("ankle_", "")
for p in ("fit", "rest"):
    J = B.build(pose=p) if p == "fit" else J
    bpy.context.view_layer.update()
    for s in FEET:
        o = bpy.data.objects.get(f"{s}_geo")
        if o and p == "fit":
            V = verts(o) * np.array(o.scale)
            M = np.array(o.matrix_world.normalized())
            z = (V @ M[:3, :3].T + M[:3, 3])[:, 2].min()
            check(f"足裏の接地 {name(s)}(原画の姿勢)", abs(z) < .012, f"床から {z * 1000:.1f}mm")
heft = getattr(rig, "HEFT", {})
bd = motion.Body(rig.joints(), heft)
m = bd.weigh({k: v for k, v in J.items()})
M = bd.fk(rig.POSE)
c = bd.com(M)
print("重さの割合(体積×見かけの比重)" if heft else "重さの割合(体積)",
    "  ".join(f"{k} {v[0] / m * 100:.0f}%" for k, v in sorted(bd.mass.items(), key=lambda q: -q[1][0])[:8]))
print("原画の姿勢の重心", c.round(3), " 足首", *(M[n][:3, 3].round(3) for n in FEET))
P = []
for s in FEET:
    o = bpy.data.objects[f"{s}_geo"]
    V = verts(o) * np.array(o.scale)
    W = np.array(o.matrix_world.normalized())
    X = V @ W[:3, :3].T + W[:3, 3]
    P.append(X[X[:, 2] < .03][:, :2])
    Q = V[X[:, 2] < X[:, 2].min() + .006]
    print(f"足 {name(s)} の長さ(足首から) 前 {V[:, 1].min():.3f} 後ろ {V[:, 1].max():.3f}  幅 {V[:, 0].min():.3f}〜{V[:, 0].max():.3f}   床に着く範囲(plan の sole, half) 前 {Q[:, 1].min():.3f} 後ろ {Q[:, 1].max():.3f}  幅 {Q[:, 0].min():.3f}〜{Q[:, 0].max():.3f}")
H2 = motion.hull2(np.concatenate(P))
note = ""
if heft:  # 重さの仮定で結果が変わるので、仮定なしの値も必ず見せる
    b1 = motion.Body(rig.joints())
    b1.weigh(J)
    note = f"  見かけの比重 {heft} と仮定。全部同じ密度なら {motion.margin(b1.com(M)[:2], H2) * 1000:.0f}mm"
check("重心が足の範囲に入る(立っていられる)", motion.margin(c[:2], H2) > 0, f"縁まで {motion.margin(c[:2], H2) * 1000:.0f}mm{note}")
import fx, studio  # 撮影と演出の道具も一度通し、Blender の「廃止予定」の知らせを集める
sc = bpy.context.scene
studio.setup(sc, 4)
fx.Fx(sc, 9).puff(bpy.data.materials["fx_smoke"], 1, (0, 0, 1), (0, 0, 1), .1, .3, 9)
fx.bloom(sc)
check("廃止予定の書き方を使っていない", not OLD, f"Blender {bpy.app.version_string} " + " / ".join(sorted(OLD)))
done()
