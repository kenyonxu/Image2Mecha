"""描画エンジンへ渡すファイル(scene.py)の検査。答えの分かっている形・動き・画像を書き出し、Blender で読み戻して比べる。
  python tools/bl.py tools/test_scene.py"""
import math, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import bpy, numpy as np
from mathutils import Matrix, Vector
import finish, scene, studio
from forge import *
from proof import check, done
bpy.ops.wm.read_factory_settings(use_empty=True)
mats = finish.library()
sc = bpy.context.scene
TMP = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
D = pathlib.Path(TMP.name)
R = np.random.default_rng(4)


def turn(*deg, at=(0, 0, 0)):
    return np.array(Matrix.Translation(at) @ Matrix.LocRotScale(None,
            Matrix.Rotation(math.radians(deg[2]), 3, "Z") @ Matrix.Rotation(math.radians(deg[1]), 3,
                "Y") @ Matrix.Rotation(math.radians(deg[0]), 3, "X"), None))


def pixels(f, raw=True):
    """画像ファイルの値(高さ, 幅, 4)。上の行から。"""
    i = bpy.data.images.load(str(f))
    i.colorspace_settings.name = "Non-Color" if raw else i.colorspace_settings.name
    A = np.empty(i.size[0] * i.size[1] * 4, np.float32)
    i.pixels.foreach_get(A)
    return A.reshape(i.size[1], i.size[0], 4)[::-1]


# ---- 1) 行列 → 位置・回転・倍率。組み直すと元に戻り、回転の符号は前のコマとつながる
M = np.stack([turn(*(np.array((170, 80, -200)) * t), at=(t, 2 * t, -t)) for t in np.linspace(0, 1, 60)])
k = np.array((1.2, .7, 2.0))
M[:, :3, :3] *= k
T, q, S = scene.trs(M)
x, y, z, w = q.T
Q = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)], 1)
e = max(np.abs(Q * S[:, None] - M[:, :3, :3]).max(), np.abs(T - M[:, :3, 3]).max(), np.abs(S - k).max())
step = (q[1:] * q[:-1]).sum(1).min()
check("行列の分解", e < 1e-6 and step > .9, f"組み直しの誤差 {e:.1e}  隣のコマの回転の近さ {step:.3f}")

# ---- 2) glb: 骨 3 本の鎖に箱を 1 つずつ付けて動かし、Blender で読み戻す。どのコマでも、頂点が計算どおりの所にあるか
bind = [turn(0, 0, 0, at=(0, 0, .2)), turn(20, -30, 40, at=(.3, -.1, .9)), turn(-70, 10, 5, at=(.2, .5, 1.4))]
par = [-1, 0, 1]
F = 12
W = np.empty((F, 3, 4, 4))
for f in range(F):
    for b in range(3):
        L = bind[b] if par[b] < 0 else np.linalg.inv(bind[par[b]]) @ bind[b]
        L = L @ turn(9 * f * (b + 1), -5 * f, 7 * f * b, at=(.01 * f, 0, .02 * f * (b == 0)))
        W[f, b] = L if par[b] < 0 else W[f, par[b]] @ L
C = np.array([(x, y, z) for x in (-.1, .1) for y in (-.2, .2) for z in (-.05, .3)])
tri = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
        (1, 5, 7), (1, 7, 3)])
P = np.concatenate([C @ b[:3, :3].T + b[:3, 3] for b in bind])
N = np.concatenate([(C - C.mean(0)) / np.linalg.norm(C - C.mean(0), axis=1)[:, None] @ b[:3, :3].T for b in bind])
B = np.repeat(np.arange(3), 8)
UV = R.random((24, 2))
show = np.ones((F, 3, 3))
show[[0, 1, 2, 3, 9, 10, 11], 2] = 0  # 先の骨は、5〜9 コマ目にだけ有る
g = scene.Glb()
s = g.bones(["root", "arm", "hand"], par, bind)
g.mesh("body", s, {"red": dict(P=P, N=N, bone=B, tri=np.concatenate([tri + 8 * i for i in range(3)]), uv=[UV])},
    {"red": dict(rgb=(200, 40, 30), rough=.4)})
g.move("motion", s, par, W, 24)
g.save(D / "a.glb")
g.J["animations"].clear()
g.move("motion", s, par, W, 24, show)
g.save(D / "b.glb")
sc.render.fps = 24
bpy.ops.import_scene.gltf(filepath=str(D / "a.glb"))
o = next(o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers))
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
far = []
me = o.data
idx = None


def shape(f):
    sc.frame_set(f)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return np.array([e.matrix_world @ v.co for v in e.data.vertices])


for f in range(1, F + 1):
    want = np.concatenate([(P[B == b] - bind[b][:3, 3]) @ bind[b][:3, :3] @ W[f - 1, b, :3, :3].T + W[f - 1, b, :3, 3] for b in range(3)])
    X = shape(f)
    far.append(np.linalg.norm(X - want, axis=1).max() if len(X) == len(want) else np.inf)
check("glb の形と動き", max(far) < 2e-5 and [b.name for b in arm.data.bones] == ["root", "arm", "hand"],
    f"読み戻した頂点のずれ 最大 {max(far) * 1000:.4f}mm({F} コマ × {len(P)} 点)")
far = np.linalg.norm(shape(0) - shape(1), axis=1).max(), max(np.linalg.norm(shape(F + i) - shape(F), axis=1).max()
    for i in range(1, scene.PAD + 1))
check("glb の動きの前後の余白", max(far) < 1e-6 and arm.animation_data.action.frame_range[1] == F + scene.PAD,
    f"前 1 コマ・後ろ {scene.PAD} コマは、端と同じ姿勢")
v = np.empty(len(me.loops), int)
me.loops.foreach_get("vertex_index", v)
n = np.array([c.vector for c in me.corner_normals])
u = np.array([d.uv for d in me.uv_layers[0].data])
c = np.array([m.diffuse_color[:] if not m.node_tree else m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value[:]
        for m in me.materials])[0, :3]
check("glb の法線・UV・色", np.abs(n - (N @ scene.Y.T)[v] @ np.linalg.inv(scene.Y.T)).max() < 1e-3
    and np.abs(np.c_[u[:, 0], 1 - u[:, 1]] - UV[v]).max() < 1e-5 and np.abs(c - finish.lin((200, 40, 30))).max() < 1e-4,
    f"法線の差 {np.abs(n - N[v]).max():.1e}")
[bpy.data.objects.remove(q) for q in list(bpy.data.objects)]
bpy.ops.import_scene.gltf(filepath=str(D / "b.glb"))
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
e = 0
for f in range(1, F + 1):
    for d in (-.4, 0, .4):
        sc.frame_set(math.floor(f + d), subframe=(f + d) % 1)
        e = max(e, *(np.abs(np.array(b.scale) - show[f - 1, i]).max() for i, b in enumerate(arm.pose.bones)))
check("glb の現れたり消えたりする骨", e < 1e-4, f"コマの前後 .4 コマまで、そのコマの大きさのまま(差 {e:.1e})")
[bpy.data.objects.remove(q) for q in list(bpy.data.objects)]

# ---- 3) 部品 → 頂点の表。向きの決まらない角(背中合わせの面が分け合う頂点)、面ごとに向きの違う角、並び順によらない指紋
def solid(name, V, F, smooth=True):
    m = bpy.data.meshes.new(name)
    m.from_pydata(V, [], F)
    m.materials.append(mats["steel"])
    m.polygons.foreach_set("use_smooth", [smooth] * len(F))
    m.update()
    o = bpy.data.objects.new(name, m)
    sc.collection.objects.link(o)
    bpy.context.view_layer.update()
    return o


def facing(q):
    """三角の面ごとの向き(長さ 1)。"""
    a, b, c = (q["P"][q["tri"][:, i]] for i in range(3))
    f = np.cross(b - a, c - a)
    return f / np.linalg.norm(f, axis=1)[:, None]


o = solid("card", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2), (0, 4, 3)])
raw = np.linalg.norm([c.vector for c in o.data.corner_normals], axis=1).min()
q = next(iter(scene.pieces([o], lambda o: 0, False).values()))
n = q["N"]
face = facing(q)
check("向きの決まらない角", raw < .5 and np.abs(np.linalg.norm(n, axis=1) - 1).max() < 1e-4
    and (n[q["tri"]] * face[:, None]).sum(-1).min() > .99, f"Blender の法線の長さ 最小 {raw:.2f} → 書き出した物は、どれも 1 で、面の向き")
o = solid("box", [tuple(p) for p in C], [tuple(t) for t in tri], False)
q = next(iter(scene.pieces([o], lambda o: 0, False).values()))
face = facing(q)
check("角の立った箱", len(q["P"]) == 24 and (q["N"][q["tri"]] * face[:, None]).sum(-1).min() > .999,
    f"頂点 8 → {len(q['P'])}(面の向きごとに分ける)")
e = bpy.data.objects.new("leg", None)
sc.collection.objects.link(e)
A = Part(e, mats)
A.add(Billet.box(-.2, .3, -.1, .1, 0, .5).geo(), "cream")
A.add(Billet.box(-.1, .1, -.3, .1, .4, .7).geo(), "steel")
A.build()
bpy.context.view_layer.update()
O = [bpy.data.objects["leg_geo"]]
q = scene.pieces(O, lambda o: 3)
a = scene.bag(q)
mix = {}
for m, r in q.items():
    i, j = R.permutation(len(r["P"])), R.permutation(len(r["tri"]))
    back = np.argsort(i)
    mix[m] = dict(P=r["P"][i], N=r["N"][i], bone=r["bone"][i], tri=np.roll(back[r["tri"][j]], 1, 1), uv=[t[i] for t in r["uv"]])
b = scene.bag(mix)
m = next(iter(q))
q[m]["P"][5, 0] += .001
c = scene.bag(q)
q[m]["P"][5, 0] -= .001
q[m]["bone"][5] = 2
d = scene.bag(q)
check("並び順によらない指紋", a == b and c[m] != a[m] and d[m] != a[m] and set(a) == {"cream", "steel"},
    "並べ替えても同じ・1 点を 1mm 動かすか、付く骨を変えると違う")

# ---- 4) 画像: 書いた値がそのまま読めるか
A = R.normal(size=(7, 13, 4)).astype(np.float32) * 50
scene.exr(D / "a.exr", A)
b = pixels(D / "a.exr")
check("EXR", b.shape == A.shape and np.array_equal(b, A), "7×13 の負の数も含む値が、1 ビットも違わない")
A = 10 ** R.uniform(-3, 2, (16, 32, 1)) * R.uniform(.2, 1, (16, 32, 3))
scene.hdr(D / "a.hdr", A)
b = pixels(D / "a.hdr")[..., :3]
e = np.abs(b - A).max(2) / A.max(2)
check("HDR", b.shape == A.shape and e.max() < 1 / 128, f".001〜100 の明るさで、差は最大 {e.max() * 100:.2f}%")

# ---- 5) 環境の光: studio.sky の式が、Blender の world をカメラで写した値と同じか
[bpy.data.objects.remove(q) for q in list(bpy.data.objects)]
w = studio.world(sc, strength=1.3)
t = w.node_tree
t.links.new(next(n for n in t.nodes if n.type == "BACKGROUND"
        and abs(n.inputs["Strength"].default_value - 1.3 * studio.AMBIENT) < 1e-5).outputs[0],
    next(n for n in t.nodes if n.type == "OUTPUT_WORLD").inputs[0])
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.angle = math.pi / 2
r = sc.render
r.engine = "CYCLES"
r.resolution_x = r.resolution_y = 64
r.resolution_percentage = 100
sc.cycles.samples = 1
sc.cycles.use_denoising = False
sc.cycles.pixel_filter_type = "BOX"
sc.cycles.filter_width = .01
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_depth = "32"
e = []
u = (np.arange(64) + .5) / 32 - 1
for i, to in enumerate(((0, 0, 1), (0, 0, -1), (-.75, -.9, .2), (1, .4, .1), (0, 1, .3))):
    cam.rotation_euler = Vector(to).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    r.filepath = str(D / f"sky{i}.exr")
    bpy.ops.render.render(write_still=True)
    d = np.stack([*np.meshgrid(u, -u), -np.ones((64, 64))], -1) @ np.array(cam.matrix_world)[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    e.append(np.abs(pixels(D / f"sky{i}.exr")[..., :3] - studio.sky(d, 1.3)).max())
check("環境の光の式", max(e) < .02,
    f"5 方向 × 4096 点で、Blender の world との差は最大 {max(e):.4f}(明るさ 0〜{studio.sky(d, 1.3).max():.1f} のうち)")

# ---- 6) 煙の粒の表: 数・包む球・次のコマの値・太陽の陰
n, F = 21, 9
Z = np.zeros((n, F, 3, 4), np.float32)
at = R.uniform(-2, 2, (n, 3))
at[0], at[1] = (0, 0, 5), (0, 0, 3)
go = R.uniform(-.1, .1, (n, 3))
a, b = R.integers(0, 3, n), R.integers(5, F, n)
a[:2], b[:2] = 0, F - 1
for i in range(n):
    for f in range(a[i], b[i] + 1):
        Z[i, f] = (*(at[i] + go[i] * f * (i > 1)), .8), (*(3 * [.3 + .02 * f]), f / 10), (0, 0, 0, 1)
beam = np.zeros((3, F, 4))
beam[:, :] = (0, 0, 1.5, 0)
beam[0, 2:4, 3], beam[1, 3:6, 3], beam[2, 6:8, 3] = 70, 50, 30
beam[1, :, :3] = (0, 0, 4)
K = scene.lanes(beam)
lit = [[int(q[f, 3]) for q in K] for f in range(F)]
check("発射の光の列", len(K) == 2 and [sorted(v) for v in lit] == [[0, 0], [0, 0], [0, 70], [50, 70], [0, 50], [0, 50], [0, 30], [0, 30],
        [0, 0]] and (K[:, 1:8, 2] > 0).sum() >= 10, "前後の 1 コマも含めて重なる 3 つの光が、2 列に収まる")
A, N = scene.puffs(Z, range(n), [9.0] * n, np.array((0, 0, 1.0)), K)
C = N // 8
Q = 1 + C + 6 * N
on = Z[:, :, 1, 0] > 0
soon = on | np.c_[on[:, 1:], on[:, -1:]]
ok = N == int(-(-soon.sum(0).max() // 8) * 8) and A.shape == (F, Q + 4 + N,
    4) and (A[:, 0, 0] == soon.sum(0)).all() and (A[:, 0, 1] == 2).all() and scene.puffs(Z, [0] * n, [9.0] * n,
    np.array((0, 0, 1.0)))[0].shape == (F, Q, 4)
worst = 0
seen, dim = [], []
for f in range(F):
    k = int(A[f, 0, 0])
    p = A[f, 1 + C:1 + C + 6 * k].reshape(k, 6, 4)
    g = min(f + 1, F - 1)
    who = [int(q[5, 3]) for q in p]
    ok &= sorted(who) == sorted(np.flatnonzero(soon[:, f]))
    seen.append(dict(zip(who, p)))
    dim.append(dict(zip(who, A[f, Q + 4:Q + 4 + k])))
    ok &= all(np.allclose(A[f, Q + 2 * c], (*K[c, f, :3], K[c, f, 3] or -float(K[c, g, 3] > 0)))
        and np.allclose(A[f, Q + 2 * c + 1], K[c, g]) for c in range(2))
    for j, (i, q) in enumerate(zip(who, p)):
        c = A[f, 1 + j // 8]
        worst = max(worst, *(np.linalg.norm(q[s, :3] - c[:3]) + q[s + 2, :3].max() - c[3] for s in (0, 1)))
        ok &= np.allclose(q[0], Z[i, f, 0] if on[i, f] else (*Z[i, g, 0, :3], -1)) and (np.allclose(q[1], Z[i, g, 0]) if on[i, g]
            else q[1, 3] == -1)
T = np.zeros((9, F, 3, 4), np.float32)
T[:8, :4, 1, :3] = T[8, 4:, 1, :3] = .1
ok &= scene.puffs(T, [0] * 9, [9.0] * 9, np.array((0, 0, 1.0)))[1] == 16  # 8 粒が消えるのと入れ替わりに 1 粒現れる: 1 行に 9 粒入る
check("煙の粒の表", ok and worst < 1e-4 and (A[:, 1 + C:Q].reshape(F, N, 6, 4)[:, :, :2, 3] == -1).any((0, 1)).all(),
    f"{F} コマ × 最大 {on.sum(0).max()} 粒。現れる前・消えた後には印が付く。どの粒も、次のコマの位置も、包む球の中(はみ出し {max(0, worst) * 1000:.3f}mm)")
# 太陽の側の粒(0)には全部届き、その陰の粒(1)には、真ん中を通り抜ける分だけ弱まって届く。答えは、粒の濃さの式を細かく足し合わせて出す
ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
z = np.linspace(-1, 1, 20001)
thick = np.mean([np.trapezoid(ramp(1 - ramp(abs(z), .15, .98) + g - .28, 0, .34) * (1 - ramp(abs(z), .80, .99)), z)
        for g in (-.24, -.1, 0, .1, .24)]) * .3 * .8 * 9
a, b = seen[0][0][5, 0], seen[0][1][5, 0]
check("煙の粒の陰(太陽)", a == 1 and abs(-np.log(b) / thick - 1) < .02,
    f"届く割合: 太陽の側の粒 {a:.3f}  その陰の粒 {b:.3f}(答え {np.exp(-thick):.3f})")
u, v = (next(c for c in range(2) if K[c, f, 3] == w) for f, w in ((3, 70), (3, 50)))
far, mid = dim[3][0][2 * u], dim[3][0][2 * v]
check("煙の粒の陰(発射の光)", 0 < far < .6 and mid == 1 and dim[3][1][2 * u] > .95 and dim[2][0][2 * u + 1] == far,
    f"届く割合: 高さ 1.5m の光から見て、3m の粒の陰にある 5m の粒 {far:.3f}、手前の 3m の粒 {dim[3][1][2 * u]:.3f}、2 つの粒の間(4m)の光から見た 5m の粒 {mid:.3f}")

# ---- 7) 煙に当たる光: Mecha.ush の MechaSmoke が使う式(空・太陽・発射の光)が、Blender(EEVEE)で描いた煙の箱の明るさと同じか。Blender の光の計算が変わったら、ここで分かる
[bpy.data.objects.remove(q) for q in list(bpy.data.objects)]
r.engine = "BLENDER_EEVEE"
sc.eevee.taa_render_samples = 16
sc.eevee.volumetric_tile_size = "2"
w = studio.world(sc, strength=1.3)
back = [(n.inputs["Strength"], n.inputs["Strength"].default_value) for n in w.node_tree.nodes if n.type == "BACKGROUND"]
bpy.ops.mesh.primitive_cube_add(size=1)
o = bpy.context.object
m = bpy.data.materials.new("smoke")
t = m.node_tree
t.nodes.clear()
v = t.nodes.new("ShaderNodeVolumePrincipled")
t.links.new(v.outputs[0], t.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
v.inputs["Color"].default_value = (1, 1, 1, 1)
v.inputs["Anisotropy"].default_value = .25
o.data.materials.append(m)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 100
sun, lamp = (bpy.data.objects.new(k, bpy.data.lights.new(k, k)) for k in ("SUN", "POINT"))
[sc.collection.objects.link(q) for q in (cam, sun, lamp)]
sc.camera = cam
phase = lambda c: .9375 / (4 * np.pi * (1.0625 - .5 * c) ** 1.5)
unit = lambda q: np.array(q, float) / np.linalg.norm(q)


def seen_from(D, size, dens, sky=False, to=None, dist=None):
    """1 辺 size の煙の箱を D の向きに見た、真ん中の明るさ。to = 光のある向き(dist を渡すと点の光、無ければ太陽)。"""
    o.scale = (size,) * 3
    v.inputs["Density"].default_value = dens
    cam.location = Vector(D) * -6 * size
    cam.rotation_euler = Vector(D).to_track_quat("-Z", "Y").to_euler()
    sun.hide_render, lamp.hide_render = to is None or dist is not None, to is None or dist is None
    sun.data.energy, sun.data.angle = 3, .01
    L = lamp.data
    L.energy, L.shadow_soft_size, L.volume_factor = 1000, .25, .12
    if to is not None:
        sun.rotation_euler = Vector(to).to_track_quat("Z", "Y").to_euler()
        lamp.location = Vector(to) * (dist or 1)
    for k, x in back: k.default_value = x if sky else 0
    r.filepath = str(D_ / "smoke.exr")
    bpy.ops.render.render(write_still=True)
    q = pixels(D_ / "smoke.exr")[30:34, 30:34, :3].mean((0, 1))
    bpy.data.images.remove(bpy.data.images["smoke.exr"])
    return q


D_, (_, amb, lean, *_) = pathlib.Path(TMP.name), scene.ambient(1.3)
e = []
for q in ((1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (.3, .4, -.8)):
    d = unit(q)
    e.append(np.abs(seen_from(d, 1, 30, True) / (amb + d @ lean) - 1).max())
check("煙に当たる空の光", max(e) < .05, f"5 方向から見た濃い煙の箱と、式の差は最大 {max(e) * 100:.1f}%")
e = []
for q, to in (((0, 1, 0), (0, -1, 0)), ((0, 1, 0), (0, 1, 0)), ((0, 1, 0), (-.4, -.6, .7)), ((.5, .8, 0), (1, 0, .2))):
    d, to = unit(q), unit(to)
    e.append(abs(seen_from(d, .4, .5, to=to)[0] / (3 * phase(d @ to) * (1 - np.exp(-.5 * .4 / np.abs(d).max()))) - 1))
check("煙に当たる太陽の光", max(e) < .05, f"4 通りの向きの薄い煙の箱と、式の差は最大 {max(e) * 100:.1f}%")
e = []
for to, far in (((1, 0, 0), .4), ((0, 1, 0), .8), ((0, -1, 0), 1.6), ((.6, .3, .8), .8)):
    to = unit(to)
    d = np.array((0, 1.0, 0))
    e.append(abs(seen_from(d, .1, .5, to=to,
                dist=far)[0] / (1000 / (4 * np.pi) * .12 / (far ** 2 + .714 * .25 ** 2) * phase(d @ to) * (1 - np.exp(-.05))) - 1))
check("煙に当たる発射の光", max(e) < .05, f"4 通りの向きと距離の薄い煙の箱と、式の差は最大 {max(e) * 100:.1f}%")
TMP.cleanup()
done()
