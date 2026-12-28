"""部品集・採寸・動き・演出の道具の検査。答えが分かっている形と動きで確かめる(forge.py の検査は test_forge.py、画像を読む道具の検査は test_image.py)。
  python tools/bl.py tools/test_kit.py"""
import math, pathlib, sys, tempfile, types
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import bmesh, bpy, numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import assemble, bones, comp, drape, film, finish, forge, fx, grasp, hand, loose, rebone, skew
import hardware as hw
import motion as mo
from fitcam import place
from forge import *
from lens import Lens
from proof import check, done, facing
from straight import Straight
bpy.ops.wm.read_factory_settings(use_empty=True)
mats = finish.library()
sc = bpy.context.scene
EYE = np.eye(4)
TMP = []


def folder():
    """一時フォルダ。最後にまとめて消す。"""
    TMP.append(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))
    return pathlib.Path(TMP[-1].name)


def new(n):
    e = bpy.data.objects.new(n, None)
    sc.collection.objects.link(e)
    return e


def volume(S):
    return sum(np.dot(S.V[f[0]], np.cross(S.V[f[i]], S.V[f[i + 1]])) for f in S.F for i in range(1, len(f) - 1)) / 6


# ---- 1) 規格部品: 面の向き、ひとつながりか、狙った所に端が来るか
A, B = np.array((.1, -.2, .3)), np.array((.5, .1, .9))
L = np.linalg.norm(B - A)
u = (B - A) / L
W = dict(plate=None)
KIT = dict(piston=(lambda P: hw.piston(P, A, B, .05), (A, B, .066)), cable=(lambda P: hw.cable(P, [A, (.3, -.2, .3), B], .02), None),
    tank=(lambda P: hw.tank(P, A, B, .1), (A, B, .002)), link=(lambda P: hw.link(P, (0, 0, 0), (0, .3, .4), .08, .05, .04), None),
    hinge=(lambda P: hw.hinge(P, A, B, .03), (A, B, .003)), antenna=(lambda P: hw.antenna(P, A, u, L), (A, B, .012)),
    barrel=(lambda P: hw.barrel(P, A, B, .04), (A, B, .002)),
           handle=(lambda P: hw.handle(P, EYE, .3, .1), None), vent=(lambda P: hw.vent(P, EYE, .3, .2), None),
    latch=(lambda P: hw.latch(P, EYE, .1, .14), None), strip=(lambda P: hw.strip(P, EYE, .2, .03), None),
    dial=(lambda P: hw.dial(P, EYE, [(0, .1), (.02, .1), (.02, .06), (.03, .05), (.03, 0)]), None),
    rail=(lambda P: hw.rail(P, EYE, .5), None), ribs=(lambda P: hw.ribs(P, EYE, .4, .2), None),
    nozzle=(lambda P: hw.nozzle(P, EYE, .1, .2), None))
for n, (fn, ends) in KIT.items():
    e = new(n)
    P = Part(e, mats)
    fn(P)
    f = max(facing(g) for g, _ in P.items)
    X = np.concatenate([g.V for g, _ in P.items])
    P.build()
    bpy.context.view_layer.update()
    o = [q for q in bpy.data.objects if q.name == f"{n}_geo"]
    gone = loose.find(o) if n not in ("ribs",) else []
    far = 0.0
    if ends:
        t = (X - ends[0]) @ u
        far = max(abs(t.min()), abs(t.max() - L))
    check(f"部品 {n}", f < .002 and np.isfinite(X).all() and not gone and (not ends or far <= ends[2]),
        f"逆向き {f * 100:.2f}%  浮いた所 {len(gone)}" + (f"  端のずれ {far * 1000:.0f}mm" if ends else ""))
    bpy.data.objects.remove(o[0])
    bpy.data.objects.remove(e)

# ---- 2) 手: 手のひらの幅、指の本数、指先の向き(下)
for w in (.2, .5):
    e = new("hand")
    P = Part(e, mats)
    T = hand.hand(P, w, "flat")
    X = np.concatenate([g.V for g, _ in P.items[:2]])
    f = max(facing(g) for g, _ in P.items)
    P.build()
    bpy.context.view_layer.update()
    o = bpy.data.objects["hand_geo"]
    gone = loose.find([o])
    y = [T[k][1] for k in ("index", "middle", "ring", "little")]
    check(f"手 幅 {w}m", abs(np.ptp(X[:, 1]) / w - 1) < .02 and len(T) == 5
        and all(T[k][2] < -1.3 * w for k in ("index", "middle", "ring", "little")) and all(np.diff(y) > 0) and T["thumb"][1] < y[0]
        and f < .002 and not gone,
        f"手のひら {np.ptp(X[:, 1]) * 100:.1f}cm  中指の先まで {-T['middle'][2] / w:.2f} 倍  浮いた所 {len(gone)}")
    bpy.data.objects.remove(o)
    bpy.data.objects.remove(e)

# ---- 3) 倍率が 3 方向で違っても円盤は真円のまま
k = np.array((1.2, .8, 1.05))
M = comp.true(k, np.array(aim((1, .3, .2), (.1, 0, 0))))
t = np.arange(48) * 2 * math.pi / 48
C = np.c_[np.cos(t), np.sin(t), 0 * t] * .1
X = (C @ M[:3, :3].T) * k
n = unit(k * unit((1, .3, .2)))
r = np.linalg.norm(X, axis=1)
check("異方倍率でも円は真円", np.ptp(r) / r.mean() < 1e-6 and abs(X @ n).max() < 1e-6,
    f"半径のばらつき {np.ptp(r) / r.mean() * 1e6:.2f}ppm")

# ---- 4) 逆投影: 部品の点 → px → 同じ平面へ戻すと元の点。px は Blender の実際のカメラと一致
rig = types.SimpleNamespace(FIT=dict(camera=[34, 7, -1.5, 270, .12, -.08, .055], size=1000), DIM=dict(a=1.1, b=.9, c=1.05, one=1.0),
    SCALE=dict(chest=("a", "b", "c"), arm="b"), COMP={},
    POSE=dict(root=(0, 0, 0), chest=(6, -4, 12, .02, .01, 0), arm_L=(-20, 14, 6), arm_R=(-35, -12, 9)),
    joints=lambda d=None: [("root", None, (0, 0, 0)), ("chest", "root", (0, .1, 2.2)), ("arm_L", "chest", (.8, 0, .2)),
        ("arm_R", "chest", (-.8, 0, .2))])
J = assemble.skeleton(rig.joints(), rig.POSE)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
sc.render.resolution_x = sc.render.resolution_y = 1000
place(cam, rig.FIT["camera"], 1000)
bpy.context.view_layer.update()
R = np.random.default_rng(2).uniform(-.6, .6, (20, 3))
for j in ("chest", "arm_L", "arm_R"):
    V = Lens(rig, j)
    q = V.px(R)
    back = np.array([V.on("x", X[0], p)[0] for X, p in zip(R, q)])
    s = comp.scale(rig, j.split("_")[0]) * ((-1 if j.endswith("_R") else 1), 1, 1)
    w = [world_to_camera_view(sc, cam, J[j].matrix_world @ Vector(X * s)) for X in R]
    real = np.array([(c.x * 1000, (1 - c.y) * 1000) for c in w])
    check(f"逆投影 {j}", np.abs(back - R).max() < 1e-6 and np.abs(real - q).max() < .02,
        f"往復の誤差 {np.abs(back - R).max() * 1e6:.3f}μm  Blender のカメラとの差 {np.abs(real - q).max():.4f}px")
V = Lens(rig, "chest")
X = np.array((.4, -.3, .2))
Y, gap = V.twin(V.px(X)[0], V.px(X * (-1, 1, 1))[0])
check("左右対称の三角測量", np.abs(Y - X).max() < 1e-5 and gap < 1e-5, f"誤差 {np.abs(Y - X).max() * 1e6:.2f}μm")
a, b = V.px(X)[0], V.px(X * (-1, 1, 1))[0]
Y, far = V.deep(a, b + (3, -2))
o, d = V(a)
check("左の見え方を変えない三角測量", np.linalg.norm(np.cross(Y - o, unit(d))) < 1e-9 and np.abs(V.px(Y)[0] - a).max() < 1e-6
    and np.abs(V.deep(a, b)[0] - X).max() < 1e-5,
    f"右の px を 3px ずらしても、左の px の動きは {np.abs(V.px(Y)[0] - a).max():.1e}px(奥行きは {np.linalg.norm(Y - X) * 100:.1f}cm 動く)")
from lens import edge
t = np.linspace(0, 1, 9)[:, None]
C = lambda t: np.hstack([.40 + .03 * np.sin(3 * t), -.5 + .5 * t, .2 + .15 * t])
E = edge(V.twin, V.px(C(t)), V.px(C(np.linspace(-.05, 1.05, 40)[:, None]) * (-1, 1, 1)))
check("線どうしの三角測量", np.abs(np.array([q[0] for q in E]) - C(t)).max() < .002 and max(q[2] for q in E) < .001,
    f"どの点が同じ点かを教えずに、曲がった縁を 誤差 {np.abs(np.array([q[0] for q in E]) - C(t)).max() * 1000:.1f}mm で求めた")
e = new("top")
P = Part(e, mats)
d = V(V.px((.05, .1, .3))[0])[1]
n = unit(unit((0, 0, 1) - d[2] * d) - .17 * d)
P.add(Geo(np.array([(x, y, .3 - (n[0] * x + n[1] * y) / n[2]) for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]), [(0, 1, 2, 3)],
        None, np.zeros(4)), "slate")
q = np.array(V.tile(P, V.px((.05, .1, .3 - (n[0] * .05 + n[1] * .1) / n[2]))[0], .07, .05))
M, Q = V.flat(P, [tuple(p) for p in q])
R = np.random.default_rng(2)
bend = lambda Q: abs(90 - np.degrees(np.arccos(np.clip(unit(Q[1] - Q[0]) @ unit(Q[3] - Q[0]), -1, 1))))
T = [[tuple(p) for p in q + R.normal(0, 1, (4, 2))] for _ in range(20)]
raw = [bend((V.on(M[:3, 2], M[:3, 3], *t) - M[:3, 3]) @ M[:3, :2]) for t in T]
fix = [V.flat(P, t) for t in T]
turn = [abs(np.degrees(np.arctan2((Q_[1] - Q_[0])[1], (Q_[1] - Q_[0])[0]) - np.arctan2((Q[1] - Q[0])[1], (Q[1] - Q[0])[0])))
    for _, Q_ in fix]
check("かすめる角度の四角を長方形に整える", V.graze(M[:3, 2], q) and max(bend(Q_) for _, Q_ in fix) < 1e-3 and np.median(turn) < 9
    and np.median(raw) > 8 and abs(np.linalg.norm(Q[1] - Q[0]) - .07) < 1e-3,
    f"読み取り誤差 1px で、角は直角から 中央値 {np.median(raw):.0f}° ずれる → 0°。向きのずれ 中央値 {np.median(turn):.1f}°")
bpy.data.objects.remove(e)
b = V.block(("y", -.3), [(p[0], p[1]) for p in V.px([(-.2, -.3, 0), (.2, -.3, 0), (.2, -.3, .3), (0, -.3, .1), (-.2, -.3, .3)])], .1)
check("原画の輪郭から起こした塊", abs(volume(b) - (.4 * .3 - .4 * .2 / 2) * .1) < 1e-5 and b.V[:, 1].min() > -.3001,
    f"体積 {volume(b) * 1e6:.1f}cm³")

# ---- 5) 塊の足し引き
P, Q = drape.Solid.of(Billet.box(0, 1, 0, 1, 0, 1)), drape.Solid.of(Billet.box(.5, 1.5, .25, .75, -.1, 1.1))
v = [volume(x) for x in (P & Q, P + Q, P - Q, P.cut((1, 0, 0), (.3, 0, 0)))]
check("塊の足し引き", np.abs(np.array(v) - (.25, 1.35, .75, .3)).max() < 1e-5, " ".join(f"{x:.4f}" for x in v))

# ---- 5b) 測った点を包む塊: 読み取り誤差で三角形に割れず、もとの面の数に戻る
R = np.random.default_rng(5)
box = np.array([(x, y, z) for x in (0, .6) for y in (0, .4) for z in (0, .5)])
o8 = np.array([(x, y, z) for x, y in ((.1, 0), (.4, 0), (.5, .1), (.5, .3), (.4, .4), (.1, .4), (0, .3), (0, .1)) for z in (0, .6)])
r = []
for X in (box, o8):
    b = Billet.hull(X + R.uniform(-.004, .004, X.shape))
    r.append((len(b.faces()), max(np.abs(np.concatenate(b.faces()) - x).sum(1).min() for x in X)))
check("測った点を包む塊", r[0][0] == 6 and r[1][0] == 10 and max(d for _, d in r) < .02,
    f"面の数 {r[0][0]} と {r[1][0]}(正解 6 と 10)  角のずれ 最大 {max(d for _, d in r) * 1000:.0f}mm(与えた誤差 ±4mm)")

# ---- 6) 浮いた部品を見つける
O = []
for i, x in enumerate((0, .112, .27, .6)):  # 12mm すき間 = つながり扱い, 次は 58mm 離れて浮いている, 最後の箱は前の箱に管でつなぐ
    e = new(f"b{i}")
    P = Part(e, mats)
    P.add(Billet.box(x, x + .1, 0, .1, 0, .1).geo(), "slate")
    if i == 3:
        P.add(tube([(.05, .05, .05), (.05, .05, .3), (.65, .05, .3), (.65, .05, .05)], .01, 10), "gun")
    P.build()
    O.append(bpy.data.objects[f"b{i}_geo"])
bpy.context.view_layer.update()
F = loose.find(O)
check("浮いた部品を見つける", len(F) == 1 and F[0]["joint"] == "b2" and abs(F[0]["gap"] - 58) < 6,
    f"{[(d['joint'], d['gap']) for d in F]} (正解 b2, 58mm)")
# 軸の端の球が軸から 40mm 離れ、次の関節の部品にだけ触れている(全部まとめて見る find では、つながって見える)
O = []
for n, B in (("arm", ((0, .2), (.24, .30))), ("hand", ((.29, .5),))):
    e = new(n)
    P = Part(e, mats)
    for a, b in B: P.add(Billet.box(a, b, 0, .1, 0, .1).geo(), "slate")
    P.build()
    O.append(bpy.data.objects[f"{n}_geo"])
bpy.context.view_layer.update()
F, K = loose.find(O), loose.adrift(O, {"hand": "arm"})
check("関節のすき間を見つける", not F and len(K) == 1 and K[0]["joint"] == "arm" and abs(K[0]["gap"] - 40) < 6,
    f"{[(d['joint'], d['gap']) for d in K]} (正解 arm, 40mm)")

# ---- 6a) 向こうが見える穴を見つける: 窓の開いた枠は 1 か所、奥に板を置けば 0
import who
W = [(b.geo(), "slate") for b in (Billet.box(0, .1, 0, .6, 0, .1), Billet.box(0, .1, 0, .6, .3, .4), Billet.box(0, .1, 0, .2, .05, .35),
        Billet.box(0, .1, .3, .6, .05, .35))]
A, B = who.through(W), who.through(W + [(Billet.box(.3, .32, .1, .4, .05, .35).geo(), "slate")])
check("向こうが見える穴を見つける", len(A) == 1 and A[0][1] == "真横" and abs(A[0][0] - 200) <= 30 and not B,
    f"10×20cm の窓を {A[0][0] if A else 0}cm² と測り、奥に板を置くと {len(B)} か所")

# ---- 6b) 面の割り直し(形は変わらない)、閉じない塊の包み直し、面から外れる溝
area = lambda g: sum(np.linalg.norm(np.cross(g.V[list(f)][1:-1] - g.V[f[0]], g.V[list(f)][2:] - g.V[f[0]]).sum(0)) / 2 for f in g.F)
g = Billet.prism([(0, 0), (.6, 0), (.8, .3), (0, .5)], 0, .4, None, c=.03).geo()
a0 = area(g)
q = [area(slices(g, np.arange(.05, .4, .05))), area(crisp(g)), area(tri(Geo(g.V, g.F, None, g.D)))]
check("面を割っても形は同じ", max(abs(x / a0 - 1) for x in q) < 1e-5 and max(len(f) for f in tri(Geo(g.V, g.F, None, g.D)).F) == 3,
    f"面積の比 {' '.join(f'{x / a0:.6f}' for x in q)}")
def edges(S):
    c = {}
    for f in S.F:
        for x, y in zip(f, (*f[1:], f[0])):
            k = (min(x, y), max(x, y))
            c[k] = c.get(k, 0) + 1
    return sum(v != 2 for v in c.values())
R = np.random.default_rng(3)
worst = max(edges(drape.Solid.of(Billet.hull(R.normal(size=(int(k), 3)) * (1, .6, .4), flat=f))) for k in R.integers(8, 40, 60)
    for f in (0, .007))
check("塊はいつも閉じている", worst == 0, f"乱数の塊 120 個で、閉じていない辺 最大 {worst}")
e = new("cut")
P = Part(e, mats)
P.add(Billet.box(-.5, .5, -.5, .5, -.1, 0).geo(c=.01), "cream")
n = len(P.items)
miss = len(MISSES)
P.groove([(-.3, 0, 1), (.9, 0, 1)], (0, 0, -1))
X = P.items[-1][0].V
check("溝は外れた所だけ切れて、記録が残る", len(P.items) == n + 1 and len(MISSES) == miss + 1 and X[:, 0].min() < -.29
    and .44 < X[:, 0].max() < .505, f"-0.30〜0.90 と書いた溝が {X[:, 0].min():.2f}〜{X[:, 0].max():.2f} に残る(板は 0.50 まで)")
del MISSES[miss:]
bpy.data.objects.remove(e)

# ---- 7) 動き: 倒立振子の行きと帰り、足、歩きの符号、腕の逆運動学
z = np.interp(np.arange(120), [0, 20, 40, 70, 119], [0, .4, .4, -.3, 0])
x = mo.pendulum(z, 1.9)
check("支点 → 重心 → 支点", np.abs(mo.support(x, 1.9) - z)[1:-1].max() < 1e-6,
    f"誤差 {np.abs(mo.support(x, 1.9) - z)[1:-1].max() * 1000:.4f}mm")
S = mo.Steps(dict(L=(.5, 2, 5), R=(-.5, 2, -5)), [("R", 10, 28, (-.5, 1.2, -5)), ("L", 34, 52, (.5, .4, 5)), ("R", 58, 76, (-.5, .4, -5))],
    sole=(-.4, .3), ah=.3, lift=.12)
F = np.arange(1, 101)
low, slip = 9, 0
for k in "LR":
    q = [S.foot(k, f) for f in F]
    for p, _, tilt in q:
        r = math.radians(tilt)
        low = min(low, min(p[2] - .3 * math.cos(r) + y * math.sin(r) for y in S.sole))
    slip = max([slip] + [np.linalg.norm(b[0] - a[0]) for a, b, f in zip(q, q[1:], F) if S.ground(k, f) and S.ground(k, f + 1)])
check("足裏が床に潜らず、滑らない", low > -1e-6 and slip < 1e-9, f"いちばん低い所 {low * 1000:.2f}mm  ずれ {slip * 1000:.3f}mm")
z, e = S.zmp(F, 5, [(F[-1] - 12, (.3, .1)), (F[-1], (.3, .1))]), S.zmp(F, 5)[-1]
w = np.abs(z[-12:] - (.3, .1)).max()
check("頼んだ終点で支点が止まる", w < 1e-9 and np.abs(e - (S.center("L", F[-1]) + S.center("R", F[-1])) / 2).max() < 1e-9,
    f"最後の 12 コマの動き {w * 1000:.2f}mm  頼まなければ両足の中央")
sw, air = S.gait(F)
D = mo.Body([("root", None, (0, 0, 0)), ("pelvis", "root", (0, 0, 2)),
        ("chest", "pelvis", (0, 0, .5))] + [(f"hip_{s}", "pelvis", (g * .5, 0, 0))
        for s, g in (("L", 1), ("R", -1))] + [(f"shoulder_{s}", "chest", (g * .8, 0, .4))
        for s, g in (("L", 1), ("R", -1))] + [(f"elbow_{s}", f"shoulder_{s}", (0, 0, -.6))
        for s in "LR"] + [(f"wrist_{s}", f"elbow_{s}", (0, 0, -.6)) for s in "LR"])


def pose(a, b):
    h, c, arm = mo.walk(a, b)
    return D.fk({"pelvis": h, "chest": c} | {f"shoulder_{s}": (v[0], 0, 0) for s, v in arm.items()} | {f"elbow_{s}": (-15 + v[1], 0, 0)
            for s, v in arm.items()})


m, up = pose(1, 0), pose(0, 1)
y = lambda M, n: M[n][1, 3]
bend = {s: math.degrees(math.acos(min(1, m[f"shoulder_{s}"][:3, 2] @ m[f"elbow_{s}"][:3, 2]))) for s in "LR"}
check("歩きの向き", sw[51] > .9 and sw[27] < -.9 and air[42] == 1 and abs(sw[-1]) < .01 and y(m, "hip_L") < y(m, "hip_R")
    and y(m, "wrist_L") > y(m, "wrist_R") + .2 and y(m, "shoulder_L") > y(m, "shoulder_R") and up["hip_L"][2, 3] < up["hip_R"][2, 3]
    and bend["R"] > bend["L"],
    f"左足が前: 左の腰 {-(y(m, 'hip_L') - y(m, 'hip_R')) * 100:+.1f}cm 前, 左手 {-(y(m, 'wrist_L') - y(m, 'wrist_R')) * 100:+.1f}cm 前")
dof = [("shoulder_R", i, a, b, 0, .01) for i, (a, b) in enumerate(((-120, 60), (-20, 100), (-90, 90)))] + [("elbow_R", 0, -140, 0, -40,
        .01), ("elbow_R", 1, -80, 80, 0, .02)]
p, worst, last = {}, 0, None
for i in range(30):
    g = np.array((-.7 + .2 * math.sin(i / 8), -.75, 2.5 + .25 * math.cos(i / 8)))
    p, _ = mo.reach(D, p, dof, [("at", "wrist_R", (0, 0, 0), g, 1.0)])
    worst = max(worst, np.linalg.norm(D.fk(p)["wrist_R"][:3, 3] - g)) if i else worst
    v = np.r_[p["shoulder_R"][:3], p["elbow_R"][:3]]
    jump = 0 if last is None or i < 2 else max(jump, np.abs(v - last).max())
    last = v
check("腕の逆運動学", worst < .004 and jump < 12, f"手先の誤差 最大 {worst * 1000:.2f}mm  1 コマの角度 最大 {jump:.1f}°")
def leg_error(knee, ankle):
    G = mo.Leg(knee, ankle)
    H = np.eye(4)
    H[:3, 3] = (.5, 0, 2)
    f = mo.eul((0, 0, 12))
    hip, kn, an, s = G.solve(H, (.6, -.3, .4), f, 15)
    A1 = np.eye(4)
    A1[:3, :3] = mo.eul(hip)
    A2 = np.eye(4)
    A2[:3, :3], A2[:3, 3] = mo.eul((kn, 0, 0)), G.k
    A3 = np.eye(4)
    A3[:3, :3], A3[:3, 3] = mo.eul(an), G.a
    E = H @ A1 @ A2 @ A3
    return np.linalg.norm(E[:3, 3] - (.6, -.3, .4)) + np.abs(E[:3, :3] - f).max() + 9 * (s >= 1)


e = leg_error((0, .25, -.8), (0, -.2, -.9)), leg_error((.11, .25, -.8), (-.03, -.2, -.9))
check("脚の逆運動学", max(e) < 1e-6, f"足首の誤差 {e[0] * 1e6:.3f}μm  ひざの軸が横に 11cm ずれた脚 {e[1] * 1e6:.3f}μm")

# ---- 7b) 骨格: ボーンにしても関節は計算どおりの所に来る。Blender でボーンを直しても、部品と動きは変わらない。直した結果は bones.json に読み戻せる
JT = [("root", None, (0, 0, 0)), ("hips", "root", (0, .1, 2)),
    ("chest", "hips", (0, -.1, .4))] + [q for s, g in (("L", 1), ("R", -1))
    for q in ((f"arm_{s}", "chest", (g * .7, 0, .3)), (f"fore_{s}", f"arm_{s}", (g * .05, .1, -.6)),
        (f"tip_{s}", f"fore_{s}", (0, -.1, -.5)))]
q_ = lambda *v: {n + s: (a[0], a[1] * g, a[2] * g) for n, a in zip(("arm_", "fore_", "tip_"), v) for s, g in (("L", 1), ("R", -1))}
REST_ = q_((4, -9, 3), (0, 12, 0), (0, 0, 0))
R = np.random.default_rng(11)
F = np.arange(1, 13)
PQ = [{n: tuple(R.uniform(-50, 50, 3)) for n, _, _ in JT} | {"hips": (*R.uniform(-20, 20, 3), *R.uniform(-.3, .3, 3))} | {f"fore_{s}": (0,
            R.uniform(-80, 5), 0) for s in "LR"} for _ in F]
body = mo.Body(JT)
JJ = bones.make(JT, REST_, {}, {"arm": dict(tip=(.1, .05, -.5))}, "test_rig")
arm = JJ["root"].rig
H = {n: JJ[n].hold(new(f"held_{n}")) for n in JJ}
[setattr(j.bone, "location", (.02, -.01, .03)) for j in JJ.values()]
film.keys(JJ, PQ, F)
see = lambda: [(sc.frame_set(int(f)), {n: np.array(o.matrix_world) for n, o in H.items()})[1] for f in F]
W0 = see()
M0 = [body.fk(q) for q in PQ]
e1 = max(np.abs(w[n] - m[n]).max() for w, m in zip(W0, M0) for n in H)
sym = max(np.abs(np.array(v) * (-1, 1, 1) - np.array(w)).max() for n in JJ if n.endswith("_L")
    for b, c in [(arm.data.bones[n], arm.data.bones[n[:-1] + "R"])]
    for v, w in ((b.head_local, c.head_local), (b.tail_local, c.tail_local)))
check("骨格: 部品が計算どおりの所に来る", e1 < 2e-5 and sym < 1e-6 and list(arm.pose.bones["fore_L"].lock_rotation) == [False, True, True]
    and not arm.pose.bones["arm_L"].lock_rotation[1],
    f"12 コマ × {len(H)} 関節の差 最大 {e1 * 1000:.4f}mm  左右の鏡写し {sym * 1000:.4f}mm  1 軸のひじは他の軸に鍵")
arm.data.pose_position = "REST"
bpy.context.view_layer.update()
r0 = {n: np.array(o.matrix_world) for n, o in H.items()}
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for n, d, r in (("chest", (0, .05, -.1), .4), ("arm_L", (.03, .02, .05), .7), ("fore_L", (0, .04, 0), -.3), ("hips", (0, 0, .08), 0)):
    arm.data.use_mirror_x = n != "fore_L"
    b = arm.data.edit_bones[n]
    b.head = b.head + Vector(d)
    b.tail = b.tail + Vector((d[1], 0, d[0]))
    b.roll += r
bpy.ops.object.mode_set(mode="OBJECT")
bpy.context.view_layer.update()
still = max(np.abs(np.array(o.matrix_world) - r0[n]).max() for n, o in H.items())
arm.data.pose_position = "POSE"
gap = lambda A: max(np.abs(a[n] - b[n]).max() for a, b in zip(A, W0) for n in H)
g0 = gap(see())
N = rebone.rebone(arm)
g1 = gap(see())
check("骨格: ボーンを直しても部品と動きは変わらない",
    still < 1e-6 and g0 > .05 and g1 < 3e-5 and set(N) == {"chest", "arm_L", "arm_R", "fore_L", "hips"} and not rebone.rebone(arm),
    f"直した直後の部品のずれ {still * 1000:.4f}mm  動きのずれ {g0 * 1000:.0f}mm → 書き直して {g1 * 1000:.4f}mm  書き直したボーン {' '.join(N)}")
t = folder()
D_ = bones.read(arm, JT, REST_, {})
bones.save(t, D_)
D2 = bones.load(types.SimpleNamespace(__file__=str(t / "rig.py")))
J2 = bones.make(JT, REST_, {}, D2, "again_rig")
a2 = J2["root"].rig
w = max(np.abs(np.array(b.matrix_local) - np.array(a2.data.bones[b.name].matrix_local)).max() + abs(b.length - a2.data.bones[b.name].length)
    for b in arm.data.bones)
check("骨格: 直した結果を bones.json に読み戻せる", w < 5e-4 and set(D2) == {"hips", "chest", "arm", "fore_L", "tip_L"},
    f"組み直した骨格との差 {w * 1000:.3f}mm  書かれた関節 {' '.join(D2)}")
see()
m1 = rebone.turn(arm)
s1 = (arm.mode, arm.data.pose_position)
near = max((arm.pose.bones[b.name].head - b.head).length for b in arm.data.edit_bones)
b = arm.data.edit_bones["chest"]
b.tail = b.tail + Vector((0, .1, .05))
b.roll += .3
m2 = rebone.turn(arm)
s2 = (arm.mode, arm.data.pose_position)
g2 = gap(see())
m3 = rebone.turn(arm)
rebone.turn(arm)
s3 = (arm.mode, arm.data.pose_position)
check("骨格: ▶ 1 回目で骨と部品が重なり、2 回目で元の動きに戻る",
    s1 == ("EDIT", "REST") and near < 1e-6 and s2 == s3 == ("OBJECT", "POSE") and "1 本" in m2[0] and "fore" in m3[2] and g2 < 3e-5,
    f"1 回目 {s1} 骨と部品のずれ {near * 1000:.4f}mm → 2 回目 {s2} 動きのずれ {g2 * 1000:.4f}mm")
E_ = [bones.make(JT, REST_, {}, o, n)["root"].rig for o, n in (({}, "even_rig"), ({"arm_R": dict(tip=(.1, .05, -.5))}, "uneven_rig"))]
check("骨格: 左右で違う骨があれば、鏡写しを切っておく",
    [(rebone.uneven(a), a.data.use_mirror_x) for a in E_] == [([], True), (["arm"], False)],
    " / ".join(f"{a.name} 違う骨 {rebone.uneven(a) or 'なし'} 鏡写し {'入' if a.data.use_mirror_x else '切'}" for a in E_))
for o in (*H.values(), arm, a2, *E_): bpy.data.objects.remove(o)

# ---- 8) 演出: 薬きょうは床に潜らず止まる。煙は風の速さに近づく
X = fx.Fx(sc, 200, wind=(-2, 0, 0))
o = X.case(5, (0, 0, 2), (1.2, .3, 1.5), .02, .1, life=110)
Z = []
for f in range(5, 116):
    sc.frame_set(f)
    Z.append(np.array(o.location))
Z = np.array(Z)
v = np.linalg.norm(np.diff(Z, axis=0), axis=1)
check("薬きょうの落下", Z[:, 2].min() > .019 and v[-5:].max() < .012 and Z[:, 2].max() < 2.2,
    f"いちばん低い所 {Z[:, 2].min() * 1000:.0f}mm(半径 20mm)  終わりの速さ {v[-5:].max() * 24 * 100:.1f}cm/s")
o = X.puff(X.smoke_m, 10, (0, 0, 1), (0, -8, 0), .2, .8, 72, drag=5, rise=0)
Y = []
for f in (10, 34, 82):
    sc.frame_set(f)
    Y.append(np.array(o.location))
S = []
for f in (9, 10, 82, 83):
    sc.frame_set(f)
    S.append((not o.hide_render, not o.hide_viewport, o.visible_get()))
check("演出は、描画されるコマだけ画面にも出る", S == [(False,) * 3, (True,) * 3, (True,) * 3, (False,) * 3],
    f"10〜82 コマの煙: コマ 9・10・82・83 で {' '.join('出る' if all(q) else '出ない' if not any(q) else '食い違い' for q in S)}")
Y = np.array(Y)
check("煙の飛び方", abs(Y[2, 1] + 8 / 5) < .01 and abs(Y[2, 0] + 2 * (3 - .2)) < .02,
    f"前へ {-Y[2, 1]:.2f}m(初速 8m/s ÷ 抵抗 5)  風下へ {-Y[2, 0]:.2f}m")

# ---- 9) 握り(grasp.py): 計算した握り方で本物の手を作ると、握りにめり込まず、4 本の指が触れ、人差し指の腹が引き金に届く
w, half = .225, (.038, .055)
for side in (None, .106):
    G = grasp.hold(w, half=half, side=side, tilt=12)
    e = new("grip")
    P = Part(e, mats)
    with P.moved(G["hand"]):
        hand.hand(P, w, G["pose"], thumb=G["thumb"], spread=G["spread"], cuff=False)
    I, O_ = np.linalg.inv(G["grip"]), grasp.oval(*half)
    L = [g.V @ I[:3, :3].T + I[:3, 3] for g, _ in P.items]
    L = [np.concatenate([X, (X[None] + X[:, None])[np.triu_indices(len(X), 1)] / 2]) if len(X) < 90 else X for X in L]
    deep = max(-grasp.away(X[np.abs(X[:, 2]) < .5 * w][:, :2], O_).min() for X in L if (np.abs(X[:, 2]) < .5 * w).any())
    n = len(P.items)
    q = [L[i:i + 12] for i in range(n - 60, n, 12)]
    near = [min(grasp.away(X[:, :2], O_).min() for X in k) for k in q[1:]]
    t = I @ (*G["trigger"], 1)
    B = forge.merge([g for g, _ in P.items[n - 60:n - 48]]).tree().find_nearest(Vector(G["trigger"]))[3]
    check(f"握り 中心の面まで {'なりゆき' if side is None else f'{side * 1000:.0f}mm'}",
        deep < .003 and max(near) < .004 and abs(t[0]) < .002 and B < .003,
        f"めり込み 最大 {deep * 1000:.1f}mm  指のすき間 {' '.join(f'{x * 1000:.1f}' for x in near)}mm  引き金の面からの横ずれ {t[0] * 1000:.1f}mm  人差し指の腹まで {B * 1000:.1f}mm")
    bpy.data.objects.remove(e)

# ---- 9b) 寸法表の手と、握りへ届かせる腕: 人の比の表を渡せば幅だけのときと同じ握り方。親指の骨が 4 本の手でも、骨の長さは変わらない。腕は、曲げて作った姿勢の手首の行列だけから、もとの姿勢に戻る
h = grasp.human(.2)
a, b = grasp.hold(.2, half=(.034, .050)), grasp.hold(h, half=(.034, .050))
e0 = max(np.abs(np.array(a[k], float) - np.array(b[k], float)).max() for k in ("hand", "grip", "pose", "thumb", "trigger"))
l = [.045, .040, .032, .026]
h4 = h | dict(bone=h["bone"] | dict(thumb=[(x, .034) for x in l]))
g = grasp.hold(h4, half=(.034, .050), lean=12)
e1 = max(abs(np.linalg.norm(np.diff(q, axis=0), axis=1) - [x for x, _ in h4["bone"][k]]).max() for k, q in g["joints"].items())
R, e2, twist = np.random.default_rng(8), 0.0, 0.0
for i in range(40):
    up, fo, sd, S_ = np.array((.04, .10, -.6)) + R.uniform(-.05, .05, 3), np.array((.0, -.22, -.8)) + R.uniform(-.05, .05, 3), R.uniform(-9,
        9, 2), R.uniform(-1, 1, 3)
    A_, t = mo.eul(R.uniform(-60, 60, 3)), R.uniform(-80, -20)
    F_ = (grasp.rot(sd[1], "Z") @ grasp.rot(sd[0], "Y") @ grasp.rot(t, "X"))[:3, :3]
    W_ = np.eye(4)
    W_[:3, :3], W_[:3, 3] = A_ @ F_ @ mo.eul((R.uniform(-30, 30), R.uniform(-15, 15), 0)), S_ + A_ @ (up + F_ @ fo)
    Q_, t2, h2 = grasp.arm(S_, W_, up, fo, sd)
    F2 = (grasp.rot(sd[1], "Z") @ grasp.rot(sd[0], "Y") @ grasp.rot(t2, "X"))[:3, :3]
    e2 = max(e2, np.abs(S_ + Q_ @ (up + F2 @ fo) - W_[:3, 3]).max(), np.abs(Q_ @ F2 @ h2 - W_[:3, :3]).max(), math.radians(abs(t2 - t)))
    twist = max(twist, abs(math.degrees(math.atan2(h2[1, 0], h2[0, 0]))))
far = False
try:
    grasp.arm(np.zeros(3), np.diag((1, 1, 1, 1.0)) + np.array([[0, 0, 0, 9]] + [[0] * 4] * 3), up, fo, sd)
except ValueError as x: far = "届かない" in str(x)
check("寸法表の手と、握りへ届く腕", e0 < 1e-9 and e1 < 1e-9 and e2 < 1e-5 and twist < 1e-6 and far,
    f"表と幅の差 {e0:.1e}  4 本骨の親指の長さの差 {e1 * 1000:.4f}mm  腕 40 通りの位置・向きの差 {e2 * 1000:.4f}mm  手首のねじれ {twist:.1e}°  遠すぎれば{'知らせる' if far else '黙っている'}")

# ---- 10) まっすぐな軸の物(straight.py): 傾けて置いても、その物の座標では左右対称・直角。わざと 10° ゆがめた箱だけが、ひし形として見つかる(skew.py)
N = np.array(aim((.3, -.2, .93), (.1, .2, .3)))
e = new("gun")
P = Part(e, mats)
G = Straight(P, N)
G.add(G.box(.08, -.1, .9, 0, .14, top=.05), "slate")
G.add(G.side([(0, -.3), (.2, -.3), (.2, .02), (.1, -.05), (0, .02)], .03), "gun")
G.add(G.hull((.05, -.4, .02), (.05, -.1, .02), (.08, -.1, .12), (.03, -.4, .12)), "slate")
G.add([G.plan([(.02, -.3), (.06, -.1), (.06, .2)], .2, .25), G.cross([(-.04, .25), (.04, .25), (.02, .32), (-.02, .32)], 0, .3)], "slate")
G.ring("steel", (-.9, .03), (-.4, .03))
G.axle("steel", (.08, .02), (.11, .02), at=(.3, .07), both=True)
I = np.linalg.inv(N)
X = np.concatenate([g.V for g, _ in P.items]) @ I[:3, :3].T + I[:3, 3]
near = max(np.linalg.norm(X - x * (-1, 1, 1), axis=1).min() for x in X[::7])
K = Billet.box(-.1, .1, -.3, .3, 0, .1).geo(c=.012)
K.V = K.V @ np.array(((1, 0, 0), (math.tan(math.radians(10)), 1, 0), (0, 0, 1)))
K.V = K.V + (1, 0, 0)
P.build()
e2 = new("bent")
P2 = Part(e2, mats)
P2.add(Geo(K.V, K.F, None, K.D), "slate")
P2.build()
bpy.context.view_layer.update()
o = [bpy.data.objects[n] for n in ("gun_geo", "bent_geo")]
S = skew.scan(o)
check("まっすぐな物は左右対称で直角", near < 2e-5 and [d["joint"] for d in S] == ["bent"] and abs(S[0]["angle"] - 10) < .3
    and skew.side(S[0]["view"]) in ("真上", "真下"),
    f"鏡写しとの差 最大 {near * 1000:.4f}mm   ひし形 {[(d['joint'], d['angle'], skew.side(d['view'])) for d in S]}(正解 bent 10° 真上か真下)")
for q in (*o, e, e2): bpy.data.objects.remove(q)

# ---- 11) 見かけの比重(HEFT): 同じ大きさの箱 2 つの重心。片方を 3 倍重くすると、そちらへ寄る
E = {}
for i, n in enumerate("ab"):
    E[n] = new(n)
    P = Part(E[n], mats)
    P.add(Billet.box(-.5, .5, -.5, .5, -.5, .5).geo(r=0), "slate")
    P.build()
q = []
for heft in (None, dict(b=3)):
    b = mo.Body([("a", None, (0, 0, 0)), ("b", "a", (2, 0, 0))], heft)
    q.append((b.weigh(E), b.com(b.fk({}))[0]))
check("部品の重さと重心", np.abs(np.array(q) - ((2, 1), (4, 1.5))).max() < 1e-4,
    f"体積の合計 {q[0][0]:.4f}m³(正解 2)  重心 x {q[0][1]:.4f}(正解 1)  片方を 3 倍重くすると {q[1][1]:.4f}(正解 1.5)")
for n in "ab":
    bpy.data.objects.remove(bpy.data.objects[f"{n}_geo"])
    bpy.data.objects.remove(E[n])

# ---- 12) 広い面の割り直し: 切れ込みの角が反対の縁まで 0.07mm しか無い面も、左右どちらの部品でも裏返らない。面の真ん中では、角までの距離(塗装はげ)が 0 に戻らない
def flipped(bm, k):
    """三角形に割ったとき裏を向く面積 cm²(k=-1 なら鏡写し)。"""
    b = bm.copy()
    [setattr(v, "co", Vector((v.co.x * k, v.co.y, v.co.z))) for v in b.verts]
    [f.normal_flip() for f in b.faces if k < 0]
    b.normal_update()
    s = 0.0
    for t in b.calc_loop_triangles():
        p = [np.array(l.vert.co, float) for l in t]
        c = np.cross(p[1] - p[0], p[2] - p[0]) / 2
        s += max(0.0, -c @ np.array(t[0].face.normal))
    b.free()
    return s * 1e4
r = []
for y in (.00007, .0004, .002, .03, .12):
    for x in (.05, .2, .33):
        O_ = [(0, 0), (.4, 0), (.4, .1), (.38, .2), (.4, .3), (x + .03, .3), (x + .02, .28), (x + .004, y + .002), (x, y),
            (x - .004, y + .002), (x - .02, .28), (x - .03, .3), (.01, .3), (.004, .2), (0, .1)]
        bm = bmesh.new()
        bm.faces.new([bm.verts.new((*p, 0)) for p in O_])
        bm.normal_update()
        a0 = sum(f.calc_area() for f in bm.faces)
        inner_ring(bm, .018, .36, .028)
        r.append((max(flipped(bm, 1), flipped(bm, -1)), abs(sum(f.calc_area() for f in bm.faces) / a0 - 1)))
        bm.free()
g = (drape.Solid.of(Billet.box(-.3, .3, -.2, .2, -.04, 0)) - drape.Solid.of(Billet.box(-.06, .06, -.05, .05, -1, 1))).geo(c=.004)
g = tri(Geo(g.V, g.F, None, g.D))
T = np.array(g.F)
T = T[np.abs(g.V[T][:, :, 2]).max(1) < 1e-4]
p0, p1, p2 = (g.V[T[:, i], :2] for i in range(3))
d2 = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
deep = []
for x in np.arange(-.26, .27, .02):
    for y in np.arange(-.16, .17, .02):
        if min(.3 - abs(x), .2 - abs(y)) > .035 and max(abs(x) - .06, abs(y) - .05) > .035:
            q = np.array((x, y))
            a = d2(p1 - p0, p2 - p0)
            u, v = d2(q - p0, p2 - p0) / a, d2(p1 - p0, q - p0) / a
            i = np.flatnonzero((u > -1e-6) & (v > -1e-6) & (u + v < 1 + 1e-6))
            deep.append(float((g.D[T[i[0]]] @ (1 - u[i[0]] - v[i[0]], u[i[0]], v[i[0]]))) if len(i) else 0)
check("広い面の割り直し", max(a for a, _ in r) < 1e-4 and max(b for _, b in r) < 1e-5 and min(deep) > .012,
    f"切れ込みのある面 {len(r)} 枚 × 左右: 裏返り 最大 {max(a for a, _ in r):.5f}cm²  面積の差 {max(b for _, b in r) * 1e6:.1f}ppm   穴あき板の縁から 35mm 以上の所で、角までの距離 {min(deep) * 1000:.0f}mm 以上({len(deep)} 点)")

# ---- 13) 食い込みと部品の行(who.py): 小さな機体を書いて、12mm めり込んだ箱と、px に写る部品の行を言い当てる(機体を組み直すので、いちばん最後に行う)
import argparse, contextlib, io, re, who
T = folder()
(T / "parts").mkdir()
(T / "parts/two.py").write_text("from forge import Billet\n\n\ndef a(P):\n    P.add(Billet.box(-.2, .2, -.2, .2, -.2, .2).geo(), 'slate')\n\n\ndef b(P):\n    P.add(Billet.box(.188, .5, -.1, .1, -.1, .1).geo(), 'gun')\n    P.add(Billet.box(.21, .3, .15, .2, -.1, .1).geo(), 'steel')\n",
    encoding="utf8")
(T / "rig.py").write_text("FIT = dict(camera=[34, 7, -1.5, 270, .12, -.08, .055], size=1000); DIM = dict(one=1.0); SCALE, COMP, REST = {}, {}, {}; POSE = dict(root=(0, 0, 0), a=(5, -8, 20))\n\n\ndef joints(d=None): return [('root', None, (0, 0, 0)), ('a', 'root', (0, .1, 2)), ('b', 'a', (0, 0, 0))]\n",
    encoding="utf8")
(T / "build.py").write_text("import assemble, rig\nfrom parts import two\n\n\ndef build(pose='fit', only=None):\n    assemble.reset(); M = assemble.materials(); J = assemble.skeleton(rig.joints(), rig.POSE); return assemble.place(J, M, [('a', two.a, 1), ('b', two.b, 1)], assemble.wanted(only))\n",
    encoding="utf8")
keep = forge.Part.add, forge.Geo.copy, assemble.part
o = io.StringIO()
[sys.modules.pop(m, None) for m in ("rig", "parts", "build")]
sys.path.insert(0, str(T))
with contextlib.redirect_stdout(o):
    who.clash(argparse.Namespace(proj=str(T), clash="a:b", deep=0, over=2.0))
    forge.Part.add, forge.Geo.copy, assemble.part = keep
    q = tuple(Lens(sys.modules["rig"], "a").px((.02, -.2, .03))[0])
    who.under(argparse.Namespace(proj=str(T), only="", deep=1), [q])
    forge.Part.add, forge.Geo.copy, assemble.part = keep
t = o.getvalue()
m = re.findall(r"(\d+)mm  a slate (\S+) a  ×  b gun (\S+) b", t)
check("食い込みと、px に写る部品の行", t.startswith("a:b の食い込み(2mm より深い物) 1 組") and m == [("12", "two.py:5", "two.py:9")]
    and re.search(r"a +slate +two\.py:5 a", t.split("px (")[1]), " ".join(t.split())[:230])

# ---- 13b) 左右で違う部品(sides.py): 理由の無い違いだけを、書いた行まで言い当てる。中央の部品は自分の鏡写しと、左右の部品は互いに比べる
import sides
T = folder()
(T / "parts").mkdir()
(T / "parts/both.py").write_text("from forge import Billet\n\n\ndef body(P):\n    with P.even(): P.add(Billet.box(-.1, .2, 0, .2, 0, .3).geo(), 'slate')\n    P.add(Billet.box(.3, .4, 0, .1, 0, .1).geo(), 'gun')\n    with P.odd('左だけの灯'): P.add(Billet.box(.3, .4, .2, .3, 0, .1).geo(), 'gun')\n\n\ndef arm(P):\n    P.add(Billet.box(0, .1, 0, .1, -.5, 0).geo(), 'slate')\n    if P.mirror: P.add(Billet.box(.1, .15, 0, .1, -.3, -.2).geo(), 'steel')\n",
    encoding="utf8")
(T / "rig.py").write_text("FIT = dict(camera=[34, 7, -1.5, 270, .12, -.08, .055], size=1000); DIM = dict(one=1.0); SCALE, COMP, REST, ASYM = {}, {}, {}, {}; POSE = dict(root=(0, 0, 0), body=(5, -8, 20), arm_L=(10, 0, 5), arm_R=(-30, 4, 0))\n\n\ndef joints(d=None): return [('root', None, (0, 0, 0)), ('body', 'root', (0, .1, 2)), ('arm_L', 'body', (.5, 0, .2)), ('arm_R', 'body', (-.5, 0, .2))]\n",
    encoding="utf8")
(T / "build.py").write_text("import assemble, rig\nfrom parts import both\n\n\ndef build(pose='fit', only=None):\n    assemble.reset(); M = assemble.materials(); J = assemble.skeleton(rig.joints(), rig.POSE); return assemble.place(J, M, [('body', both.body, 1), ('arm_L', both.arm, 1), ('arm_R', both.arm, 1)], assemble.wanted(only))\n",
    encoding="utf8")
[sys.modules.pop(m, None) for m in list(sys.modules) if m in ("rig", "parts", "build") or m.startswith("parts.")]
sys.path.insert(0, str(T))
o = io.StringIO()
with contextlib.redirect_stdout(o):
    q = sides.table(*sides.sort(T))
    sys.modules["rig"].ASYM = {"arm": "右腕だけの箱"}
    v = sides.table(*sides.sort(T))
forge.Part.add, forge.Geo.copy, assemble.part = keep
m = re.findall(r"^NG +(\w+) .*?(both\.py:\d+)", q[0], re.M)
check("左右で違う部品の行", q[1] == 2 and sorted(m) == [("arm", "both.py:12"), ("body", "both.py:6")] and "左だけの灯" in q[0] and v[1] == 1
    and "右腕だけの箱" in v[0], f"理由の無い違い {q[1]} 件 {m}  関節に理由を書くと {v[1]} 件")

# ---- 14) 部品の食い込み(flex.py): ひざを 40° 曲げると、すね b の後ろの棒と、連動する板 c が、もも a にめり込む機体。連動して避ける向きに回せば c は消え、許す深さを書けば b も通る。同じ食い込みでも、箱で囲って外から見えなければ数えない。ひざの後ろに立てた、つながっていない壁 d に、すねが当たるのも見つける
import flex


def mini(hood, wall=False):
    """ひざ下の小さな機体のフォルダ。hood = 全体を箱で囲う。wall = すねが当たる所に、体とつながっていない壁 d を立てる。"""
    T = folder()
    (T / "parts").mkdir()
    (T / "parts/leg.py").write_text("from forge import Billet\n\n\ndef a(P):\n    P.add(Billet.box(-.2, .2, -.2, .2, -.5, 0).geo(), 'slate')\n" + "".join(f"    P.add(Billet.box{b}.geo(), 'cream')\n"
            for b in ((-1, -.98, -1, 1, -1.6, .6), (.98, 1, -1, 1, -1.6, .6), (-1, 1, -1, -.98, -1.6, .6), (-1, 1, .98, 1, -1.6, .6),
                (-1, 1, -1, 1, -1.62, -1.6), (-1, 1, -1, 1, .6, .62))
            if hood) + "\n\ndef b(P):\n    P.add(Billet.box(-.15, .15, -.15, .15, -.5, -.2).geo(), 'gun')\n    P.add(Billet.box(.11, .17, .22, .28, -.3, .15).geo(), 'steel')\n\n\ndef c(P):\n    P.add(Billet.box(-.1, .1, -.03, .03, -.05, .4).geo(), 'cream')\n\n\ndef d(P):\n    P.add(Billet.box(-.3, .3, .36, .5, -1.1, -.7).geo(), 'slate')\n",
        encoding="utf8")
    D_ = ", ('d', 'root', (0, .1, 2))" * wall
    (T / "rig.py").write_text("FIT = dict(camera=[34, 7, -1.5, 270, .12, -.08, .055], size=1000); DIM = dict(one=1.0); SCALE, COMP, REST = {}, {}, {}; POSE = dict(root=(0, 0, 0), a=(0, 0, 0), b=(0, 0, 0), c=(0, 0, 0)); LINK, BURY = dict(c=('b', -1.0)), {}\n\n\ndef joints(d=None): return [('root', None, (0, 0, 0)), ('a', 'root', (0, .1, 2)), ('b', 'a', (0, 0, -.5)), ('c', 'b', (0, .25, -.25))" + D_ + "]\n",
        encoding="utf8")
    (T / "build.py").write_text("import assemble, rig\nfrom parts import leg\n\n\ndef build(pose='fit', only=None):\n    assemble.reset(); M = assemble.materials(); J = assemble.skeleton(rig.joints(), rig.POSE); return assemble.place(J, M, [(n, getattr(leg, n), 1) for n in '" + "abcd"[:3 + wall] + "'], assemble.wanted(only))\n",
        encoding="utf8")
    (T / "plan.py").write_text("import rig\nfrom motion import Body\nF = list(range(1, 13)); B = Body(rig.joints(), None, rig.LINK)\n\n\ndef frames(): return [dict(rig.POSE, b=(40 * i / 11, 0, 0)) for i in range(12)], None\n",
        encoding="utf8")
    return T


def enter(T):
    """この後の import rig, build, plan が、フォルダ T の物になるようにする。"""
    [sys.modules.pop(m, None) for m in list(sys.modules) if m in ("rig", "parts", "build", "plan") or m.startswith("parts.")]
    sys.path[:] = [str(T), *(p for p in sys.path if "tmp" not in p.lower() or p == str(T))]


def dig(T, *runs):
    """小さな機体 T で flex.motion を動かす。runs = (c の割合, BURY)。[(不合格の数, 出た文)]"""
    enter(T)
    R = []
    for k, bury in runs:
        import rig
        rig.LINK["c"] = ("b", k)
        rig.BURY = bury
        o = io.StringIO()
        with contextlib.redirect_stdout(o): n = flex.motion(T)
        R.append((n, o.getvalue()))
    return R


q = dig(mini(False), (0.0, {}), (-1.0, {}), (-1.0, {"b": (15, "見て確かめた")}),
    (-1.0, {"b": (5, "浅すぎる")})) + dig(mini(True), (0.0, {}))
hit = [re.findall(r"^NG  (\w) と (\w)", t, re.M) for _, t in q]
m = re.search(r"NG  a と b  深さ ([\d.]+)cm  いちばん見えるのはコマ (\d+) の \d+cm: slate (\S+) a × steel (\S+) b", q[1][1])
w = dig(mini(False, True), (-1.0, {"b": (15, "見て確かめた")}), (-1.0, {"b": (15, "見て確かめた"), "d+b": (40, "壁に当ててよい")}))
f = re.search(r"NG  b と d  深さ ([\d.]+)cm  いちばん見えるのはコマ (\d+) の \d+cm: gun (\S+) b × slate (\S+) d", w[0][1])
check("離れた部品の食い込み", [n for n, _ in w] == [1, 0] and f and f[2] == "12" and (f[3], f[4]) == ("leg.py:9", "leg.py:18")
    and "OK  b と d" in w[1][1] and "壁に当ててよい" in w[1][1] and re.search(r"離れた部品 [12]\(", w[0][1]),
    f"壁との食い込み {f[1] if f else '?'}cm コマ {f[2] if f else '?'} {f[3] if f else ''} × {f[4] if f else ''}  深さを許すと {w[1][0]} 件")
check("つながった部品の食い込み", [n for n, _ in q] == [2, 1, 0, 1, 0] and hit[:2] == [[("a", "b"), ("a", "c")], [("a", "b")]] and m
    and m[2] == "12" and (m[3], m[4]) == ("leg.py:5", "leg.py:10") and q[4][1].count("外から見えない") == 2,
    f"連動なし {hit[0]}  避けるように連動 {hit[1]}(深さ {m[1] if m else '?'}cm コマ {m[2] if m else '?'} {m[3] if m else ''} × {m[4] if m else ''})  深さを許す {hit[2]}  箱の中 {hit[4]}")

# ---- 14b) 計画の値を試す(tune.py): 曲げる角度 K を 40° から減らすと、食い込みも、K から計算している 1 コマの角度も減る。plan.py は書き換えない。知らない名前への代入は断る
import tune
T = mini(False)
src = "import rig\nfrom motion import Body\nK, N = 40, 12\nSTEP = K / (N - 1)\nF = list(range(1, N + 1)); B = Body(rig.joints(), None, rig.LINK)\n\n\ndef frames(): return [dict(rig.POSE, b=(STEP * i, 0, 0)) for i in range(N)], dict(speed=[STEP] * N)\n"
(T / "plan.py").write_text(src, encoding="utf8")
enter(T)
o = io.StringIO()
with contextlib.redirect_stdout(o):
    tune.tune(T, ["a:b", "a/nothing:b"], tune.frames("2-12/5"), ["", "K = 20", "K, N = 0, 12"])
    tune.tune(T, ["a:b"], tune.frames("7,12"), [])
    try:
        tune.tune(T, ["a:b"], [12], ["KK = 1"])
        no = False
    except SystemExit as e: no = "KK = 1" in str(e)
r = [(float(a), int(f), float(b), float(w))
    for a, f, b, w in re.findall(r"a:b ([\d.]+)cm@(\d+)   a/nothing:b ([\d.]+)cm@\d+ .*?速さ ([\d.]+)°", o.getvalue())]
m = re.search(r"a:b  コマ:深さ cm  7:([\d.]+)  12:([\d.]+)\n    コマ 12  +([\d.]+)cm  slate leg\.py:5 a  ×  steel leg\.py:10 b",
    o.getvalue())
check("計画の値を試す", len(r) == 3 and r[0][0] > r[1][0] > 1 and r[0][1] == 12 and r[2][0] == 0 and not any(q[2] for q in r)
    and [q[3] for q in r] == [3.6, 1.8, 0] and m and m[2] == m[3] == str(r[0][0]) and no and (T / "plan.py").read_text("utf8") == src
    and tune.frames("100-108/4,220") == [100, 104, 108, 220], f"K = 40, 20, 0 で、深さ {[q[0] for q in r]}cm・速さ {[q[3] for q in r]}°")
for d in TMP: d.cleanup()
done()
