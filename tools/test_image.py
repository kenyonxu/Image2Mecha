"""画像を読む道具の検査。答えの分かっている絵とカメラを計算で作り、道具が同じ答えを出すかを見る(Blender は使わない)。
  python tools/test_image.py"""
import json, math, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
from PIL import Image, ImageDraw
from proof import check, done


# ---- 1) 合わせ込み: カメラ・寸法・姿勢を決めて点を投影し、その px だけから元の値を解き直す
RIG = '''import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).parent; FIT = json.load(open(HERE / "fit.json", encoding="utf8")) if (HERE / "fit.json").exists() else {}
BASE = dict(hip=.6, leg=1.0, sh=.9, hz=2.1, one=1.0); DIM = BASE | FIT.get("dim", {}); SCALE = {}; ANKLE_H = .3; CAM_PRIOR = {0: (31.0, .5)}; IMAGE = (HERE / "refs" / "original.png", 1000)
def joints(d=DIM):
    J = [("root", None, (0, 0, 0)), ("pelvis", "root", (0, 0, d["hz"])), ("chest", "pelvis", (0, .1, .5))]
    for s, g in (("L", 1), ("R", -1)): J += [(f"hip_{s}", "pelvis", (g * d["hip"], 0, 0)), (f"knee_{s}", f"hip_{s}", (0, 0, -d["leg"])), (f"ankle_{s}", f"knee_{s}", (0, 0, -d["leg"])), (f"arm_{s}", "chest", (g * d["sh"], 0, .6))]
    return J
P = json.load(open(HERE / "points.json"))
def landmarks(): return [(j, n, np.array(x), tuple(q), 1) for j, n, x, q in P]
FREE = [("dim", "hip", 0, .6, .1), ("dim", "leg", 0, 1.0, .1), ("dim", "sh", 0, .9, .1), ("dim", "hz", 0, 2.1, .15)] + [("pose", "pelvis", i, 0, 10) for i in range(3)] + [("pose", "chest", i, 0, 10) for i in range(3)]
for s in "LR": FREE += [("pose", f"hip_{s}", i, 0, 25) for i in range(3)] + [("pose", f"knee_{s}", 0, 20, 25), ("foot", f"ankle_{s}", 2, 0, 25)] + [("pose", f"arm_{s}", i, 0, 30) for i in range(3)]
'''
import angle, fit
with tempfile.TemporaryDirectory() as T:
    T = pathlib.Path(T)
    (T / "refs").mkdir()
    Image.new("RGB", (1000, 1000), "white").save(T / "refs/original.png")
    (T / "rig.py").write_text(RIG, encoding="utf8")
    (T / "points.json").write_text("[]")
    rig = fit.load(T)
    R = np.random.default_rng(4)
    dim = dict(hip=.68, leg=1.07, sh=.97, hz=2.22, one=1.0)
    q = CAM = np.array((31.0, 9, -2.5, 262, .1, -.12, .05))
    pose = dict(pelvis=(6, -3, 8), chest=(4, 2, -9), arm_L=(-25, -12, 8), arm_R=(-40, 15, -6), knee_L=(24, 0, 0), knee_R=(33, 0, 0))
    M0 = angle.world(rig.joints(dim), pose)  # 足が床に付くように、股の角度は足首の高さから解く
    from scipy.optimize import brentq
    for s, yaw in (("L", 14), ("R", -20)):
        J = [(n, p, (np.array(o) if n != "root" else np.zeros(3))) for n, p, o in rig.joints(dim)]
        g = lambda a: angle.world(J, pose | {f"hip_{s}": (a, 4 if s == "L" else -5, yaw)})[f"ankle_{s}"][2, 3] - .3
        A = np.linspace(-70, 40, 111)
        v = [g(a) for a in A]
        i = next((i for i in range(110) if v[i] * v[i + 1] < 0), None)
        pose[f"hip_{s}"] = (brentq(g, A[i], A[i + 1]) if i is not None else -20, 4 if s == "L" else -5, yaw)
    rig.ANKLE_H = .3
    M = angle.world(rig.joints(dim), pose)
    lift = [M[f"ankle_{s}"][2, 3] for s in "LR"]
    P = []
    for j in ("pelvis", "chest", "arm_L", "arm_R", "hip_L", "hip_R", "knee_L", "knee_R", "ankle_L", "ankle_R"):
        for i in range(6):
            X = R.uniform(-.3, .3, 3)
            W = M[j][:3, :3] @ (X * ((-1, 1, 1) if j.endswith("_R") else (1, 1, 1))) + M[j][:3, 3]
            # 足裏は水平
            if j.startswith("ankle"):
                W = angle.eul((0, 0, 14 if j[-1] == "L" else -20)) @ (X * ((-1, 1, 1) if j.endswith("_R") else (1, 1, 1))) + M[j][:3, 3]
            P.append([j, f"p{i}", X.tolist(), (fit.project(q, W[None], 1000)[0] + R.normal(0, .4, 2)).tolist()])
    (T / "points.json").write_text(json.dumps(P))
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): cam, d, ps = fit.solve(T)
    F = json.loads((T / "fit.json").read_text(encoding="utf8"))
    err = max(abs(d[k] - dim[k]) for k in ("hip", "leg", "sh", "hz"))
    ang = max(np.abs(np.array(ps[k][:3]) - pose[k]).max() for k in ("pelvis", "chest"))
    check("合わせ込み", max(abs(a - .3) for a in lift) < 1e-6 and F["rms_px"] < 1.2 and abs(cam[0] - q[0]) < 1.5
        and abs(cam[1] - q[1]) < 1.5 and err < .03 and ang < 2.5,
        f"RMS {F['rms_px']:.2f}px(与えた読み取り誤差 0.57px)  方位の差 {cam[0] - q[0]:+.2f}°  寸法の差 最大 {err * 1000:.0f}mm  角度の差 最大 {ang:.2f}°")

with tempfile.TemporaryDirectory() as T:  # 答えの末尾の桁だけが違うときは、書き換えない
    f, r = pathlib.Path(T) / "fit.json", []
    for J in (dict(a=[1.0, 2.0], b=None), dict(a=[1.0, 2.00001], b=None), dict(a=[1.0, 2.01], b=None), dict(a=[1.0], b=None)):
        fit.save(f, J)
        r.append(json.loads(f.read_text())["a"])
    check("合わせ込みの答えの保存", r == [[1.0, 2.0], [1.0, 2.0], [1.0, 2.01], [1.0]], r)

# ---- 2) 型紙起こし: 境目の線・ボルト・板の中の線を引いた絵を作り、板の角と数を取り戻す
import pattern
k = 4
im = Image.new("RGB", (240 * k, 180 * k), "white")
D = ImageDraw.Draw(im)
PL = [[(20, 20), (110, 20), (110, 90), (20, 70)], [(110, 20), (220, 40), (220, 90), (110, 90)],
    [(20, 70), (110, 90), (110, 160), (40, 160)], [(110, 90), (220, 90), (200, 160), (110, 160)]]
col = [(150, 155, 165), (205, 190, 165), (120, 125, 132), (165, 170, 178)]
up = lambda p: [(x * k, y * k) for x, y in p]
for p, c in zip(PL, col): D.polygon(up(p), fill=c)
for p in PL: D.line(up(p + p[:1]), fill=(35, 36, 40), width=round(1.6 * k), joint="curve")
D.line(up([(130, 110), (180, 110)]), fill=(35, 36, 40), width=round(1.2 * k))
im = im.resize((240, 180), Image.LANCZOS)
V, _ = pattern.trace(im, (0, 0, 240, 180))
G = sorted(V["plates"].values(), key=lambda p: -p["area"])
ok = len([p for p in G if p["area"] > 60]) == 4
far = 0
for p in PL:
    c = np.mean(p, 0)
    g = min(G, key=lambda q: np.linalg.norm(np.array(q["c"]) - c))
    far = max([far] + [min(np.linalg.norm(np.array(v[:2]) - a) for v in g["poly"]) for a in np.array(p, float)])
seam = min((max(np.linalg.norm(np.array(l[a]) - q) for a, q in zip((0, -1), e)) for p in G for l in p["lines"]
        for e in (((130, 110), (180, 110)), ((180, 110), (130, 110)))), default=99)
check("型紙起こし", ok and far < 3 and seam < 2, f"板 {len(G)} 枚(正解 4)  角のずれ 最大 {far:.2f}px  板の中の線の端のずれ {seam:.2f}px")

# ---- 3) 切り抜き: 明るさにむらのある紙・影・機体
import cutout
y, x = np.mgrid[0:300, 0:300]
g = np.stack([(236 - .03 * x - .02 * y) * c for c in (1, .975, .94)], -1)
shade = 1 - .28 * np.exp(-(((x - 170) / 70) ** 2 + ((y - 235) / 16) ** 2) ** 2)
g *= shade[..., None]
body = (abs(x - 150) < 50) & (abs(y - 150) < 75)
g[body] = np.stack([70 + .2 * x, 74 + .2 * x, 82 + .2 * x], -1)[body] + np.random.default_rng(1).normal(0, 6, (body.sum(), 1))
m = cutout.cutout(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)))
m = np.asarray(m[0] if isinstance(m, tuple) else m).astype(float)
m = m > .5 * m.max()
iou = (m & body).sum() / (m | body).sum()
check("機体の切り抜き", iou > .96, f"正解との重なり {iou:.3f}")
# ---- 4) 直角の箱の向き(square.py): 本当の向きから 7° ほどずらした姿勢を渡し、箱の角と丸棒の輪郭の px だけで、向きと寸法を戻す
import types, square
from lens import Lens
def rig_of(pose):
    return types.SimpleNamespace(FIT=dict(camera=[34, 7, -1.5, 270, .12, -.08, .055], size=1000), DIM=dict(one=1.0), SCALE={}, COMP={},
        POSE=dict(root=(0, 0, 0), gun=pose), joints=lambda d=None: [("root", None, (0, 0, 0)), ("gun", "root", (.3, -.2, 2.1))])
SET, OFF = (24.0, -6.0, 9.0), (19.0, -2.0, 13.0)
V = Lens(rig_of(SET), "gun")
D_ = dict(w1=.08, w2=.05, y0=-.2, y1=.9, z1=.14, z2=.31, r1=.03, z5=.21, x0=.012)
C_ = [(f"箱 {'+' if g > 0 else '-'}w1 {y} {z}", (g * .08, D_[y], z_)) for g in (1, -1) for y in ("y0", "y1")
    for z, z_ in (("0", 0), ("z1", .14))] + [(f"上 {'+' if g > 0 else '-'}w2 y0+{a} {z}", (g * .05, a - .2, D_[z])) for g in (1, -1)
    for a in (.2, .8) for z in ("z1", "z2")]
E = V.eye
d = np.array((E[0] - .012, E[2] - .21))
th = math.atan2(d[1], d[0])
rod = []  # 丸棒の輪郭 = 視線が筒に接する線
for g in (1, -1):
    b = th + g * math.acos(.03 / np.hypot(*d))
    p = V.px((.012 + .03 * math.cos(b), -.5, .21 + .03 * math.sin(b)))[0]
    m, n = V.px([(.012, -.5, .21), (.012, -.6, .21)])
    u = n - m
    rod.append((p, np.sign((p - m) @ (-u[1], u[0]))))
def table(noise):
    return "\n".join(f"{t} {p[0]:.4f},{p[1]:.4f}" for t, p in zip([t for t, _ in C_],
            V.px(np.array([x for _, x in C_]) + (.012, 0, 0)) + noise)) + "\n" + "\n".join(f"@棒 0 z5 r1 {p[0]:.4f},{p[1]:.4f} {g:.0f}"
        for p, g in rod)
r = []
for noise in (0, np.random.default_rng(6).normal(0, .4, (len(C_), 2))):
    q = square.solve(rig_of(OFF), "gun", table(noise), start=dict(w1=(.1, .1), w2=(.06, .1), r1=(.04, .03)))
    r.append((np.abs(np.subtract(q["pose"], SET)).max(), max(abs(q["dim"][k] - v) for k, v in D_.items()), q["rms"]))
check("直角の箱の向きと寸法", r[0][0] < .1 and r[0][1] < .002 and r[1][0] < 1.5 and r[1][1] < .012,
    f"向きの差 {r[0][0]:.3f}°  寸法の差 最大 {r[0][1] * 1000:.2f}mm   読み取り誤差 0.4px を足すと {r[1][0]:.2f}°  {r[1][1] * 1000:.1f}mm(残り {r[1][2]:.2f}px)")

# ---- 5) ひし形の見分け(skew.py): 面取りした長方形・台形は 0、10° のひし形は 10
import skew
def cut(P, c=.012):
    P = np.array(P, float)
    u = np.roll(P, -1, 0) - P
    u /= np.linalg.norm(u, axis=1)[:, None]
    return np.array([x for i in range(len(P)) for x in (P[i] - u[i - 1] * c, P[i] + u[i] * c)])
B_ = np.array([(0, 0), (.3, 0), (.3, .1), (0, .1)])
q = [skew.lean(skew.quad(skew.hull(cut(p)))) for p in (B_, [(0, 0), (.3, 0), (.26, .1), (.04, .1)],
        B_ @ np.array(((1, 0), (math.tan(math.radians(10)), 1))))]
check("ひし形の見分け", q[0][0] < .01 and q[1][0] < .01 and abs(q[2][0] - 10) < .01,
    "  ".join(f"{n} {a:.2f}°" for n, (a, _) in zip(("長方形", "台形", "10° のひし形"), q)))

# ---- 6) 手の形(handfit.py): 決めた手を投影し、関節の px だけから同じ手を戻す
import handfit
w, neck = .225, .036
TR = dict(turn=(8, -5, -52), pose=((25, 48, 26), (30, 52, 30), (36, 55, 32), (41, 56, 33)), spread=(-6, -1, 2, 5),
    thumb=(34, 14, 18, 24, 6))
L = Lens(rig_of(SET), "gun")
wrist = lambda t, p, s, h: {k: q @ M[:3, :3].T + M[:3, 3]
    for M in [handfit.rot(t[2], "Z") @ handfit.rot(t[1], "Y") @ handfit.rot(t[0], "X") @ handfit.mov(0, 0, -neck)]
    for k, q in handfit.bones(w, p, s, h).items()}
X = wrist(**{"t": TR["turn"], "p": TR["pose"], "s": TR["spread"], "h": TR["thumb"]})
big = rig_of(SET)
big.SCALE, big.DIM = dict(gun="k"), dict(one=1.0, k=1.3)
Lb = Lens(big, "gun")
# 部品の倍率が 1 でない関節でも、手は実寸
gb = handfit.solve(big, "gun", dict(w=w, neck=neck, turn=(0, 0, -60), px={k: [tuple(p) for p in Lb.px(q / 1.3)] for k, q in X.items()}))
g = handfit.solve(rig_of(SET), "gun", dict(w=w, neck=neck, turn=(0, 0, -60), px={k: [tuple(p) for p in L.px(q)] for k, q in X.items()}))
Y = wrist(g["turn"], g["pose"], g["spread"], g["thumb"])
far = max(np.linalg.norm(X[k] - Y[k], axis=1).max() for k in X)
Yb = wrist(gb["turn"], gb["pose"], gb["spread"], gb["thumb"])
fb = max(np.linalg.norm(X[k] - Yb[k], axis=1).max() for k in X)
check("手の形", g["rms"] < 1 and far < .03 and gb["rms"] < 1 and fb < .03,
    f"ずれ RMS {g['rms']:.2f}px(部品の倍率 1.3 なら {gb['rms']:.2f}px, {fb * 1000:.0f}mm)  関節の位置の差 最大 {far * 1000:.0f}mm(手のひらの幅 {w * 1000:.0f}mm。奥行きは 1 枚では決まらない)")

# ---- 6b) 手に持つ物から腕を解く(hold.py): 銃の置き方と、原画に写っているひじの px から、ひじの位置が決まる
import contextlib, hold, io
ARM = '''import numpy as np
FIT = dict(camera=[34, 7, -1.5, 270, .12, -.08, .055], size=1000); POSE = dict(root=(0, 0, 0), shoulder_R=(0, 0, 0), elbow_R=(-20, 0, 0), wrist_R=(0, 0, 0))
def joints(d=None): return [("root", None, (0, 0, 0)), ("shoulder_R", "root", (-.6, 0, 3)), ("elbow_R", "shoulder_R", (-.05, .05, -.7)), ("wrist_R", "elbow_R", (0, -.03, -.6)), ("gun", "wrist_R", (0, 0, 0))]
HOLD = dict(item="gun", hand="wrist_R", world=WORLD, grip=((0, 0, 0), (0, -.1, -.1)), free=[("shoulder_R", (-20, 0, 0), (40, 30, 30)), ("elbow_R", (-60, 0, 0), (40, 6, 6)), ("wrist_R", (0, 0, 0), (25, 25, 25))])
if PX: HOLD["px"] = dict(elbow_R=PX)
'''
with tempfile.TemporaryDirectory() as T:
    T = pathlib.Path(T)
    A = angle.world([(n, p, o) for n, p, o in (("root", None, (0, 0, 0)), ("shoulder_R", "root", (-.6, 0, 3)),
                ("elbow_R", "shoulder_R", (-.05, .05, -.7)), ("wrist_R", "elbow_R", (0, -.03, -.6)))],
        dict(root=(0, 0, 0), shoulder_R=(-35, 22, 10), elbow_R=(-70, 0, 0), wrist_R=(5, 8, -6)))
    G = A["wrist_R"] @ angle.local((0, -.1, -.1), (0, 0, 0))
    ang = [float(v) for v in __import__("scipy.spatial.transform",
            fromlist=["Rotation"]).Rotation.from_matrix(G[:3, :3]).as_euler("xyz", degrees=True)]
    cam = np.array([34, 7, -1.5, 270, .12, -.08, .055])
    at = lambda M: fit.project(cam, M[:3, 3][None], 1000)[0]
    r = []
    for i, px in enumerate((None, tuple(float(v) for v in at(A["elbow_R"])))):
        D = T / f"p{i}"
        D.mkdir()
        (D / "rig.py").write_text(f"WORLD, PX = {(ang, [float(v) for v in G[:3, 3]])}, {px}\n" + ARM, encoding="utf8")
        with contextlib.redirect_stdout(io.StringIO()): hold.solve(D)
        q = json.loads((D / "hold.json").read_text(encoding="utf8"))
        rg = fit.load(D)
        K = angle.world([j for j in rg.joints() if j[0] != "gun"], {**rg.POSE, **{k: tuple(v) for k, v in q["pose"].items()}})
        r.append((float(np.linalg.norm(at(K["elbow_R"]) - at(A["elbow_R"]))),
                float(np.linalg.norm((K["wrist_R"] @ angle.local(q["rel"][3:], q["rel"][:3]))[:3, 3] - G[:3, 3])) * 1000))
check("持つ物とひじの px から腕を解く", r[1][0] < 2 and r[1][0] < r[0][0] and max(e for _, e in r) < 2,
    f"ひじのずれ px なし {r[0][0]:.1f}px → あり {r[1][0]:.1f}px  銃の位置のずれ {max(e for _, e in r):.2f}mm")

# ---- 7) 形の違いを許す合わせ込み(LOOSE): 四面図の部品の形が原画と最大 5cm(各軸)違っていても、左右の対の px から本当の位置を測る。カメラの上下の角度は、左右の対では決まらないので数度残る
with tempfile.TemporaryDirectory() as T:
    T = pathlib.Path(T)
    (T / "refs").mkdir()
    Image.new("RGB", (1000, 1000), "white").save(T / "refs/original.png")
    (T / "rig.py").write_text(RIG + "LOOSE = .06\n", encoding="utf8")
    R = np.random.default_rng(8)
    P, far = [], []
    for j in ("pelvis", "chest", "arm", "hip", "knee", "ankle"):
        for i in range(5):
            X = R.uniform((.05, -.3, -.3), .3)
            d = R.uniform(-.05, .05, 3) * (j != "ankle")
            far.append((f"{j}.p{i}", X, X + d))
            for s, g in (("L", 1), ("R", -1)):
                k = j if j in ("pelvis", "chest") else f"{j}_{s}"
                m = angle.eul((0, 0, 14 if s == "L" else -20)) if j == "ankle" else M[k][:3, :3]
                P.append([k, f"p{i}", (X * ((g, 1, 1) if k == j else (1, 1, 1))).tolist(),
                        fit.project(CAM, (m @ ((X + d) * (g, 1, 1)) + M[k][:3, 3])[None], 1000)[0].tolist()])
    (T / "points.json").write_text(json.dumps(P))
    with contextlib.redirect_stdout(io.StringIO()): cam, _, _ = fit.solve(T)
    S = json.loads((T / "fit.json").read_text(encoding="utf8"))["shape"]
    a, b = (np.median([np.linalg.norm(np.array(v) - x) for v, x in L])
        for L in ([(X, Y) for n, X, Y in far if n[:5] != "ankle"], [(S[n], Y) for n, _, Y in far if n[:5] != "ankle"]))
    check("形の違いを左右の対から測る", b < .5 * a,
        f"本当の位置との差 中央値 {a * 1000:.0f}mm(四面図のまま) → {b * 1000:.0f}mm   カメラの向きの差 {abs(cam[0] - 31):.1f}°, {abs(cam[1] - 9):.1f}°")


# ---- 写真の姿勢(silfit.py): 箱で組んだ 4 脚の、決めた姿勢を 2 台のカメラで写し、切り抜きの輪郭と点の px だけから、出発点を変えても同じ姿勢に戻るか
import silfit, types
def crate(lo, hi):
    """箱の 12 枚の三角形。"""
    X = np.array([[(lo, hi)[k >> i & 1][i] for i in range(3)] for k in range(8)], float)
    return np.array([X[list(t)] for a, b, c, d in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
            for t in ((a, b, c), (a, c, d))])
LEG = {f"{f}_{s}": (g, y) for s, g in (("L", 1), ("R", -1)) for f, y in (("f", -.5), ("r", .5))}
four = types.SimpleNamespace(PLANT=True, ANKLE_H=.25, FEET=[f"foot{k}" for k in LEG], PHOTO={},
    joints=lambda: [("body", None, (0, 0, 1.2))] + [q for k, (g, y) in LEG.items() for q in ((f"hip{k}", "body", (g * .45, y, 0)),
            (f"knee{k}", f"hip{k}", (0, -.8, .1)), (f"foot{k}", f"knee{k}", (0, -.25, -1.3)))],
    REST={"body": (0, 0, 0)} | {f"hip{k}": (0, 0, g * (90 + 70 * y)) for k, (g, y) in LEG.items()},
    PHOTO_FREE=[("body", i, 5) for i in range(3)] + [q for k in LEG for q in (*((f"hip{k}", i, 14) for i in range(3)), (f"knee{k}", 0, 12),
            (f"foot{k}", 2, 14))])
BOXES = {"body": crate((-.45, -.75, -.2), (.45, .7, .35))} | {f"{j}{k}": crate(*b) for k in LEG for j, b in dict(hip=((-.12, -.85, -.12),
            (.12, 0, .15)), knee=((-.1, -.3, -1.3), (.14, .1, .15)), foot=((-.2, -.35, -.25), (.2, .15, .02))).items()}
MARK = {"body": ((.45, -.75, .35), (-.45, -.75, .35), (.45, .7, .35), (-.45, .7, -.2))} | {f"{j}{k}": x for k in LEG
    for j, x in dict(hip=((.12, -.85, .15),), knee=((0, 0, 0), (.14, .1, .15)), foot=((.2, -.35, -.25), (-.2, -.35, -.25))).items()}
R = np.random.default_rng(3)
CAMS = dict(a=np.array((32, 18, 1, 170, 0, .6, .08)), b=np.array((-50, 6, -1.5, 175, .1, .6, .09)))
P0 = silfit.Pose(four, [], CAMS, 800, {c: None for c in CAMS}, BOXES)
P0.C, P0.ref, P0.q, P0.sd = [*CAMS], P0.base, CAMS, np.array([a for *_, a in P0.free])
true, W0, _ = P0.split(np.r_[R.uniform(-.9, .9, len(P0.free)), np.zeros(14)])
masks = {c: silfit.Mask(np.asarray(Image.fromarray(np.maximum.reduce([P0.fill(j, W0[j], q) for j in BOXES]) * 255).resize((800,
            800))) > 127)
    for c, q in CAMS.items()}
# 読み取りの誤差 1px と、点の 1 割の読み違い(25px)、カメラの誤差 0.2° を足す
obs = [(f"{j}.{i}", j, np.array(x, float), c, fit.project(q, (W0[j] @ np.r_[x, 1])[None, :3], 800)[0] + R.normal(0, 1, 2)
        + (R.uniform() < .1) * R.choice((-25, 25), 2), 1.0) for c, q in CAMS.items() for j, X in MARK.items() for i, x in enumerate(X)]
off = lambda W: max(np.linalg.norm(W[j][:3, 3] - W0[j][:3, 3]) for j in W) * 1000
turn_ = lambda A, B: max(math.degrees(math.acos(np.clip((np.trace(A[j][:3, :3].T @ B[j][:3, :3]) - 1) / 2, -1, 1))) for j in A)
got = {}
for parts, x in ((0, None), (1, None), (1, 5)):
    S_ = silfit.Pose(four, obs, {c: q + (.2, -.2, .1, 0, 0, 0, 0) for c, q in CAMS.items()}, 800, masks if parts else {},
        BOXES if parts else {})
    got[parts, x] = S_.world(S_.solve([*CAMS], x=x and np.random.default_rng(x).normal(0, .7, len(S_.free)))[0])
A, B, C = got.values()
low = max(abs(B[f][2, 3] - .25) for f in four.FEET)
check("写真の姿勢を点と輪郭から解く", off(B) < 25 and off(B) < off(A) and turn_(B, W0) < 3 and turn_(B, C) < .5 and low < 1e-5,
    f"関節の位置の差 最大 {off(A):.0f}mm(点だけ) → {off(B):.0f}mm(輪郭も)  角度の差 {turn_(A, W0):.1f}° → {turn_(B, W0):.1f}°  出発点を変えたときの差 {turn_(B, C):.2f}°")

# ---- 版の名前: 2 桁にそろえ、番号の順に並ぶ
from ver import need, ver, versions
check("版の名前は 2 桁にそろう", [ver(v) for v in ("v3", "3", "v03", "v22", 7, "work")] == ["v03", "v03", "v03", "v22", "v07", "work"])
with tempfile.TemporaryDirectory() as T:
    T = pathlib.Path(T)
    for v in ("v10", "v02", "v01", "views", "work", "v02_side"):  # 時刻は番号と逆の順
        (T / v).mkdir()
        (T / v / "match.json").write_text("{}")
    V = [q.name for q in versions(T)]
    check("版は番号の順(版でないフォルダは入らない)", V == ["v01", "v02", "v10"], V)
    try:
        need(T / "v02/match.png", "match x v02")
        q = ""
    except SystemExit as e: q = str(e)
    check("途中の画像が無いときは、作り方を示す", q.endswith("python flow.py match x v02")
        and need(T / "v02/match.json", "") == T / "v02/match.json", q[-40:])

# ---- 動画の検査: 計算で作った 3 場面の映像を、わざと乱して見つけるか
import check_video as cv
R = np.random.default_rng(8)
y, x = np.mgrid[:90, :160] / 90
K = R.normal(size=(3, 12, 3)) * (14, 14, 6)
clip = lambda k, t: 120 + 22 * sum(np.sign(np.sin(a * x + b * y + p + .03 * t)) for a, b, p in K[k]) / 2
V = np.stack([clip(f // 20, f) for f in range(60)]).astype(np.float32)
V[29:34, 20:60, 40:100] += np.array((90, 70, 40, 20, 8))[:, None, None]  # 20 コマずつの 3 場面。30 コマ目に発射の光
def faults(edit=None, want=60, first=(21, 41)):
    U = V.copy()
    edit and edit(U)
    return [name for ok, name, *_ in cv.judge(U, want, first) if not ok]
def blend(U, to, a, b): U[to] = (U[a] + U[b]) / 2
got = [faults(), faults(lambda U: blend(U, 20, 19, 20)), faults(lambda U: blend(U, 39, 39, 40)), faults(first=(21, 45)),
    faults(lambda U: U[9].__iadd__(40)), faults(want=61)]
want = ["場面の最初のコマに、前の場面が混ざっていない", "場面の切り替わりの直前に、次の場面が混ざっていない",
    "計画どおりのコマで場面が切り替わる", "1 コマだけのちらつきが無い", "コマ数が計画どおり"]
check("動画の検査", not got[0] and all(w in g for w, g in zip(want, got[1:])),
    "発射の光は見逃し、混ざったコマ・違う所での切り替わり・ちらつき・コマの不足を見つける")

# ---- 動画からコマを取り出す: 番号が明るさで分かる動画(i コマ目 = 20 + 4i)を作り、頼んだ番号のコマが、頼んだ順に出るか
import pc, sheet, subprocess
with tempfile.TemporaryDirectory() as T:
    v, F = str(pathlib.Path(T) / "t.mp4"), [40, 1, 17, 17, 2]
    subprocess.run([pc.tool("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x90", "-r", "24",
            "-i", "-", "-pix_fmt",
            "yuv420p", "-crf", "4", v], input=b"".join(bytes([20 + 4 * i]) * 160 * 90 * 3 for i in range(1, 41)), check=True)
    got = [round((np.asarray(i)[45, 80].mean() - 20) / 4) for i in sheet.movie(v, F)]
    check("動画のコマの番号", got == F, f"頼んだ {F} 出た {got}")

# ---- 画面に出す文字(say.py): 端末の文字コードが cp932 でも、呼んだ道具の出力が化けず、cp932 に無い字で止まらないか
import ast, os, re
H = pathlib.Path(__file__).resolve().parent
kid = "import subprocess, sys; r = subprocess.run([sys.executable, '-c', 'print(\\'² — あ\\')'], capture_output=True, text=True, encoding='utf8', errors='replace'); print(r.stdout.strip() == '² — あ', '²', 'あ')"
r = [subprocess.run([sys.executable, "-c", q + kid], cwd=H, env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp932"},
        capture_output=True) for q in ("", "import say; ")]
check("呼んだ道具の文字が化けない", r[0].returncode and r[1].returncode == 0 and r[1].stdout.decode("cp932").split() == ["True", "?", "あ"],
    f"say なし: 終了 {r[0].returncode}  あり: {r[1].stdout.decode('cp932', 'replace').strip()}")
L = [f"{f.name}:{c.lineno}" for f in sorted(H.glob("*.py")) if not f.name.startswith("test_") for s in [f.read_text(encoding="utf8")]
    for c in ast.walk(ast.parse(s)) if isinstance(c, ast.Call) and c.args and ast.unparse(c.args[0]).startswith("[sys.executable")
    and (not re.search(r"^\s*import .*\bsay\b", s, re.M) or not {"capture_output", "stdout"} & {k.arg for k in c.keywords})]
check("ほかの道具を呼ぶ所は、say を読み込み、出力を自分で受け取る", not L, L)

# ---- Unreal へ渡す物: 煙の元の雑音(端どうしがつながるか)、環境光の倍率の解き方
import ue, uelight
C = np.asarray(Image.open(ue.cloud())).astype(float)
n = 128
C = C.reshape(8, n, 16, n).transpose(0, 2, 1, 3).reshape(n, n, n)
inside, seam = [np.abs(np.diff(C, axis=k)).mean() for k in range(3)], [np.abs(np.take(C, 0, k) - np.take(C, -1, k)).mean()
    for k in range(3)]
check("煙の雑音は端どうしがつながる", max(b / a for a, b in zip(inside, seam)) < 1.15 and .45 < C.mean() / 255 < .55
    and C.std() / 255 > .08, f"隣の点との差 {np.mean(inside):.1f}、端と反対の端との差 {np.mean(seam):.1f}(0〜255)")
R = np.random.default_rng(6)
u, v = R.gamma(1.2, .12, 20000), R.gamma(3, .05, 20000)
P = np.linspace(.02, .98, 49)
got = [uelight.solve(u, v, uelight.srgb(np.quantile(u + k * v, P)), P)[0] for k in (.8, 1.45, 2.3)]
check("環境光の倍率", np.abs(np.array(got) - (.8, 1.45, 2.3)).max() < 1e-6, f"明るさの分布だけから {np.round(got, 2)}")

# ---- 値を元の場所へ書き込む(put.py): 値の所だけが変わり、注釈・ほかの値・並びは残る。計算式・決まらない所では、何も書かずに止まる
from put import Hand, put
SRC = '''BASE = dict(hip=.6, sh=.9)  # 四面図から
PART = {"prow.y": -.1,  # へさき
        "prow.z": .2}
LOCK = 1.0  # 仕上げたら .05
LIGHT = dict(key=(-28, 52, 3.1), fill=1.0)  # 注釈
SUM = BASE["hip"] * 2
'''
with tempfile.TemporaryDirectory() as T:
    f = pathlib.Path(T) / "rig.py"
    f.write_text(SRC, encoding="utf8", newline="\n")
    said = [put(f, *q) for q in ((("PART", "prow.y"), -.25), ("LOCK", .05), ("LIGHT.key", (-28, 52, 1.88)), ("LIGHT.ue", 1.4),
            ("BASE.sh", .9731))]
    want = SRC.replace("-.1,", "-0.25,").replace("1.0  # 仕", "0.05  # 仕").replace("3.1)", "1.88)").replace("fill=1.0)",
        "fill=1.0, ue=1.4)").replace("sh=.9)", "sh=0.9731)")
    got, stop = f.read_text(encoding="utf8"), 0
    for q in (("SUM", 2), ("NONE", 1), ("LOCK.a", 1), ("LIGHT.a.b", 1)):
        try: put(f, *q)
        except Hand: stop += 1
    check("値を元の場所へ書き込む", got == want and stop == 4 and f.read_text(encoding="utf8") == want,
        f"{said[0]} / 式や無い名前で止まった {stop} 件")

# ---- 作り直すかどうか(deps.py): 結果を変えない直しでは指紋が変わらず、変える直しでは、使っている工程だけが変わる
import deps, hashlib
with tempfile.TemporaryDirectory() as T:
    p, t = pathlib.Path(T) / "m", pathlib.Path(T) / "tools"
    for q in (p / "parts", p / "refs", p / "measure", t): q.mkdir(parents=True)
    FILES = {p / "rig.py": "A = 1\nLIGHT = dict(fill=1.0, ue=1.4)\nBURY = {}\n", p / "build.py": "import rig, shape\n",
        p / "anim.py": "import plan, build\n", p / "plan.py": "B = 1\n", p / "measure/points.py": "P = 1\n",
        p / "parts/leg.py": "import shape\n", p / "fit.json": "{}",
        t / "shape.py": "import deps\nC = 1\n", t / "deps.py": "STEPS = 'anim.py', 'alone.py'\n", t / "check.py": "import shape\n",
        t / "alone.py": "D = 1\n",
        **{t / f"{n}.py": "" for n in ("fit", "photos", "silfit", "match", "sides", "loose", "bones", "render", "gui", "ue", "flex")},
        t / "check_motion.py": "RUN = 'alone.py'\n"}
    for f, s in FILES.items(): f.write_text(s, encoding="utf8")
    keys = lambda: {k: deps.key(k, p, t) for k in ("fit", "match", "check", "anim", "blend", "ue")}
    K = keys()

    def moved(f, a, b):
        s = f.read_text(encoding="utf8")
        f.write_text(s.replace(a, b), encoding="utf8")
        q = " ".join(k for k, v in keys().items() if v != K[k])
        f.write_text(s, encoding="utf8")
        return q
    got = [moved(p / "rig.py", "A = 1", "# 注釈\nA  =  1"), moved(p / "rig.py", "1.4", "1.5"),
        moved(p / "rig.py", "BURY = {}", "BURY = {1: 2}"),
        moved(p / "rig.py", "1.0", "1.1"), moved(p / "rig.py", "A = 1", "A = 2"), moved(t / "shape.py", "1", "2"),
        moved(p / "plan.py", "1", "2"),
        moved(t / "alone.py", "1", "2"), moved(p / "fit.json", "{}", "[]"), moved(p / "measure/points.py", "1", "2")]
    want = ["", "ue", "check anim", "match check anim blend ue", "fit match check anim blend ue", "match check anim blend ue",
        "anim blend ue", "anim",
        "match check anim blend ue", "fit"]
    os.chdir(T)
    near = {k: deps.key(k, pathlib.Path("m"), pathlib.Path("tools")) for k in K}  # フォルダの書き方が違っても同じ
    os.chdir(H)
    q = deps.tree(ast.parse("def f(a, b=None): return g(*a)[1:]"))
    check("指紋が Python の版で変わらない", hashlib.sha1(q.encode()).hexdigest()[:12] == "871f4fc21cca", q[:60])
    check("作り直す工程の見分け", got == want and keys() == K == near, "" if got == want else f"出た {got}")

# ---- 別の PC で動くか(pc.py): 置き場所が違っても見つけ、無い物は代わりを使うか、入れ方を出して止まる
import pc
with tempfile.TemporaryDirectory() as T:
    T = pathlib.Path(T)
    old = {k: os.environ.get(k) for k in ("ProgramFiles", "LOCALAPPDATA", "PATH", "BLENDER")}
    real, steam, win = pc.blender(), pc._steam, pc.WIN
    f = lambda v: T / f"Blender Foundation/Blender {v}/blender.exe"
    for v in ("4.5", "5.3", "5.10"):
        (f(v).parent / v).mkdir(parents=True)
        f(v).write_bytes(b"")
    os.environ.update(ProgramFiles=str(T), LOCALAPPDATA=str(T), PATH="")
    os.environ.pop("BLENDER", None)
    pc._steam = lambda: []
    got = [pathlib.Path(pc.blender())]
    f("5.3").unlink()
    got.append(pathlib.Path(pc.blender()))
    f("5.10").unlink()
    try: pc.blender()
    except SystemExit as e: got.append("4.5" in str(e) and "BLENDER" in str(e))
    check("Blender を探す", got == [f("5.3"), f("5.10"), True], got)
    # Windows の日本語のフォントが無い PC の代わりに、フォントの無いフォルダを見せる
    pc.WIN, os.environ["BLENDER"] = T, real
    F = pc.font(40, "meiryob.ttc")
    a, b = (np.asarray(F.getmask(c)).sum() for c in "機\U000f0000")
    check("フォントの無い PC でも、見出しの日本語が出る",
        pc.face("impact.ttf") is None and a > 0 and F.getname()[0].startswith("Noto") and a != b, F.getname())
    pc._steam, pc.WIN = steam, win
    for k, v in old.items(): os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

# ---- パスや秘密の漏れ(leak.py)。ここに書いた例が見つからないように、つなげて作る
import leak
d, q = "D" + ":", "\\"
BAD = [f"x = '{d}/data/taro/a.png'", f"{d}{q}仕事{q}絵.png", f"h = '/ho{''}me/taro/x'", "k = 'sk-" + "a1B2" * 8 + "'",
    "pass" + "word = 'hunter2hunter2'",
    "http://taro:" + "pw123" + "@example.com/", "taro" + "@example.com", "192.168" + ".1.20",
    b"\0\1" + f"{d}{q}Temp{q}floor_1.exr".encode() + b"\0",
    b"\0\1" + f"{d}/Work/cloud.png".encode("utf-16le") + b"\0\0"]
GOOD = ["C:/Program Files/Epic Games", r"Y:\...\robot.jpg", "http://127.0.0.1:8188/queue", "a = b[:, 1:/2]", "@functools.cache",
    b"\0K:/AF9/AF9/AF9T\0", "10.0.22621.0"]
got = [bool(leak.look(s if isinstance(s, bytes) else s.encode())) for s in BAD + GOOD]
check("パスや秘密の漏れを見つける", got == [True] * len(BAD) + [False] * len(GOOD), got)

done()
