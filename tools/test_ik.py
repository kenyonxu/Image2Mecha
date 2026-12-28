"""IK(ik.py・tug.py)・連動する関節(bones.link)・ボーンの手直し(rebone.py)の検査。動きの分かっている、試験用の骨格で確かめる。
  python tools/bl.py tools/test_ik.py
どの検査も、骨ではなく、骨に付けた物の位置と向きを見る。差は「位置のずれ + 50cm 先での向きのずれ」。"""
import contextlib, io, json, math, os, pathlib, runpy, sys, tempfile, types
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import bpy, numpy as np
from mathutils import Matrix, Vector
import bones, film, ik, rebone, tug
import motion as mo
from proof import check, done
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
F = np.arange(1, 25)
gap = lambda A, B: 1000 * max(np.linalg.norm(a[n][:3, 3] - b[n][:3, 3]) + .5 * np.linalg.norm(a[n][:3, :3] - b[n][:3, :3], axis=0).max()
    for a, b in zip(A, B) for n in a)
mm = lambda *g: " ".join(f"{x:.3f}" for x in g) + "mm"


@contextlib.contextmanager
def quiet():
    """消したボーンを探す Blender 自身の知らせを、出さない。"""
    sys.stdout.flush()
    keep, n = [os.dup(i) for i in (1, 2)], os.open(os.devnull, os.O_WRONLY)
    [os.dup2(n, i) for i in (1, 2)]
    try: yield
    finally:
        sys.stdout.flush()
        [os.dup2(k, i) for k, i in zip(keep, (1, 2))]
        [os.close(k) for k in (*keep, n)]


class Man:
    """頭の無い人の形の骨格に、歩くような 24 コマの動きを付けたもの。
    gear = ひざを二重関節にする(上の軸が、下の軸の gear 倍回る), tilt = ひじの、曲がる軸でないほうの傾き °, wrist = 手首があるか, still = ひざが一度も曲がらない, link・over = rig.py の LINK・IK, edit = bones.json"""
    def __init__(s, name, gear=0, tilt=0, wrist=True, still=False, link=None, over=None, edit=None):
        JT = [("root", None, (0, 0, 0)), ("pelvis", "root", (0, 0, 2)), ("chest", "pelvis", (0, .05, .4))]
        for k, g in mo.SIDE:
            JT += [(f"hip_{k}", "pelvis", (g * .35, 0, -.1))] + ([(f"kblk_{k}", f"hip_{k}", (0, -.05, -.75)),
                    (f"knee_{k}", f"kblk_{k}", (0, .02, -.15))] if gear
                else [(f"knee_{k}", f"hip_{k}", (g * .03, -.05, -.9))]) + [(f"ankle_{k}", f"knee_{k}", (0, .1, -.85)),
                (f"flap_{k}", f"knee_{k}", (0, .15, -.1)), (f"cuff_{k}", f"ankle_{k}", (0, 0, .1)),
                (f"shoulder_{k}", "chest", (g * .6, 0, .4)), (f"elbow_{k}", f"shoulder_{k}",
                    (g * .05, .03, -.6))] + ([(f"wrist_{k}", f"elbow_{k}", (0, -.05, -.55))] if wrist else [])
        P, link = [], link or {}
        for f in F:
            t = f / len(F) * 2 * math.pi
            p = {"root": (0, 0, 3 * math.sin(t), 0, -f / 40, 0),
                "pelvis": (2 * math.sin(t), 0, 4 * math.sin(t), .02 * math.sin(t), 0, .03 * math.cos(2 * t)),
                "chest": (3, 0, -5 * math.sin(t))}
            P.append(p)
            for k, g, u in (("L", 1, 0), ("R", -1, math.pi)):
                w = math.sin(t + u)
                b = 0 if still else 42 + 22 * math.sin(t + u + .6)
                p |= {f"hip_{k}": (-22 + 16 * w, g * 4 * w, g * 6), f"knee_{k}": (b, 0, 0), f"ankle_{k}": (-20 + 5 * w, g * 3, g * 8),
                    f"shoulder_{k}": (-12 - 22 * w, g * -9, g * 5 * w),
                    f"elbow_{k}": (-40 - 24 * math.sin(t + u + .3), g * tilt, g * tilt * .7), f"wrist_{k}": (6 * w, g * 10, g * -12)}
                if gear: p[f"kblk_{k}"] = (gear * b + 3, 0, 0)
        P = [{n: q for n, q in p.items() if n in {j[0] for j in JT}} for p in P]
        s.body = mo.Body(JT, link=link)
        sys.modules["rig"] = types.SimpleNamespace(LINK=link, IK=over or {})
        s.JT, s.REST, s.POSE = JT, {f"{n}_{k}": (0, g * a, 0) for n, a in (("shoulder", -8), ("elbow", 5)) for k, g in mo.SIDE}, dict(P[0])
        s.J = bones.make(JT, s.REST, s.POSE, edit, name)
        s.arm = s.J["root"].rig
        s.P = mo.linked(P, link)
        s.H = {}
        for n, j in s.J.items():
            e = bpy.data.objects.new(f"{name}_{n}", None)
            sc.collection.objects.link(e)
            s.H[n] = j.hold(e)
        film.keys(s.J, s.P, F)
        s.plan = [s.body.fk(p) for p in s.P]
        s.pb = s.arm.pose.bones

    def flip(s, on, only=None):
        for c in ik.chains(s.arm):
            if only is None or c["name"] in only: s.pb[c["ik"]]["IK"] = float(on)
        s.arm.update_tag()
        bpy.context.view_layer.update()

    def now(s): return {n: np.array(o.matrix_world) for n, o in s.H.items()}

    def see(s, on=None):
        """部品の置き場所を、全部のコマで読む。on = IK の入 1 / 切 0(書かなければ、そのまま)。"""
        if on is not None: s.flip(on)
        return [(sc.frame_set(int(f)), s.now())[1] for f in F]

    def pull(s, name, f, v, key=True):
        """コマ f で、手足 name の操作ボーンを v m 動かす(key = キーも打つ)。"""
        c = next(c for c in ik.chains(s.arm) if c["name"] == name)
        q = s.pb[c["ik"]]
        sc.frame_set(f)
        q.matrix = Matrix.Translation(v) @ q.matrix
        if key:
            q.keyframe_insert("location", frame=f)
            q.keyframe_insert("rotation_quaternion", frame=f)
        bpy.context.view_layer.update()

    def bend(s, n, f, a, key=True):
        """コマ f で、ボーン n を、曲がる軸のまわりに a° 回す。"""
        sc.frame_set(f)
        q = s.pb[n]
        q.rotation_euler.x += math.radians(a)
        if key: q.keyframe_insert("rotation_euler", frame=f)
        bpy.context.view_layer.update()

    def drop(s):
        for o in (*s.H.values(), s.arm): bpy.data.objects.remove(o)


def count(arm):
    """IK の付いた骨格の、ボーン・制約・ドライバー・F カーブ・形の数。"""
    return len(arm.data.bones), sum(len(q.constraints)
        for q in arm.pose.bones), len(arm.animation_data.drivers), len(ik.curves(arm)[1]), len(bpy.data.objects), len(bpy.data.meshes)


# ---- 1) いろいろな手足で、計画どおりに動くか。IK を入れても切っても同じか。引くと付いてくるか
KINDS = dict(ふつう={}, 二重関節のひざ=dict(gear=1.0), 比の違う二重関節=dict(gear=.4), 傾いたひじ=dict(tilt=14), 手首なし=dict(wrist=False),
    曲がらない脚=dict(still=True), 上限つき=dict(over=dict(foot=dict(fold=74), hand_L=dict(turn=False))),
    向きの違うもも=dict(edit=dict(hip=dict(tip=(0, .5, .22))), over=dict(foot=dict(fold=80))))
for k, v in KINDS.items():
    m = Man("a", **v)
    L = ik.chains(m.arm)
    a, b = [gap(m.see(on), m.plan) for on in (0, 1)]
    check(f"IK {k}: 入れても切っても計画どおり", len(L) == 4 and max(a, b) < .3 and not ik.apart(m.arm),
        f"計画との差 切 {mm(a)} 入 {mm(b)}  手足 {' '.join(c['name'] for c in L)}")
    U = tug.tug(m.arm, frames=3, tries=2, walk=30)
    check(f"IK {k}: 引くと付いてくる", *tug.ok(U))
    top = {}
    for c in L:  # 付け根まで押し込んだときの、ももとすね(上腕と前腕)の線のあいだの角度
        sc.frame_set(9)
        q = m.pb[c["ik"]]
        w = q.matrix.copy()
        w.translation = m.pb[c["root"]].matrix.translation.lerp(w.translation, .02)
        q.matrix = w
        bpy.context.view_layer.update()
        h, e, t = np.array(m.pb[c["root"]].head), np.array(m.pb[c["mids"][-1]].head), np.array(m.pb[c["tip"]].tail)
        top[c["name"]] = math.degrees(math.acos(ik.unit(e - h) @ ik.unit(t - e)))
    lim = {c["name"]: c["fold"] for c in L}
    check(f"IK {k}: 押し込んでも、曲げの上限で止まる",
        all(lim[n] - (16 if "gear" in v or "tilt" in v else 3) < x < lim[n] + .5 for n, x in top.items())
        and sorted(set(lim.values())) == ([v["over"]["foot"]["fold"], 150] if "over" in v else [150]),
        " ".join(f"{n} {x:.1f}°(上限 {lim[n]}°)" for n, x in top.items()))
    m.drop()

# ---- 2) 付け直しても、同じものが 1 つだけ。動きも変わらない
m = Man("b", gear=1.0)
n0 = count(m.arm)
ik.fit(m.arm)
n1 = count(m.arm)
ik.fit(m.arm, only=["foot_R"])
n2 = count(m.arm)
check("IK を付け直しても増えない", n0 == n1 == n2 and gap(m.see(1), m.plan) < .3,
    f"ボーン・制約・ドライバー・F カーブ・物・網 {n0} → {n1} → {n2}")

# ---- 3) 片方で直した動きを、もう片方へ写す(sync)。混ざっていても、切り替えの途中でも、キーを打っていなくても、いま見えている動きが残る
m.pull("foot_L", 9, (.05, -.25, .3))
m.pull("hand_R", 15, (-.1, -.3, .2))
W = m.see(1)
e0 = gap(W, m.plan)
a = ik.apart(m.arm)
ik.sync(m.arm)
g = [gap(m.see(on), W) for on in (1, 0)]
check("IK で引いた動きが、FK のキーにも写る", e0 > 100 and sorted(a) == ["foot_L", "hand_R"] and max(g) < .3 and not ik.apart(m.arm),
    f"引いた量 {e0:.0f}mm  食い違いとして見つかった手足 {' '.join(a)}  写したあとの差 入 {mm(g[0])} 切 {mm(g[1])}")
m.flip(0)
m.bend("knee_L", 7, 18)
m.bend("shoulder_R", 13, -25)
m.bend("pelvis", 18, 9)
W = m.see(0)
a = ik.apart(m.arm)
ik.sync(m.arm)
g = [gap(m.see(on), W) for on in (0, 1)]
check("FK で回した動きが、IK のキーにも写る", sorted(a) == ["foot_L", "foot_R", "hand_R"] and max(g) < .3 and not ik.apart(m.arm),
    f"食い違い {' '.join(a)}  写したあとの差 切 {mm(g[0])} 入 {mm(g[1])}")
m.flip(0)
m.flip(1, ["foot_L", "hand_R"])
m.pull("foot_L", 12, (0, .2, .2))
m.bend("elbow_L", 12, -20)
q = m.pb[next(c["ik"] for c in ik.chains(m.arm) if c["name"] == "hand_R")]
# 右手は、10〜14 コマで IK から FK へ移る
for f, v in ((10, 1.0), (14, 0.0)):
    q["IK"] = v
    q.keyframe_insert('["IK"]', frame=f)
m.pull("hand_R", 8, (0, -.2, .1))
W = m.see()
ik.sync(m.arm)
g = [gap(m.see(), W)]
bag, C = ik.curves(m.arm)
bag.fcurves.remove(C[f'{q.path_from_id()}["IK"]', 0])
g += [gap(m.see(on), W) for on in (0, 1)]
check("IK と FK が混ざっていても、途中で切り替えていても写る", max(g) < .3,
    f"写したあとの差 そのまま {mm(g[0])} 全部 切 {mm(g[1])} 全部 入 {mm(g[2])}")
m.pull("foot_R", 16, (0, -.15, .25), key=False)
w = m.now()
n = len(ik.loose(m.arm))
ik.sync(m.arm)
g = [gap([m.see(on)[15]], [w]) for on in (1, 0)]
check("キーを打っていない姿勢も、消えずに写る", n > 0 and max(g) < .3, f"打っていない値 {n} 個  写したあとの差 入 {mm(g[0])} 切 {mm(g[1])}")
m.drop()

m = Man("n", over=dict(foot=dict(fold=60)), gear=0)
m.flip(0)
m.bend("knee_L", 9, 70)
W = m.see(0)
ik.sync(m.arm)
g = [gap(m.see(on), W) for on in (0, 1)]
k = [math.degrees(m.pb["knee_L"].rotation_euler.x) for _ in [sc.frame_set(9)]][0]
check("上限を超えて FK で曲げた姿勢も、IK に写る", k > 100 and max(g) < .3,
    f"ひざ {k:.0f}°(IK の上限は、伸ばした所から 60°)  写したあとの差 切 {mm(g[0])} 入 {mm(g[1])}")
m.drop()

# ---- 4) 連動する関節: 計画の式と同じ角度。手で回しても、IK で引いても付いてくる。その上に手で足した分も残る
LINK = {f"{n}_{k}": q for k in "LR" for n, q in (("flap", (f"knee_{k}", .7)), ("cuff", (f"ankle_{k}", -.5, 4.0)))}
o = dict(flap=(0, .15, -.1), cuff=(0, 0, .1))


def follow(m):
    """いまの姿勢での、連動する関節 4 つの、式との差 mm。"""
    w = m.now()
    R, up = [], {n: p for n, p, _ in m.body.J}
    for n, (a, k, *z) in LINK.items():
        r = np.linalg.inv(w[up[a]]) @ w[a]
        x = math.degrees(2 * math.atan2(r[2, 1] - r[1, 2], np.trace(r[:3, :3]) + 1))
        R.append(gap([{0: np.linalg.inv(w[a]) @ w[n]}], [{0: bones.local(o[n[:-2]], (x * k + sum(z), 0, 0))}]))
    return max(R)


m = Man("e", link=LINK, tilt=8)
b = m.arm.data.bones["knee_L"]
y = (b.tail_local - b.head_local).angle(Vector((0, .1, -.85)))
check("子が 2 つある骨は、先まで続く子のほうを向く", y < 1e-3,
    f"ひざの骨(足首と、裏の板が付く)の向きと、足首への向きの差 {math.degrees(y):.3f}°")
g = [gap(m.see(on), m.plan) for on in (0, 1)]
n = [b.name for b in m.pb if rebone.LINK in b.constraints]
m.pull("foot_L", 9, (0, -.3, .5), key=False)
e = [follow(m)]
m.flip(0)
m.see()
m.bend("knee_R", 9, 35, key=False)
e.append(follow(m))
a = m.now()
m.pb["flap_R"].rotation_euler.x = math.radians(10)
bpy.context.view_layer.update()
b = m.now()
r = np.linalg.inv(a["flap_R"]) @ b["flap_R"]
add = math.degrees(math.atan2(r[2, 1], r[1, 1]))
check("連動する関節が、計画の式どおりに付いてくる", sorted(n) == sorted(LINK) and max(g) < .3 and max(e) < .1 and abs(add - 10) < .01,
    f"計画との差 切 {mm(g[0])} 入 {mm(g[1])}  引いたとき・ひざを回したときの、式との差 {mm(*e)}  手で 10° 足すと {add:.2f}°")
m.drop()

# ---- 5) ボーンの手直し(rebone.py の ▶)と IK
EDIT = (("chest", (0, .05, -.1), (0, .1, 0), .4), ("hip_L", (.02, .03, .05), (.03, 0, .04), .5),
    ("knee_L", (.01, .04, .03), (0, -.05, .06), -.25), ("ankle_L", (0, .02, 0), (.02, 0, .05), .2),
    ("elbow_L", (0, .03, .02), (.04, 0, 0), .3), ("wrist_L", (0, 0, 0), (.03, .02, 0), -.6))


def edit(m, E):
    """骨を (名前, 根元のずれ, 先のずれ, 回す rad) のとおりに直す。左を直すと、右も鏡写しで直る。"""
    if m.arm.mode != "EDIT":
        bpy.context.view_layer.objects.active = m.arm
        bpy.ops.object.mode_set(mode="EDIT")
    m.arm.data.use_mirror_x = True
    for n, d, e, r in E:
        if n in m.arm.data.edit_bones:
            b = m.arm.data.edit_bones[n]
            b.head = b.head + Vector(d)
            b.tail = b.tail + Vector(e)
            b.roll += r


def main(mod):
    """道具を、文章の画面の ▶ と同じように動かす。返り値 = 出た文。"""
    t = io.StringIO()
    with contextlib.redirect_stdout(t):
        exec(compile(pathlib.Path(mod.__file__).read_text(encoding="utf8"), mod.__file__, "exec"), {"__name__": "__main__"})
    return t.getvalue()


show = lambda m: m.arm.data.collections["IK"].is_visible
for k, v in KINDS.items():
    m = Man("f", link=LINK, **v)
    n0 = count(m.arm)
    r1 = rebone.turn(m.arm)
    s1 = m.arm.mode, show(m), ik.busy(m.arm)
    edit(m, EDIT)
    r2 = rebone.turn(m.arm)
    s2 = m.arm.mode, show(m), ik.busy(m.arm)
    g = [gap(m.see(on), m.plan) for on in (0, 1)]
    U = tug.ok(tug.tug(m.arm, frames=3, tries=2, walk=30), gear=2.5)
    check(f"骨の手直し {k}: 部品と動きが変わらず、IK も付いてくる",
        s1 == ("EDIT", False, True) and s2 == ("OBJECT", True, False) and max(g) < .5 and U[0] and count(m.arm)[:3] == n0[:3]
        and "IK も作り直しました" in " ".join(r2), f"計画との差 切 {mm(g[0])} 入 {mm(g[1])}  引く試験 {U[1]}")
    m.drop()
m = Man("g", link=LINK, gear=1.0)
r = []
rebone.turn(m.arm)
edit(m, [("knee_L", (0, 0, 0), (0, 0, 0), .3), ("flap_L", (0, 0, 0), (.05, 0, .02), -.4), ("hip_L", (0, 0, 0), (0, 0, 0), .3)])
r = " ".join(rebone.turn(m.arm))
g = [gap(m.see(on), m.plan) for on in (0, 1)]
ax = max(np.abs(np.array(m.arm.data.bones[n].matrix_local.col[0].xyz) - (1, 0, 0)).max() for n in ("knee_L", "flap_L"))
check("連動する骨と二重関節の骨は、曲がる軸だけ元に戻る",
    max(g) < .3 and ax < .02 and "元に戻した骨: flap_L flap_R knee_L knee_R" in r and "hip" not in r.split("元に戻した骨")[1],
    f"計画との差 切 {mm(g[0])} 入 {mm(g[1])}  出た文: {r}")
m.drop()
m = Man("h", link=LINK)
t = []
m.pull("foot_L", 9, (.05, -.25, .3))
m.pull("hand_R", 15, (-.1, -.3, .2))
W = m.see(1)
a = " ".join(rebone.turn(m.arm))
edit(m, EDIT)
rebone.turn(m.arm)
t.append([gap(m.see(on), W) for on in (0, 1)])
m.flip(1)
m.pull("hand_L", 20, (0, -.2, .1))
W = m.see(1)
edit(m, EDIT[1:4])
bpy.ops.object.mode_set(mode="OBJECT")
s = ik.busy(m.arm)
b = " ".join(rebone.turn(m.arm))
t.append([gap(m.see(on), W) for on in (0, 1)])
check("IK で動かした分を写さずに骨を直しても、消えない",
    max(map(max, t)) < .5 and "FK のキーにも写しました" in a and s and "書き直しました" in b and m.arm.mode == "OBJECT"
    and not ik.busy(m.arm), f"動かした動きとの差  ▶ で始めたとき {mm(*t[0])}  ▶ を押さずに直したとき {mm(*t[1])}")
m.drop()
m = Man("i")
K = lambda: [[tuple(k.co) for k in c.keyframe_points] for c in ik.curves(m.arm)[1].values()]
k0 = K()
m.pull("foot_L", 9, (0, -.2, .2), key=False)
rebone.turn(m.arm)
k1 = K()
a = main(ik)
k2 = K()
rebone.turn(m.arm)
b = main(ik)
g = [gap(m.see(on), m.plan) for on in (0, 1)]
check("骨を直している途中は、書き写しを止める", "直している途中" in a and k1 == k2 and "書き写し" in b and min(g) > 5,
    f"途中: {a.strip()}   終えたあと: {b.strip()}")
m.drop()
with quiet():
    m = Man("j")
    m.pull("foot_L", 9, (0, -.2, .2))
    ik.sync(m.arm)
    W = m.see(0)
    bpy.context.view_layer.objects.active = m.arm
    bpy.ops.object.mode_set(mode="EDIT")
    E = m.arm.data.edit_bones
    E.remove(E["hand_ik_L"])
    E.remove(E["knee_pole_R"])
    bpy.ops.object.mode_set(mode="OBJECT")
    a = ik.apart(m.arm)
    ik.loose(m.arm)
    ik.sync(m.arm)
    g = [gap(m.see(on), W) for on in (0, 1)]
    U = tug.ok(tug.tug(m.arm, frames=2, tries=2, walk=20))
    bpy.ops.object.mode_set(mode="EDIT")
    E = m.arm.data.edit_bones
    E.remove(E["ankle_R"])
    bpy.ops.object.mode_set(mode="OBJECT")
    L = [c["name"] for c in ik.chains(m.arm)]
    ik.sync(m.arm)
    rebone.turn(m.arm)
    rebone.turn(m.arm)
    m.drop()
check("操作ボーンを消しても作り直せる。機体のボーンを消した手足は外す",
    sorted(a) == ["foot_R", "hand_L"] and max(g) < .3 and U[0] and L == ["foot_L", "hand_L", "hand_R"],
    f"作り直したあとの差 切 {mm(g[0])} 入 {mm(g[1])}  引く試験 {'合格' if U[0] else U[1]}  足首を消したあとの手足 {' '.join(L)}")

# ---- 6) rig.py の IK の書き方。間違いは、組むときに分かる
def says(**over):
    try: m = Man("k", over=over)
    except ValueError as e:
        [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]
        return str(e)
    L = {c["name"]: c for c in ik.chains(m.arm)}
    m.drop()
    return L
a = says(hand=None, foot_L=dict(parent="pelvis", turn=False))
b = says(tail=dict(root="chest"))
c = says(hand_L=dict(parent="elbow_L"))
check("rig.py の IK で付け方を変えられ、間違いは知らせる",
    isinstance(a, dict) and list(a) == ["foot_L", "foot_R"]
    and (a["foot_L"]["parent"], a["foot_L"]["turn"], a["foot_R"]["parent"], a["foot_R"]["turn"]) == ("pelvis", False, "root", True)
    and "tail" in b and "elbow_L" in c, f"腕なし {' '.join(a)}   {b}   {c}")

# ---- 7) 直した .blend から bones.json へ。ひじの骨の先を動かす。手首は、先に関節が無くて向きをひじの骨から決めているので、元のままにするために一緒に書かれる。flow.py bones が呼ぶのと同じ入口(bones.py を単独で動かす)から通す。.blend を開き直すので、いちばん最後に行う
m = Man("p", link=LINK)
rebone.turn(m.arm)
edit(m, [("elbow_L", (0, 0, 0), (.05, .02, 0), 0)])
rebone.turn(m.arm)
tmp = tempfile.TemporaryDirectory()
T = pathlib.Path(tmp.name)
(T / "rig.py").write_text(f"import numpy as np\nJT, REST, POSE = {m.JT!r}, {m.REST!r}, {m.POSE!r}\n\n\ndef joints(d=None): return JT\n",
    encoding="utf8")
want = np.array(m.arm.data.bones["elbow_L"].matrix_local)
bpy.ops.wm.save_as_mainfile(filepath=str(T / "edited.blend"))
JT, R0, P0 = m.JT, m.REST, m.POSE
keep = sys.argv, sys.path[:]
sys.argv = ["bones.py", "--", "--take", str(T), str(T / "edited.blend"), str(T / "take.txt")]
sys.path[:] = [p for p in sys.path if pathlib.Path(p) != pathlib.Path(__file__).parent]
[sys.modules.pop(n, None) for n in ("rig", "rebone")]
o = io.StringIO()
with contextlib.redirect_stdout(o):
    runpy.run_path(str(pathlib.Path(__file__).with_name("bones.py")), run_name="__main__")
sys.argv, sys.path[:] = keep
D = {k: v for k, v in json.loads((T / "bones.json").read_text(encoding="utf8")).items() if k[0] != "_"}
tmp.cleanup()
J2 = bones.make(JT, R0, P0, D, "q")
w = np.abs(np.array(J2["root"].rig.data.bones["elbow_L"].matrix_local) - want).max()
check("直した .blend を、IK が付いていても bones.json へ読み戻せる", set(D) == {"elbow", "wrist"} and w < 1e-3 and "ik" not in o.getvalue(),
    f"書かれた関節 {' '.join(D)}  組み直した骨との差 {w * 1000:.3f}mm  {o.getvalue().strip()}")
done()
