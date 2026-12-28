"""bones.py — 骨格。関節の表(rig.joints())から、アーマチュア(ボーンの骨組み)を作る。関節 1 つ = ボーン 1 本、部品はそのボーンの子。ふだんは flow.py bones から呼ぶ。
  python tools/bones.py projects/<名>                   骨格の図 out/bones.jpg(直立の機体に、ボーンを重ねて描く)と、ボーンの一覧
  python tools/bones.py projects/<名> 直した.blend      Blender で直したボーンを読み取り、projects/<名>/bones.json に書く(次に組むときから使われる)

ボーンの決まり(何も書かなければ、こう置く)
  根元   関節の軸の位置
  X 軸   その関節が曲がる軸(ひざ・ひじ・指など)。だからポーズモードで R X X と打てば、どの関節も正しく曲がる
  先     次の関節の方向。曲がる軸に直角な成分だけを使う(ひざを曲げても、軸がぶれない)。先に関節が無ければ、親のボーンの続きの向き
  基準   直立(rig.REST)。左右は鏡写しなので、X 軸ミラーの編集も、ポーズの左右反転の貼り付けもそのまま使える(腕の長さなどが左右で違う機体では、X 軸ミラーを切っておく)

ボーンを直すには(部品の形・原画との一致・計画した動きは変わらない)
  Blender で   .blend の「ボーン調整」のタブで ▶(tools/rebone.py)→ 機体が直立して骨と部品が重なるので、編集モードで動かす → もう一度 ▶。付いている動きが、直したボーンに合わせて書き直される。部品は動かない
  数値で       projects/<名>/bones.json に  "関節": {"head": [x, y, z], "tip": [x, y, z], "axis": "X" か [x, y, z]}  と書く(要る物だけ)。単位 m、関節の座標(直立のとき 前 -Y・上 +Z・左 +X)。_L _R を付けない名前は左右とも(左の値)。tip だけ書けばボーンはちょうどそこへ伸び、曲がる軸はそれに直角に直る。axis も書けば axis を優先する
部品の寸法・検査・動きの計算は、ボーンの向きに関係なく、すべて関節の座標で書く。その変換は Joint が引き受ける。"""
import json, math, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pc, say
from angle import local, rad, world
try:
    import bpy
    from mathutils import Euler, Matrix, Vector
except ImportError:
    bpy = None  # 図を描くときの呼び出し側(ふつうの Python)
else:
    import rebone
FILE, NOTE = "bones.json", "ボーンの置き方の手直し。関節: {head: 根元, tip: 先, axis: 曲がる軸(ボーンの X)}。単位 m、関節の座標(直立のとき 前 -Y・上 +Z・左 +X)。_L _R を付けない名前は左右とも(左の値)。書かない物は tools/bones.py の決まりで置く"
SIDE = dict(L=("左", "THEME04"), R=("右", "THEME01"))  # ボーンの入れ物の名前と色(左 青、右 赤、中央 黄)
side = lambda n: n[-1] if n[-2:] in ("_L", "_R") else ""


mat = lambda M: Matrix(np.asarray(M).tolist())


class Joint:
    """関節 1 つ。matrix_world は関節の座標(ボーンの向きではない)。"""
    def __init__(s, rig, name, parent, o, rest, W):
        s.rig, s.name, s.parent, s.kids = rig, name, parent, []
        s.W = W
        s.C = np.linalg.inv(W) @ np.array(s.bone.bone.matrix_local)
        s.Ci = np.linalg.inv(s.C)
        # W = 直立のときの世界行列。C = 関節の座標で見たボーンの向き(Blender が丸めた値から逆算するので、ずれない)
        s.back = s.Ci @ np.linalg.inv(local(o, rest)) @ local(o, (0, 0, 0))
        if parent: parent.kids.append(s)

    @property
    def bone(s): return s.rig.pose.bones[s.name]

    @property
    def matrix_world(s): return s.rig.matrix_world @ s.bone.matrix @ mat(s.Ci)

    @property
    def children(s):
        return [o for o in s.rig.children if o.parent_type == "BONE" and o.parent_bone == s.name]

    @property
    def children_recursive(s): return [q for k in s.kids for q in (k, *k.children_recursive)]

    def hold(s, o):
        """物 o を、この関節に付ける。o の位置と向きは、関節の座標で書く。直立の姿勢を基準に付けるので、ボーンの根元や先をあとから直しても、o は動かない。"""
        o.parent = s.rig
        o.parent_type = "BONE"
        o.parent_bone = s.name
        o.matrix_parent_inverse = mat(s.W)
        return o

    def channels(s, q, near=None):
        """関節の角度(° 3 つ。位置のずれ m 3 つを続けてもよい)→ ボーンの (回転 XYZ °, 位置 m)。near = 前のコマの回転(つながる側の値を選ぶ)。"""
        M = s.back @ local((0, 0, 0), q) @ s.C
        R = mat(M[:3, :3])
        e = R.to_euler("XYZ", Euler(rad(near), "XYZ")) if near is not None else R.to_euler("XYZ")
        return tuple(math.degrees(a) for a in e), tuple(M[:3, 3])

    def pose(s, q):
        e, d = s.channels(q)
        s.bone.rotation_euler = rad(e)
        s.bone.location = d


def layout(joints, rest, pose, over=None):
    """ボーンの置き方 {関節: (根元, 先, X 軸)}(関節の座標)。over = bones.json の中身。"""
    over = over or {}
    T, W, kids, R, ends = {n: (p, np.asarray(o, float)) for n, p, o in joints}, world(joints,
        rest), {n: [k for k, p, _ in joints if p == n] for n, _, _ in joints}, {}, {}

    def axis(n):  # 曲がる軸の番号。使っている角度が 1 つだけなら、その軸。決まらなければ、その先の関節に合わせる
        use = {i for q in (rest.get(n, ()), pose.get(n, ())) for i, a in enumerate(q[:3]) if abs(a) > .05}
        return use.pop() if len(use) == 1 else axis(kids[n][0]) if use and len(kids[n]) == 1 else 0

    def size(n): return 1 + sum(map(size, kids[n]))  # その先にある関節の数

    def tip(n, up):
        if T[n][0] is None: return np.array((0, -.6, 0))  # いちばん根元: 床の上で前向き
        if "ankle" in n: return np.array((0, -.45, 0))
        K = [k for k in kids[n] if np.linalg.norm(T[k][1]) > (.03 if side(n) else .15)
            and (side(n) or not side(k) and abs(T[k][1][0]) < .01)]
        far = {k: size(k) for k in K}
        # 中央の関節は、中央の次の関節だけを見る。子が 2 つ以上あれば、いちばん先まで続く子(ももなら、ひざ裏の部品ではなく、足首へ続くひざ)
        K = [k for k in K if far[k] == max(far.values())]
        if len(K) == 1: return T[K[0]][1]
        # 胸など: 腕の付け根の高さまで、まっすぐ上
        if not side(n) and kids[n]:
            return np.array((0, 0, max(.25, max(T[k][1][2] for k in kids[n]))))
        return up * min(.75, .4 / max(np.linalg.norm(up), 1e-6))

    for n, p, _ in joints:
        v = over.get(n) or over.get(n[:-2] if side(n) else n, {})
        m = -1 if side(n) == "R" else 1
        g = 1 if n in over else m
        # 右は左の鏡写し。曲がる軸は、前後・上下の成分だけ逆にすると、同じ角度で左右対称に曲がる。_R を付けた手直しは、書いたとおりに置く
        flip = lambda k: (1, k, k)
        a = v.get("axis")
        x = np.eye(3)[axis(n)] * flip(m) if a is None else (np.eye(3)["XYZ".index(a[-1])] * (-1 if a[0] == "-" else 1) if isinstance(a, str)
            else np.asarray(a, float)) * flip(g)
        h = np.asarray(v.get("head", (0, 0, 0)), float) * (g, 1, 1)
        up = W[n][:3, :3].T @ ends[p] if p else np.zeros(3)
        y = (np.asarray(v["tip"], float) * (g, 1, 1) if "tip" in v else tip(n, up)) - h
        x = x / np.linalg.norm(x)
        e = y / max(np.linalg.norm(y), 1e-9)
        # 先だけ書いてあれば、ちょうどそこへ向け、曲がる軸をそれに直角に直す
        if "tip" in v and a is None and abs(x @ e) < .95:
            x = x - e * (x @ e)
            x /= np.linalg.norm(x)
        q = y - x * (y @ x)
        # 先が曲がる軸とほぼ平行: 軸のほうを選び直す
        if np.linalg.norm(q) < .3 * np.linalg.norm(y) or np.linalg.norm(q) < .02:
            y = y if np.linalg.norm(y) > .02 else np.array((0, 0, .15))
            x = np.eye(3)[np.abs(y).argmin()] * flip(m)
            q = y - x * (y @ x)
        R[n] = (h, h + q, x)
        ends[n] = W[n][:3, :3] @ q
    return R


def make(joints, rest=None, pose=None, over=None, name="rig"):
    """アーマチュアを作り、{関節の名前: Joint} を返す。joints=[(名前, 親, 親からの位置)], rest=直立の角度, pose=原画の角度(曲がる軸を知るため), over=bones.json の中身。"""
    rest = rest or {}
    joints = list(joints)
    W, R = world(joints, rest), layout(joints, rest, pose or {}, over)
    a = bpy.data.armatures.new(name)
    arm = bpy.data.objects.new(name, a)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    J = {}
    bpy.ops.object.mode_set(mode="EDIT")
    for n, p, _ in joints:
        h, t, x = R[n]
        y = t - h
        l = float(np.linalg.norm(y))
        y = y / l
        b = a.edit_bones.new(n)
        b.head, b.tail = (0, 0, 0), (0, l, 0)
        M = np.eye(4)
        M[:3] = np.stack([x, y, np.cross(x, y), h], 1)
        b.matrix = mat(W[n] @ M)
        b.parent = a.edit_bones[p] if p else None
        b.use_relative_parent = True  # 子の部品は、ボーンの根元や先ではなく、直立の姿勢を基準に付ける
    bpy.ops.object.mode_set(mode="OBJECT")
    C = {k: a.collections.new(v) for k, v in (("", "中央"), ("L", "左"), ("R", "右"))}
    for n, p, o in joints:
        b, q, s = a.bones[n], arm.pose.bones[n], side(n)
        J[n] = Joint(arm, n, J.get(p), o, rest.get(n, (0, 0, 0)), W[n])
        C[s].assign(b)
        b.color.palette = SIDE[s][1] if s else "THEME09"
        q.rotation_mode = "XYZ"
        q.lock_scale = (True,) * 3
        q.lock_location = (p not in (None, "root"),) * 3  # 部品が外れないように、位置を動かせるのは根元の 2 本だけ
    a.display_type = "OCTAHEDRAL"
    a.use_mirror_x = not rebone.uneven(arm)
    arm.show_in_front = True
    rebone.remember(arm)
    return J


def pose(J, P):
    """姿勢 P = {関節: 角度° 3 つ(と位置のずれ m 3 つ)} にする。書いていない関節は、そのまま。"""
    for n, q in P.items(): J[n].pose(q)


def link(J, L):
    """連動する関節(rig.py の LINK = {関節: (元の関節, 割合[, 定数 °])})に、「元の関節の X 軸まわりのねじれ × 割合」だけ回す制約を付ける。キーを打たなくても、元の関節を手で回しても IK で引いても、付いてくる。手で回した分は、その上に足される。返り値 = 付けた関節の名前。
    元の関節のボーンの X 軸が曲がる軸でないときは、写せる回転が無いので付けない(その関節には、ふつうにキーを打つ)。"""
    done = []
    for n, (a, k, *z) in L.items():
        q = [(J[a].channels((t, 0, 0)), J[n].channels((t * k + sum(z), 0, 0))) for t in (0, 35, -50)]
        # 3 つの角度で、X 軸だけの回転になり、比がちょうど割合どおりかを確かめる。z = 元の関節が 0 のときの角度
        z = q[0][1][0][0] - k * q[0][0][0][0]
        if max(abs(v) for (e, d), (g, h) in q for v in (*e[1:], *g[1:], g[0] - k * e[0] - z, *(1e3 * x for x in (*d, *h)))) > .01:
            print(f"  {n}: 元の関節 {a} のボーンの X 軸が、曲がる軸と違う。連動の制約は付けず、キーを打つ")
            continue
        b = J[n].bone
        b.rotation_euler = (0, 0, 0)
        b.lock_rotation = (False, True, True)
        c = b.constraints.new("TRANSFORM")
        c.name = rebone.LINK
        c.target = b.id_data
        c.subtarget = a
        c.owner_space = c.target_space = "LOCAL"
        c.map_from = c.map_to = "ROTATION"
        c.from_rotation_mode = "SWING_TWIST_X"
        c.map_to_x_from = "X"
        c.mix_mode_rot = "ADD"
        c.from_min_x_rot, c.from_max_x_rot, c.to_min_x_rot, c.to_max_x_rot = -math.pi, math.pi, math.radians(z - 180 * k), math.radians(z + 180 * k)
        done.append(n)
    return done


def under(arm, head):
    """名前が head で始まるボーンと、その先のボーンに付いた物。"""
    B = {q.name for b in arm.data.bones if b.name.startswith(head) for q in (b, *b.children_recursive)}
    R = [o for o in arm.children if o.parent_type == "BONE" and o.parent_bone in B]
    return {q for o in R for q in (o, *o.children_recursive)}


def load(rig):
    """rig.py と同じフォルダの bones.json。無ければ空。"""
    f = getattr(rig, "__file__", None)
    f = pathlib.Path(f).parent / FILE if f else None
    return {k: v for k, v in json.load(open(f, encoding="utf8")).items() if k[0] != "_"} if f and f.exists() else {}


def save(proj, over):
    """bones.json に書く。ボーン 1 本を 1 行に。"""
    r = lambda v: v if isinstance(v, str) else [round(float(x), 4) + 0.0 for x in v]
    L = [f' {json.dumps(k)}: {json.dumps({a: r(b) for a, b in v.items()})}' for k, v in over.items()]
    (proj / FILE).write_text("{\n" + ",\n".join([f' "_": {json.dumps(NOTE, ensure_ascii=False)}'] + L) + "\n}\n",
        encoding="utf8", newline="\n")


def read(arm, joints, rest, pose):
    """Blender で直した骨格 → bones.json の中身。決まりどおりの置き方と違うボーンだけを書く。左右が鏡写しなら 1 つにまとめる。"""
    W, D = world(joints, rest), {}
    for n, _, _ in joints:
        if n not in arm.data.bones:
            print(f"  {n}: .blend にこのボーンが無い(前の置き方のまま)")
            continue
        b = arm.data.bones[n]
        C = np.linalg.inv(W[n]) @ np.array(b.matrix_local)
        v = C[:3, 3], C[:3, 3] + C[:3, 1] * b.length, C[:3, 0]
        a = layout(joints, rest, pose, D)[n]
        keep = {}  # 先の無いボーンの向きは親のボーンで決まるので、ここまでの手直しを入れて比べる
        if np.abs(v[0] - a[0]).max() > 5e-4: keep["head"] = v[0]
        if np.abs(v[1] - a[1]).max() > 5e-4 or keep: keep["tip"] = v[1]
        if np.abs(v[2] - a[2]).max() > 2e-3: keep["axis"] = v[2]
        if keep: D[n] = keep
    out = {}
    for n, v in D.items():
        m = D.get(n[:-1] + ("R" if side(n) == "L" else "L"), {}) if side(n) else {}
        if v.keys() == m.keys() and all(np.abs(v[k] - m[k] * ((-1, 1, 1) if k != "axis" else (1, -1, -1))).max() < 1e-3 for k in v):
            if side(n) == "L": out[n[:-2]] = v
        else: out[n] = v
    for b in rebone.own(arm):
        if b.name not in {n for n, _, _ in joints}:
            print(f"  {b.name}: rig.py に無いボーンなので読まない(関節を増やすなら rig.py の joints() に書く)")
    return out


# ---------------------------------------------------------------- 図と、読み戻し
def shoot(proj, out, size=900):
    """Blender 側: 直立の機体を 3 方向から描き、同じカメラで見たボーンの位置を書き出す。"""
    from bpy_extras.object_utils import world_to_camera_view
    proj, out = pathlib.Path(proj), pathlib.Path(out)
    import assemble, studio
    B = assemble.load(proj)
    J = B.build("rest")
    bpy.context.view_layer.update()
    X = np.array([o.matrix_world @ Vector(c) for o in bpy.data.objects if o.name.endswith("_geo") for c in o.bound_box])
    lo, hi = X.min(0), X.max(0)
    c = (lo + hi) / 2
    sc = bpy.context.scene
    cam = studio.setup(sc, samples=16)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = (hi - lo).max() * 1.06
    cam.data.clip_start, cam.data.clip_end = 15, 45
    sc.render.resolution_x = sc.render.resolution_y = size
    R = []
    for i, az in enumerate((0, 90, 180)):
        studio.aim(cam, c, az, 0)
        sc.render.filepath = str(out / f"{i}.png")
        bpy.ops.render.render(write_still=True)
        V = {}
        for n, j in J.items():
            l = j.bone.bone.length
            r = l * .09
            V[n] = [(w.x * size, (1 - w.y) * size, w.z) for w in (world_to_camera_view(sc, cam,
                        j.rig.matrix_world @ j.bone.matrix @ Vector(q)) for q in ((0, 0, 0), (r, r, r), (r, r, -r), (-r, r, -r),
                        (-r, r, r), (0, l, 0)))]
        R.append(V)
    O = load(B.rig)
    json.dump(dict(views=R, bones=[(n, j.parent.name if j.parent else "", round(j.bone.bone.length, 2),
                (j.C[:3, 0].round(2) + 0.0).tolist(), 2 if n in O else int(bool(side(n)) and n[:-2] in O)) for n, j in J.items()]),
        open(out / "bones.json", "w"))


def take(proj, blend, out):
    """Blender 側: 直した .blend を読んで bones.json に書く。"""
    proj = pathlib.Path(proj)
    sys.path.insert(0, str(proj))
    import rig
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    A = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    arm = next((o for o in A if o.name == f"{proj.name}_rig"), A[0] if A else sys.exit("この .blend に骨格(アーマチュア)がありません"))
    D = read(arm, rig.joints(), rig.REST, rig.POSE)
    save(proj, D)
    pathlib.Path(out).write_text(f"{proj / FILE} に {len(D)} 本ぶんの置き方を書いた: {' '.join(D) or '(決まりどおり)'}", encoding="utf8")


def picture(proj, out, blend=None):
    """描いた画を淡くして、ボーンを 8 面体で重ねる。blend があれば、先にその骨格を bones.json へ読み取る。"""
    import subprocess, tempfile
    from PIL import Image, ImageDraw
    H = pathlib.Path(__file__).resolve().parent
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    t = pathlib.Path(tmp.name)

    def bl(*a, want):
        r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "bones.py"), *map(str, a)], capture_output=True, text=True,
            encoding="utf8", errors="replace")
        L = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("  ")]
        if r.returncode or not (t / want).exists(): sys.exit((r.stdout + r.stderr)[-2500:])
        return "\n".join(L)

    if blend:
        print(bl("--take", proj, pathlib.Path(blend).resolve(), t / "take.txt",
                want="take.txt") + (t / "take.txt").read_text(encoding="utf8"))
    bl("--bl", proj, t, want="bones.json")
    D = json.load(open(t / "bones.json"))
    I = []
    F = pc.font(13, "consola.ttf")
    col = lambda n: dict(L=(40, 110, 235), R=(225, 60, 50)).get(side(n), (225, 160, 20))
    for i, V in enumerate(D["views"]):
        im = Image.open(t / f"{i}.png").convert("RGB")
        im = Image.blend(im, Image.new("RGB", im.size, "white"), .45)
        lay = Image.new("RGBA", im.size)
        g = ImageDraw.Draw(lay)
        for n, P in sorted(V.items(), key=lambda q: -q[1][0][2]):
            q = [p[:2] for p in P]
            for a in range(4):
                for e in (0, 5):
                    g.polygon([q[e], q[1 + a], q[1 + (a + 1) % 4]], fill=(*col(n), 90), outline=(*[c * 2 // 3 for c in col(n)], 255))
        for n, P in V.items():
            if i == 0 and side(n) != "R" or i == 1 and side(n) != "R" and abs(P[5][0] - P[0][0]) + abs(P[5][1] - P[0][1]) > 24:
                x, y = (P[0][0] + P[5][0]) / 2, (P[0][1] + P[5][1]) / 2
                g.text((x + 6, y - 7), n, fill=(20, 20, 20, 255), font=F, stroke_width=2, stroke_fill=(255, 255, 255, 230))
        im.paste(lay, (0, 0), lay)
        I.append(im)
    o = Image.new("RGB", (sum(q.width for q in I), I[0].height), "white")
    [o.paste(q, (k * I[0].width, 0)) for k, q in enumerate(I)]
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    o.save(out, quality=92)
    K = {q[0]: q[4] for q in D["bones"]}
    print(f"ボーン {len(D['bones'])} 本(右は、左の鏡写しでない物だけ出す)。名前 ← 親  長さ m  曲がる軸(関節の座標)  * は bones.json で手直しした物")
    [print(f"  {'*' if k else ' '} {n:12} ← {p or '-':12} {l:.2f}  {x}") for n, p, l, x, k in D["bones"] if side(n) != "R"
        or 2 in (k, K.get(n[:-1] + "L", 2))]
    print(f"見る: {out}")


if __name__ == "__main__":
    A = sys.argv[1:]
    if "--bl" in A: shoot(*A[A.index("--bl") + 1:][:2])
    elif "--take" in A: take(*A[A.index("--take") + 1:][:3])
    else:
        p = pathlib.Path(A[0]).resolve()
        picture(p, p / "out" / "bones.jpg", A[1] if len(A) > 1 else None)
