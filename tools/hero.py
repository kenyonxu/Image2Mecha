"""部品 1 つ(または組み上げた全身)を、好きな向きから大きく描いて並べる。四面図に無い角度の破綻や、細部の出来を見る。
  python tools/hero.py <parts/xxx.py か build.py> <出力.jpg> 37,12 150,12 ... [--size 1000] [--at x,y,z] [--high 写る高さ m] [--only 関節の頭] [--pose rest か 動きのコマ番号]
  python tools/hero.py projects/<名>/build.py <出力.jpg> top inner front --along gun --only gun          その関節の、真上・内側の真横・正面(ほかに outer under back)。傾けて持った銃や腕が、直角・左右対称かを見る
角度は 方位,仰角(方位 0=正面、正で機体の左側へ)。--at の負の値は = でつなぐ(--at=-.5,0,1)。"""
import argparse, pathlib, re, subprocess, sys, tempfile
sys.argv[1:] = [" " + q if re.match(r"-\d", q) else q for q in sys.argv[1:]]  # 負の方位を、オプションと間違えないように
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import say
a = argparse.ArgumentParser()
a.add_argument("src")
a.add_argument("out")
a.add_argument("views", nargs="*", default=["37,12", "150,12"])
a.add_argument("--size", type=int, default=1000)
a.add_argument("--at")
a.add_argument("--high", type=float)
a.add_argument("--only")
a.add_argument("--pose", default="fit")
a.add_argument("--samples", type=int, default=24)
a.add_argument("--along", default="gun")
try:
    import bpy
except ImportError:
    bpy = None
if bpy is None:
    from PIL import Image
    a = a.parse_args()
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    t = pathlib.Path(tmp.name)
    r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "hero.py"), a.src, str(t), *a.views, "--size", str(a.size), "--pose",
            a.pose, "--samples", str(a.samples), "--along", a.along, *([f"--at={a.at}"] if a.at else []),
            *(["--high", str(a.high)] if a.high else []), *(["--only", a.only] if a.only else [])], capture_output=True, text=True,
        encoding="utf8", errors="replace")
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if l.strip() and "eprec" not in l)[-3000:])
    I = [Image.open(f).convert("RGB") for f in sorted(t.glob("*.png"))]
    if r.returncode or not I: sys.exit(1)
    o = Image.new("RGB", (sum(q.width for q in I) + 8 * (len(I) - 1), I[0].height), "white")
    x = 0
    for q in I:
        o.paste(q, (x, 0))
        x += q.width + 8
    o.save(a.out, quality=92)
    print(a.out, o.size)
    sys.exit()
import assemble, numpy as np, ortho, studio
from mathutils import Matrix, Vector
a = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
src = pathlib.Path(a.src).resolve()
if src.stem == "build":
    B = assemble.load(src.parent)
    # 動きの途中のコマを、好きな向きから見る
    if a.pose.isdigit():
        import plan
        plan.B.weigh(B.build("fit"))
        a.pose = plan.frames()[0][int(a.pose) - 1]
    J = B.build(a.pose)
    O = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in O:
        o.hide_render = bool(a.only) and not any(o.name.startswith(k) for k in a.only.split(","))
    O = [o for o in O if not o.hide_render and o.name.endswith("_geo")]
else: O = [ortho.load(src)[1]]
bpy.context.view_layer.update()
X = []
for o in O:
    V = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", V)
    W = np.array(o.matrix_world)
    X.append(V.reshape(-1, 3)[::5] @ W[:3, :3].T + W[:3, 3])
X = np.concatenate(X)
c = np.array(J[a.at].matrix_world.translation if a.at and a.at[0].isalpha()
    else [float(t) for t in a.at.split(",")]) if a.at else (X.min(0) + X.max(0)) / 2
h = a.high or np.ptp(X, axis=0).max() * 1.05
print("大きさ m", X.min(0).round(2).tolist(), X.max(0).round(2).tolist())
sc = bpy.context.scene
cam = studio.setup(sc, samples=a.samples)
cam.data.type = "ORTHO"
cam.data.ortho_scale = h
cam.data.clip_start, cam.data.clip_end = 15, 45
sc.render.resolution_x = sc.render.resolution_y = a.size
# 面の名前 → (外向き, 画面の右)。横・後ろ・上の座標
FACE = dict(top=((0, 0, 1), (0, 1, 0)), under=((0, 0, -1), (0, 1, 0)), inner=((1, 0, 0), (0, 1, 0)), outer=((-1, 0, 0), (0, -1, 0)),
    front=((0, -1, 0), (1, 0, 0)), back=((0, 1, 0), (-1, 0, 0)))
for i, v in enumerate(a.views):
    if v in FACE:  # 関節の座標(rig.SQUARE に frame があれば、その物の座標)の面に、まっすぐ向き合う
        R = np.array(J[a.along].matrix_world.normalized())[:3,
            :3] @ np.array(getattr(B.rig, "SQUARE", {}).get(a.along, {}).get("frame", np.eye(4)), float)[:3, :3]
        d, r = (R @ np.array(q, float) for q in FACE[v])
        R = np.stack((r, np.cross(d, r), d), 1)
        Y = X @ R
        c_ = R @ ((Y.min(0) + Y.max(0)) / 2)
        cam.rotation_quaternion = Matrix(R.tolist()).to_quaternion()
        cam.location = Vector(c if a.at else c_) + Vector(d) * 30
        cam.data.ortho_scale = a.high or max(np.ptp(X @ R, axis=0)) * 1.05
    else:
        studio.aim(cam, c, *map(float, v.split(",")))
        cam.data.ortho_scale = h
    sc.render.filepath = str(pathlib.Path(a.out) / f"{i:02}.png")
    bpy.ops.render.render(write_still=True)
