"""描画ツール。Blender から実行する:
  python tools/bl.py tools/render.py <入力 .glb|.blend|.py> <出力フォルダ> [オプション]
    --views front,side,back,top,hero  固定視点を PNG で出す(既定)
    --turn 24                         360度を N コマに分けて出し turn.mp4 にする
    --only leg_FL                     名前がこの文字で始まる関節の下だけ表示
    --cam 方位,仰角[,焦点距離]         hero の視点(方位0=正面、正で機体の左側へ)
    --fit projects/x/fit.json         原画と同じカメラで match.png(背景は透明)を出す
    --pose photo                      build() に渡す姿勢の名前(省くと、build() の決まりどおり)
    --yaw 度                          入力全体の向きを補正
    --size 800   --save out.blend
.py はその場で build() を呼ぶ。"""
import argparse, math, pathlib, runpy, subprocess, sys
import bpy
from mathutils import Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent))

a = argparse.ArgumentParser()
a.add_argument("src")
a.add_argument("out")
a.add_argument("--views", default="front,side,back,top,hero")
a.add_argument("--turn", type=int, default=0)
a.add_argument("--only")
a.add_argument("--cam", default="35,12,70")
a.add_argument("--fit")
a.add_argument("--pose")
a.add_argument("--yaw", type=float, default=0)
a.add_argument("--size", type=int, default=800)
a.add_argument("--save")
a.add_argument("--samples", type=int, default=24)
a = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
src = pathlib.Path(a.src).resolve()
out = pathlib.Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)

if src.suffix == ".blend":
    bpy.ops.wm.open_mainfile(filepath=str(src))
elif src.suffix == ".py":
    sys.path.insert(0, str(src.parent))
    runpy.run_path(str(src))["build"](*([a.pose] if a.pose else []))
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))
    for o in [o for o in bpy.data.objects if o.type == "MESH"]:
        if o.data.color_attributes and not any(m and m.name.startswith("vc") for m in o.data.materials):
            m = bpy.data.materials.new("vc")
            c = m.node_tree.nodes.new("ShaderNodeVertexColor")
            c.layer_name = o.data.color_attributes[0].name
            m.node_tree.links.new(c.outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
            o.data.materials.clear()
            o.data.materials.append(m)

sc = bpy.context.scene
bpy.context.view_layer.update()
if a.save:
    bpy.ops.wm.save_as_mainfile(filepath=str(pathlib.Path(a.save).resolve()), check_existing=False)
if a.yaw:
    piv = bpy.data.objects.new("yaw", None)
    sc.collection.objects.link(piv)
    for o in [o for o in bpy.data.objects if o.parent is None and o is not piv]:
        o.parent = piv
    piv.rotation_euler.z = math.radians(a.yaw)
if a.only:
    keep = set()
    for r in list(bpy.data.objects):
        if r.type == "ARMATURE":
            import bones
            keep |= bones.under(r, a.only)
        elif r.name.startswith(a.only): keep |= {r, *r.children_recursive}
    if not keep:
        sys.exit(f"--only {a.only}: 該当なし")
    for o in bpy.data.objects:
        o.hide_render = o not in keep
for o in bpy.data.objects:
    if o.type in ("CAMERA", "LIGHT"):
        o.hide_render = True
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
pts = []
for o in bpy.data.objects:
    if o.type in ("MESH", "CURVE") and not o.hide_render and not o.name.startswith("fx_"):
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        step = max(1, len(me.vertices) // 5000)
        pts += [e.matrix_world @ v.co for v in list(me.vertices)[::step]]
        e.to_mesh_clear()
lo = Vector(map(min, zip(*pts)))
hi = Vector(map(max, zip(*pts)))
mid = (lo + hi) / 2
print("BBOX", [round(v, 3) for v in lo], [round(v, 3) for v in hi])

import pc, studio
cam = studio.setup(sc, samples=a.samples, bg=(.86, .84, .82))
sc.render.resolution_x = sc.render.resolution_y = a.size


def shoot(az, el, path, lens=None):
    """lens 省略時は平行投影。機体全体がちょうど収まるように置く。"""
    R = max((p - mid).length for p in pts)
    studio.aim(cam, mid, az, el, R * 3)
    q = cam.rotation_quaternion.copy()
    loc = [q.inverted() @ (p - mid) for p in pts]
    cx = (max(p.x for p in loc) + min(p.x for p in loc)) / 2
    cy = (max(p.y for p in loc) + min(p.y for p in loc)) / 2
    if lens:
        cam.data.type = "PERSP"
        cam.data.lens = lens
        k = cam.data.sensor_width / 2 / lens * .92
        dist = max(p.z + max(abs(p.x - cx), abs(p.y - cy)) / k for p in loc)
        cam.location = mid + q @ Vector((cx, cy, dist))
    else:
        cam.data.type = "ORTHO"
        if a.turn: cam.data.ortho_scale = R * 2.05
        else:
            cam.data.ortho_scale = 1.08 * max(max(abs(p.x - cx), abs(p.y - cy)) for p in loc) * 2
            cam.location = mid + q @ Vector((cx, cy, R * 3))
    D = (mid - cam.location).length
    cam.data.clip_start, cam.data.clip_end = max(.05, D - R * 1.2), D + R * 1.2
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


if a.fit:
    import json
    from fitcam import place
    J = json.load(open(a.fit, encoding="utf8"))
    place(cam, J["camera"], J["size"])
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.filepath = str(out / "match.png")
    bpy.ops.render.render(write_still=True)
    # 材質 ID の絵(赤の値 = 番号)。原画の同じ画素の色と比べるため
    keep = {}
    names = sorted(m.name for m in bpy.data.materials if m.node_tree)
    for i, n in enumerate(names):
        t = bpy.data.materials[n].node_tree
        mo = next(x for x in t.nodes if x.type == "OUTPUT_MATERIAL")
        e = t.nodes.new("ShaderNodeEmission")
        e.inputs[0].default_value = ((i + 1) * 6 / 255, 0, 0, 1)
        keep[n] = (t, mo, mo.inputs[0].links[0].from_socket, e)
        t.links.new(e.outputs[0], mo.inputs[0])
    vt, fs, sm = sc.view_settings.view_transform, sc.render.filter_size, sc.eevee.taa_render_samples
    sc.view_settings.view_transform = "Raw"
    sc.render.filter_size = 0
    sc.eevee.taa_render_samples = 1
    sc.render.filepath = str(out / "match_id.png")
    bpy.ops.render.render(write_still=True)
    json.dump(names, open(out / "match_id.json", "w"))
    sc.view_settings.view_transform, sc.render.filter_size, sc.eevee.taa_render_samples = vt, fs, sm
    sc.render.film_transparent = False
    for t, mo, a_, e in keep.values():
        t.links.new(a_, mo.inputs[0])
        t.nodes.remove(e)
if a.turn:
    fr = out / "turn"
    fr.mkdir(exist_ok=True)
    for i in range(a.turn):
        shoot(360 * i / a.turn, 8, fr / f"{i:03}.png")
    subprocess.run([pc.tool("ffmpeg"), "-v", "error", "-y", "-framerate", str(max(4, a.turn / 6)), "-i", str(fr / "%03d.png"),
                    "-pix_fmt", "yuv420p", "-crf", "18", str(out / "turn.mp4")], check=True)
else:
    az, el, *f = map(float, a.cam.split(","))
    V = {"front": (0, 0), "side": (90, 0), "back": (180, 0), "right": (-90, 0), "top": (0, 90), "bottom": (0, -90)}
    for v in filter(None, a.views.split(",")):
        shoot(az, el, out / "hero.png", f[0] if f else 70) if v == "hero" else shoot(*V[v], out / f"{v}.png")
