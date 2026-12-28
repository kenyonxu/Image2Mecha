"""studio.py — 撮影環境。自動車のスタジオ撮影にならい、大きな面光源と明るさの勾配を映り込ませて面の張りを見せる。"""
import math, sys
import bpy
from mathutils import Vector
from angle import toward
from finish import G, lin


# 環境の光。高さ z(向きの上下 -1〜1)で変わる地の明るさと、天井の大きな面光源 3 つ(向き, 境目の始まりと終わり(向きの内積), 明るさ)
GROUND = [((-.15, .12), (120, 112, 106), (176, 174, 176)), ((.15, 1), None, (222, 224, 230))]
SOFT = [((-.75, -.9, 1.0), .80, .90, (3.6, 3.45, 3.25)), ((1.2, .5, .7), .90, .95, (1.9, 2.0, 2.2)),
    ((.3, 1.2, .5), .93, .97, (2.2, 2.2, 2.3))]
AMBIENT = .62  # 環境の光の強さ


def sky(d, strength=1.0):
    """向き d(…, 3)から届く環境の光(RGB)。world のノードと同じ式を numpy で計算する。ほかの描画エンジンに渡す全方位の絵を作るため。"""
    import numpy as np
    d = np.asarray(d, float)
    ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)[..., None]
    mix = lambda t, a, b: a + (np.asarray(b) - a) * t
    z = d[..., 2]
    (r0, a, b), (r1, _, c) = GROUND
    e = mix(ramp(z, *r1), mix(ramp(z, *r0), np.array(lin(a)), lin(b)), lin(c))
    for v, lo, hi, col in SOFT: e = mix(ramp(d @ (np.array(v) / np.linalg.norm(v)), lo, hi), e, col)
    return e * strength * AMBIENT


def world(sc, bg=(.86, .84, .82), strength=1.0):
    """カメラから直接見える背景は単色。映り込みと環境光は、天井の大きな面光源と暗い床の勾配。"""
    w = bpy.data.worlds.new("studio")
    t = w.node_tree
    t.nodes.clear()
    g = G.__new__(G)
    g.t = t
    d = g.node("TexCoord", out=0)
    z = g.node("SeparateXYZ", out=2, Vector=d)
    (r0, a, b), (r1, _, c) = GROUND
    e = g.mix(g.ramp(z, *r1), g.mix(g.ramp(z, *r0), lin(a), lin(b)), lin(c))
    def soft(v, lo, hi):
        n = math.sqrt(sum(i * i for i in v))
        return g.ramp(g.node("VectorMath", out=1, props=dict(operation="DOT_PRODUCT"), i0=d, i1=tuple(i / n for i in v)), lo, hi)
    for v, lo, hi, col in SOFT: e = g.mix(soft(v, lo, hi), e, col)
    a = g.node("Background", Color=e, Strength=strength * AMBIENT)
    b = g.node("Background", Color=(*bg, 1), Strength=1.0)
    m = g.node("MixShader", i0=g.node("LightPath", out=0), i1=a, i2=b)
    o = t.nodes.new("ShaderNodeOutputWorld")
    t.links.new(m, o.inputs[0])
    w.probe_resolution = "1024"
    sc.world = w
    return w


def sun(sc, name, az, el, energy, color=(1, 1, 1), soft=3):
    """方位 az(0=正面, 正で機体の左)、高さ el から照らす太陽光。"""
    o = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
    o.data.energy = energy
    o.data.color = color
    o.data.angle = math.radians(soft)
    o.rotation_euler = Vector(toward(az, el)).to_track_quat("Z", "Y").to_euler()
    sc.collection.objects.link(o)
    return o


def aim(cam, at, az, el, D=30):
    """カメラを、点 at から方位 az・高さ el の向きへ D m 離して、at へ向ける。返り値 = at からカメラへの向き。"""
    d = Vector(toward(az, el))
    cam.rotation_quaternion = d.to_track_quat("Z", "Y")
    cam.location = Vector(at) + d * D
    return d


def light():
    """光の強さ。rig.py に LIGHT = dict(key=(方位, 高さ, 太陽の強さ), fill=環境光の倍率, ue=Unreal でさらに掛ける倍率) があれば使う(値は、key と fill は tools/relight.py が、ue は tools/uelight.py が原画から解く)。"""
    return dict(key=(-28, 52, 3.1), fill=1.0, ue=1.5) | getattr(sys.modules.get("rig"), "LIGHT", {})


def setup(sc, samples=24, bg=(.86, .84, .82), key=None, ray=False, fill=None):
    q = light()
    key, fill = key or q["key"], q["fill"] if fill is None else fill
    sc.render.engine = "BLENDER_EEVEE"
    ev = sc.eevee
    ev.taa_render_samples = samples
    ev.use_raytracing = ray
    ev.use_shadows = True
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    world(sc, bg, fill)
    sun(sc, "key", *key, color=(1, .965, .92), soft=2.5)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"
    cam.data.clip_end = 1000
    return cam
