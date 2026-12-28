"""fx.py — 発射・着地の演出と撮影台。広がり方は式で決め、煙と炎は体積(ボリューム)として描く。作る物の名前は fx_ で始める(採寸の対象外)。
  煙・砂ぼこり: 初速は空気抵抗で指数的に落ち、半径は渦の拡散で広がり、広がるほど薄くなる。古い所から雑音のしきい値で溶ける
  炎: 砲口の子にする(筒が反動で下がっても離れない)。芯ほど白く、縁ほど赤い"""
import math, os, tempfile
import bpy
import numpy as np
from mathutils import Matrix, Vector
from finish import G, lin, recipe
from motion import FPS, bake, show


def _cube():
    me = bpy.data.meshes.get("fx_cube")
    if not me:
        me = bpy.data.meshes.new("fx_cube")
        c = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        me.from_pydata(c, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    return me


@recipe
def volume(name, rgb, dens, scale=1.5, fire=0.0, inner=0.0):
    """球形にぼける体積の材質。物体の色 = (溶け具合 0〜1, 未使用, 未使用, 濃さの倍率)。fire>0 で自ら光る。
    inner = 粒の中で何度も跳ね返る光。EEVEE は 1 回の散乱しか計算せず煙が黒くなるので、濃さに比例した弱い発光で補う(厚い所の明るさが inner になる)。"""
    g = G(name)
    t = g.t
    t.nodes.remove(g.b)
    p = g.node("TexCoord", out=3)
    i = t.nodes.new("ShaderNodeObjectInfo")
    age = g.node("SeparateColor", i0=i.outputs["Color"])
    seed = g.f("MULTIPLY", i.outputs["Random"], 61.0)
    r = g.node("VectorMath", out=1, props=dict(operation="LENGTH"), i0=p)
    n = g.node("TexNoise", props=dict(noise_dimensions="4D"), Vector=p, W=g.f("ADD", seed, g.f("MULTIPLY", age, .9)), Scale=scale,
        Detail=5.0, Roughness=.62)
    q = g.f("SUBTRACT", g.f("ADD", g.ramp(r, .15, .98, 1, 0), g.f("MULTIPLY", g.f("SUBTRACT", n, .5), 1.7)),
        g.f("ADD", .28, g.f("MULTIPLY", age, .75)))
    body = g.f("MULTIPLY", g.ramp(q, 0, .34), g.ramp(r, .80, .99, 1, 0))
    D = g.f("MULTIPLY", g.f("MULTIPLY", body, i.outputs["Alpha"]), dens)
    v = t.nodes.new("ShaderNodeVolumePrincipled")
    g.put(v.inputs["Color"], (*rgb, 1))
    g.put(v.inputs["Density"], D)
    g.put(v.inputs["Anisotropy"], .25)
    if fire:
        g.put(v.inputs["Emission Color"], g.mix(g.ramp(q, .34, .85),
                g.mix(g.ramp(q, .02, .36), (.10, .010, .001), (.30, .085, .012)), (1, .60, .20)))
        g.put(v.inputs["Emission Strength"], g.f("MULTIPLY", g.f("MULTIPLY", body, i.outputs["Alpha"]), fire))
    elif inner:
        g.put(v.inputs["Emission Color"], (*rgb, 1))
        g.put(v.inputs["Emission Strength"], g.f("MULTIPLY", D, inner))
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    t.links.new(v.outputs[0], out.inputs["Volume"])
    return g.m


@recipe
def shiny(name, color, metallic=0.0, rough=.5, glow=(0, 0, 0), emit=0.0):
    """弾と薬きょうの材質。色は線形の値。"""
    return G(name).set(Base_Color=color, Metallic=metallic, Roughness=rough, Emission_Color=glow, Emission_Strength=emit)


def muzzle(J, joint, at, axis=(0, -1, 0), name="muzzle"):
    """砲口の目印(+Z が弾の向き)を関節に付ける。at, axis は関節の座標。"""
    m = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(m)
    J[joint].hold(m)
    m.location = at
    m.rotation_euler = Vector(axis).to_track_quat("Z", "Y").to_euler()
    return m


def glow(mat):
    """材質 mat の光る強さの欄(bake でキーを打つ)。"""
    return next(n for n in bpy.data.materials[mat].node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Emission Strength"]


def revolve(pr, n):
    """断面 [(軸方向, 半径)] を z 軸まわりに n 角で回した (頂点, 辺, 面)。"""
    t = [2 * math.pi * j / n for j in range(n)]
    return [(r * math.cos(a), r * math.sin(a), z) for z, r in pr for a in t], [], [(i * n + j, i * n + (j + 1) % n,
            (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(pr) - 1) for j in range(n)]


class Fx:
    """演出の置き場。last = 最後のコマ, wind = 風(世界の m/s)。煙が次の場面で機体に重なるときは、機体から離れる向きに吹かせる。"""
    def __init__(s, sc, last, seed=7, wind=(0, 0, 0)):
        s.sc, s.last, s.R, s.n, s.wind = sc, last, np.random.default_rng(seed), 0, np.asarray(wind, float)
        s.smoke_m, s.dust_m, s.fire_m = volume("fx_smoke", (.90, .87, .84), 7, 1.3, inner=.24), volume("fx_dust", (.86, .79, .72), 4.5, 1.5,
            inner=.42), volume("fx_fire", (.5, .3, .2), 1.5, 2.1, 26)

    def _obj(s, mat, parent=None):
        s.n += 1
        o = bpy.data.objects.new(f"fx_{s.n}", _cube())
        s.sc.collection.objects.link(o)
        o.parent = parent
        if not o.data.materials:
            o.data.materials.append(None)
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = mat
        return o

    def puff(s, mat, f0, p, v, r0, r1, life, dens=1.0, drag=4.0, rise=.25, floor=None):
        """1 粒。p=位置, v=初速 m/s, r0→r1 半径, life コマ数。"""
        life = int(life)
        f = f0 + np.linspace(0, life, 13) if life > 13 else np.arange(f0, f0 + life + 1)
        t = (f - f0) / FPS
        T = life / FPS
        r = r0 + (r1 - r0) * (1 - np.exp(-t / T * 3.2)) / (1 - math.exp(-3.2))
        x = np.asarray(p, float) + np.asarray(v, float) * ((1 - np.exp(-drag * t)) / drag)[:,
            None] + s.wind * (t - (1 - np.exp(-drag * t)) / drag)[:, None]
        x[:, 2] += rise * t  # 粒の速さは、空気抵抗で初速から風の速さへ近づく
        if floor is not None:
            x[:, 2] = np.maximum(x[:, 2], floor + r * .45)
        o = s._obj(mat)
        a = t / T
        bake(o, "location", f, x)
        bake(o, "scale", f, np.repeat(r[:, None], 3, 1))
        bake(o, "rotation_euler", f, s.R.uniform(0, 360, 3) + a[:, None] * s.R.uniform(-70, 70, 3))
        bake(o, "color", f, np.stack([a ** 1.3, 0 * a, 0 * a, dens * (r0 / r) ** 1.15 * np.minimum(1, (1 - a) * 3)], 1))
        show(o, [(f0, f0 + life)], s.last)
        return o

    def land(s, f, p, yaw, size=(.45, .66), n=12, power=1.0):
        """足の着地。足の外周から外へ低く吹き出す。p=足裏の中心。"""
        a = math.radians(yaw)
        for i in range(n):
            q = 2 * math.pi * (i + s.R.uniform(-.3, .3)) / n
            d = np.array((math.cos(q), math.sin(q)))
            e = d * size * .95
            w = lambda v: np.array((v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a), 0))
            k = s.R.uniform(.7, 1.3) * power
            s.puff(s.dust_m, f, w(e) + (*p[:2], .04), w(d) * 2.9 * k + (0, 0, .35 * k), .13, .46 * k, s.R.integers(22, 40),
                .95, 5.5, .06, 0)

    def steps(s, st, turn=True, **k):
        """計画 st(motion.Steps)の足が着くたびに、足元の土ぼこり(k は land と同じ)。turn=False は、向きの無い丸い足。"""
        for q, _, f, *_ in st.plan: s.land(f, st.center(q, f), st.foot(q, f)[1] if turn else 0, **k)

    def ground(s, f, c, r=1.2, n=34, power=1.0):
        """発射の圧力で、足元の砂ぼこりが輪になって広がる。"""
        for i in range(n):
            q = 2 * math.pi * (i + s.R.uniform(-.4, .4)) / n
            d = np.array((math.cos(q), math.sin(q), 0))
            k = s.R.uniform(.6, 1.3) * power
            s.puff(s.dust_m, f + s.R.integers(0, 3), d * r * s.R.uniform(.85, 1.1) + (*c[:2], .05), d * 7.5 * k + (0, 0, .5 * k), .22,
                .85 * k, s.R.integers(38, 70), .95, 4.2, .08, 0)

    def fire(s, f, muzzle, at, axis, bore=.1, smoke=1.0, light=1.0):
        """1 発。muzzle=砲口の関節(+Z が前), at, axis=発射の瞬間の砲口の位置と向き(世界)。smoke=煙の量(連射では .3 ほどに減らす), light=機体を照らす光の強さ。"""
        num = lambda n: max(1, round(n * smoke))
        at, axis = np.asarray(at, float), np.asarray(axis, float)
        u = np.cross(axis, (0, 0, 1))
        u /= max(np.linalg.norm(u), 1e-6)
        w = np.cross(axis, u)
        k = bore / .1
        for z, l, r, d in ((.34, .62, .25, 0), (.95, .62, .27, 1), (.10, .30, .34, 0)):  # 芯の炎, 先で燃え直す炎, 口元の玉
            o = s._obj(s.fire_m, muzzle)
            g = np.array((0, 1, 2, 3, 4)) + f + d
            m = np.array((.62, 1.0, 1.0, .85, .6))
            bake(o, "scale", g, np.stack([r * m, r * m, l * m], 1) * k)
            bake(o, "location", g, np.stack([0 * m, 0 * m, z * (.7 + .3 * np.arange(5) / 2)], 1) * k)
            o.rotation_euler = (0, 0, s.R.uniform(0, 6))
            bake(o, "color", g, np.stack([np.array((0, .10, .35, .68, .95)), 0 * m, 0 * m, np.array((1, 1, .7, .4, .15))], 1))
            show(o, [(f + d, f + d + 4)], s.last)
        for i in range(num(20)):  # 前へ噴き出す煙(遠くへ飛ぶ粒ほど遅れて広がる)
            v = axis * (1.5 + 10.5 * (i + s.R.uniform(0, 1)) / num(20)) + (u * s.R.normal(0, .8) + w * s.R.normal(0, .8))
            s.puff(s.smoke_m, f + 1 + i // 7, at + axis * s.R.uniform(.05, .3), v * k ** .5, .20 * k, s.R.uniform(.55, 1.0) * k,
                s.R.integers(44, 80), 1.0, 4.8, .42)
        for i in range(num(9)):  # 口元から横へ広がる輪
            q = 2 * math.pi * (i + s.R.uniform(-.3, .3)) / num(9)
            s.puff(s.smoke_m, f + 1, at, (u * math.cos(q) + w * math.sin(q)) * 4.2 * k ** .5 + axis * 1.2, .16 * k, .52 * k,
                s.R.integers(28, 48), .8, 5.5, .35)
        for i in range(num(8)):  # 撃ったあと、口から細く立ちのぼる
            s.puff(s.smoke_m, f + 7 + i * 3, at + axis * .02, axis * .8 + (s.R.normal(0, .1), s.R.normal(0, .1), .2), .09 * k, .32 * k,
                s.R.integers(30, 48), .6 * (1 - i / 11), 2.2, .55)
        L = bpy.data.lights.new("fx_light", "POINT")
        o = bpy.data.objects.new("fx_light", L)
        s.sc.collection.objects.link(o)
        o.parent = muzzle
        o.location = (0, 0, .5 * k)
        L.color = (1, .58, .24)
        L.shadow_soft_size = .25
        L.volume_factor = .12
        bake(L, "energy", [f - 1, f, f + 1, f + 2, f + 3, f + 5], np.array([0, 1500, 1900, 900, 300, 0]) * k * k * light)
        me = bpy.data.meshes.new("fx_shell")
        # 弾: 光の筋
        me.from_pydata(*revolve([(a * 1.3 * k, b * bore * .55) for a, b in ((0, 0), (.25, .55), (.6, 1), (.9, .7), (1, 0))], 12))
        m = bpy.data.materials.get("fx_hot") or shiny("fx_hot", (0, 0, 0), glow=(1, .36, .05), emit=1.5)
        me.materials.append(m)
        b = bpy.data.objects.new("fx_shell", me)
        s.sc.collection.objects.link(b)
        b.rotation_euler = Vector(axis).to_track_quat("Z", "Y").to_euler()
        b.visible_shadow = False
        g = np.arange(6)
        bake(b, "location", f + g, at + axis * (g * 3.4 * k)[:, None] - np.array((0, 0, .5 * 9.81 / FPS ** 2)) * (g ** 2)[:, None])
        show(b, [(f, f + 5)], s.last)

    def case(s, f, at, v, r=.02, l=.10, spin=720, e=.38, mu=.55, life=70):
        """薬きょう 1 個。at=飛び出す位置, v=初速 m/s。重力で落ち、床で跳ね(反発係数 e、横の速さは mu 倍)、転がって止まる。"""
        me = bpy.data.meshes.get("fx_case")
        if not me:
            pr = ((0, 0), (0, .92), (.05, 1.0), (.09, 1.0), (.11, .84), (.15, .84), (.17, .96), (.80, .92), (.90, .66), (1.0, .66),
                (1.0, .52), (.86, .50), (.80, .0))
            me = bpy.data.meshes.new("fx_case")
            me.from_pydata(*revolve([(a - .5, b) for a, b in pr], 20))
            me.materials.append(shiny("fx_brass", (.52, .33, .10), 1.0, .32))
        o = bpy.data.objects.new("fx_case", me)
        s.sc.collection.objects.link(o)
        n = 8
        dt = 1 / FPS / n
        x, v = np.array(at, float), np.array(v, float)
        ax = s.R.normal(size=3)
        ax /= np.linalg.norm(ax)
        q = Vector(s.R.normal(size=3)).to_track_quat("Z", "Y")
        w = math.radians(spin) * s.R.uniform(.7, 1.3)
        X, E, g, low = [], [], [], r * 1.02
        flat = Vector((*s.R.normal(size=2), 0)).to_track_quat("Z", "Y")
        rest = 0.0
        for i in range(life + 1):
            X.append(x.copy())
            m = q.slerp(flat, min(1.0, rest))
            E.append([math.degrees(k) for k in m.to_euler("XYZ")])
            g.append(f + i)
            for _ in range(n):
                v[2] -= 9.81 * dt
                x = x + v * dt
                q = (Vector(ax).to_track_quat("Z", "Y").to_matrix() @ Matrix.Rotation(w * dt, 3, "Z") @ Vector(ax).to_track_quat("Z",
                        "Y").to_matrix().transposed() @ q.to_matrix()).to_quaternion()
                if x[2] < low and v[2] < 0:
                    x[2] = low
                    v = v * (mu, mu, -e)
                    w *= .55
                    if abs(v[2]) < .25:
                        v[2] = 0
                        rest += .12
                        v[:2] *= .97
                        w *= .9
        o.scale = (r, r, l)
        bake(o, "location", g, np.array(X))
        bake(o, "rotation_euler", g, np.array(E))
        show(o, [(f, s.last)], s.last)
        return o


def floor(sc, bg, fade, dark=(58, 54, 52), lines=2.0, size=400):
    """つなぎ目のない白ホリの床。光が当たれば背景と同じ色、影と接地の近くだけ暗い。明るさの基準は、床だけを描いて測る。
    fade=(始, 終) = 目地を消していくコマ(最後の画は、原画と同じ無地)。"""
    me = bpy.data.meshes.new("fx_floor")
    me.from_pydata([(-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)], [], [(0, 1, 2, 3)])
    o = bpy.data.objects.new("fx_floor", me)
    sc.collection.objects.link(o)
    g = G("fx_floor")
    t = g.t
    t.nodes.remove(g.b)
    me.materials.append(g.m)
    out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL")
    lit = g.node("ShaderToRGB", Shader=g.node("BsdfDiffuse", Color=(.8, .8, .8, 1)))
    lum = g.node("RGBToBW", Color=lit)
    e = g.node("Emission", Color=lum, Strength=1.0)
    t.links.new(e, out.inputs[0])
    keep = {x: x.hide_render for x in bpy.data.objects if x is not o and x.type not in ("LIGHT", "CAMERA")}
    r, v = sc.render, sc.view_settings
    # 影の無い床の明るさを実測
    old = (r.resolution_x, r.resolution_y, r.image_settings.file_format, v.view_transform, sc.camera, r.use_motion_blur, r.use_compositing,
        sc.eevee.taa_render_samples)
    for x in keep:
        x.hide_render = True
    c = bpy.data.objects.new("fx_tmp", bpy.data.cameras.new("fx_tmp"))
    sc.collection.objects.link(c)
    c.location = (0, 0, 5)
    sc.camera = c
    r.resolution_x = r.resolution_y = 16
    r.image_settings.file_format = "OPEN_EXR"
    v.view_transform = "Raw"
    r.use_motion_blur = r.use_compositing = False
    sc.eevee.taa_render_samples = 4
    f = os.path.join(tempfile.gettempdir(), f"fx_floor_{os.getpid()}.exr")
    r.filepath = f
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(f)
    L = float(np.array(im.pixels[:]).reshape(-1, 4)[:, 0].mean())
    sc["floor"] = dict(dark=lin(dark), grid=lines, measured=L)
    bpy.data.images.remove(im)
    os.remove(f)
    bpy.data.objects.remove(c)
    r.resolution_x, r.resolution_y, r.image_settings.file_format, v.view_transform, sc.camera, r.use_motion_blur, r.use_compositing, sc.eevee.taa_render_samples = old
    for x, h in keep.items():
        x.hide_render = h
    p = t.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
    ax = [g.f("ABSOLUTE", g.f("SUBTRACT", g.f("FRACT", g.f("DIVIDE", g.node("SeparateXYZ", out=i, Vector=p), lines)), .5)) for i in (0, 1)]
    line = g.f("MAXIMUM", *(g.ramp(a, .5 - .013 / lines, .5 - .007 / lines) for a in ax))
    far = g.ramp(g.node("CameraData", out=2), 14, 45, 1, 0)
    amt = t.nodes.new("ShaderNodeValue").outputs[0]
    amt.default_value = .16
    ao = g.node("AmbientOcclusion", out=1, props=dict(samples=8), Distance=.55)
    s = g.f("MULTIPLY", g.f("POWER", g.ramp(g.f("DIVIDE", lum, L), .02, .97), .85), g.ramp(ao, .15, .95, .35, 1))
    col = g.mix(g.f("MULTIPLY", line, g.f("MULTIPLY", far, amt)), bg, [v * .25 for v in bg])
    t.links.new(g.mix(s, lin(dark), col), e.node.inputs[0])
    bake(amt, "default_value", [1, *fade], [.16, .16, 0])


def bloom(sc, strength=.55, size=.55, threshold=1.3):
    """強い光のにじみ。"""
    g = bpy.data.node_groups.new("fx_comp", "CompositorNodeTree")
    g.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    a = g.nodes.new("CompositorNodeRLayers")
    b = g.nodes.new("CompositorNodeGlare")
    o = g.nodes.new("NodeGroupOutput")
    for k, v in dict(Type="Bloom", Quality="High", Threshold=threshold, Strength=strength, Size=size).items():
        b.inputs[k].default_value = v
    g.links.new(a.outputs["Image"], b.inputs["Image"])
    g.links.new(b.outputs["Image"], o.inputs[0])
    sc.compositor_effects.new("にじみ").node_group = g
    sc.render.use_compositing = True
