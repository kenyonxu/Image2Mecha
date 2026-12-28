"""finish.py — 塗装・金属・布の材質。色むらや傷も、形から計算した値(角からの距離・すき間の深さ・工程座標)で決める。
@recipe を付けた関数は、種類と数値を材質に書き残す(m["recipe"])。Unreal など、ほかの描画エンジンで同じ材質を組むときに読む(tools/scene.py)。式を変えたら、unreal/Shaders/Mecha.ush の同じ名前の式も直す。"""
import functools, inspect, json
import bpy


def recipe(fn):
    """材質を作る関数に付ける。種類(関数の名前)と、渡した数値を、作った材質に残す。"""
    g = inspect.signature(fn)

    @functools.wraps(fn)
    def w(*a, **k):
        b = g.bind(*a, **k)
        b.apply_defaults()
        m = fn(*a, **k)
        m["recipe"] = json.dumps(dict(kind=fn.__name__, **b.arguments))
        return m
    return w


def lin(c):
    return [(v / 255 / 12.92 if v / 255 <= .04045 else ((v / 255 + .055) / 1.055) ** 2.4) for v in c]


class G:
    """シェーダーノードを式のように書くための薄い包み。"""
    def __init__(s, name):
        s.m = bpy.data.materials.new(name)
        s.t = s.m.node_tree
        s.b = s.t.nodes["Principled BSDF"]
    def node(s, kind, out=0, props=None, **inp):
        n = s.t.nodes.new("ShaderNode" + kind)
        for k, v in (props or {}).items():
            setattr(n, k, v)
        for k, v in inp.items():
            s.put(n.inputs[int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")], v)
        return n.outputs[out]
    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        elif isinstance(v, (tuple, list)) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1)
        else:
            sock.default_value = v
    def f(s, op, a, b=0.0, c=0.0):
        return s.node("Math", props=dict(operation=op), i0=a, i1=b, i2=c)
    def ramp(s, x, a, b, c=0.0, d=1.0):
        """x が a→b のとき c→d。範囲外は止める。"""
        return s.node("MapRange", Value=x, From_Min=a, From_Max=b, To_Min=c, To_Max=d)
    def mix(s, t, a, b, mode="MIX"):
        n = s.t.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = mode
        s.put(n.inputs[0], t)
        s.put(n.inputs[6], a)
        s.put(n.inputs[7], b)
        return n.outputs[2]
    def lerp(s, t, a, b):
        """数値どうしの補間(mix は色用)。"""
        return s.f("ADD", s.f("MULTIPLY", s.f("SUBTRACT", 1.0, t), a), s.f("MULTIPLY", t, b))
    def worn(s, rgb, dust, scale, lo, k):
        """塗装の下地: 広い色むら(dust = ゆるやかなノイズ)と、細かな砂の跡(scale = 細かさ, lo = 出始めるノイズの値, k = 濃さ)。"""
        b = lin(rgb)
        col = s.mix(1.0, b, s.node("CombineColor", i0=s.ramp(dust, .3, .7, .93, 1.04), i1=s.ramp(dust, .3, .7, .93, 1.03),
                i2=s.ramp(dust, .3, .7, .92, 1.03)), "MULTIPLY")
        return s.mix(s.f("MULTIPLY", s.ramp(s.noise(scale, 2), lo, .74), k), col, [v * .45 for v in b])
    def attr(s, name, out="Fac"):
        n = s.t.nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs[out]
    def noise(s, scale, detail=4, vec=None):
        return s.node("TexNoise", Vector=vec if vec is not None else s.node("TexCoord", out=3), Scale=scale, Detail=detail)
    def set(s, **k):
        for a, v in k.items():
            s.put(s.b.inputs[a.replace("_", " ")], v)
        return s.m


@recipe
def paint(name, rgb, chip=(58, 44, 36), wear=1.0, rough=.46):
    """塗装。角の近くほどはげ、すき間ほど汚れ、角の稜線はこすれて少し明るい。"""
    g = G(name)
    d = g.attr("dist")
    n1, n2, n3 = g.noise(5.5, 5), g.noise(46, 3), g.noise(1.7, 3)
    col = g.worn(rgb, n3, 140, .70, .22)
    edge = g.ramp(d, .0025, .0085, 1, 0)
    col = g.mix(g.f("MULTIPLY", edge, .34), col, [min(1, v * 1.35 + .03) for v in lin(rgb)])  # こすれた稜線
    ao = g.node("AmbientOcclusion", out=1, props=dict(samples=6), Distance=.11)
    col = g.mix(g.ramp(ao, .30, .97, .80, 0), col, lin((44, 38, 36)))  # すき間の汚れ
    w = g.f("MULTIPLY", g.ramp(n1, .58, .82), g.f("ADD", .0015, g.f("MULTIPLY", n2, .0062 * wear)))
    mask = g.f("MULTIPLY", g.f("LESS_THAN", d, w), g.f("GREATER_THAN", n2, .50))
    col = g.mix(mask, col, lin(chip))
    return g.set(Base_Color=col, Roughness=g.lerp(mask, g.ramp(n1, .3, .7, rough - .05, rough + .07), .62),
        Metallic=g.f("MULTIPLY", mask, .4), Coat_Weight=.18, Coat_Roughness=.28)


@recipe
def metal(name, rgb, rough=.36, metallic=.85, turn=True):
    """金属。旋盤の挽き目は工程座標(断面に沿った距離)だけで変わる細い縞にする。"""
    g = G(name)
    st = g.attr("st", "Vector")
    base = lin(rgb)
    sep = g.node("SeparateXYZ", out=1, Vector=st)
    n = g.noise(4, 4)
    line = g.noise(1.0, 2, g.node("CombineXYZ", X=0.0, Y=g.f("MULTIPLY", sep, 420.0), Z=0.0)) if turn else g.noise(60, 3)
    ao = g.node("AmbientOcclusion", out=1, props=dict(samples=6), Distance=.12)
    col = g.mix(g.ramp(n, .3, .75, 0, .45), base, [v * .62 for v in base])
    col = g.mix(g.ramp(line, .35, .7, 0, .16), col, [v * 1.5 for v in base])
    col = g.mix(g.ramp(ao, .25, .95, .82, 0), col, lin((26, 23, 23)))
    edge = g.ramp(g.attr("dist"), .001, .006, .45, 0)
    col = g.mix(edge, col, [min(1, v * 1.9 + .02) for v in base])
    return g.set(Base_Color=col, Metallic=metallic, Roughness=g.f("ADD", g.ramp(line, .3, .7, rough - .06, rough + .08),
            g.ramp(n, .3, .7, -.04, .08)))


@recipe
def flat(name, rgb, rough=.6, metallic=0.0, emit=0.0, spec=.5, coat=0.0):
    g = G(name)
    c = lin(rgb)
    g.set(Base_Color=c, Roughness=rough, Metallic=metallic, Specular_IOR_Level=spec, Coat_Weight=coat)
    return g.set(Emission_Color=c, Emission_Strength=emit) if emit else g.m


@recipe
def glow(name, colors, length, emit=1.0):
    """光るレンズ。縁(旋盤の断面の書き始め)から中心までの道のり length(m)に沿って colors を並べる。縁ほど暗く、奥で光って見える。"""
    g = G(name)
    x = g.f("DIVIDE", g.node("SeparateXYZ", out=1, Vector=g.attr("st", "Vector")), length)
    col = lin(colors[0])
    k = len(colors) - 1
    for i, c in enumerate(colors[1:]):
        col = g.mix(g.ramp(x, i / k, (i + 1) / k), col, lin(c))
    return g.set(Base_Color=(.01, .02, .05), Roughness=.06, Coat_Weight=1.0, Coat_Roughness=.03, Emission_Color=col, Emission_Strength=emit)


@recipe
def outline(name, rgb=(20, 17, 16)):
    """輪郭線の殻の材質。手前を向いた面は描かない。"""
    m = bpy.data.materials.new(name)
    t = m.node_tree
    t.nodes.clear()
    e = t.nodes.new("ShaderNodeEmission")
    e.inputs[0].default_value = (*lin(rgb), 1)
    o = t.nodes.new("ShaderNodeOutputMaterial")
    t.links.new(e.outputs[0], o.inputs[0])
    m.use_backface_culling = True
    m.use_backface_culling_shadow = True
    return m


@recipe
def mesh_cloth(name, rgb, pitch=.017, dark=(9, 9, 10)):
    """編み目の布(スピーカーネットやダブルラッセル)。六角の穴が pitch 間隔。目の大きさは m で決める。"""
    g = G(name)
    v = g.node("VectorMath", props=dict(operation="SCALE"), Vector=g.attr("st", "Vector"), Scale=1 / pitch)
    vo = g.node("TexVoronoi", props=dict(voronoi_dimensions="2D", feature="DISTANCE_TO_EDGE"), Vector=v, Scale=1.0, Randomness=.28)
    thread = g.ramp(vo, .16, .23, 1, 0)
    bump = g.node("Bump", Strength=.9, Distance=.004, Height=g.ramp(vo, .02, .26, 1, 0))
    return g.set(Base_Color=g.mix(thread, lin(dark), lin(rgb)), Roughness=.72, Metallic=.15, Normal=bump)


@recipe
def woven(name, rgb, pitch=.0035, twill=True):
    """帆布。綾織り(2/2)は斜めの畝、平織りは市松。糸の太さ pitch(m)。"""
    g = G(name)
    sx = g.node("SeparateXYZ", out=0, Vector=g.attr("st", "Vector"))
    sy = g.node("SeparateXYZ", out=1, Vector=g.attr("st", "Vector"))
    u, w = g.f("DIVIDE", sx, pitch), g.f("DIVIDE", sy, pitch)
    over = g.f("LESS_THAN", g.f("FRACT", g.f("DIVIDE", g.f("ADD", g.f("FLOOR", u), g.f("FLOOR", w)), 4.0 if twill else 2.0)), .5)
    hu = g.f("SINE", g.f("MULTIPLY", g.f("FRACT", u), 3.14159))
    hw = g.f("SINE", g.f("MULTIPLY", g.f("FRACT", w), 3.14159))
    h = g.f("ADD", g.f("MULTIPLY", over, hu), g.f("MULTIPLY", g.f("SUBTRACT", 1.0, over), hw))
    c = lin(rgb)
    return g.set(Base_Color=g.mix(h, [v * .45 for v in c], c), Roughness=.88, Sheen_Weight=.25,
        Normal=g.node("Bump", Strength=.5, Distance=.0015, Height=h))


def library():
    """この作例の色。原画から採取した値(暗部でなく中間の明るさ)。"""
    return dict(line=outline("line"), cream=paint("cream", (196, 182, 169)), ash=paint("ash", (180, 174, 168)),
        slate=paint("slate", (97, 96, 96), chip=(96, 66, 48)), slate_d=paint("slate_d", (54, 52, 53), chip=(96, 72, 56)),
        slate_dk=paint("slate_dk", (76, 77, 80), chip=(104, 78, 60)), grey=paint("grey", (118, 112, 105), chip=(70, 58, 50)),
        sole=paint("sole", (104, 101, 98), chip=(60, 52, 46)), steel=metal("steel", (106, 97, 90)),
        steel_d=metal("steel_d", (86, 77, 71), .42), gun=metal("gun", (50, 48, 49), .45, .7),
                bronze=metal("bronze", (176, 132, 84), .4), gold=metal("gold", (172, 122, 66), .34, .8),
        ink=flat("ink", (16, 15, 16), .85, spec=.1), seam=flat("seam", (32, 31, 33), .85, spec=.1),
        core=flat("core", (26, 25, 27), .75, spec=.25), rubber=flat("rubber", (34, 33, 34), .62),
        orange=flat("orange", (205, 112, 26), .42, coat=.3), lamp=flat("lamp", (244, 132, 22), .3, emit=.55),
        amber=flat("amber", (196, 118, 40), .3, coat=.4),
                bolt=metal("bolt", (104, 98, 92), .4, turn=False), white=flat("white", (232, 230, 226), .5),
        lens=glow("lens", [(8, 20, 52), (20, 66, 150), (44, 130, 224), (120, 200, 255)], .078), net=mesh_cloth("net", (74, 71, 69)),
        canvas=woven("canvas", (64, 60, 54)), thread=flat("thread", (150, 140, 120), .8))
