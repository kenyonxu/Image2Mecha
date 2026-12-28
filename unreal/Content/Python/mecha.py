"""mecha.py — Unreal の中で動く側。flow.py ue が、開いているエディタに build(名前, フォルダ) を実行させる。フォルダの中身は tools/scene.py が Blender から書き出した物。
作る物:
  /Game/Common/     材質のもと(M_塗装の種類)・画面の仕上げ(M_screen)・煙の雑音・動きで変わる値(State)。4 体で共通
  /Game/<名>/       機体(body = 本体, line = 輪郭線, body_Skeleton = 骨格, motion = 動き)・弾(things)・材質(mat/)・環境の光(sky)・煙の粒の表(puffs)
  /Game/<名>/<名>        レベル(機体・床・光)
  /Game/<名>/<名>_film   シーケンス(カメラ・動き・演出)
座標: Blender の (x, y, z) m → Unreal の (x, -y, z) × 100 cm。機体の前は +Y、機体の左は +X。
2 回目からは、前と変わった物だけを入れ替える。レベルとシーケンスを人が直していたら、それには触らない(作り直すのは fresh のときだけで、直した物は Saved/Backup へ写しておく)。"""
import hashlib, inspect, json, linecache, math, pathlib, re, shutil, time
import unreal as U

MEL, EAL, TOOLS = U.MaterialEditingLibrary, U.EditorAssetLibrary, U.AssetToolsHelpers.get_asset_tools()
PAD = 3  # 動きの後ろの余白(コマ)。tools/scene.py の PAD と同じ
SEEN = .89  # 影の無い床が空から受ける光は、計算の .89 倍になる(4 体で測った値。太陽の分は計算どおり)
ROOT = pathlib.Path(U.Paths.convert_relative_path_to_full(U.Paths.project_dir()))
# NOTE = 前に作った物の記録。変わっていない物を作り直さないためと、人が直した物を見分けるため(だから、レベルやシーケンスと一緒にリポジトリに入れる)
NOTE = ROOT / "made.json"
sub = U.get_editor_subsystem
lin = lambda c: [v / 255 / 12.92 if v / 255 <= .04045 else ((v / 255 + .055) / 1.055) ** 2.4 for v in c]
col = lambda c, a=1.0: U.LinearColor(*map(float, c[:3]), float(a))
pos = lambda p: U.Vector(p[0] * 100, -p[1] * 100, p[2] * 100)
way = lambda p: U.Vector(p[0], -p[1], p[2])


def put(o, **k):
    for a, v in k.items(): o.set_editor_property(a, v)
    return o


def note(key=None, value=None):
    J = json.loads(NOTE.read_text(encoding="utf8")) if NOTE.exists() else {}
    if key:
        J[key] = value
        NOTE.write_text(json.dumps(J, indent=1, sort_keys=True) + "\n", encoding="utf8", newline="\n")
    return J


def anew(key, value, *work):
    """work を順に実行して作り直し、できたら value を記録する。先に記録を消しておくので、途中で失敗しても、次は必ず作り直す(中途半端な物を「前と同じ」と間違えない)。"""
    note(key, None)
    [w() for w in work]
    note(key, value)


# ファイルの中身・値の並びの指紋
def digest(*what):
    return hashlib.sha1(b"".join(w.read_bytes() if isinstance(w, pathlib.Path) else json.dumps(w, sort_keys=True).encode()
            for w in what)).hexdigest()
# 作り方(この下の関数)を直したときも、作り直すため
def source(*f):
    linecache.checkcache()
    return [inspect.getsource(q) for q in f]
def disk(path, ext=".uasset"): return ROOT / "Content" / (path[6:] + ext)  # /Game/… のファイルの場所


def asset(path, cls, factory):
    if EAL.does_asset_exist(path): return U.load_asset(path)
    d, n = path.rsplit("/", 1)
    return TOOLS.create_asset(n, d, cls, factory)


def bring(src, path, **prop):
    """画像を読み込む。工場を名指しするのは、ふだんの読み込み(Interchange)だと、元の画像の絶対パスが資産に残るため。"""
    d, n = path.rsplit("/", 1)
    t = put(U.AssetImportTask(), filename=str(src), destination_path=d, destination_name=n, automated=True,
        replace_existing=True, save=False, factory=U.TextureFactory())
    TOOLS.import_asset_tasks([t])
    return put(U.load_asset(path), **prop)


def log(): return max((ROOT / "Saved/Logs").glob("*.log"), key=lambda f: f.stat().st_mtime)  # この起動の記録


def slip(at):
    """記録の at バイト目より後ろから、Mecha.ush の間違いのある行を探す(記録は少し遅れて書かれるので、1 秒まで待つ)。"""
    for _ in range(10):
        if L := re.findall(r"/Project/(Mecha\.ush:\d+):\d+: error: (.*)", log().read_bytes()[at:].decode("utf8", "replace")):
            return "Shaders/{} {}".format(*L[0])
        time.sleep(.1)


# ---- 材質のもと。式は Shaders/Mecha.ush にあり、ここでは入力と出力をつなぐだけ
class Graph:
    def __init__(s, name, **prop):
        s.m = asset(f"/Game/Common/{name}", U.Material, U.MaterialFactoryNew())
        s.n, s.at = 0, log().stat().st_size
        while MEL.get_num_material_expressions(s.m): MEL.delete_all_material_expressions(s.m)  # この命令は、1 回では 1 つおきにしか消さない
        put(s.m, **prop)

    def node(s, kind, x=-900, **prop):
        e = MEL.create_material_expression(s.m, getattr(U, "MaterialExpression" + kind), x, s.n * 130)
        s.n += 1
        return put(e, **prop)
    def num(s, name, v):
        return s.node("ScalarParameter", parameter_name=name, default_value=float(v))
    def vec(s, name, v=(0, 0, 0, 0)):
        return s.node("VectorParameter", parameter_name=name, default_value=U.LinearColor(*map(float, v)))
    def link(s, a, b, pin):
        a, k = a if isinstance(a, tuple) else (a, "")
        if not MEL.connect_material_expressions(a, k, b, pin):
            raise RuntimeError(f"{s.m.get_name()}: {a.get_name()}.{k} → {pin} をつなげません(出口 {MEL.get_material_expression_output_names(a)})")

    def code(s, text, width, outs=(), defines=(), **inputs):
        """Custom ノード。outs = 追加で出す値(どれも 1 個の数)。inputs の値はノードか、(ノード, 出口の名前)。"""
        T = U.CustomMaterialOutputType
        c = s.node("Custom", -450, code=text, output_type=getattr(T, f"CMOT_FLOAT{width}"), include_file_paths=["/Project/Mecha.ush"],
            inputs=[put(U.CustomInput(), input_name=k) for k in inputs],
            additional_outputs=[put(U.CustomOutput(), output_name=k, output_type=T.CMOT_FLOAT1) for k in outs],
            additional_defines=[put(U.CustomDefine(), define_name=k, define_value="1") for k in defines])
        for k, v in inputs.items(): s.link(v, c, k)
        return c

    def out(s, **k):
        """材質の出口へつなぐ。値はノード、(ノード, 出口の名前)、または数。"""
        e = s.node("MakeMaterialAttributes", -150)
        put(s.m, use_material_attributes=True)  # ClearCoat は、この束ねるノードを通さないと Python からつなげない
        for p, v in k.items():
            s.link(s.node("Constant", r=float(v)) if isinstance(v, (int, float)) else v, e, p)
        if not MEL.connect_material_property(e, "", U.MaterialProperty.MP_MATERIAL_ATTRIBUTES):
            raise RuntimeError(f"{s.m.get_name()}: 出口につなげません")

    def done(s, *use):
        for u in use: MEL.set_material_usage(s.m, getattr(U.MaterialUsage, "MATUSAGE_" + u))
        MEL.recompile_material(s.m)
        # 組み立てられない材質は、だまって灰色になるので、ここで止める
        if not MEL.get_statistics(s.m).num_pixel_shader_instructions:
            raise RuntimeError(f"材質 {s.m.get_name()} を組み立てられません。{slip(s.at) or 'つなぎ方に間違いがあります(くわしくは Saved/Logs の、いちばん新しい記録)'}")
        EAL.save_loaded_asset(s.m, False)
        return s.m


HEAD = "float3 P = float3(X, Z.x); float Foot = sqrt(length(ddx(W)) * length(ddy(W))) * .01; "  # 部品の座標と、1 画素に写る長さ(m)


def state():
    """動きの中で変わる値の置き場。シーケンスが動かす: Frame = コマ番号(煙が使う), Lines = 床の目地の濃さ, Shine = 光る材質の強さ(4 種類まで)。"""
    c = asset("/Game/Common/State", U.MaterialParameterCollection, U.MaterialParameterCollectionFactoryNew())
    if not c.get_editor_property("scalar_parameters"):
        put(c, scalar_parameters=[put(U.CollectionScalarParameter(), parameter_name=n, default_value=v)
                for n, v in (("Frame", 1.0), ("Lines", .16))], vector_parameters=[put(U.CollectionVectorParameter(), parameter_name="Shine",
                    default_value=U.LinearColor(0, 0, 0, 0))])
        EAL.save_loaded_asset(c, False)
    return c


def common(cloud):
    """材質のもとを作る。式もつなぎ方も前と同じなら、何もしない。"""
    key = digest(ROOT / "Shaders/Mecha.ush", pathlib.Path(cloud), HEAD, source(Graph, state, bring, common))
    if note().get("common") == key and EAL.does_asset_exist("/Game/Common/M_screen"): return
    note("common", None)
    U.SystemLibrary.execute_console_command(None, "RecompileShaders Changed")
    st = state()
    M = U.MaterialShadingModel
    coat = dict(shading_model=M.MSM_CLEAR_COAT)
    W = lambda g: g.node("WorldPosition", world_position_shader_offset=U.WorldPositionIncludedOffsets.WPT_CAMERA_RELATIVE_NO_OFFSETS)
    uv = lambda g, i: g.node("TextureCoordinate", coordinate_index=i)
    base = lambda g: dict(X=uv(g, 2), Z=uv(g, 3), D=uv(g, 1), W=W(g))
    shine = lambda g: dict(Emit=g.num("Emit", 0), Slot=g.vec("Slot"), SlotA=(g.vec("Slot"), "A"),
        Shine=g.node("CollectionParameter", collection=st, parameter_name="Shine"))
    GLOW = "(Emit * (1 - dot(Slot, 1) - SlotA) + dot(Shine, float4(Slot, SlotA)))"
    g = Graph("M_paint", **coat)
    c = g.code(HEAD + "return MechaPaint(P, D.x, Foot, Rgb, Chip, Wear, Rough, Roughness, Metallic);", 3, ("Roughness", "Metallic"),
        Rgb=g.vec("Rgb"), Chip=g.vec("Chip"), Wear=g.num("Wear", 1), Rough=g.num("Rough", .46), **base(g))
    g.out(BaseColor=c, Roughness=(c, "Roughness"), Metallic=(c, "Metallic"), ClearCoat=.18, ClearCoatRoughness=.28,
        AmbientOcclusion=253 / 255)
    g.done("SKELETAL_MESH")
    g = Graph("M_coat", **coat)
    c = g.code(HEAD + "return MechaCoat(P, Foot, Rgb, Rough, Roughness);", 3, ("Roughness",), Rgb=g.vec("Rgb"),
        Rough=g.num("Rough", .46), **base(g))
    g.out(BaseColor=c, Roughness=(c, "Roughness"), Metallic=0, ClearCoat=.18, ClearCoatRoughness=.28, AmbientOcclusion=249 / 255)
    g.done("SKELETAL_MESH")
    g = Graph("M_metal")
    c = g.code(HEAD + "return MechaMetal(P, St, D.x, Foot, Rgb, Rough, Turn, Roughness);", 3, ("Roughness",), Rgb=g.vec("Rgb"),
        Rough=g.num("Rough", .36), Turn=g.num("Turn", 1), St=uv(g, 0), **base(g))
    g.out(BaseColor=c, Roughness=(c, "Roughness"), Metallic=g.num("Metallic", .85), AmbientOcclusion=251 / 255)
    g.done("SKELETAL_MESH")
    g = Graph("M_flat", **coat)
    k = g.vec("Rgb")
    g.out(BaseColor=k, Roughness=g.num("Rough", .6), Metallic=g.num("Metallic", 0), Specular=g.num("Spec", .5), ClearCoat=g.num("Coat", 0),
        ClearCoatRoughness=.03, EmissiveColor=g.code(f"return Rgb * {GLOW};", 3, Rgb=k, **shine(g)))
    g.done("SKELETAL_MESH")
    g = Graph("M_glow", **coat)
    g.out(BaseColor=g.node("Constant3Vector", constant=U.LinearColor(.01, .02, .05, 1)), Roughness=.06, ClearCoat=1, ClearCoatRoughness=.03,
        EmissiveColor=g.code(f"return MechaGlow(St, Length, C0, C1, C2, C3, Count) * {GLOW};", 3, St=uv(g, 0), Length=g.num("Length", .1),
            Count=g.num("Count", 4), **{f"C{i}": g.vec(f"C{i}") for i in range(4)}, **shine(g)))
    g.done("SKELETAL_MESH")
    g = Graph("M_outline", shading_model=M.MSM_UNLIT)
    g.out(EmissiveColor=g.vec("Rgb"))
    g.done("SKELETAL_MESH")
    cloth = lambda g, text, **k: g.code("float Foot = sqrt(length(ddx(W)) * length(ddy(W))) * .01; " + text, 3, ("H",), St=uv(g, 0), W=W(g),
        Rgb=g.vec("Rgb"), Pitch=g.num("Pitch", .01), **k)
    bump = lambda g, c, s, d: g.code(f"return MechaBump(N, W, H, {s}, {d});", 3, N=g.node("VertexNormalWS"), W=W(g), H=(c, "H"))
    g = Graph("M_mesh_cloth", tangent_space_normal=False)
    c = cloth(g, "return lerp(Dark, Rgb, MechaMesh_cloth(St, Pitch, Foot, H));", Dark=g.vec("Dark"))
    g.out(BaseColor=c, Roughness=.72, Metallic=.15, Normal=bump(g, c, .9, .004))
    g.done("SKELETAL_MESH")
    g = Graph("M_woven", tangent_space_normal=False)
    c = cloth(g, "H = MechaWoven(St, Pitch, Twill, Foot); return lerp(Rgb * .45, Rgb, H);", Twill=g.num("Twill", 1))
    g.out(BaseColor=c, Roughness=.88, Normal=bump(g, c, .5, .0015))
    g.done("SKELETAL_MESH")
    g = Graph("M_shiny")
    g.out(BaseColor=g.vec("Rgb"), Roughness=g.num("Rough", .5), Metallic=g.num("Metallic", 0),
        EmissiveColor=g.code("return Rgb * Emit;", 3, Rgb=g.vec("Glow"), Emit=g.num("Emit", 0)))
    g.done("SKELETAL_MESH")
    g = Graph("M_floor")
    g.out(BaseColor=g.vec("Rgb", (.8, .8, .8, 1)), Roughness=1, Specular=0)
    g.done()
    # 画面の仕上げ
    t = bring(cloud, "/Game/Common/cloud_slices", srgb=False, mip_gen_settings=U.TextureMipGenSettings.TMGS_NO_MIPMAPS,
        compression_settings=U.TextureCompressionSettings.TC_GRAYSCALE)
    EAL.save_loaded_asset(t, False)
    v = asset("/Game/Common/cloud", U.VolumeTexture, U.VolumeTextureFactory())
    put(v, source2d_tile_size_x=128, source2d_tile_size_y=128, srgb=False, mip_gen_settings=U.TextureMipGenSettings.TMGS_NO_MIPMAPS,
        compression_settings=U.TextureCompressionSettings.TC_GRAYSCALE, address_mode=U.TextureAddress.TA_WRAP, source2d_texture=t)
    EAL.save_loaded_asset(v, False)
    g = Graph("M_screen", material_domain=U.MaterialDomain.MD_POST_PROCESS,
        blendable_location=U.BlendableLocation.BL_SCENE_COLOR_BEFORE_DOF)
    tex = lambda n, o, k: g.node("TextureObjectParameter", parameter_name=n, texture=o, sampler_type=k)
    world = lambda kind, **p: (lambda e: (g.link(g.node(kind, **p), e, ""), e)[1])(g.node("TruncateLWC"))
    mpc = lambda n: g.node("CollectionParameter", collection=st, parameter_name=n)
    K = U.MaterialSamplerType
    T = U.SceneTextureId
    # 中では使わないが、つないでおかないと、画面の値を読む用意がされない
    S = {f"S{i}": (g.node("SceneTexture", scene_texture_id=getattr(T, n)), "Color")
        for i, n in enumerate(("PPI_POST_PROCESS_INPUT0", "PPI_SCENE_DEPTH", "PPI_WORLD_NORMAL", "PPI_BASE_COLOR", "PPI_MATERIAL_AO"))}
    A = {f"{a}{i}": g.vec(f"{a}{i}") for a in "AB" for i in range(3)}
    E = {k + "w": (v, "A") for k, v in A.items() if k[0] == "A"}
    c = g.code("float4 A[3] = { float4(A0, A0w), float4(A1, A1w), float4(A2, A2w) }, B[3] = { float4(B0, 0), float4(B1, 0), float4(B2, 0) }; return MechaScreen(Parameters, Eye, Hit, Bg, Dark, float4(Grid, Lines, Light, 0), Frame, Slots, Puffs, Cloud, CloudSampler, ToSun, SunE, SkyL, float3x3(SkyX, SkyY, SkyZ), float4(Flash, FlashW), A, B);",
        3, (), ("MECHA_SCREEN",), Eye=world("CameraPositionWS"), Hit=world("WorldPosition"), Bg=g.vec("Bg"), Dark=g.vec("Dark"),
        Grid=g.num("Grid", 2), Light=g.num("Light", 1), Slots=g.num("Slots", 8), Lines=mpc("Lines"), Frame=mpc("Frame"),
        Puffs=tex("Puffs", t, K.SAMPLERTYPE_LINEAR_GRAYSCALE), Cloud=tex("Cloud", v, K.SAMPLERTYPE_LINEAR_GRAYSCALE), ToSun=g.vec("ToSun"),
        SunE=g.vec("SunE"), SkyL=g.vec("SkyL"), SkyX=g.vec("SkyX"), SkyY=g.vec("SkyY"), SkyZ=g.vec("SkyZ"), Flash=(q := g.vec("Flash")),
        FlashW=(q, "A"), **A, **E, **S)
    g.out(EmissiveColor=c)
    g.done()
    note("common", key)


# ---- 機体ごと
def paints(name, J):
    """材質。J["materials"] の数値を、同じ種類のもとに入れる。返り値 = {材質の名前: 材質}。数値が前と同じ物は触らない(触ると、機体を描く用意のやり直しになる)。"""
    base = f"/Game/{name}/mat"
    old, out, anim = note().get(base) or {}, {}, sorted(J["shine"])
    key = {n: digest(q, anim.index(n) if n in anim else -1, note()["common"]) for n, q in J["materials"].items()}
    keep = {n: k for n, k in key.items() if old.get(n) == k and EAL.does_asset_exist(f"{base}/{n}")}
    note(base, keep)
    for n, q in J["materials"].items():
        p, k = f"{base}/{n}", q["kind"]
        if n in keep:
            out[n] = U.load_asset(p)
            continue
        i = asset(p, U.MaterialInstanceConstant, U.MaterialInstanceConstantFactoryNew())
        MEL.set_material_instance_parent(i, U.load_asset(f"/Game/Common/M_{k}"))
        V, S = {}, {a.capitalize(): float(q[a]) for a in ("wear", "rough", "metallic", "turn", "emit", "spec", "coat", "length", "pitch",
                "twill") if a in q}
        if "rgb" in q: V["Rgb"] = lin(q["rgb"])
        if "chip" in q: V["Chip"] = lin(q["chip"])
        if "dark" in q: V["Dark"] = lin(q["dark"])
        if k == "shiny": V |= dict(Rgb=q["color"], Glow=q["glow"])
        if k == "glow":
            C = [lin(c) for c in q["colors"]]
            S["Count"] = len(C)
            V |= {f"C{j}": (C + [C[-1]] * 4)[j] for j in range(4)}
        if k in ("flat", "glow"):
            V["Slot"] = [float(n in anim and anim.index(n) == j) for j in range(4)]
        for a, v in V.items():
            MEL.set_material_instance_vector_parameter_value(i, a, U.LinearColor(*map(float, (*v, 1)[:4])))
        for a, v in S.items(): MEL.set_material_instance_scalar_parameter_value(i, a, float(v))
        MEL.update_material_instance(i)
        out[n] = i
    note(base, key)
    return out


def take(name, src, file, only=None):
    """glb を取り込む(形・骨格・動き)。only = 動きの資産を渡すと、それだけを入れ替える(形はそのまま。1 秒かからない)。弾と薬きょうは、コマの途中(シャッターの閉じている間)に現れたり消えたりするので、5 倍細かく取り込む。"""
    p = U.InterchangeGenericAssetsPipeline()
    get = p.get_editor_property
    put(p, use_source_name_for_asset=False, asset_type_sub_folders=False, scene_name_sub_folder=False,
        reimport_strategy=U.ReimportStrategyFlags.APPLY_PIPELINE_PROPERTIES)
    put(get("common_meshes_properties"), recompute_normals=False, recompute_tangents=False, use_mikk_t_space=False,
        use_full_precision_u_vs=True, remove_degenerates=False, keep_sections_separate=False)
    put(get("mesh_pipeline"), import_static_meshes=False, create_physics_asset=False, import_morph_targets=False,
        combine_skeletal_meshes_behavior=U.InterchangeCombineSkeletalMeshesBehavior.DO_NOT_COMBINE)
    put(get("animation_pipeline"), custom_bone_animation_sample_rate=120 if file == "things.glb" else 24,
        use30_hz_to_bake_bone_animation=False)
    put(get("material_pipeline"), import_materials=False)
    m = U.InterchangeManager.get_interchange_manager_scripted()
    q = put(U.ImportAssetParameters(), is_automated=True, replace_existing=True, override_pipelines=[U.SoftObjectPath(p.get_path_name())])
    f = str(src / file)
    if only: only.get_editor_property("asset_import_data").scripted_add_filename(f, 0, "")
    if not (m.reimport_asset(only, q) if only else m.import_asset(f"/Game/{name}", m.create_source_data(f), q)):
        raise RuntimeError(f"{file} を取り込めません")


def dress(path, mats):
    """メッシュの材質の口に、同じ名前の材質を入れる。"""
    o = U.load_asset(path)
    L = o.get_editor_property("materials")
    # 取り出した物は写しなので、入れ直す
    for i, m in enumerate(L):
        L[i] = put(m, material_interface=mats[str(m.get_editor_property("material_slot_name"))])
    put(o, materials=L)
    return o


def probe(name, J):
    """取り込んだ動きが、Blender の動きと重なるか。返り値 = 骨の位置のずれの最大(mm)。"""
    A, a, q, bad = U.AnimPoseExtensions, U.load_asset(f"/Game/{name}/motion"), U.AnimPoseEvaluationOptions(), 0.0
    for f, P in J["probe"].items():
        p = A.get_anim_pose_at_frame(a, int(f), q)
        bad = max(bad, *((A.get_bone_pose(p, b, U.AnimPoseSpaces.WORLD).translation - pos(w)).length() * 10 for b, w in zip(J["bones"], P)))
    return bad


def level(name, J, mats):
    """レベル: 機体・弾・床・太陽・環境の光・画面の仕上げ・カメラ・発射の光。"""
    L, act, path = sub(U.LevelEditorSubsystem), sub(U.EditorActorSubsystem), f"/Game/{name}/{name}"
    if EAL.does_asset_exist(path):
        L.load_level(path)
        act.destroy_actors([a for a in act.get_all_level_actors() if a.actor_has_tag("mecha")])
    else: L.new_level(path)
    def add(cls, label, at=(0, 0, 0), rot=None, folder="撮影台"):
        a = act.spawn_actor_from_class(cls, pos(at), rot or U.Rotator())
        a.set_actor_label(label)
        put(a, tags=["mecha"])
        a.set_folder_path(folder)
        return a
    out = {}
    for n in ("body", "line", *(["things"] if J["things"] else [])):
        a = add(U.SkeletalMeshActor, dict(body="機体", line="輪郭線", things="弾と薬きょう")[n], folder="機体" if n != "things" else "演出")
        c = a.skeletal_mesh_component
        c.set_skinned_asset_and_update(U.load_asset(f"/Game/{name}/{n}"))
        out[n] = a
        put(c, cast_shadow=n != "line", visible_in_ray_tracing=n == "body", affect_dynamic_indirect_lighting=n == "body",
            component_use_fixed_skel_bounds=False, bounds_scale=1.5 if n != "things" else 20.0,
            visibility_based_anim_tick_option=U.VisibilityBasedAnimTickOption.ALWAYS_TICK_POSE_AND_REFRESH_BONES)
    plane = U.load_asset("/Engine/BasicShapes/Plane")
    # 見える床は白く、機体を下から照らし返す床は、Blender の環境の光の下半分と同じ暗さにする
    for n, kind in (("床", "floor"), ("床(照り返し)", "bounce")):
        a = add(U.StaticMeshActor, n, (0, 0, 0 if kind == "floor" else -.05))
        c = a.static_mesh_component
        c.set_static_mesh(plane)
        a.set_actor_scale3d(U.Vector(800, 800, 1))
        see = kind == "floor"
        m = asset(f"/Game/{name}/mat/{kind}", U.MaterialInstanceConstant, U.MaterialInstanceConstantFactoryNew())
        MEL.set_material_instance_parent(m, U.load_asset("/Game/Common/M_floor"))
        MEL.set_material_instance_vector_parameter_value(m, "Rgb", col((.8,) * 3 if see else J["floor"]["bounce"]))
        MEL.update_material_instance(m)
        c.set_material(0, m)
        put(c, cast_shadow=False, visible_in_ray_tracing=not see, affect_dynamic_indirect_lighting=not see,
            affect_indirect_lighting_while_hidden=not see, visible=see)
    q = J["sun"]
    a = add(U.DirectionalLight, "太陽", (0, 0, 8), U.MathLibrary.make_rot_from_x(way(q["dir"])))
    c = a.get_component_by_class(U.DirectionalLightComponent)
    put(c, mobility=U.ComponentMobility.MOVABLE, intensity=q["energy"], light_source_angle=q["angle"], use_temperature=False)
    c.set_light_color(col(q["color"]), True)
    a = add(U.SkyLight, "環境の光", (0, 0, 6))
    c = a.get_component_by_class(U.SkyLightComponent)
    put(c, mobility=U.ComponentMobility.MOVABLE, source_type=U.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP,
        cubemap=U.load_asset(f"/Game/{name}/sky"), cubemap_resolution=512, lower_hemisphere_is_black=False, intensity=J["gain"])
    c.recapture_sky()
    a = add(U.PostProcessVolume, "画面の仕上げ", (0, 0, 4))
    s = a.settings
    m = asset(f"/Game/{name}/mat/screen", U.MaterialInstanceConstant, U.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(m, U.load_asset("/Game/Common/M_screen"))
    P = J["puffs"]
    V = dict(Bg=J["bg"], Dark=J["floor"]["dark"], ToSun=[-v for v in q["dir"]], SunE=[q["energy"] * v for v in q["color"]], SkyL=J["sky"],
        SkyX=J["lean"][0], SkyY=J["lean"][1], SkyZ=J["lean"][2],
        Flash=[v * J["lights"][0]["haze"] for v in J["lights"][0]["color"]] + [.714 * J["lights"][0]["radius"] ** 2] if J["lights"]
        else [0, 0, 0, 1]) | {f"A{i}": (*k["rgb"], k["dens"])
        for i, k in enumerate(P["kinds"])} | {f"B{i}": (k["scale"], k["fire"], k["inner"]) for i, k in enumerate(P["kinds"])}
    # Flash: 発射の光が煙を照らす強さ = 強さ × haze ÷ (距離² + .714 × 光の半径²)。Blender(EEVEE)で、薄い煙を点の光から .3〜2m に置いて測った式。biped の発射の 3 コマでも、陰を切った Blender の画と 1 割以内で合う
    for k, v in V.items():
        MEL.set_material_instance_vector_parameter_value(m, k, U.LinearColor(*map(float, (*v, 1)[:4])))
    for k, v in dict(Grid=J["floor"]["grid"], Light=J["floor"]["light"][0] + J["floor"]["light"][1] * J["gain"] * SEEN,
        Slots=P["slots"]).items():
        MEL.set_material_instance_scalar_parameter_value(m, k, float(v))
    if P["count"]:
        MEL.set_material_instance_texture_parameter_value(m, "Puffs", U.load_asset(f"/Game/{name}/puffs"))
    MEL.update_material_instance(m)
    X = dict(auto_exposure_method=U.AutoExposureMethod.AEM_MANUAL, auto_exposure_bias=0.0,
        auto_exposure_apply_physical_camera_exposure=False, tone_curve_amount=0.0, expand_gamut=0.0, blue_correction=0.0,
        vignette_intensity=0.0, film_grain_intensity=0.0, lens_flare_intensity=0.0, bloom_intensity=9.0, bloom_threshold=1.3,
        motion_blur_amount=.45, motion_blur_target_fps=24, motion_blur_max=15.0, ambient_occlusion_intensity=0.0,
        dynamic_global_illumination_method=U.DynamicGlobalIlluminationMethod.LUMEN, reflection_method=U.ReflectionMethod.LUMEN,
        lumen_final_gather_screen_traces=False, lumen_reflections_screen_traces=False,
        lumen_ray_lighting_mode=U.LumenRayLightingModeOverride.HIT_LIGHTING, lumen_max_trace_distance=2000.0)
    # bloom_intensity: まぶしい所のまわりのにじみ。Blender の Glare(Bloom .55)と、発射の光から 60〜280 画素の明るさの広がりがそろう値
    for k, v in X.items(): put(s, **{f"override_{k}": True, k: v})
    put(s, weighted_blendables=put(U.WeightedBlendables(), array=[put(U.WeightedBlendable(), weight=1.0, object=m)]))
    put(a, settings=s, unbound=True)
    out["cams"] = []
    for i, k in enumerate(J["shots"]):
        a = add(U.CineCameraActor, f"カメラ{i + 1}", folder="カメラ")
        c = a.get_cine_camera_component()
        put(c, filmback=put(U.CameraFilmbackSettings(), sensor_width=J["sensor"], sensor_height=J["sensor"] * 9 / 16),
            lens_settings=put(c.get_editor_property("lens_settings"), min_focal_length=1.0, max_focal_length=5000.0),
            focus_settings=put(c.get_editor_property("focus_settings"), focus_method=U.CameraFocusMethod.DISABLE),
            constrain_aspect_ratio=True)
        out["cams"].append(a)
    out["flash"] = []
    for i, k in enumerate(J["lights"]):
        a = add(U.PointLight, f"発射の光{i + 1}", folder="演出")
        c = a.point_light_component
        put(c, mobility=U.ComponentMobility.MOVABLE, intensity_units=U.LightUnits.CANDELAS, intensity=0.0, source_radius=k["radius"] * 100,
            attenuation_radius=3000.0)
        c.set_light_color(col(k["color"]), True)
        out["flash"].append(a)
    return out


def lamps(name, sun=1.0, sky=1.0):
    """太陽と環境光の強さを、一時的に変える(保存しない。省略すると元に戻る)。tools/uelight.py が、光を 1 つずつ描くのに使う。"""
    U.LevelSequenceEditorBlueprintLibrary.close_level_sequence()
    sub(U.LevelEditorSubsystem).load_level(f"/Game/{name}/{name}")
    if (sun, sky) == (1.0, 1.0): return
    for a in sub(U.EditorActorSubsystem).get_all_level_actors():
        if isinstance(a, U.DirectionalLight):
            c = a.get_component_by_class(U.DirectionalLightComponent)
            put(c, intensity=c.get_editor_property("intensity") * sun)
        if isinstance(a, U.SkyLight):
            put(a.get_component_by_class(U.SkyLightComponent), intensity=float(sky))


def film(name, J, A):
    """シーケンス: カメラの切り替え・機体の動き・煙のコマ番号・光る材質・発射の光。"""
    path = f"/Game/{name}/{name}_film"
    q = asset(path, U.LevelSequence, U.LevelSequenceFactoryNew())
    end = J["end"]
    F = U.FrameNumber
    LINEAR = U.MovieSceneKeyInterpolation.LINEAR
    for b in q.get_bindings(): b.remove()
    for t in q.get_tracks(): q.remove_track(t)
    # 何もしないと、作った人の Windows のユーザー名が書かれる。リポジトリに入れるファイルなので、仕組みの名前にする
    q.find_or_add_meta_data_by_class(U.MovieSceneMetaData).set_author("Image2Mecha")
    q.set_display_rate(U.FrameRate(J["fps"], 1))
    q.set_playback_start(1)
    q.set_playback_end(end + 1)
    q.set_view_range_start(0)
    q.set_view_range_end((end + 1) / J["fps"])
    q.set_work_range_start(0)
    q.set_work_range_end((end + 1) / J["fps"])
    def key(c, f, v):
        i = math.floor(f + 1e-6)
        c.add_key(F(i), float(v), max(0.0, f - i), U.MovieSceneTimeUnit.DISPLAY_RATE, LINEAR)
    # 動きと同じだけ、前後を長くする(ぶれを作るために、コマの少し先まで見るため)
    def section(t):
        s = t.add_section()
        s.set_range(0, end + PAD)
        return s
    def value(b, prop, keys):
        t = b.add_track(U.MovieSceneFloatTrack)
        t.set_property_name_and_path(prop, prop)
        c = section(t).get_all_channels()[0]
        [key(c, f, v) for f, v in keys]
    cut = q.add_track(U.MovieSceneCameraCutTrack)
    for s, a in zip(J["shots"], A["cams"]):
        b = q.add_possessable(a)
        C = section(b.add_track(U.MovieScene3DTransformTrack)).get_all_channels()
        last = None
        for f, *k, lens in s["keys"]:
            p, r = pos(k[:3]), U.MathLibrary.make_rot_from_xz(way(k[3:6]), way(k[6:9]))
            r = [r.roll, r.pitch, r.yaw]
            r = [v + 360 * round((u - v) / 360) for u, v in zip(last, r)] if last else r
            last = r
            for c, v in zip(C, (p.x, p.y, p.z, *r)): key(c, f, v)
        for c in C[6:9]: c.set_default(1.0)
        c = q.add_possessable(a.get_cine_camera_component())
        c.set_parent(b)
        value(c, "CurrentFocalLength", [(k[0], k[-1]) for k in s["keys"]])
        v = cut.add_section()
        v.set_range(s["first"] if s is not J["shots"][0] else 0, s["last"] + (1 if s is not J["shots"][-1] else PAD))
        v.set_camera_binding_id(q.get_binding_id(b))
    for n in ("body", "line", "things"):
        if n not in A: continue
        s = section(q.add_possessable(A[n]).add_track(U.MovieSceneSkeletalAnimationTrack))
        p = s.get_editor_property("params")
        put(p, animation=U.load_asset(f"/Game/{name}/{'things_motion' if n == 'things' else 'motion'}"))
        put(s, params=p)
    t = put(q.add_track(U.MovieSceneMaterialParameterCollectionTrack), mpc=U.load_asset("/Game/Common/State"))
    s = section(t)
    r = q.get_tick_resolution()
    T = lambda f: F(round(f * r.numerator / r.denominator / J["fps"]))
    s.add_scalar_parameter_key("Frame", T(0), 0.0, LINEAR)
    s.add_scalar_parameter_key("Frame", T(end + PAD), float(end + PAD), LINEAR)
    M = sorted(J["shine"])  # この命令だけは、時刻をコマでなく細かい刻みで渡す
    for i in range(end):
        if J["lines"] and (i in (0, end - 1) or J["lines"][i - 1:i + 2] != [J["lines"][i]] * 3):
            s.add_scalar_parameter_key("Lines", T(i + 1), J["lines"][i], LINEAR)
        v = [[J["shine"][m][j] for m in M] for j in (max(i - 1, 0), i, min(i + 1, end - 1))]
        if M and (i in (0, end - 1) or v[0] != v[1] or v[1] != v[2]):
            s.add_color_parameter_key("Shine", T(i + 1), U.LinearColor(*(v[1] + [0.0] * 4)[:4]), LINEAR)
    for k, a in zip(J["lights"], A["flash"]):
        K = k["keys"]
        b = q.add_possessable(a)
        C = section(b.add_track(U.MovieScene3DTransformTrack)).get_all_channels()
        [key(c, f, v) for f, x, y, z, _ in K for c, v in zip(C, (x * 100, -y * 100, z * 100))]
        c = q.add_possessable(a.point_light_component)
        c.set_parent(b)
        # 光り始めは、コマの途中(シャッターの閉じている間)に、一度に明るくする。なめらかにつなぐと、発射の 1 コマ前から光がにじむ
        value(c, "Intensity", [(K[0][0] - .51, 0), (K[0][0] - .5, K[0][-1] / (4 * math.pi)), *((f, w / (4 * math.pi)) for f, *_, w in K),
                (K[-1][0] + 1, 0)])
    return q


def build(name, folder, cloud, look=True, fresh=False):
    """機体 1 つ分を作る。2 回目からは、変わった物だけを入れ替える。look = 終わったらシーケンスを開いて再生する。fresh = レベルとシーケンスを、人が直していても作り直す(直した物は Saved/Backup へ写す)。"""
    t0 = time.time()
    src = pathlib.Path(folder)
    J = json.loads((src / "scene.json").read_text(encoding="utf8"))
    say = lambda s: print(f"  {time.time() - t0:5.1f}秒  {s}")
    G = f"/Game/{name}/"
    stage, reel = G + name, G + name + "_film"
    if sub(U.LevelSequenceEditorSubsystem):
        U.LevelSequenceEditorBlueprintLibrary.close_level_sequence()
    EAL.save_directory(G[:-1], True, True)
    common(cloud)
    mats = paints(name, J)  # 先に保存するのは、人が直してまだ保存していない物を、失わないため
    for f, k, prop in (("sky.hdr", G + "sky", dict(mip_gen_settings=U.TextureMipGenSettings.TMGS_NO_MIPMAPS)),
        ("puffs.exr", G + "puffs", dict(srgb=False, mip_gen_settings=U.TextureMipGenSettings.TMGS_NO_MIPMAPS,
                compression_settings=U.TextureCompressionSettings.TC_HDR_F32, filter=U.TextureFilter.TF_NEAREST, never_stream=True))):
        if (src / f).exists() and (note().get(k) != digest(src / f) or not EAL.does_asset_exist(k)):
            anew(k, digest(src / f), lambda: bring(src / f, k, **prop))
    say(f"材質 {len(mats)} 種類・環境の光・煙の表")
    for f, L, bones, move in ((f"{name}.glb", ("body", "line"), J["bones"], "motion"),
        ("things.glb", ("things",), J["things"], "things_motion")):
        if f not in J["seal"]: continue
        k, (shape, motion) = G + f, J["seal"][f]
        old = [q for q in (G + n for n in (move, *L, L[0] + "_Skeleton")) if EAL.does_asset_exist(q)]
        # 骨の名前や親子が変わったら、骨格から作り直す(前の骨格に重ねると、合わなくなる)。骨格は最後に消す(先に消すと、骨格を失った動きの資産を消す所で止まる)
        if old and note().get(k + "#") != bones:
            sub(U.LevelEditorSubsystem).load_level("/Engine/Maps/Entry")
            [EAL.delete_asset(q) for q in old]
            old = []
            fresh = True
        if note().get(k) != shape or len(old) < len(L) + 2:
            anew(k, shape, lambda: take(name, src, f), lambda: [dress(G + n, mats) for n in L], lambda: note(k + "#", bones),
                lambda: note(k + "@", None))
            say(f"{f} の形")
        if note().get(k + "@") != motion:
            anew(k + "@", motion, lambda: take(name, src, f, U.load_asset(G + move)))
            say(f"{f} の動き")
    bad = probe(name, J)
    say(f"骨の位置を Blender と比べた: ずれは最大 {bad:.2f}mm")
    if bad > 1: raise RuntimeError("取り込んだ動きが、Blender とずれています")
    hand = [p for p in (disk(stage, ".umap"), disk(reel)) if p.exists() and note().get(str(p.name)) != digest(p)]
    key = digest({a: b for a, b in J.items() if a not in ("seal", "probe", "materials", "faces")}, source(level, film))
    lost = not (EAL.does_asset_exist(stage) and EAL.does_asset_exist(reel))
    if hand and not fresh and not lost:
        print(f"  {' と '.join(p.name for p in hand)} は手で直してあるので、そのまま使います(形・材質・動きだけ新しくしました)" + ("。カメラ・光・演出の元の値が変わっています。取り込むには --fresh を付けてください"
                if note().get(stage + "#") != key else ""))
    elif fresh or lost or note().get(stage + "#") != key:
        if hand:
            d = ROOT / "Saved/Backup" / time.strftime(f"{name}_%Y%m%d_%H%M%S")
            d.mkdir(parents=True)
            [shutil.copy2(p, d) for p in (disk(stage, ".umap"), disk(reel)) if p.exists()]
            print(f"  手で直したレベルとシーケンスを {d} に写しました(エディタを閉じて Content/{name}/ へ戻せば、元どおりになります)")
        anew(stage + "#", key, lambda: film(name, J, level(name, J, mats)), lambda: sub(U.LevelEditorSubsystem).save_current_level(),
            lambda: EAL.save_directory(G[:-1], True, True))
        [note(p.name, digest(p)) for p in (disk(stage, ".umap"), disk(reel))]
        say("レベルとシーケンス")
    EAL.save_directory(G[:-1], True, True)
    say("保存")
    if look: show(name)


def show(name, play=True):
    """シーケンスを開き、画面をカメラに合わせて再生する。"""
    L, S = sub(U.LevelEditorSubsystem), U.LevelSequenceEditorBlueprintLibrary
    path = f"/Game/{name}/{name}"
    # 窓が手前に無いと、UE は 3D の画面を描き直さない(最初の 1 枚のまま止まる)。この起動の間だけ、それを切る(設定ファイルには書かれない)
    U.find_object(None, "/Script/UnrealEd.Default__EditorPerformanceSettings").set_editor_property("bThrottleCPUWhenNotForeground", False)
    if U.EditorLevelLibrary.get_editor_world().get_path_name().split(".")[0] != path:
        L.load_level(path)
    S.open_level_sequence(U.load_asset(path + "_film"))
    S.set_lock_camera_cut_to_viewport(True)
    S.set_loop_mode(U.SequencerLoopMode.SLM_LOOP)
    L.editor_set_game_view(True)
    S.set_current_time(1)
    if play: S.play()


# ---- 動画のコマの書き出し(Movie Render Queue)
RUN = []  # 書き出し中の物(どこかで持っていないと、途中で片付けられてしまう)


def render(name, out, parts=None, size=(1920, 1080), spatial=1, temporal=8, warm=24):
    """コマを out/0001.png … に書く。parts = [(始, 終), …](省略すると全部)。1 コマにつき spatial × temporal 回描いて平均する(temporal は、シャッターが開いている間の動きも分けて描く)。すぐ戻るので、終わりは busy() で見る。
    場面の最初のコマから描くときは、1 コマ余分に、前の場面の最後から描く。描く範囲に入らない場面のカメラは、書き出しの間も切られないので、最初のコマの前半に混ざってしまう。"""
    q = U.MoviePipelineQueue()
    f = U.load_asset(f"/Game/{name}/{name}_film")
    cuts = {c.get_start_frame() for t in f.find_tracks_by_type(U.MovieSceneCameraCutTrack) for c in t.get_sections()}
    for a, b in parts or [(f.get_playback_start(), f.get_playback_end() - 1)]:
        j = put(q.allocate_new_job(U.MoviePipelineExecutorJob), job_name=f"{name} {a}-{b}",
            sequence=U.SoftObjectPath(f"/Game/{name}/{name}_film.{name}_film"), map=U.SoftObjectPath(f"/Game/{name}/{name}.{name}"))
        c = j.get_configuration()
        s = c.find_or_add_setting_by_class
        s(U.MoviePipelineDeferredPassBase)
        s(U.MoviePipelineImageSequenceOutput_PNG)
        put(s(U.MoviePipelineOutputSetting), output_directory=put(U.DirectoryPath(), path=str(out)), file_name_format="{frame_number}",
            output_resolution=U.IntPoint(*size), zero_pad_frame_numbers=4, override_existing_output=True, use_custom_playback_range=True,
            custom_start_frame=a - (a in cuts), custom_end_frame=b + 1)
        put(s(U.MoviePipelineAntiAliasingSetting), spatial_sample_count=spatial, temporal_sample_count=temporal,
            override_anti_aliasing=True, anti_aliasing_method=U.AntiAliasingMethod.AAM_TSR, render_warm_up_frames=True,
            engine_warm_up_count=warm, render_warm_up_count=warm, use_camera_cut_for_warm_up=False)
        # シャッターは、Blender と同じように、コマの時刻の前後に半分ずつ開く
        put(s(U.MoviePipelineCameraSetting), shutter_timing=U.MoviePipelineShutterTiming.FRAME_CENTER)
    e = U.MoviePipelinePIEExecutor()
    RUN[:] = [q, e]
    e.execute(q)


def busy(): return bool(RUN) and RUN[1].is_rendering()
