"""film.py — anim.py の共通部分: 引数、関節へのキー打ち、カメラの切り替え、コマの書き出し。"""
import argparse, math, pathlib, sys, time
import bpy
import numpy as np
from mathutils import Matrix, Vector
import bones, fx, ik, rebone, studio
from angle import axes
from motion import FPS, bake, ramp


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true", help="一覧用の小さいコマ")
    p.add_argument("--frames", help="1-110 のように範囲で")
    p.add_argument("--list", help="1,20,33 のように 1 枚ずつ")
    p.add_argument("--part", help="0/3 = 全体を 3 つに分けた 1 つ目(並列に描くため)")
    p.add_argument("--save", help=".blend を保存")
    p.add_argument("--scene", help="Unreal などの描画エンジンに渡すファイルを、このフォルダに書く(tools/scene.py)")
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--out")
    p.add_argument("--side", action="store_true", help="真横から追う(歩き方の検査用)")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    a.W, a.H = (512, 288) if a.preview else map(int, a.size.split("x"))
    return a


def start(build, plan, bg):
    """機体を組んで計画した動きを付け、背景の色 bg(0〜255)の舞台とカメラを置く。→ (引数, 場面, カメラ, 関節, 姿勢の列, 検査の数値)。引数の bg に、描画で使う背景の色が入る。"""
    a = options()
    J = build.build("fit")
    plan.B.weigh(J)
    P, chk = plan.frames()
    sc, a.bg = bpy.context.scene, fx.lin(bg)
    cam = studio.setup(sc, 12 if a.preview else a.samples, a.bg)
    keys(J, P, plan.F)
    return a, sc, cam, J, P, chk


def keys(J, P, F):
    """計画した姿勢 P を、ボーンのキーとして打つ(アクションは骨格に 1 つ)。動かないボーンはキー 1 個。位置を動かさないボーンの位置と、1 つの軸でしか曲がらないボーンのほかの軸には、鍵をかける。連動する関節(rig.py の LINK)は、キーではなく制約で動かす。最後に、手足へ IK(引いて動かす操作ボーン)を付ける。rig.py の IK で、付け方を変えられる(項目は ik.find)。"""
    rig = sys.modules.get("rig")
    auto = bones.link(J, getattr(rig, "LINK", {}))
    for n, j in J.items():
        if n in auto: continue
        b, e, V = j.bone, None, []
        for q in P if n in P[0] else ():
            e, d = j.channels(q[n], e)
            V.append((*e, *d))
        V = np.array(V or [(*np.degrees(b.rotation_euler), *b.location)])
        still = lambda X, tol: np.ptp(X, axis=0).max() < tol
        put = lambda path, X, tol: bake(b, path, *((F[:1], X[:1]) if still(X, tol) else (F, X)))
        put("rotation_euler", V[:, :3], 1e-3)
        hinge = bool(np.ptp(V[:, 0]) > .05 and np.abs(V[:, 1:3]).max() < .01)
        b.lock_rotation = (False, hinge, hinge)
        if np.abs(V[:, 3:]).max() > 1e-6:
            put("location", V[:, 3:], 1e-6)
            b.lock_location = (False,) * 3
        else: b.location = (0, 0, 0)  # 原画の姿勢で組んだときの、位置のずれを残さない
    r = j.rig
    r.animation_data.action.name = r.name.replace("_rig", "") + "_motion"
    ik.fit(r, getattr(rig, "IK", {}))


def cuts(cam, shots, a, shake=None, follow=None):
    """shots=[(始, 終, f→(方位°, 仰角°, 距離 m, 写る高さ m, 注視点[, ロール°]))]。切り替わりは、前の場面の +.4 コマと次の場面の -.4 コマの間で起こす。被写体ぶれが拾う幅(前後 .225 コマ)より外で、Blender がキーを 1 つにまとめる間隔(.01 コマ)より広い。
    shake(f)→(横, 縦) m。follow(f)→注視点(--side のとき使う)。"""
    F, X, Q, N, C, last = [], [], [], [], [], None
    if a.side and follow:
        shots, shake = [(shots[0][0], shots[-1][1], lambda f: (90, 2, 40, 4.9, follow(f)))], None
    bpy.context.scene["shots"] = [n for u, v, _ in shots for n in (u, v)]  # 場面の区切り(scene.py が読む)
    for u, v, fn in shots:
        for f in [u - .4, *range(u, v + 1), v + .4]:
            az, el, D, h, at, *ro = fn(f)
            R = axes((az, el, ro[0] if ro else 0))
            j = np.array(shake(f)) if shake else np.zeros(2)
            X.append(np.asarray(at, float) + R.T @ np.array((*j, D)))
            q = Matrix(R.T.tolist()).to_quaternion()
            q = -q if last and last.dot(q) < 0 else q
            last = q
            Q.append(q)
            N.append(cam.data.sensor_width * D * a.H / a.W / h)
            C.append((max(.05, D - 14), D + 60))
            F.append(f)
    cam.data.type = "PERSP"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.rotation_mode = "QUATERNION"
    bake(cam, "location", F, X)
    bake(cam, "rotation_quaternion", F, Q)
    bake(cam.data, "lens", F, N)
    bake(cam.data, "clip_start", F, [c[0] for c in C])
    bake(cam.data, "clip_end", F, [c[1] for c in C])


def chase(F, chk):
    """体に付いていく点: (コマ, x, y, z) → 重心の真下の床から x, y, z(m)の所。chk = 計画の検査の数値(plan.frames)。"""
    return lambda f, x, y, z: np.array([np.interp(f, F, chk["com"][:, i]) for i in range(2)] + [0.0]) + (x, y, z)


def home(rig, span, begin, wide=1.06):
    """最後の場面: begin(方位, 仰角, 距離, 写る高さ, 注視点。cuts と同じ)から、span の間のコマで、原画のカメラへ動く。位置と向きは原画と同じで、切り取りだけ wide 倍広い。
    距離は逆数で補間する(望遠へ引いても機体の大きさが急に変わらない)。begin は、コマの関数でもよい。"""
    q, S = rig.FIT["camera"], rig.IMAGE[1]
    last = q[0], q[1], max(q[6], .004), S / q[3] * wide, np.array((0, 0, 2.0)) - axes(q).T @ np.array((q[4], q[5], 0)), q[2]
    def shot(f):
        az, el, D, h, at = begin(f) if callable(begin) else begin
        t = ramp(f, *span)
        az, el, D, h, at, roll = (x + (y - x) * t for x, y in zip((az, el, 1 / D, h, np.array(at, float), 0), last))
        return az, el, 1 / D, h, at, roll
    return shot


def shake(last, *hits):
    """衝撃での画面の揺れ(cuts の shake)。hits = (強さ m, 消える速さ コマ, [コマ, …])。last コマ目から後は揺らさない。約 7Hz と 8Hz で揺らす(24 コマ/秒で表せるのは 12Hz までで、それに近いと揺れではなくちらつきに見える)。"""
    return lambda f: np.array((math.sin(f * 1.8), math.cos(f * 2.1 + 1))) * sum(k * sum(math.exp(-(f - t) / d) for t in T if f >= t)
        for k, d, T in hits) * (f < last)


def desk(arm):
    """骨格を触るための画面を 2 つ作る。
      ボーン調整(もとは Scripting)  左上 = ボーンを直すスクリプト, 左中 = 左側面, 左下 = 再生バー, 中央 = 正面。どちらの 3D 画面にも、直立の機体がちょうど入る
      動き調整(もとは Animation)    左 = IK と FK をそろえるスクリプト, 中央 = 最初のコマの機体, 下 = キーの一覧。このタブを開くと、骨格は自動でポーズモードになる
    画面なしの Blender では、領域の種類を変えることだけができる(画面の複製は Blender ごと落ち、領域の結合は中途半端に終わる)。"""
    win = bpy.context.window_manager.windows[0]
    vl = bpy.context.view_layer
    EY = np.eye(3)

    def box(mode):  # 機体のいちばん外の点
        arm.data.pose_position = mode
        vl.update()
        X = np.array([o.matrix_world @ Vector(c) for o in arm.children_recursive if o.name.endswith("_geo") for c in o.bound_box])
        arm.data.pose_position = "POSE"
        vl.update()
        return X

    def turn(s, old, new):
        r = next(r for r in s.areas if r.type == old)
        with bpy.context.temp_override(window=win, screen=s, area=r): r.ui_type = new
        return r

    def code(r, name, src):
        t = bpy.data.texts.new(name)
        t.write(pathlib.Path(src.__file__).read_text(encoding="utf8"))
        t.cursor_set(0)
        r.show_menus = False
        v = r.spaces.active
        v.text = t
        v.show_word_wrap = True
        v.show_line_numbers = False  # 欄が狭いので、メニューを畳まないと ▶ が隠れる

    def look(r, X, R, free=0):
        """3D 画面 r に、点 X がちょうど入るようにする。R = 画面の右・上・手前の向き(行), free = 右の欄(骨の数値など)が隠す幅 px。"""
        v = r.spaces.active
        k = v.region_3d
        q = X @ np.array(R).T
        lo, hi = q.min(0), q.max(0)
        # size = 1px に写る m(1.2 は余白)。平行投影で、長いほうの辺に写る長さ = 距離 × 2 × 36 / 焦点距離
        size = max((hi - lo)[1] / r.height, (hi - lo)[0] / (r.width - free)) * 1.2
        k.view_perspective = "ORTHO"
        k.view_rotation = Matrix(np.array(R).T.tolist()).to_quaternion()
        k.view_location = ((lo + hi) / 2 + EY[0] * size * free / 2) @ np.array(R)
        k.view_distance = size * max(r.width, r.height) / (2 * 36 / v.lens)
        v.show_region_ui = v.show_region_tool_header = bool(free)
        v.overlay.show_extras = v.overlay.show_cursor = v.overlay.show_object_origins = False
        return k

    ws = bpy.data.workspaces["Scripting"]
    ws.name = "ボーン調整"
    s = ws.screens[0]
    X = box("REST")
    left = next(r for r in s.areas if r.type == "VIEW_3D")
    front = turn(s, "TEXT_EDITOR", "VIEW_3D")
    turn(s, "INFO", "TIMELINE")
    with bpy.context.temp_override(window=win, screen=s, area=left): left.ui_type = "TEXT_EDITOR"
    code(left, "ボーンを直す.py", rebone)
    look(front, X, axes((0, 0, 0)), 290).is_orthographic_side_view = True
    look(turn(s, "CONSOLE", "VIEW_3D"), X, axes((90, 0, 0))).is_orthographic_side_view = True
    ws = bpy.data.workspaces["Animation"]
    ws.name = "動き調整"
    s = ws.screens[0]
    left, mid = sorted((r for r in s.areas if r.type == "VIEW_3D"), key=lambda r: r.x)
    with bpy.context.temp_override(window=win, screen=s, area=left): left.ui_type = "TEXT_EDITOR"
    code(left, "IKとFKをそろえる.py", ik)
    look(mid, box("POSE"), axes((35, 12, 0)), 290)


def tidy(sc):
    """保存する .blend を、開いた人が触りやすい形にする: 物を 機体・演出・撮影台 の 3 つの入れ物に分け、最初に開く 3D 画面を、動画と同じカメラ・同じ光で見せ、「ボーン調整」と「動き調整」の画面を足す。"""
    root = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bpy.context.view_layer.objects.active = root
    root.select_set(True)
    body = {root.name, *(o.name for o in root.children_recursive if not o.name.startswith("fx_"))}
    C = {n: bpy.data.collections.new(n) for n in ("機体", "演出", "撮影台")}
    for c in C.values(): sc.collection.children.link(c)
    for o in list(sc.collection.objects):
        C["機体" if o.name in body else "撮影台" if o == sc.camera or o.name in ("key", "fx_floor") else "演出"].objects.link(o)
        sc.collection.objects.unlink(o)
    sc.frame_set(1)
    desk(root)
    for s in bpy.data.screens:
        for v in (r.spaces.active for r in s.areas if r.type == "VIEW_3D"):
            v.clip_end = 1000
            v.overlay.show_relationship_lines = False
            # RENDERED で保存しても、Blender は開くときに SOLID へ戻す
            if s.name == "Layout":
                v.region_3d.view_perspective = "CAMERA"
                v.shading.type = "MATERIAL"
                v.shading.use_scene_lights = v.shading.use_scene_world = True


def blank(sc):
    """保存する .blend に、この PC のフォルダの名前(利用者名が入る)を残さない。短く書き直しただけでは後ろに前の字が残るので、いちど長い字で埋める。"""
    P = [(v.params, "directory", b"//", b"-") for s in bpy.data.screens for r in s.areas for v in r.spaces
        if v.type == "FILE_BROWSER" and v.params]
    for o, k, new, x in [*P, (sc.render, "filepath", "//render/", "-")]:
        setattr(o, k, x * 1000)
        setattr(o, k, new)
    for f in [*bpy.data.fonts]: bpy.data.fonts.remove(f)  # 文字はもう面にしてあるので、使い終わった物


def shoot(a, sc, end, out, preview):
    """描画の設定をして、頼まれたコマを書き出す。preview = 一覧にするコマの番号。"""
    r, ev = sc.render, sc.eevee
    r.resolution_x, r.resolution_y, r.fps = a.W, a.H, FPS
    sc.frame_start, sc.frame_end = 1, end
    r.use_motion_blur = not a.preview
    r.motion_blur_shutter = .45
    ev.volumetric_tile_size = "8" if a.preview else "4"
    ev.volumetric_samples = 48 if a.preview else 96
    ev.use_volumetric_shadows = True
    ev.volumetric_shadow_samples = 8
    if a.save:
        tidy(sc)
        blank(sc)
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(pathlib.Path(a.save).resolve()), check_existing=False)
    if a.scene:
        import scene
        scene.write(a.scene, pathlib.Path(out).parents[1].name, end, FPS, a.bg)
    out = pathlib.Path(a.out).resolve() if a.out else pathlib.Path(out) / ("preview" if a.preview else "frames")
    out.mkdir(parents=True, exist_ok=True)
    u, v = map(int, a.frames.split("-")) if a.frames else (1, 0)
    L = [int(x) for x in a.list.split(",")] if a.list else list(range(u,
            v + 1)) if a.frames else list(preview) if a.preview else list(range(1, end + 1)) if a.part else []
    if a.part:
        i, n = map(int, a.part.split("/"))
        L = L[len(L) * i // n:len(L) * (i + 1) // n]
        if i == 0 and not a.preview: print("場面の最初のコマ", *list(sc["shots"])[::2])  # flow.py が読んで、動画の検査に渡す
    for f in L:
        t = time.time()
        sc.frame_set(f)
        r.filepath = str(out / f"{f:04}.png")
        bpy.ops.render.render(write_still=True)
        print(f"コマ {f}  {time.time() - t:.1f}秒")
