"""gui.py — 保存した .blend を、実際に画面を開いた Blender で触ってみる検査。描画だけの検査では、開いた人に何が見えるかは分からない。ふだんは flow.py gui から呼ぶ。
  python tools/gui.py projects/<名>
模擬のマウスとキーで README の「IK で動かす」と「ボーンを直す」を最初から最後までやり、画面の写しを out/gui.jpg に並べる。調べること:
  炎・煙・薬きょうは、描画されるコマだけ画面に出るか
  IK   操作ボーンをクリックで選べるか / つかんで動かすと、足が付いてくるか / ▶ のあと、IK と FK を切り替えても姿勢が同じか
  骨   ▶ で骨と部品が重なるか / 骨をつかんで動かせて、反対側も鏡写しで動くか / もう一度 ▶ で、部品の位置と動きが(IK でも FK でも)元のまま戻るか / Ctrl+Z で ▶ を押す前に戻れるか
30 秒ほど Blender のウィンドウが開く(操作中の画面は奪わない)。.blend は上書きしない。設定・最近使ったファイル・「前回の状態を復元」には触れない(別のフォルダを使う)。"""
import os, pathlib, subprocess, sys, tempfile
try:
    import bpy
except ImportError:
    bpy = None  # 呼び出し側(ふつうの Python)
SHOTS = [("open", "開いたところ"), ("pull", "「動き調整」のタブで、足の操作ボーンをつかんで 12cm 上げたところ"),
    ("sync", "▶ を押したところ(IK の動きが FK にも写る)"), ("ready", "「ボーン調整」のタブで ▶ を押したところ"),
    ("edit", "骨の先を 12cm 動かしたところ"), ("done", "もう一度 ▶ を押したところ")]


# ---------------------------------------------------------------- Blender 側
def play(out):
    """画面の手順。yield した秒数だけ画面に任せてから、続きをする。"""
    from bpy_extras.view3d_utils import location_3d_to_region_2d as at2d
    from mathutils import Vector
    v = bpy.context.preferences.view
    v.language = "ja_JP"
    v.use_translate_interface = v.use_translate_tooltips = True
    win = lambda: bpy.context.window_manager.windows[0]
    area = lambda t: max((a for a in win().screen.areas if a.type == t), key=lambda a: a.width * a.height)
    mid = lambda a: (int(a.x + a.width / 2), int(a.y + a.height / 2))
    sc = bpy.context.scene
    rig = lambda: next(o for o in bpy.data.objects if o.type == "ARMATURE")
    arm = rig()
    FR = [int(sc.frame_start + (sc.frame_end - sc.frame_start) * k / 6) for k in range(7)]
    check = lambda name, ok, info="": print(("OK  " if ok else "NG  ") + name, info, flush=True)

    def shot(n):
        with bpy.context.temp_override(window=win(), screen=win().screen):
            bpy.ops.screen.screenshot(filepath=os.path.join(out, n + ".png"))

    def key(t, at, text="", **mod):
        w = win()
        w.event_simulate(type="MOUSEMOVE", value="NOTHING", x=at[0], y=at[1])
        yield .1
        w.event_simulate(type=t, value="PRESS", x=at[0], y=at[1], **({"unicode": text} if text else {}), **mod)
        yield .05
        w.event_simulate(type=t, value="RELEASE", x=at[0], y=at[1], **mod)
        yield .1

    def parts():
        R, now = {}, sc.frame_current
        for f in FR:
            sc.frame_set(f)
            for o in arm.children_recursive:
                if o.type == "MESH" and not o.name.startswith("fx_"):
                    m = o.matrix_world
                    R[o.name, f] = [m @ Vector(c) for c in o.bound_box]
        sc.frame_set(now)
        return R

    def flip(on):  # IK の 1 / 0
        for b in arm.pose.bones:
            if "IK" in b: b["IK"] = float(on)
        arm.update_tag()
        bpy.context.view_layer.update()

    gap = lambda A, B: max((max((a - b).length for a, b in zip(A[k], B[k])), *k) for k in A)
    yield 1.5
    shot("open")
    L = [o for o in bpy.data.objects if o.name.startswith("fx_") and o.type == "MESH" and o.name != "fx_floor"]
    bad, most = [], 0
    for f in sorted({*range(sc.frame_start, sc.frame_end + 1, 4), sc.frame_end}):
        sc.frame_set(f)
        on = [o for o in L if o.visible_get()]
        most = max(most, len(on))
        bad += [f"{o.name}(コマ {f})" for o in L if o.visible_get() == o.hide_render]
    sc.frame_set(sc.frame_start)
    check("炎・煙・薬きょうは、描画されるコマだけ画面に出る", not bad,
        f"{len(L)} 個、同時に出るのは最大 {most} 個" + (f"  違うもの {len(bad)}: {' '.join(bad[:4])}" if bad else ""))
    yield .2
    q = next((b for b in arm.pose.bones if b.name.startswith("foot_ik")), None) or next((b for b in arm.pose.bones if "IK" in b), None)
    if q:
        win().workspace = bpy.data.workspaces["動き調整"]
        yield 1.2
        code, view = area("TEXT_EDITOR"), area("VIEW_3D")
        t = code.spaces.active.text
        reg = next(r for r in view.regions if r.type == "WINDOW")
        W = arm.matrix_world @ q.matrix
        S = q.custom_shape.data
        X = [at2d(reg, view.spaces.active.region_3d, W @ ((S.vertices[e.vertices[0]].co + S.vertices[e.vertices[1]].co) / 2))
            for e in S.edges]
        c = sum(X, Vector((0, 0))) / len(X)
        tries = 0
        for p in sorted(X, key=lambda p: -(p - c).length)[:6]:  # 籠の外側の線から順に、選べるまでクリックする
            tries += 1
            at = int(reg.x + p.x), int(reg.y + p.y)
            yield from key("LEFTMOUSE", at)
            yield .25
            if (b := bpy.context.active_pose_bone) and b.name == q.name: break
        check("「動き調整」のタブに、スクリプトが開いてあり、操作ボーンをクリックで選べる",
            bool(t) and t.name == "IKとFKをそろえる.py" and bpy.context.mode == "POSE" and bool(b) and b.name == q.name,
            f"{t.name if t else '空'}  {bpy.context.mode}  {b.name if b else '何も選べない'}({tries} 回目のクリック)")
        n = next(c.name for c in arm.pose.bones if any(k.name == "IK の向き" and k.subtarget == q.name for k in c.constraints))
        z0 = arm.pose.bones[n].matrix.translation.copy()
        yield from key("LEFT_CTRL", mid(view))
        for k, u in (("G", "g"), ("Z", "z"), ("ZERO", "0"), ("PERIOD", "."), ("ONE", "1"), ("TWO", "2"), ("RET", "")):
            yield from key(k, mid(view), u)
        yield .4
        shot("pull")
        m = arm.pose.bones[n].matrix.translation
        far = (m - z0 - Vector((0, 0, .12))).length
        check("操作ボーンをつかんで動かすと、足が付いてくる", far < 1e-3, f"{q.name} を +120mm  {n} のずれ {far * 1000:.3f}mm")
        # 隠れている炎や煙は、位置が更新されない
        here = {o.name: o.matrix_world.copy() for o in arm.children_recursive if o.type == "MESH" and not o.name.startswith("fx_")}
        yield from key("P", mid(code), alt=True)
        yield .9
        shot("sync")
        yield from key("ESC", mid(code))
        yield .2
        still = max((o.matrix_world.translation - here[o.name].translation).length for o in arm.children_recursive if o.name in here)
        A = parts()
        flip(0)
        g, n, f = gap(A, parts())
        flip(1)
        check("▶ のあとは、IK と FK を切り替えても同じ姿勢", still < 2e-4 and g < 1e-3,
            f"▶ の前後のずれ {still * 1000:.3f}mm  切り替えたときのずれ 最大 {g * 1000:.3f}mm({n} コマ {f})")
    A = parts()
    win().workspace = bpy.data.workspaces["ボーン調整"]
    yield 1.2
    code, view = area("TEXT_EDITOR"), area("VIEW_3D")
    t = code.spaces.active.text
    check("「ボーン調整」のタブに、スクリプトが開いてある", bool(t) and t.name == "ボーンを直す.py", t.name if t else "空")
    yield from key("P", mid(code), alt=True)
    yield .7  # Alt+P = ▶
    shot("ready")
    E = arm.data.edit_bones
    far = max(((arm.pose.bones[b.name].head - b.head).length for b in E), default=9)
    hid = not q or not arm.data.collections["IK"].is_visible
    check("▶ で、骨と部品が重なって編集モードに入る(IK の操作ボーンは隠れる)", bpy.context.mode == "EDIT_ARMATURE" and far < 1e-5 and hid,
        f"{bpy.context.mode}  骨と、部品の付いている所のずれ 最大 {far * 1000:.3f}mm")
    yield from key("ESC", mid(code))
    yield .2
    # 触る骨。名前が違う機体(脚が何本もあるなど)では、隠れていない左の ひざ・足首
    N = [n for n in ("elbow_L", "wrist_L", "knee_L") if n in E][-2:]
    N = N or [b.name for b in E if b.name.endswith(("knee_L", "ankle_L")) and not b.hide
        and any(c.is_visible for c in b.collections)][-1:] or [E[0].name]
    side = {n: n[:-1] + "R" for n in N if n.endswith("_L") and n[:-1] + "R" in E}
    for b in E: b.select = b.select_head = b.select_tail = False
    for n in N:
        E[n].select_tail = True
        E.active = E[n]
    old = {n: E[n].tail.copy() for n in (*N, *side.values())}
    yield .2
    for k, u in (("G", "g"), ("X", "x"), ("ZERO", "0"), ("PERIOD", "."), ("ONE", "1"), ("TWO", "2"), ("RET", "")):
        yield from key(k, mid(view), u)
    yield .4
    shot("edit")
    E = arm.data.edit_bones
    X = arm.data.use_mirror_x
    far = max([0, *(((E[n].tail * Vector((-1, 1, 1)) if X else old[r]) - E[r].tail).length for n, r in side.items())])
    check("骨をつかんで動かすと、" + ("反対側も鏡写しの位置にそろう" if X
            else "その骨だけが動く(左右で違う骨格なので、鏡写しは切ってある)"),
        all((E[n].tail - old[n] - Vector((.12, 0, 0))).length < 1e-4 for n in N) and far < 1e-4,
        f"{' '.join(N)} の先を +120mm  反対側の、あるべき位置からのずれ {far * 1000:.3f}mm")
    yield from key("P", mid(code), alt=True)
    yield .7
    shot("done")
    yield from key("ESC", mid(code))
    yield .2
    flip(0)
    h, *_ = gap(A, parts())
    flip(1)
    g, n, f = gap(A, parts())
    check("もう一度 ▶ で、部品の位置と動きが元のまま戻る",
        bpy.context.mode == "OBJECT" and arm.data.pose_position == "POSE" and max(g, h) < 1e-3
        and (not q or arm.data.collections["IK"].is_visible),
        f"{len(FR)} コマ × {len(A) // len(FR)} 部品のずれ 最大 {g * 1000:.4f}mm({n} コマ {f})  FK に切り替えると {h * 1000:.4f}mm")
    yield .2
    yield from key("Z", mid(view), ctrl=True)
    yield .5
    arm = rig()
    check("Ctrl+Z で、▶ を押す前に戻る", bpy.context.mode == "EDIT_ARMATURE" and arm.data.pose_position == "REST"
        and all((arm.data.edit_bones[n].tail - old[n]).length > .1 for n in N), bpy.context.mode)
    print("おわり", flush=True)


def drive(G):
    def tick():
        import traceback
        try: return next(G)
        except StopIteration: pass
        except Exception:
            traceback.print_exc()
            sys.stderr.flush()
        bpy.ops.wm.quit_blender()
    bpy.context.preferences.view.show_splash = False
    bpy.app.timers.register(tick, first_interval=1.0)  # 起動画面は、画面が出る前に止めておく


# ---------------------------------------------------------------- 呼び出し側
def main(proj):
    import say
    import pc
    from bl import slot
    proj = pathlib.Path(proj).resolve()
    out = proj / "out"
    f = out / f"{proj.name}.blend"
    if not f.exists(): sys.exit(f"{f} がありません。先に python flow.py blend {proj.name}")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        with slot():
            p = subprocess.run([pc.blender(), "--factory-startup", "--enable-event-simulate", "--no-window-focus",
                    "--window-geometry", "60", "60",
                    "1720", "980", str(f), "-P", __file__, "--", d], env={**os.environ, "BLENDER_USER_RESOURCES": d, "TEMP": d, "TMP": d,
                    "TMPDIR": d}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8",
                errors="replace", timeout=180)
        L = p.stdout.splitlines()
        bad = sum(l.startswith("NG") for l in L)
        S = [f"{pathlib.Path(d) / n}.png={t}" for n, t in SHOTS if (pathlib.Path(d) / f"{n}.png").exists()]
        if "おわり" not in L:
            bad += 1
            print("NG  手順の途中で止まった\n" + "\n".join(L[-12:]))
        if S:
            subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("sheet.py")), str(out / "gui.jpg"), "--cols", "3", "--h",
                    "620", "--band", "38", *S], check=True, stdout=subprocess.DEVNULL)
    print("\n".join(l for l in L if l[:4] in ("OK  ", "NG  ")))
    print(f"見る: {out / 'gui.jpg'}\n不合格 {bad}")
    sys.exit(bad > 0)


if __name__ == "__main__":
    if bpy: drive(play(sys.argv[sys.argv.index("--") + 1]))
    elif len(sys.argv) == 2: main(sys.argv[1])
    else: sys.exit(__doc__)
