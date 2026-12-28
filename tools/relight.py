"""光の強さを原画から解く。太陽光だけの絵 S と、環境光だけの絵 W を同じカメラで描き、原画 = 塗りの明るさ × (a S + b W) になる a, b と、材質ごとの明るさの倍率を最小二乗で出す(光は足し算なので、強さは後から掛けるだけでよい)。
  python tools/relight.py projects/<名前> <match の版>          → rig.py に書く LIGHT と、palette.py の色に掛ける倍率を表示
  --write を付けると、LIGHT を rig.py に書き込む。sun=.25 と書けば、太陽の強さをその倍率に決めて、環境光だけを解く(床の影の濃さとの折り合い)
  --keep を付けると、いまの光のままで、色に掛ける倍率だけを出す"""
import json, pathlib, subprocess, sys
H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H))
import say


def shoot(proj, out, size=627):
    """Blender 側。明るい所が飽和しないよう、露出を 1.5 段下げて描く。"""
    import assemble, bpy
    proj, out = pathlib.Path(proj), pathlib.Path(out)
    assemble.load(proj).build("fit")
    import studio
    from fitcam import place
    sc = bpy.context.scene
    cam = studio.setup(sc, samples=16)
    J = json.load(open(proj / "fit.json", encoding="utf8"))
    place(cam, J["camera"], J["size"])
    sc.render.resolution_x = sc.render.resolution_y = size
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "16"
    sc.view_settings.exposure = -1.5
    key = bpy.data.objects["key"]
    bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND" and n.inputs["Strength"].default_value != 1.0
        or n.type == "BACKGROUND" and n.inputs["Color"].is_linked)
    e, w = key.data.energy, bg.inputs["Strength"].default_value
    for n, a, b in (("S", 1, 0), ("W", 0, 1)):
        key.data.energy, bg.inputs["Strength"].default_value = e * a, w * b
        sc.render.filepath = str(out / f"light_{n}.png")
        bpy.ops.render.render(write_still=True)


def solve(proj, tag):
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ni
    from scipy.optimize import least_squares
    from fit import load
    from ver import need, ver
    proj = pathlib.Path(proj).resolve()
    out = proj / "out" / ver(tag)
    need(out / "match_id.png", f"match {proj.name} {out.name}")
    rig = load(proj)
    r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "relight.py"), "--bl", str(proj), str(out)], capture_output=True,
        text=True, encoding="utf8", errors="replace")
    if "Traceback" in r.stdout + r.stderr: sys.exit((r.stdout + r.stderr)[-2500:])
    lin = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    rd = lambda p: np.asarray(Image.open(p)).astype(float)
    S0 = rd(out / "light_S.png")
    n = S0.shape[0]
    sc = 65535 if S0.max() > 255 else 255
    S = lin(S0[..., :3] / sc).mean(2) * 2 ** 1.5
    W = lin(rd(out / "light_W.png")[..., :3] / sc).mean(2) * 2 ** 1.5
    art = lin(np.asarray(Image.open(rig.IMAGE[0]).convert("RGB").resize((n, n), Image.LANCZOS)).astype(float) / 255)
    ids = np.asarray(Image.open(out / "match_id.png").convert("RGBA").resize((n, n), Image.NEAREST)).astype(float)
    names = json.load(open(out / "match_id.json"))
    idx = np.round(ids[..., 0] / 6).astype(int)
    A = art.mean(2)
    sd = lambda X, w=7: np.sqrt(np.maximum(ni.uniform_filter(X * X, w) - ni.uniform_filter(X, w) ** 2, 0))
    # 両方の絵で明るさがなめらかな所(平らな面の中)だけを使う。縁や影の境目は、わずかな位置のずれで比が狂う
    flat = (sd(np.log(A + .003)) < .10) & (sd(np.log(S + W + .003)) < .10)
    big = [i for i in range(1, len(names) + 1) if (idx == i).sum() > 700
        and names[i - 1].split(".")[0] not in ("line", "ink", "seam", "lamp", "bolt", "white")]
    rows = []
    for k, i in enumerate(big):
        m = ni.binary_erosion((idx == i) & (ids[..., 3] > 127), iterations=2) & flat
        y, x = np.nonzero(m)
        s = slice(None, None, max(1, len(y) // 3000))
        rows.append(np.c_[np.full(len(y[s]), k), S[y[s], x[s]], W[y[s], x[s]], A[y[s], x[s]],
                np.full(len(y[s]), min(1, (len(y) / 6000) ** .5))])
    D = np.concatenate(rows)
    k = D[:, 0].astype(int)
    f = lambda v: D[:, 4] * (np.log(np.maximum(np.exp(v[2:][k]) * (np.exp(v[0]) * D[:, 1] + np.exp(v[1]) * D[:, 2]),
                1e-3)) - np.log(np.maximum(D[:, 3], 1e-3)))
    q = least_squares(lambda v: np.r_[f(v), v[2:] / .02, (v[0] + v[1]) * 0], np.zeros(2 + len(big)), loss="soft_l1", f_scale=.25)
    a, b = (1.0, 1.0) if "--keep" in sys.argv else np.exp(q.x[:2])

    # 太陽の強さを g 倍に決め打ちしたときの、環境光の倍率とずれ
    def fixed(g):
        h = least_squares(lambda v: np.r_[f(np.r_[np.log(g), v]), v[1:] / .02], np.zeros(1 + len(big)), loss="soft_l1", f_scale=.25)
        return float(np.exp(h.x[0])), np.median(np.abs(f(np.r_[np.log(g), h.x])))
    if sun := next((float(s[4:]) for s in sys.argv if s.startswith("sun=")), None):
        a, b = sun, fixed(sun)[0]
    L = rig.__dict__.get("LIGHT", dict(key=(-28, 52, 3.1), fill=1.0))
    before = np.median(np.abs(f(np.zeros(2 + len(big)))))
    after = np.median(np.abs(f(q.x)))
    print(f"明るさのずれ(対数の中央値) {before:.3f} → {after:.3f}")
    print(f"LIGHT = dict(key=({L['key'][0]}, {L['key'][1]}, {L['key'][2] * a:.2f}), fill={L['fill'] * b:.2f})        # 太陽 ×{a:.2f}  環境 ×{b:.2f}")
    if "--write" in sys.argv:
        from put import put
        print(put(proj / "rig.py", "LIGHT.key", (*L["key"][:2], round(L["key"][2] * float(a), 2))), put(proj / "rig.py", "LIGHT.fill",
            round(L["fill"] * float(b), 2)), sep="\n")
    for g in (.13, .25, .4, .6, .8, 1.0):  # 太陽の強さを決め打ちしたときの誤差。床の影の濃さとの折り合いで選ぶ
        print("  太陽 ×{:.2f}(強さ {:.2f}) のとき 環境 ×{:.2f}  ずれ {:.3f}".format(g, L["key"][2] * g, *fixed(g)))
    for j, i in enumerate(big):  # 光を直したあとに残る、材質ごとの色の差(線形の比 → 塗りの色に掛ける)
        t = idx == i
        m = ni.binary_erosion(t & (ids[..., 3] > 127), iterations=2)
        base = a * lin(rd(out / "light_S.png")[..., :3] / sc)[m] * 2 ** 1.5 + b * lin(rd(out / "light_W.png")[..., :3] / sc)[m] * 2 ** 1.5
        c = np.median(art[m] / np.maximum(base, 1e-3), 0)
        print(f"  {names[i - 1]:12} 塗りに掛ける倍率 (線形 RGB) {np.round(c, 2).tolist()}   {int(m.sum())}px{'(少ないので当てにしない)' if m.sum() < 1500 else ''}")


if __name__ == "__main__":
    if "--bl" in sys.argv: shoot(*sys.argv[sys.argv.index("--bl") + 1:][:2])
    else: solve(*sys.argv[1:3])
