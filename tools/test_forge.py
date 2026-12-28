"""forge.py の検査。 python tools/bl.py tools/test_forge.py [見本.blend]"""
import sys, pathlib, math
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import bpy, numpy as np
from forge import *
import finish
from proof import check, done, facing, opened
bpy.ops.wm.read_factory_settings(use_empty=True)
mats = finish.library()
oct_ = [(-.5, -.3, .05), (.5, -.3, .05), (.5, .1, .02), (.3, .1, .02), (.3, .4, .06), (-.5, .4, .1)]
th = np.linspace(math.pi, 0, 60)
# 肩当てのような、下に台形の切れ込みがある深絞りの殻
CUP = Cup(np.r_[[(-.25, -.25)], np.c_[.28 * np.cos(th), .05 + .13 * np.sin(th)], [(.25, -.25)]], lambda u, v: .2 - .5 * u * u - .8 * v * v,
    r=.010, draft=.08)
half = [(.13, .27, .03), (.33, .16, .03), (.40, -.05), (.33, -.14), (.145, -.11, .02), (.12, 0, .03)]
notched = half + [(-u, *q) for u, *q in half[::-1]]
cup = lambda: skin(notched, t=.034, c=.013, h=.025, lines=CUP.folds, edges=CUP.edges).warp(CUP)
# 斜めに 30°、次に 60° 折った板
bent = lambda: fold(fold(skin([(-.2, -.1), (.2, -.1), (.2, .1), (-.2, .1)], t=.022, c=.012, r=.003, h=.03), (.12, .02), (.69, .72), 30,
        .03), (.04, 0), (1, 0), 60, .03)
wide = [(-.3, -.2, .012, 1), (.3, -.2, .012, 1.8), (.3, .2, .012, 1), (-.3, .2, .012, .6)]  # 角ごとに面取りの幅が違う板
S = {"skin 幅の変わる面取り": lambda: skin(wide, t=.06, c=(.03, .04), r=.002, lines=[[(-.4, 0), (.4, .05)]]),
    "skin 面取り+穴": lambda: skin(oct_, holes=[slot(-.2, 0, .08, .2), slot(.1, 0, .1, .1, .02)]),
    "skin 丸め": lambda: skin(oct_, c=0, r=.03), "skin 段付き": lambda: skin(oct_, step=(.03, .01)),
     "skin 張り": lambda: skin(oct_).warp(crown(1.5, 2)), "skin 巻き": lambda: skin(oct_).warp(roll(.6)),
    "skin 円": lambda: skin(circle(0, 0, .3), holes=[circle(0, 0, .12)]), "skin ベルト": lambda: skin(belt([(0, 0, .2), (.5, .1, .1)])),
     "billet 箱": lambda: Billet.box(-.4, .4, -.3, .3, -.2, .2).cut((1, 0, 1), (.3, 0, .2)).geo(h=.08),
    "billet 角柱": lambda: Billet.prism([(0, 0), (.6, 0), (.8, .3), (0, .5)], 0, .2, LEFT, c=.03).geo(),
    "turned": lambda: turned([(0, 0), (0, .3), (.1, .3), (.1, .2), (.05, .2), (.05, 0)]),
     "disc": lambda: disc(.3, .1, [(.7, .02), (.4, -.015)]), "hose": lambda: hose([(0, 0, 0), (.2, 0, -.2), (.4, .1, 0)], .04),
    "stitches": lambda: stitches([(0, 0, 0), (.2, 0, 0)], [(0, 0, 1)] * 2), "深絞り Cup": cup, "斜めの折り fold": bent,
     "角のそばの点": lambda: skin([(-.40, -.03, None), (-.413, -.041, .008), (-.434, -.066, .008), (-.413, -.0775, None),
            (-.392, -.089, .03), (-.25, -.10), (-.2, .1)], t=.034, c=.013, h=.025)}
i = 0
for n, fn in S.items():
    g = fn()
    f, o = facing(g), opened(g)
    check(n, f < .002 and np.isfinite(g.V).all() and np.isfinite(g.normals()).all() and (o == 0 or n in ("disc",)),
        f"逆向き {f*100:.2f}%  開いた辺 {o}  頂点 {len(g.V)}")
    e = bpy.data.objects.new(n, None)
    bpy.context.scene.collection.objects.link(e)
    e.location = (i % 5 * 1.3, 0, -(i // 5) * 1.1)
    p = Part(e, mats)
    p.add(g, ["cream", "slate", "steel"][i % 3])
    p.build()
    i += 1
# 1) 隣り合う板: 同じ元の曲面から切れば、すき間はほぼ一定。許容差 1.5mm = 仕上がり画像の約0.4px(1px=3.6mm)
a, b = Billet.box(-.5, .5, -.4, .4, -.3, .3).split((1, 0, 0), (0, 0, 0))
w = swell((.5, .4, .3), 2.0)
A, B = a.geo(r=0, h=.05).warp(w), b.geo(r=0, h=.05).warp(w)
pa, pb = A.V[A.V[:, 0] > -.006], B.V[B.V[:, 0] < .006]
d = np.linalg.norm(pa[:, None] - pb[None], axis=-1).min(1)
check("分割線のすき間が一定", d.max() - d.min() < .0015, f"{d.min()*1000:.2f}〜{d.max()*1000:.2f} mm")
# 2) 丸めの曲率が平面とのつなぎ目で 0 に近づく(円弧なら 1/R のまま)
P, T = fillet((0, 1), (0, 0), (1, 0), .02, 400)
k = np.abs(np.gradient(np.unwrap(np.arctan2(T[:, 1], T[:, 0])))) / np.maximum(np.r_[1e-9, np.linalg.norm(np.diff(P, axis=0), axis=1)], 1e-9)
check("丸めの曲率連続(G2)", k[-3] < .25 * k[2:-2].max(), f"端 {k[-3]:.0f} / 最大 {k[2:-2].max():.0f} [1/m]")
# 3) 法線の移送: 張りを付けた後の法線が、実際の面の向きと一致
g = skin(oct_, h=.03).warp(crown(.8))
N = g.normals()
e = []
for f in g.F[:]:
    if len(f) == 3:
        p = g.V[list(f)]
        c = unit(np.cross(p[1] - p[0], p[2] - p[0]))
        e.append(np.degrees(np.arccos(min(1, c @ unit(N[list(f)].mean(0))))))
check("変形後の法線", np.percentile(e, 99) < 2.5, f"99%点の誤差 {np.percentile(e, 99):.2f}°")
# 4) 深絞りの殻: 線の内側は真正面から見て型紙のまま(切れ込みの直線がまっすぐ)、線の外側は線からの距離が深さ。厚みは一定
u, v = (q.ravel() for q in np.meshgrid(np.linspace(-.36, .36, 90), np.linspace(-.12, .22, 60)))
Q = np.c_[u, v, 0 * u]
s, e = CUP.near(Q[:, :2])
X = CUP(Q)
m = e < -.011
w = e > .011
P, = CUP.at(s, CUP.P)
d = np.linalg.norm(X - CUP(Q - (0, 0, .034)), axis=1)[np.abs(e) > .04]
check("Cup の直線と深さ", np.abs(X[m, :2] - Q[m, :2]).max() < 1e-9 and np.abs(CUP.cap(*P[w].T) - X[w, 2] - e[w]).max() < 1e-9,
    f"内側 {m.sum()} 点, 壁 {w.sum()} 点")
check("Cup の厚みが一定", d.min() > .031 and d.max() < .037, f"{d.min()*1000:.1f}〜{d.max()*1000:.1f} mm (指定 34)")
# 5) 折り: 表の面積は変わらず、先の面の向きが、折った角度だけ変わる(厚みの無い紙で測る)
u, v = np.linspace(-.2, .2, 21), np.linspace(-.1, .1, 11)
paper = Geo([(x, y, 0) for y in v for x in u], [(j * 21 + i, j * 21 + i + 1, j * 21 + i + 22, j * 21 + i + 21) for j in range(10)
        for i in range(20)])
g = fold(paper, (.04, .01), (.8, .6), 60, .03)
f = np.array(g.F)
c = np.cross(g.V[f[:, 1]] - g.V[f[:, 0]], g.V[f[:, 2]] - g.V[f[:, 0]])
s = np.linalg.norm(c, axis=1)
a = np.degrees(np.arccos(np.clip(c[:, 2] / s, -1, 1)))
check("fold の面積と角度", abs(s.sum() / 2 / .08 - 1) < .003 and abs(a.max() - 60) < .01 and a.min() < .01,
    f"面積比 {s.sum() / 2 / .08:.4f}  角度 {a.max():.2f}°")
# 6) 輪郭線の殻(法線の向きへ W だけふくらませた面)が、折り目の内側で裏返らない
for n, fn in (("Cup", cup), ("fold", bent)):
    g = fn()
    w = np.minimum(hollow(g), LINE)
    N = g.normals()
    H = g.V + N * w[:, None]
    r = []
    for f in g.F:
        p, q = g.V[list(f)], H[list(f)]
        a, b = (np.cross(k[1:-1] - k[0], k[2:] - k[0]).sum(0) for k in (p, q))
        r.append((np.linalg.norm(a) if a @ b < 0 else 0, np.linalg.norm(a)))
    r = np.array(r)
    check(f"線の殻が裏返らない {n}", r[:, 0].sum() < 1e-3 * r[:, 1].sum(),
        f"裏返る面積 {100 * r[:, 0].sum() / r[:, 1].sum():.3f}%  最も細い所 {w.min()*1000:.1f} mm")
# 7) 角ごとに幅の違う面取り: 表の折れ目が inset(輪郭, 幅) に乗る。outset は inset の逆
P = np.array([q[:2] for q in wide])
w = np.array([q[3] for q in wide])
g = skin([(*p, None, k) for p, k in zip(P, w)], t=.06, c=(.03, .04), r=.002)
T = g.V[g.V[:, 2] > -1e-9][:, :2]
Q = inset(P, (.03 + .0044) * w)
d = np.linalg.norm(T[:, None] - Q[None], axis=-1).min(0)
check("角ごとの面取り幅", d.max() < 1e-6, f"折れ目のずれ {d.max()*1e6:.3f} µm")
check("outset は inset の逆", np.abs(outset(inset(P, .03 * w), .03 * w) - P).max() < 1e-6)
# 8) tint: 向きの合う平らな面だけ材質が変わり、面取りと角はもとの色。左右の複製にも写り、面の無い所を頼むと止まる
e = bpy.data.objects.new("tint", None)
bpy.context.scene.collection.objects.link(e)
p = Part(e, mats)
with p.pair():
    g = p.add(Billet.box(.1, .5, 0, .3, 0, .2).geo(c=.02, r=.004), "cream")
    p.tint(g, (0, 0, 1), "slate", (0, 0, .2))
    p.tint(g, (1, 0, 0), "steel")
d = p.pack()
st = np.r_[0, np.cumsum(d["n"])[:-1]]
S = np.zeros((3, 3))
used = [str(q) for q in d["used"]]
for i, k, m in zip(st, d["n"], d["mat"]):
    x = d["V"][d["L"][i:i + k]]
    S[["cream", "slate", "steel"].index(used[m])] += np.abs(np.cross(x[1:-1] - x[0], x[2:] - x[0]).sum(0)) / 2
try:
    p.tint(g, (0, 0, 1), "slate", (0, 0, .5))
    none = False
except ValueError: none = True
check("面ごとの材質", abs(S[1, 2] - 2 * .352 * .252) < 2e-3 and S[1, :2].max() < 1e-6 and abs(S[2, 0] - 2 * .252 * .152) < 2e-3
    and S[2, 1:].max() < 1e-6 and none,
    f"上の面 {S[1, 2] * 1e4:.0f}cm²(計算 {2 * .352 * .252 * 1e4:.0f}) 横の面 {S[2, 0] * 1e4:.0f}cm²(計算 {2 * .252 * .152 * 1e4:.0f})")
bpy.data.objects.remove(e)
# 9) 左右対称: half は、+x 側の半分を写してつなぐ(閉じていて、体積は半分の 2 倍、材質の上書きも写る)。even は、片側の物を写し、まん中をまたぐ物は半分を写し、小さな物はまん中へ寄せ、反対側だけの物は捨てる。odd の物は残す。文字は、反対側へ写しても読める向きのまま
import forge
e = bpy.data.objects.new("even", None)
bpy.context.scene.collection.objects.link(e)
p = Part(e, mats)
vol = lambda g: sum(float(np.linalg.det(np.array((g.V[f[0]], g.V[f[i]], g.V[f[i + 1]])))) for f in g.F for i in range(1, len(f) - 1)) / 6
b = Billet.hull([(-.1, 0, 0), (.3, 0, 0), (.25, .2, 0), (-.1, .2, 0), (-.1, 0, .15), (.2, 0, .15), (.2, .2, .1), (-.1, .2, .1)])
g = p.add(b.geo(c=.004, r=.002), "cream")
p.tint(g, (0, 0, -1), "steel")
h = forge.half(g)
v = vol(b.cut((-1, 0, 0), (0, 0, 0)).geo(c=0, r=.001))
down = [f[2] for f in ((sum(np.cross(h.V[f[i]] - h.V[f[0]], h.V[f[i + 1]] - h.V[f[0]]) for i in range(1, len(f) - 1)))
        for k, f in enumerate(h.F) if h.Q and k in h.Q)]
check("半分を写してつなぐ", forge.same(h) and not forge.same(g) and opened(h) == 0 and facing(h) < .002 and abs(vol(h) / 2 / v - 1) < .01
    and down and max(down) < 0 and abs(-sum(down) / 2 / .11 - 1) < .1,
    f"体積 {vol(h) * 1e6:.0f}cm³(半分の 2 倍 {2 * v * 1e6:.0f}) 開いた辺 {opened(h)}  下の面の材質 {-sum(down) / 2 * 1e4:.0f}cm²(面取りの前 1100)")
p.items.clear()
with p.even():
    p.add(Billet.box(.1, .3, 0, .1, 0, .1).geo(), "cream")
    p.add(Billet.box(-.3, -.1, .2, .3, 0, .1).geo(), "bolt")
    p.add(Billet.box(-.1, .2, .4, .5, 0, .1).geo(), "steel")
    p.add(Billet.box(-.008, .012, .6, .62, 0, .02).geo(c=.001, r=.0005), "gun")
    with p.odd("右だけの箱"): p.add(Billet.box(-.3, -.1, .8, .9, 0, .1).geo(), "slate")
r = sorted((m, round(float(g.V[:, 0].min()), 3), round(float(g.V[:, 0].max()), 3), g.odd) for g, m in p.items)
check("左右対称にそろえる even・odd", r == [("cream", -.3, -.1, ""), ("cream", .1, .3, ""), ("gun", -.01, .01, ""),
        ("slate", -.3, -.1, "右だけの箱"), ("steel", -.2, .2, "")], str(r))
p.items.clear()
a = p.add(Billet.box(-.5, .5, 0, .1, -.2, .2).geo(), "cream")
with p.pair(): t = p.text("7F", (.3, -1, 0), (0, 1, 0), .1, only=[a])
(l, _), (q, _) = p.items[-2:]
m = [(g.V.min(0) + g.V.max(0)) / 2 for g in (l, q)]
check("文字は写しても読める", l.word[0] == q.word[0] == "7F" and np.allclose(l.word[1], q.word[1])
    and np.abs((l.V - m[0]) - (q.V - m[1])).max() < 1e-6 and np.abs(m[0] * (-1, 1, 1) - m[1]).max() < 1e-6,
    f"左 x {m[0][0]:.3f}  右 x {m[1][0]:.3f}  読む向き {q.word[1].round(2)}")
import pc
face, pc.face = pc.face, lambda n: None  # フォントの無い PC
n = len(p.items)
p.text("7F", (.3, -1, 0), (0, 1, 0), .1, only=[a])
pc.face = face
g = p.items[-1][0]
check("フォントの無い PC でも文字が書ける", len(p.items) == n + 1 and abs(np.ptp(g.V[:, 2]) - np.ptp(l.V[:, 2])) < .03,
    f"高さ {np.ptp(g.V[:, 2]):.3f}(ふだんは {np.ptp(l.V[:, 2]):.3f})")
bpy.data.objects.remove(e)
if "--" in sys.argv and sys.argv[sys.argv.index("--") + 1:]:
    bpy.ops.wm.save_as_mainfile(filepath=str(pathlib.Path(sys.argv[-1]).resolve()))
done()
