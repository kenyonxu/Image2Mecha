"""アニメーション: 歩いて止まる → 腰を落として筒を起こす → 4 発撃つ → 原画と同じ姿勢・同じカメラで終わる。動きは plan.py が計算する。
ふだんは flow.py anim から呼ぶ。直接なら python tools/bl.py projects/biped/anim.py --preview(引数は tools/film.py)"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
from parts import drum
END = plan.END

# ---- 機体と動き
a, sc, cam, J, P, chk = film.start(build, plan, (245, 238, 232))
MZ = {}
for s, g in SIDE:  # 砲口の関節: 筒の先, +Z が前
    ax = Vector(np.array(rig.DRUM[1]) * (g, 1, 1)).normalized()
    MZ[s] = fx.muzzle(J, f"drum_{s}", ax * drum.TIP, ax, f"muzzle_{s}")
bake(fx.glow("lens"), "default_value", [1, 176, 186, 244, 285, END], [.9, .9, 8, 8, 1, 1])

# ---- 演出
X = fx.Fx(sc, END)
fx.floor(sc, a.bg, (262, 300))
X.steps(plan.STEPS)
for s, f in plan.SHOTS:
    d = plan.B.fk(P[f - 1])[f"drum_{s}"]
    ax = d[:3, :3] @ (np.array(rig.DRUM[1]) * (1 if s == "L" else -1, 1, 1))
    X.fire(f, MZ[s], d[:3, 3] + ax * drum.TIP, ax)
for f, w in ((196, .8), (205, .6), (236, 1.15)):
    X.ground(f, (0, .15), 1.25, power=w)

# ---- カメラ(方位, 仰角, 距離, 写る高さ, 注視点)
at = film.chase(plan.F, chk)
home = film.home(rig, (263, 312), (14, 3, 17, 5.6, (0, -.1, 1.95)))
CUTS = [(1, 66, lambda f: (go(f, 1, 66, 40, 27), 1.5, 15, 5.3, at(f, 0, 0, 2.0))),
    (67, 104, lambda f: (go(f, 67, 104, -44, -33), 5, 7.5, 2.3, (-.62, .66, .70))),
    (105, 156, lambda f: (go(f, 105, 156, -17, -7), 3, 13, go(f, 105, 156, 5.4, 4.9), at(f, 0, 0, 2.0))),
        (157, 191, lambda f: (go(f, 157, 191, 26, 34), 20, 11, 4.05, (.05, -.1, 2.60))),
    (192, 222, lambda f: (go(f, 192, 222, 58, 54), 2, 17, 6.8, (.30, -.6, 3.0))),
    (223, 262, lambda f: (go(f, 223, 262, -24, -19), 0, 14, 6.9, (0, -.3, 3.0))), (263, END, home)]
film.cuts(cam, CUTS, a, film.shake(263, (.045, 5, [f for _, f in plan.SHOTS]), (.016, 4, plan.LAND)),
    lambda f: at(f, 0, 0, 2.0))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", [12, 36, 58, 74, 92, 97, 112, 137, 152, 166, 178, 190, 195, 196, 197, 199, 204, 206, 214, 222,
        234, 236, 237, 240, 250, 262, 270, 285, 300, 330])
