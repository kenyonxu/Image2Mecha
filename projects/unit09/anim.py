"""アニメーション: 歩いて止まる → 翼を後ろへ開き、半身に構える → 長いライフルを 3 発(翼の先から噴いて反動を受ける)→ 原画と同じ姿勢・同じカメラで終わる。動きは plan.py が計算する。
ふだんは flow.py anim から呼ぶ。直接なら python tools/bl.py projects/unit09/anim.py --preview(引数は tools/film.py)"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
END = plan.END
a, sc, cam, J, P, chk = film.start(build, plan, (245, 238, 232))

# ---- 発射: 銃口の炎と煙。同じ瞬間に、翼の先から後ろ下へ噴く
MZ = fx.muzzle(J, "gun", plan.MUZZLE, plan.BARREL)
X = fx.Fx(sc, END)
OUT, BACK = np.array((2.0, -1.1, 0)), -1.6 * plan.AX
fx.floor(sc, a.bg, (216, 256))
X.steps(plan.STEPS, size=(.10, .26), n=9, power=.55)
TIP = np.array((0, 190, -385)) * rig.KW * rig.DIM["wi"]
JET = np.array((0, .55, -.83))  # 翼の先(下半分の座標)と、噴く向き
for f in plan.SHOTS:
    M = plan.B.fk(P[f - 1])
    g = M["gun"]
    X.wind = OUT
    X.fire(f, MZ, (g @ np.r_[plan.MUZZLE, 1])[:3], g[:3, :3] @ plan.BARREL, bore=.080, smoke=.30 if f == plan.SHOTS[-1] else .45, light=.55)
    X.wind = BACK  # 銃口の煙は機体の左前へ、翼の噴流は後ろへ流す(どの場面でも機体に重ならない)
    for s in "LR":
        w = M[f"wlow_{s}"]
        p, d = (w @ np.r_[TIP, 1])[:3], w[:3, :3] @ JET
        for i in range(7):
            X.puff(X.smoke_m, f + i // 3, p, d * (3.0 + 1.1 * i) + X.R.normal(0, .35, 3), .07, .34 + .04 * i,
                X.R.integers(16, 30), .75, 5.0, .15)
for m, hi in (("lamp", 1.9), ("amber", 2.6)):  # 目と灯: 構えると明るくなる。橙(翼の灯)は撃つたびに強く光る
    e = fx.glow(m)
    s = e.default_value
    bake(e, "default_value", plan.F, [s * (1 + (hi - 1) * ramp(f, 116, 140) * (1 - ramp(f, 216, 246))
        + (3.2 * sum(math.exp(-(f - t) / 4) for t in plan.SHOTS if f >= t) if m == "amber" else 0)) for f in plan.F])

# ---- カメラ(方位, 仰角, 距離, 写る高さ, 注視点)
at = film.chase(plan.F, chk)
fwd = lambda d, z: (plan.AX[0] * d, plan.AX[1] * d, z)
home = film.home(rig, (218, 268), (4, 2, 12, 4.9, (.05, -.3, 2.15)))
CUTS = [(1, 46, lambda f: (go(f, 1, 46, -34, -24), 2, 14, 5.3, at(f, 0, -.2, 2.2))),
    (47, 91, lambda f: (go(f, 47, 91, 66, 54), 4, 8, 2.8, (-.02, .40, 1.02))),
    (92, 143, lambda f: (go(f, 92, 143, -114, -86), 7, 13, go(f, 92, 143, 5.3, 5.5), at(f, *fwd(.30, 1.95)))),
        (144, 171, lambda f: (go(f, 144, 171, -46, -40), 3, 9, 4.0, at(f, *fwd(.85, 2.45)))),
    (172, 196, lambda f: (go(f, 172, 196, 66, 60), 3, 12, 4.9, at(f, *fwd(.35, 2.05)))),
    (197, 217, lambda f: (go(f, 197, 217, -104, -98), 13, 10, 4.3, at(f, *fwd(.9, 2.45)))), (218, END, home)]
film.cuts(cam, CUTS, a, film.shake(218, (.020, 3.5, plan.SHOTS), (.010, 4, plan.LAND)),
    lambda f: at(f, 0, 0, 2.0))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", [8, 22, 36, 46, 56, 68, 80, 90, 100, 112, 124, 134, 143, 150, 154, 156, 162, 171, 176, 178,
        181, 190, 202, 204, 212, 222, 234, 248, 262, 318])
