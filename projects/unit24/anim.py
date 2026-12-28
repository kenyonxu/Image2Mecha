"""アニメーション: 歩いて止まる → 腰を落としてライフルを構える → 3 連射を 3 回 → 原画と同じ姿勢・同じカメラで終わる。動きは plan.py が計算する。
ふだんは flow.py anim から呼ぶ。直接なら python tools/bl.py projects/unit24/anim.py --preview(引数は tools/film.py)"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
END = plan.END
a, sc, cam, J, P, chk = film.start(build, plan, (245, 238, 232))

# ---- 発射: 銃口の炎と煙、薬きょう(機関部の横から内側・上へ飛び出す)
MZ = fx.muzzle(J, "gun", rig.MUZ)
K = .001 * rig.GUN["s"]
PORT = np.array((70, 1290, 330)) * K - rig.GRIP
X = fx.Fx(sc, END, wind=(-1.7, .5, 0))
fx.floor(sc, a.bg, (262, 300))
X.steps(plan.STEPS, size=(.24, .46), power=.75)
for i, f in enumerate(plan.SHOTS):
    g = plan.B.fk(P[f - 1])["gun"]
    R = g[:3, :3]
    X.fire(f, MZ, (g @ np.r_[rig.MUZ, 1])[:3], -R[:, 1], bore=.062, smoke=.34 if i < 6 else .15, light=.35)
    r = X.R.uniform(-1, 1, 3)
    X.case(f + 1, (g @ np.r_[PORT, 1])[:3], R @ (np.array((1.5, .5, 2.3)) + r * (.25, .3, .3)), .021, .105, life=60)
for m in ("lamp", "lamp_r"):  # 目の灯: 構えると明るくなる
    e = fx.glow(m)
    s = e.default_value
    bake(e, "default_value", [1, 140, 152, 258, 292, END], [s, s, s * 1.9, s * 1.9, s, s])

# ---- カメラ(方位, 仰角, 距離, 写る高さ, 注視点)
at = film.chase(plan.F, chk)
home = film.home(rig, (263, 312), (-12, 3, 12, 4.6, (-.1, -.3, 2.0)))
CUTS = [(1, 57, lambda f: (go(f, 1, 57, 44, 31), 2, 14, 5.2, at(f, 0, -.2, 2.05))),
    (58, 92, lambda f: (go(f, 58, 92, -44, -34), 5, 7, 2.1, (-.62, .46, .72))),
    (93, 142, lambda f: (go(f, 93, 142, -18, -8), 3, 12, go(f, 93, 142, 5.1, 4.7), at(f, 0, -.1, 2.05))),
        (143, 168, lambda f: (go(f, 143, 168, 56, 48), 8, 8, 2.9, (-.55, -.85, 2.0))),
    (169, 202, lambda f: (go(f, 169, 202, 62, 57), 3, 13, 4.4, (-.35, -1.15, 1.95))),
    (203, 232, lambda f: (go(f, 203, 232, 207, 200), 15, 11, 4.5, (-.35, -.35, 2.1))),
    (233, 262, lambda f: (go(f, 233, 262, 17, 24), 2, 12, 4.7, (-.15, -.6, 2.0))), (263, END, home)]
film.cuts(cam, CUTS, a, film.shake(263, (.013, 3.5, plan.SHOTS), (.014, 4, plan.LAND)),
    lambda f: at(f, 0, 0, 2.0))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", [10, 32, 50, 66, 82, 88, 100, 118, 130, 142, 150, 160, 168, 172, 174, 178, 186, 200, 206, 211,
        222, 232, 238, 243, 252, 262, 275, 290, 305, 330])
