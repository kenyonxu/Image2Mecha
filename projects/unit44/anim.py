"""アニメーション: 重い足取りで歩いて入る → 大盾を正面の地面に突き立てて踏ん張る → 盾の横からライフルを 9 発連射(反動・薬きょう) → 原画と同じ姿勢・同じカメラで終わる。動きは plan.py が計算する。
ふだんは flow.py anim から呼ぶ。直接なら python tools/bl.py projects/unit44/anim.py --preview(引数は tools/film.py)"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
END = plan.END
CUT = 215  # CUT = 最後の場面の始まり

# ---- 機体と動き
a, sc, cam, J, P, chk = film.start(build, plan, (233, 222, 216))
U = rig.DIM["gs"]
G = rig.GUN
at_gun = lambda s, t, u: np.array((s, G["u"] - u, t - G["t"])) * U  # 銃の寸法表(内側 s, 銃口からの距離 t, 上 u)→ 関節の座標 m
mz = fx.muzzle(J, "gun", at_gun(0, -.044, 0), (0, 0, -1))

# ---- 演出
X = fx.Fx(sc, END, wind=(-1.1, -.4, 0))
fx.floor(sc, a.bg, (222, 262))
for k, _, f, *_ in plan.FEET.plan:
    X.land(f, plan.FEET.center(k, f), plan.FEET.foot(k, f)[1], size=(.30, .50), n=14, power=1.25 if f == 128 else 1.0)
X.land(plan.PLANT, (plan.SHIELD[0] + .145, plan.SHIELD[1] - .09), 0, size=(.48, .20), n=20, power=1.5)  # 盾が地面に当たる
R = np.random.default_rng(44)
for i, f in enumerate(plan.SHOTS):
    M = plan.B.fk(P[f - 1])["gun"]
    w = lambda *q: M[:3, :3] @ at_gun(*q) + M[:3, 3]
    X.fire(f, mz, w(0, -.044, 0), -M[:3, 2], bore=.066, smoke=.34 if i not in (2, 8) else .7, light=.28)
    # 薬きょうは機関部の右へ。最後の場面では片付ける
    show(X.case(f + 1, w(-.10, 1.115, .03), np.array((-2.3, .5, 2.2)) + R.normal(0, .22, 3), r=.019, l=.115, spin=900),
        [(f + 1, CUT - 1)], END)

# ---- カメラ(方位, 仰角, 距離, 写る高さ, 注視点)
at = film.chase(plan.F, chk)
home = film.home(rig, (CUT, 284), (12, 4, 14, 5.0, (-.1, -.4, 2.0)))
CUTS = [(1, 62, lambda f: (go(f, 1, 62, 34, 22), 1.5, 14, 5.6, at(f, .1, 0, 2.15))),
    (63, 101, lambda f: (go(f, 63, 101, -4, 10), 3, 8, 2.3, (-.35, .35, .88))),
    (102, 150, lambda f: (go(f, 102, 150, 40, 27), 3, 12, go(f, 102, 150, 5.6, 5.0), (.05, -.35, 2.05))),
        (151, 173, lambda f: (go(f, 151, 173, -114, -103), 6, 10, 3.1, (-.8, -.95, 2.3))),
    (174, 214, lambda f: (go(f, 174, 214, 16, 8), 1, 11, 5.0, (-.15, -.7, 2.0))), (CUT, END, home)]
film.cuts(cam, CUTS, a, film.shake(CUT, (.012, 3, plan.SHOTS), (.022, 4, plan.LAND), (.035, 5, [plan.PLANT])),
    lambda f: at(f, 0, 0, 2.0))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", [6, 22, 34, 50, 62, 70, 84, 98, 101, 106, 116, 124, 130, 134, 142, 150, 154, 156, 163, 172,
        177, 185, 197, 204, 214, 222, 236, 248, 262, 324])
