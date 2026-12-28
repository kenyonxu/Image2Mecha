"""アニメーション: 4 脚で歩いて入る → 止まって腰を落とし、爪を鳴らす → 尾の砲を左・右・正面へ振って 3 発撃つ → 原画と同じ姿勢・同じカメラで終わる。動きは plan.py が計算する。
ふだんは flow.py anim から呼ぶ。直接なら python tools/bl.py projects/sasori/anim.py --preview(引数は tools/film.py)"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
END = plan.END
CUT = plan.BACK[0]  # 最後の場面の始まり

# ---- 機体と動き
a, sc, cam, J, P, chk = film.start(build, plan, (245, 238, 232))
mz = fx.muzzle(J, "gun", rig.MUZ)

# ---- 演出
X = fx.Fx(sc, END, wind=(-.5, 0, 0))
fx.floor(sc, a.bg, (CUT, CUT + 36))
X.steps(plan.STEPS, turn=False, size=(.24, .24), n=9, power=.7)
for f, _ in plan.SHOTS:
    M = plan.B.fk(P[f - 1])["gun"]
    X.fire(f, mz, M[:3, :3] @ np.array(rig.MUZ) + M[:3, 3], -M[:3, 1], bore=.075, smoke=.7, light=.4)
    X.ground(f, (0, .1), 1.7, n=26, power=.7)

# ---- カメラ(方位, 仰角, 距離, 写る高さ, 注視点)
at = film.chase(plan.F, chk)
home = film.home(rig, (CUT, 268), (16, 5, 15, 6.4, (0, 0, 2.5)))
CUTS = [(1, 57, lambda f: (go(f, 1, 57, 50, 34), 5, 16, 6.7, at(f, 0, -.65, 2.3))),
    (58, 88, lambda f: (go(f, 58, 88, 66, 54), 4, 9, 3.3, (1.6, go(f, 58, 88, -.45, -.85), 1.1))),
    (89, 138, lambda f: (go(f, 89, 138, -32, -48), 7, 14, go(f, 89, 138, 6.6, 6.2), at(f, 0, -.75, 2.3))),
    (139, 162, lambda f: (go(f, 139, 162, 158, 150), 14, 13, 6.9, (.2, -.1, 2.3))),
    (163, 190, lambda f: (go(f, 163, 190, 10, 20), 1, 13, 6.6, (-.2, -.2, 2.45))),
    (191, CUT - 1, lambda f: (go(f, 191, CUT - 1, 78, 70), 3, 15, 6.4, (0, -.75, 2.5))), (CUT, END, home)]
film.cuts(cam, CUTS, a, film.shake(CUT, (.040, 5, [f for f, _ in plan.SHOTS]), (.012, 4, plan.LAND)),
    lambda f: at(f, 0, 0, 1.9))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", [6, 18, 32, 46, 56, 60, 66, 76, 86, 92, 104, 116, 126, 133, 138, 144, 149, 150, 152, 158, 168,
        175, 176, 178, 186, 196, 203, 204, 206, 214, 222, 236, 250, 290])
