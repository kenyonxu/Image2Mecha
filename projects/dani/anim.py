"""アニメーション: 6 脚で歩いて入る → 止まって腰を落とす → 頭を左・右・正面へ振り、2 門の砲を交互に連射する → 原画と同じ姿勢・同じカメラで終わる。動きは plan.py が計算する。
ふだんは flow.py anim から呼ぶ。直接なら python tools/bl.py projects/dani/anim.py --preview(引数は tools/film.py)"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
END = plan.END
CUT = plan.BACK[0]  # 最後の場面の始まり

# ---- 機体と動き
a, sc, cam, J, P, chk = film.start(build, plan, (245, 238, 232))
MZ = {s: fx.muzzle(J, f"gun_{s}", rig.MUZ, name=f"muzzle_{s}") for s in "LR"}

# ---- 演出
X = fx.Fx(sc, END, wind=(-.5, 0, 0))
fx.floor(sc, a.bg, (CUT, CUT + 36))
X.steps(plan.STEPS, turn=False, size=(.30, .30), n=6, power=.55)
for f, s in plan.SHOTS:
    M = plan.B.fk(P[f - 1])[f"gun_{s}"]
    X.fire(f, MZ[s], M[:3, :3] @ np.array(rig.MUZ) + M[:3, 3], -M[:3, 1], bore=.05, smoke=.22, light=.3)

# ---- カメラ(方位, 仰角, 距離, 写る高さ, 注視点)
at = film.chase(plan.F, chk)
home = film.home(rig, (CUT, 289), (8, 8, 14, 5.0, (0, 0, 1.5)))
CUTS = [(1, 50, lambda f: (go(f, 1, 50, 52, 38), 12, 15, 5.4, at(f, 0, -.5, 1.4))),
    (51, 78, lambda f: (go(f, 51, 78, 74, 60), 5, 9, 2.9, at(f, 1.2, -.7, .85))),
    (79, 119, lambda f: (go(f, 79, 119, -34, -50), 14, 13, go(f, 79, 119, 5.4, 5.0), at(f, 0, -.5, 1.4))),
    (120, 162, lambda f: (go(f, 120, 162, 14, 24), 3, 12, 5.2, (.2, -.5, 1.55))),
    (163, 203, lambda f: (go(f, 163, 203, 150, 138), 20, 13, 5.8, (-.2, -.2, 1.6))),
    (204, CUT - 1, lambda f: (go(f, 204, CUT - 1, 84, 72), 5, 13, 5.6, (0, -1.0, 1.55))), (CUT, END, home)]
film.cuts(cam, CUTS, a, film.shake(CUT, (.012, 4, [f for f, _ in plan.SHOTS]), (.008, 4, plan.LAND)),
    lambda f: at(f, 0, 0, 1.4))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", [6, 14, 24, 34, 46, 54, 60, 68, 76, 84, 96, 106, 114, 122, 127, 130, 140, 147, 156,
        160, 164, 173, 180,
        187, 194, 200, 206, 213, 220, 228, 236, 246, 258, 272, 306])
