"""アニメーション。動きは plan.py が計算し、ここではカメラと演出を決める。flow.py anim から呼ばれる。"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools")]
import build, film, fx, plan, rig
from motion import *
END = plan.END
a, sc, cam, J, P, chk = film.start(build, plan, (245, 238, 232))
X = fx.Fx(sc, END)
fx.floor(sc, a.bg, (110, 135))
X.steps(plan.STEPS, size=(.16, .32), power=.6)
# カメラ: (始, 終, f→(方位°, 仰角°, 距離 m, 写る高さ m, 注視点))。最後は原画と同じカメラへ
at = film.chase(plan.F, chk)
home = film.home(rig, (80, 140), lambda f: (20, 4, 12, 3.2, at(f, 0, 0, 1.2)))
film.cuts(cam, [(1, 79, lambda f: (go(f, 1, 79, 48, 30), 2, 10, 3.0, at(f, 0, 0, 1.15))), (80, END, home)], a,
    follow=lambda f: at(f, 0, 0, 1.2))
fx.bloom(sc)
film.shoot(a, sc, END, HERE / "out" / "anim", list(range(1, END + 1, 10)))
