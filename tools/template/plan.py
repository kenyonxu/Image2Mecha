"""動きの計画(描画はしない)。足跡 → 倒れない重心の軌道 → 脚の角度、の順に計算で決める。4 歩歩いて止まり、原画の姿勢へ戻る。
撃つ・振る などを足すときは projects/biped/plan.py(砲撃)が見本。"""
import numpy as np
import rig
from motion import *
END = 180  # 最後の足が着いてから 2 秒ほど取る。それより短いと、体が止まりきる前に終わる
B, FIT, LEGS, END_FOOT, AH = begin(rig)  # END_FOOT = 最後の足の置き方(原画), AH = 足首の高さ
O = {n: o for n, _, o in rig.joints()}
F = np.arange(1, END + 1)
x = O["hip_L"][0]
# 足跡: 始めの位置と、(足, 上げるコマ, 着くコマ, (x, y, 向き°))。最後は原画の足の位置
# ah = 足首の高さ(原画の姿勢で解けた値。rig.ANKLE_H には足の倍率が入っていない)
STEPS = Steps(dict(L=(x, 1.35, 4), R=(-x, 1.30, -4)),
    [("R", 12, 30, (-x, 1.05, -4)), ("L", 36, 54, (x, .70, 4)), ("R", 60, 78, (-x, .35, -4)), ("L", 84, 102, END_FOOT["L"]),
        ("R", 108, 126, END_FOOT["R"])], sole=(-.40, .22), ah=AH, lift=.10)
LAND = [q[2] for q in STEPS.plan]
CH = .9 * O["pelvis"][2] + .3  # CH = 重心のおよその高さ


def frames():
    """全コマの {関節: 角度} と、検査の数値。"""
    fit = {k: six(v) for k, v in rig.POSE.items()}
    back = curve(F, [(1, 0), (124, 0), (144, 1)])
    low = curve(F, [(1, .10), (124, .10), (144, 0)])
    swing, air = STEPS.gait(F)
    swing, air = follow(swing, 1.3, .55), follow(air, 2.0, .8)
    jolt = rings(F, LAND, 2.8, .32)  # 腕は脚に遅れて振れ、着地のたびに沈む
    end = B.com(FIT)[:2]
    z = STEPS.zmp(F, 6, [(140, end), (END, end)])
    C = pendulum(z, CH)
    W = Walker(B, rig.joints(), STEPS, LEGS)
    tw = W.twists(FIT, fit)
    P = []
    for i, f in enumerate(F):
        w, sw = back[i], swing[i]
        p = {}
        put = poser(p, fit, w)
        hips, body, arms = walk(sw, air[i])
        put("pelvis", hips + (2, 0, 0))
        put("chest", body + (2 + 2 * jolt[i], 0, 0))  # 向きの符号は motion.walk が決める
        for s, g in SIDE:
            put(f"shoulder_{s}", (arms[s][0], g * -6, 0))
            put(f"elbow_{s}", (-14 + arms[s][1] - 3 * jolt[i], 0, 0))
        W.solve(f, p, C[i], -low[i] - .02 * jolt[i], {s: tw[s] * w for s in "LR"})
        P.append(p)
    return W.plan(F, P, CH)
