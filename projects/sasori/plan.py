"""動きの計画(描画はしない)。対角の 2 脚ずつ運んで歩いて入る(トロット) → 止まって腰を落とし、尾を起こす → 砲塔を左・右・正面へ振って 3 発撃つ → 原画の姿勢に戻る。
frames() が、全コマの {関節: 角度と位置} と検査の数値を返す。
決め方: 足跡 → 倒れない重心の軌道(倒立振子。支点は、床に着いている 2 脚を結んだ線の上) → 部品の重さから胴の位置を逆算 → 4 脚の逆運動学。脚の面はいつも垂直に立てる。砲身の向きは世界座標で決め、胴と尾の揺れの分を砲塔と砲で打ち消す。"""
import math
import numpy as np
import rig
from motion import *
END = 290
SHOTS = [(150, 24), (176, -22), (204, 0)]  # 発射コマと、砲の向き(° 正面から機体の左へ)
BACK, STOP = (222, 256), 262  # 原画の姿勢へ戻る区間, 重心が止まるコマ
B, FIT, LEGS, END_FOOT, AH = begin(rig, "fr")  # END_FOOT = 最後の足の置き方(原画), AH = 足首の高さ
F = np.arange(1, END + 1)
PAIR = (("fL", "rR"), ("fR", "rL"))
# 1 歩の長さ m と、歩くときの足の位置(機体の左へ, 前後)。原画より前後を詰めて、後ろ寄りの重心の真下に近づける
NEAR = .60  # 最後の 1 歩の前に残しておく距離 m(原画の足の位置は歩くときより後ろ寄りなので、残さないと後ずさりになる)
STRIDE, WIDE = .64, dict(f=(2.30, -2.46), r=(1.85, 1.0))
T0, SWING, BOTH = 10, 16, 4  # 歩き始め, 足を運ぶコマ数, 4 脚で支えるコマ数


def spot(k, d):
    x, y = WIDE[k[0]]
    return (x if k[1] == "L" else -x, y + d, END_FOOT[k][2])


PLAN = march(PAIR, spot, END_FOOT, STRIDE, NEAR, T0, SWING, BOTH)
STEPS = Steps({k: spot(k, 2.5 * STRIDE + NEAR) for k in LEGS}, PLAN, sole=(-.036, .036), ah=AH,
    lift=.26, half=.036, roll=0)
LAND = sorted({q[2] for q in STEPS.plan})
HALT = LAND[-1]
OPEN = (41, 2.4)  # 横の板が開き始める前脚の向き °, 脚 1° あたりの開き °
CH = 2.0  # 重心のおよその高さ


def frames():
    fit = {k: six(v) for k, v in rig.POSE.items()}
    back = curve(F, [(1, 0), (BACK[0], 0), (BACK[1], 1)])
    brace = curve(F, [(1, 0), (HALT - 4, 0), (HALT + 18, 1)])
    # 体の上下: 歩きの間は .06 下げ、撃つ前に .17 まで沈む
    low = curve(F, [(1, .06), (HALT - 2, .06), (HALT + 16, .17), (BACK[0], .17), (BACK[1], 0)])
    # 歩きの調子: +1 = 組 0(左前と右後ろ)がいちばん前。胴はその向きへ少し回り、尾は逆へ振れて釣り合う
    sw = follow(STEPS.gait(F, "fL", "fR", (-16, 0))[0], 1.5, .7)
    jolt = rings(F, LAND, 2.8, .34)
    rec = rings(F, [t for t, _ in SHOTS], 1.9, .42)  # 反動で胴と尾がしなる
    kick = np.array([sum(min(1, max(0, f - t + 1)) * np.exp(-max(0, f - t) / 5) * (f >= t) for t, _ in SHOTS) for f in F])  # 砲身の後座
    aim = curve(F, [(1, 0), (HALT + 2, 0), (SHOTS[0][0] - 10, SHOTS[0][1]), (SHOTS[0][0] + 7, SHOTS[0][1]), (SHOTS[1][0] - 7, SHOTS[1][1]),
        (SHOTS[1][0] + 8, SHOTS[1][1]), (SHOTS[2][0] - 7, SHOTS[2][1])])
    # 爪: 歩きでは半開き、止まるときに 2 回つかむ
    grip = curve(F, [(1, -8), (HALT, -8), (HALT + 8, -30), (HALT + 14, 0), (HALT + 21, -30), (HALT + 27, 0), (SHOTS[0][0] - 8, 0),
            (SHOTS[0][0], -14), (BACK[0], -14), (BACK[1], 0)])
    # 手首: 手が大きく映る場面(58〜88 コマ)で、軸まわりに回して戻す
    turn = curve(F, [(1, 0), (61, 0), (70, 60), (75, 60), (85, 0)])
    # 潜望鏡の窓のふた: 撃つ前に開き、撃ち終えたら閉じる
    lid = curve(F, [(1, 0), (HALT - 2, 0), (HALT + 9, 1), (BACK[0] + 8, 1), (BACK[0] + 22, 0)])
    lag = follow(5 * jolt + 5 * rec, 1.6, .35)
    end = B.com(FIT)[:2]
    mid = end + (0, -.02)
    z = STEPS.creep(F, .3, 4, [(HALT + 3, mid + (0, .20)), (HALT + 22, mid), (BACK[0], mid), (STOP - 12, end), (END, end)], (0, .76))
    C = pendulum(z, CH)
    W = Walker(B, rig.joints(), STEPS, LEGS)
    tw = W.twists(FIT, fit)
    P = []
    for i, f in enumerate(F):
        w, b, s_ = back[i], brace[i], sw[i]
        p = {}
        put = poser(p, fit, w)
        put("pelvis", (1.5 + 2.5 * b + .7 * jolt[i] - 2.2 * rec[i], 0, -4 * s_ + .03 * aim[i]))
        put("tail1", (13 - 1 * b - 1.2 * jolt[i] - 2.5 * rec[i], 0, 6 * s_ + .10 * aim[i]))
        put("tail2", (7 - 0 * b - 1.5 * jolt[i] - 3.0 * rec[i], 0, 6 * s_ + .10 * aim[i]))
        rx = sum(p[k][0] for k in ("pelvis", "tail1", "tail2"))
        rz = sum(p[k][2] for k in ("pelvis", "tail1", "tail2"))
        put("turret", (-rx * .8 - 1.5 * rec[i], 0, aim[i] - rz * (1 - w)))
        put("gun", (-rx * .2 - 3, 0, 0, 0, .20 * kick[i], 0))
        p["lid"] = six(rig.lid(lid[i] + .03 * rec[i] * lid[i]))
        for s, g in SIDE:
            put(f"shoulder_{s}", (-5 - 10 * b - 1.2 * lag[i] - 3 * s_ * g, 0, g * 4 * b))
            put(f"elbow_{s}", (11.5 - 4 * b - 1.5 * lag[i], 0, 0))
            put(f"wrist_{s}", (0, g * turn[i], 0))
            for c, a in zip("abc", rig.CLAWS): put(f"claw{c}_{s}", (grip[i], g * a, 0))
        W.solve(f, p, C[i], -low[i] - .025 * jolt[i] - .02 * rec[i], W.upright(tw, w))
        for s, g in SIDE:  # 横の板: 前脚が後ろへ回ると、ももに押されて外へ開く(なめらかに効き始める)
            x = (abs(p[f"fhip_{s}"][2]) - OPEN[0]) / 4
            t = (OPEN[1] * 4 * np.logaddexp(0, x) + min(6, abs(1.2 * lag[i]))) * (1 - w)
            p[f"skirt_{s}"] = deg(Matrix.Rotation(math.radians(-g * t), 3, (.34 * g, .94, 0)))  # 蝶番の軸(胴の側面に沿って斜め)まわり
        P.append(p)
    return W.plan(F, P, CH)
