"""動きの計画(描画はしない)。3 脚ずつ運んで歩いて入る(昆虫と同じ三脚歩行) → 止まって腰を落とし、頭を起こす → 頭を左・右・正面へ振り、2 門の砲を交互に連射する → 原画の姿勢に戻る。
frames() が、全コマの {関節: 角度と位置} と検査の数値を返す。
決め方: 足跡 → 倒れない重心の軌道(支点は、床に着いている 3 脚の三角形の内側) → 部品の重さから胴の位置を逆算 → 6 脚の逆運動学。脚の面はいつも垂直に立てる。砲の向きは世界座標で決め、胴と頭の揺れの分を砲の架台と俯仰で打ち消す。"""
import numpy as np
import rig
from motion import *
END = 306
BURST = [(126, 20), (172, -20), (212, 0)]  # 連射の始まりのコマと、頭の向き(° 正面から機体の左へ)
GAP, COUNT = 3, 8  # 発射の間隔(コマ), 1 回の連射の数(左右交互)
SHOTS = [(t + GAP * i, "LR"[i % 2]) for t, _ in BURST for i in range(COUNT)]
BACK, STOP = (246, 277), 282  # 原画の姿勢へ戻る区間, 重心が止まるコマ
B, FIT, LEGS, END_FOOT, AH = begin(rig, "fmr")  # END_FOOT = 最後の足の置き方(原画), AH = 足首の高さ
F = np.arange(1, END + 1)
TRIO = (("fL", "mR", "rL"), ("fR", "mL", "rR"))  # 同時に運ぶ 3 脚
# 歩くときの足の位置(機体の左へ, 前後)。中と後ろは、原画より体に寄せて、前後に振る余裕を作る。
# 前は、ひざの角度が -6〜31° に収まる幅。1.92 だと 42° まで曲がって、すねの上の輪が付け根の箱に 6cm 入り、2.26 だと -38° まで伸びて、筒が箱に入る
WIDE = dict(f=(2.05, -1.12), m=(2.12, .26), r=(1.74, 1.56))
STRIDE, NEAR = .56, .06  # 1 歩の長さ m, 最後の 1 歩の前に残す距離 m
T0, SWING, BOTH = 8, 12, 4  # 歩き始め, 足を運ぶコマ数, 6 脚で支えるコマ数


def spot(k, d):
    x, y = WIDE[k[0]]
    return (x if k[1] == "L" else -x, y + d, (1 if k[1] == "L" else -1) * rig.YAW[k[0]])


PLAN = march(TRIO, spot, END_FOOT, STRIDE, NEAR, T0, SWING, BOTH)
STEPS = Steps({k: spot(k, 2.5 * STRIDE + NEAR) for k in LEGS}, PLAN, sole=(-.46, .19), ah=AH,
    lift=.22, half=.38, roll=0)
LAND = sorted({q[2] for q in STEPS.plan})
HALT = LAND[-1]
CH = 1.9  # 重心のおよその高さ


def frames():
    fit = {k: six(v) for k, v in rig.POSE.items()}
    back = curve(F, [(1, 0), (BACK[0], 0), (BACK[1], 1)])
    brace = curve(F, [(1, 0), (HALT - 4, 0), (HALT + 16, 1)])
    low = curve(F, [(1, .02), (HALT - 2, .02), (HALT + 14, .13), (BACK[0], .13), (BACK[1], 0)])
    # 歩きの調子: +1 = 組 0(左前・右中・左後ろ)がいちばん前。頭はその向きへ少し回り、円盤は逆へ振れて釣り合う
    sw = follow(STEPS.gait(F, "fL", "fR", (-14, 0))[0], 1.7, .7)
    jolt = rings(F, LAND, 3.0, .34)
    rec = follow(np.array([sum(np.exp(-max(0, f - t) / 3) * (f >= t) for t, _ in SHOTS) for f in F]) / 1.6, 2.2, .5)  # 連射の反動
    kick = {s: np.array([sum(np.exp(-max(0, f - t) / 1.6) * (f >= t) for t, g in SHOTS if g == s) for f in F]) for s in "LR"}  # 砲の後座
    n = GAP * (COUNT - 1)
    # 頭の向き: 歩きながら左右を見回し、止まったら的へ振る。連射の間も 5° ゆっくり払う
    aim = curve(F, [(1, 0), (30, 9), (62, -9), (HALT - 4, 0), (HALT, 0), (BURST[0][0] - 4, BURST[0][1] + 2),
            (BURST[0][0] + n, BURST[0][1] - 3),
        (BURST[1][0] - 3, BURST[1][1] - 2), (BURST[1][0] + n, BURST[1][1] + 3), (BURST[2][0] - 6, BURST[2][1]), (BURST[2][0] + n, 0)])
    lag = follow(aim, 1.2, .6)  # 円盤は重いので、頭より遅れて回る
    end = B.com(FIT)[:2]
    mid = end + (0, .02)
    z = STEPS.creep(F, .3, 4, [(HALT + 3, mid + (0, .05)), (HALT + 20, mid), (BACK[0], mid), (STOP - 12, end), (END, end)], (0, .30))
    # 頭を振ったり起こしたりすると、後ろの重い円盤が動いて重心がずれる。その分は胴で打ち消さず、足の範囲の中で重心のほうを動かす
    up = 19 - 6 * brace  # 頭の前下がり: 歩きは 19°、撃つときは起こして 13°
    off = np.array([B.com(B.fk(rig.POSE | {"head": (u, 0, a)}))[:2] for u, a in zip(up, follow(aim, 2, .7))]) - end
    z = z + .9 * off * (1 - back)[:, None]
    C = pendulum(z, CH)
    W = Walker(B, rig.joints(), STEPS, LEGS)
    tw = W.twists(FIT, fit)
    P = []
    for i, f in enumerate(F):
        w, b = back[i], brace[i]
        p = {}
        put = poser(p, fit, w)
        put("pelvis", (1.0 * (1 - b) + .6 * jolt[i] - .9 * rec[i], 0, -2.5 * sw[i] + .06 * aim[i]))
        put("head", (up[i] + .8 * jolt[i] - 1.2 * rec[i], 0, .94 * aim[i] + 2.5 * sw[i]))
        put("disc", (2 * b - 1.6 * jolt[i] + 1.5 * rec[i], 0, .5 * (lag[i] - aim[i]) - 3 * sw[i]))
        for s, g in SIDE:
            rx = p["pelvis"][0] + p["head"][0]
            put(f"mount_{s}", (0, 0, 0))
            put(f"gun_{s}", (-rx + 5 + 5 * (1 - b), 0, 0, 0, .06 * min(1.2, kick[s][i]), 0))
        W.solve(f, p, C[i], -low[i] - .02 * jolt[i] - .012 * rec[i], W.upright(tw, w))
        P.append(p)
    return W.plan(F, P, CH)
