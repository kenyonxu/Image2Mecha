"""動きの計画(描画はしない)。歩いて止まる → 腰を落として前へ傾き、背中の筒を起こす → 撃つ → 原画の姿勢に戻る。
frames() が、全コマの {関節: 角度と位置} と検査の数値を返す。
決め方: 足跡 → 倒れない重心の軌道(倒立振子) → 部品の重さから骨盤の位置を逆算 → 脚の逆運動学。衝撃は減衰振動、腕の振りは 2 次遅れ。"""
import math
import numpy as np
import rig
from motion import *
END = 330
SHOTS = [("L", 196), ("R", 205), ("L", 236), ("R", 236)]  # (筒, 発射コマ)
WALK, BRACE, RISE = 148, (150, 180), (264, 306)  # 歩き終わり, 腰を落とす, 原画の姿勢へ戻る
AIM = (163, 187, 262, 292)  # 筒を起こすコマ 2 つ, 戻すコマ 2 つ
# 踏ん張り: 腰を下げる m(これより深いと、ももの裾が足の甲に当たる), 前傾, 骨盤の前傾, 筒の胸に対する後ろ・外の角度(甲板に当たらない範囲)
LOW, LEAN, PITCH, TILT, OUT = .20, 22, 20, 22, 14
# 肩当てが腕に付いて回る割合(前後の振り, 横へ開く分)。0 だと、腕を引いたときに上腕の耳が肩当ての小板へ 7cm 入る。前後を大きくすると、裏の六角の受けが肩輪に当たる
RIDE = (.35, .5)
STAND, SLIDE, CH = .13, .17, 1.95  # 歩くときに腰を下げておく m, 筒が反動で下がる m, 重心の高さ(倒立振子の長さ)
B, FIT, LEGS, END_FOOT, _ = begin(rig)  # END_FOOT = 最後の足の置き方(原画)
STEPS = Steps(dict(L=(.72, 2.77, 9), R=(-.72, 2.67, -9)),
    [("R", 14, 36, (-.72, 2.19, -9)), ("L", 42, 64, (.72, 1.57, 9)), ("R", 70, 92, (-.74, .95, -9)), ("L", 98, 120, END_FOOT["L"]),
        ("R", 126, 148, END_FOOT["R"])], sole=(-.682, .551), half=.425, ah=rig.ANKLE_H, lift=.12)
LAND = [q[2] for q in STEPS.plan]
F = np.arange(1, END + 1)


def drum(s, tilt, out):
    """筒を、胸に対して後ろへ tilt°・外へ out° の向きにする角度。"""
    g = 1 if s == "L" else -1
    t, o = math.radians(tilt), math.radians(out)
    a = Vector(np.array(rig.DRUM[1]) * (g, 1, 1))
    return np.array([math.degrees(v) for v in a.rotation_difference(Vector((g * math.sin(o), math.sin(t) * math.cos(o),
                math.cos(t) * math.cos(o)))).to_euler()])


def kick(f, hz, zeta, side=None):
    return sum(ring(f, t, hz, zeta) for s, t in SHOTS if side in (None, s))


def slide(f, side):
    """反動で筒が下がる量。2 コマで下がりきり、ばねと油圧でゆっくり戻る。"""
    return sum(SLIDE * (min(1, (f - t + 1) / 2) if f < t + 3 else math.exp(-(f - t - 3) / 7)) for s, t in SHOTS if s == side
        and t <= f < t + 40)


def frames():
    fit = {k: six(v) for k, v in rig.POSE.items()}
    back = np.array([ramp(f, RISE[0] + 4, RISE[1]) for f in F])
    swing, air = STEPS.gait(F)
    # 脚の前後(+1 = 左足が前)・浮き(+1 = 左足が浮く)と、それに遅れて付いてくる上体と腕
    swing, air = follow(swing, 1.1, .55), follow(air, 2.0, .8)
    low = curve(F, [(1, STAND - .02), (12, STAND), (118, STAND), (138, LOW - .02), (BRACE[1] - 2, LOW), (RISE[0], LOW), (RISE[1], 0)])
    lean = curve(F, [(1, 2), (14, 5), (WALK, 5), (BRACE[1], LEAN), (RISE[0], LEAN), (RISE[1], fit["torso"][0])])
    brace = curve(F, [(1, 0), (BRACE[0], 0), (BRACE[1], 1), (RISE[0], 1), (RISE[1], 0)])
    # wide: ももが外へ開く間だけ腕も開く(食い込み検査で決めた最小の角度)
    wide = curve(F, [(1, 0), (110, 0), (126, 1), (RISE[0], 1), (RISE[1], 0)])
    jolt = rings(F, LAND, 2.3, .32)
    rec = np.array([kick(f, 1.9, .30) for f in F])
    hang = follow(6 * jolt + 10 * rec, 1.6, .35)
    # 支点の計画 → 重心の軌道。踏ん張り中は前寄り、最後は原画の姿勢の重心の真下
    end = B.com(FIT)[:2]
    mid = sum(STEPS.center(s, END) for s in "LR") / 2
    fwd = mid + (0, -.10)
    z = STEPS.zmp(F, 7, [(BRACE[1] - 8, fwd), (RISE[0] + 2, fwd), (RISE[1] - 4, end), (END, end)])
    z[-12:] = end
    C = pendulum(z, CH)
    W = Walker(B, rig.joints(), STEPS, LEGS)
    tw = W.twists(FIT, fit)
    P = []
    pauld = {s: np.r_[np.array(rig.PAULD) * (1, g, g), 0, 0, 0] for s, g in SIDE}
    for i, f in enumerate(F):
        w, b, sw = back[i], brace[i], swing[i]
        p = {}
        put = poser(p, fit, w)
        hips, body, arms = walk(sw, air[i], arm=13, elbow=6.5)
        put("torso", body + (0, 0, 1.6 * (kick(f, 2.1, .3, "L") - kick(f, 2.1, .3, "R"))))
        p["torso"][0] = lean[i] + 2.2 * jolt[i] - 3 * rec[i]
        put("pelvis", hips + (3 + (PITCH - 3) * b, 0, 0))
        high = -low[i] - .045 * jolt[i] - .045 * rec[i]
        k = ramp(f, AIM[0], AIM[1]) * (1 - ramp(f, AIM[2], AIM[3]))
        for s, g in SIDE:
            a, e = np.array(arms[s]) * (1 - b)
            put(f"shoulder_{s}", (-8 + a - 28 * b - hang[i], g * (-30 - 6 * wide[i]), g * (11 - 5 * b)))
            put(f"elbow_{s}", (-15 + e + 9 * b - .8 * hang[i], g * (16 - 2 * wide[i]), g * 4 * (1 - b)))
            q = p[f"shoulder_{s}"] - (-6.5, g * -22, 0, 0, 0, 0)
            put(f"pauld_{s}", pauld[s] + np.r_[RIDE[0] * q[0], RIDE[1] * q[1], np.zeros(4)])
            t = k if s == "L" else ramp(f, AIM[0] + 3, AIM[1] + 3) * (1 - ramp(f, AIM[2], AIM[3]))
            A = fit[f"drum_{s}"][:3] * w * (1 - t) + drum(s, TILT + 2 * ring(f, AIM[1], 3, .3), OUT) * t
            A[0] += 1.2 * sum(ring(f, q, 3.2, .25) for q in LAND) * (1 - b)
            p[f"drum_{s}"] = np.r_[A, -(eul(A) @ (np.array(rig.DRUM[1]) * (g, 1, 1))) * slide(f, s) + fit[f"drum_{s}"][3:] * w]
        W.solve(f, p, C[i], high, {s: tw[s] * w for s in "LR"})
        P.append(p)
    return W.plan(F, P, CH)
