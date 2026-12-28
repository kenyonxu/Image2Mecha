"""動きの計画(描画はしない)。歩いて止まる → 腰を落とし、右手のライフルを水平に構える → 3 連射を 3 回 → 銃を下げて原画の姿勢に戻る。
frames() が、全コマの {関節: 角度と位置} と検査の数値を返す。
決め方: 足跡 → 倒れない重心の軌道(倒立振子) → 部品の重さから骨盤の位置を逆算 → 脚の逆運動学。
右腕は、銃の位置と向きを先に決めて逆運動学で解く(motion.reach)。体が揺れても銃口は目標を向いたまま。衝撃は減衰振動、上体と左腕の振りは 2 次遅れ。"""
import numpy as np
import rig
from motion import *
END = 330
SHOTS = [172, 176, 180, 206, 210, 214, 238, 242, 246]  # 3 連射 × 3(4 コマおき = 毎分 360 発)
WALK, BRACE, RISE = 130, (132, 162), (262, 304)  # 歩き終わり, 腰を落とす, 原画の姿勢へ戻る
# 銃を構えるコマ 2 つ, 下げるコマ 2 つ。腰を落とす前に上げ終え、腰が上がってから下げる(弾倉が、曲げた右ひざに当たらない)
AIM = (106, 142, 272, 312)
STAND, LOW, LEAN, CH = .16, .27, 13, 2.10  # 歩くとき・踏ん張るときに腰を下げる m, 踏ん張りの前傾°, 重心の高さ
B, FIT, LEGS, END_FOOT, _ = begin(rig)  # END_FOOT = 最後の足の置き方(原画)
STEPS = Steps(dict(L=(.64, 3.22, 8), R=(-.64, 3.12, -8)),
    [("R", 12, 32, (-.64, 2.36, -8)), ("L", 37, 57, (.64, 1.52, 8)), ("R", 62, 82, (-.72, .70, -8)), ("L", 87, 107, END_FOOT["L"]),
        ("R", 112, WALK, END_FOOT["R"])], sole=(-.319, .544), ah=rig.ANKLE_H * rig.DIM["foz"], lift=.16, half=.19)
LAND = [q[2] for q in STEPS.plan]
F = np.arange(1, END + 1)
# 銃の置き方(胸の座標)。FIT_GUN = 原画。CARRY = 歩くとき(筒先を下げ、ひざに当たらない高さ)。構えは、位置だけ胸に付き、向きは世界で決める
FIT_GUN = np.linalg.inv(FIT["chest"]) @ FIT["gun"]
# AIM_DIR: 銃の世界での角度(4° 内向き = 正面の一点を狙う)
CARRY, HOLD_AT, AIM_DIR = ((-1.66, -.42, .08), (14, 6, 2)), (-1.36, -.50, .22), (0, 0, 4)
ARM = [("shoulder_R", 0, -60, 60, 8, .03), ("shoulder_R", 1, 6, 55, 28, .05), ("shoulder_R", 2, -45, 45, -7, .05),
    ("elbow_R", 0, -125, 0, -52, .02), ("elbow_R", 1, -45, 25, -20, .05), ("elbow_R", 2, -35, 35, 8, .05),
    ("wrist_R", 0, -45, 45, -10, .05), ("wrist_R", 1, -35, 35, -5, .05), ("wrist_R", 2, -40, 40, 12, .05)]


def frames():
    fit = {k: six(v) for k, v in rig.POSE.items()}
    back = np.array([ramp(f, RISE[0] + 4, RISE[1]) for f in F])
    stride = np.interp(F, [1, 12, 32, 57, 82, 107, WALK, WALK + 22], [0, 0, -1, 1, -1, 1, 0, 0])
    swing = follow(stride, 1.2, .6)  # 脚の前後(+1 = 左足が前)と、それに遅れて付いてくる上体
    # +1 = 左足が浮いている(骨盤は浮いた側へ少し落ちる)
    air = follow(STEPS.gait(F)[1], 2.0, .8)
    low = curve(F, [(1, STAND - .02), (12, STAND), (104, STAND), (125, LOW - .03), (BRACE[1] - 2, LOW), (RISE[0], LOW), (RISE[1], 0)])
    lean = curve(F, [(1, 1), (12, 6), (WALK - 8, 6), (BRACE[1], LEAN), (RISE[0], LEAN), (RISE[1], fit["chest"][0])])
    brace = curve(F, [(1, 0), (BRACE[0], 0), (BRACE[1], 1), (RISE[0], 1), (RISE[1], 0)])
    jolt = rings(F, LAND, 2.6, .32)
    rec = rings(F, SHOTS, 2.4, .45)
    hit = rings(F, SHOTS, 5.0, .5)
    hang = follow(5 * jolt + 3 * rec, 1.7, .35)
    # 支点の計画 → 重心の軌道。踏ん張り中は少し前寄り、最後は原画の姿勢の重心の真下
    end = B.com(FIT)[:2]
    mid = sum(STEPS.center(s, END) for s in "LR") / 2
    fwd = mid + (0, -.06)
    z = STEPS.zmp(F, 6, [(BRACE[1] - 8, fwd), (RISE[0] + 2, fwd), (RISE[1] - 4, end), (END, end)])
    z[-12:] = end
    C = pendulum(z, CH)
    W = Walker(B, rig.joints(), STEPS, LEGS)
    tw = W.twists(FIT, fit)
    P = []
    arm = {j: fit[j].copy() for j in ("shoulder_R", "elbow_R", "wrist_R")}
    err = []
    for i, f in enumerate(F):
        w, b, sw, a = back[i], brace[i], swing[i], air[i]
        p = {"gun": fit["gun"]}
        put = poser(p, fit, w)
        # 前に出た足の側の腰が前へ、肩は逆へ(ねじりの釣り合い)
        put("pelvis", (2 + 6 * b, 1.6 * a, -4.5 * sw))
        put("chest", (0, -2.0 * a, 7.0 * sw - .7 * rec[i] + 3 * b))
        p["chest"][0] = lean[i] - 2 * b * (1 - w) + 1.8 * jolt[i] - .9 * rec[i]
        high = -low[i] - .035 * jolt[i] - .012 * rec[i]
        put("mast", fit["mast"][:3] + (1.0 * jolt[i] - .6 * hit[i], 0, 0))
        put("pauld_R", fit["pauld_R"][:3] + (-9 * b - 1.0 * hit[i], 0, 0))
        put("pauld_L", fit["pauld_L"][:3] + (-3 * b + 2 * sw, 0, 0))
        put("shoulder_L", (4 + 12 * sw * (1 - b) + 5 * b - hang[i], -25 - 8 * b, -3))
        put("elbow_L", (-14 + 5 * sw * (1 - b) - 12 * b - .8 * hang[i], 13 - 3 * b, -11))
        put("wrist_L", fit["wrist_L"][:3] + (4 * sw * (1 - b) - .5 * hang[i], 0, 0))  # 左腕は、長い筒がももに当たらない角度まで外へ開く
        # 右腕: 銃の置き方を決めてから解く。反動は銃を軸にそって押し戻し、筒先を少し上げる
        H = B.fk({"pelvis": (*p["pelvis"][:3], 0, 0, high), "chest": p["chest"]})
        k = ramp(f, AIM[0], AIM[1]) * (1 - ramp(f, AIM[2], AIM[3]))
        r = ramp(f, AIM[2], AIM[3])
        G = mix(H["chest"] @ local(*CARRY), H["chest"] @ FIT_GUN, r)
        A = local((H["chest"] @ (*HOLD_AT, 1))[:3], np.array(AIM_DIR) + (-1.3 * hit[i] - .5 * rec[i], 0, .5 * hit[i]))
        A[:3, 3] += A[:3, 1] * .045 * hit[i]
        G = mix(G, A, k)
        q = dict(p, pelvis=(*p["pelvis"][:3], 0, 0, high), **arm)
        q, e = reach(B, q, ARM, [("dir", "gun", (0, -1, 0), -G[:3, 1], 1.0), ("dir", "gun", (0, 0, 1), G[:3, 2], .5),
                ("at", "gun", (0, 0, 0), G[:3, 3], 1.2)])
        err.append(e)
        arm = {j: q[j].copy() for j in arm}
        u = ramp(f, AIM[3] - 12, AIM[3] + 6)
        for j in arm: p[j] = arm[j] * (1 - u) + fit[j] * u
        W.solve(f, p, C[i], high, {s: tw[s] * w for s in "LR"})
        P.append(p)
    return W.plan(F, P, CH, grip=np.array(err))
