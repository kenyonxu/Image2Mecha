"""動きの計画(描画はしない)。歩いて止まる → 翼を後ろへ開き、体を左へひねって半身に構える → 長いライフルを 3 発 → 銃を下げ、翼をたたんで原画の姿勢に戻る。
frames() が、全コマの {関節: 角度と位置} と検査の数値を返す。
決め方: 足跡 → 倒れない重心の軌道(倒立振子) → 部品の重さから骨盤の位置を逆算 → 脚の逆運動学。
構え: 原画の足は左右に 2.1m 開いている。反動を足の並ぶ向きで受けるため、右足から左足へ向かう向き(左前)を撃つ。前へ出る銃の重さは、翼を後ろへ振って釣り合わせる。
ライフルは右手が握ったまま動かない。肩から見た手首の位置と銃の向きを決めると、肩・ひじ・手首の角度が 1 通りに決まる(rig.right)。体が揺れても銃口は目標を向いたまま。"""
import math
import numpy as np
import rig
from motion import *
END = 318
SHOTS = [154, 178, 202]  # 1 秒おきの単発
WALK, BRACE, RISE, STILL = 107, (107, 140), (216, 258), 284  # 歩き終わり, 構えるコマ, 原画の姿勢へ戻るコマ, 脚が伸びきって銃が収まるコマ
AIM = (112, 144, 214, 252)  # 銃を上げるコマ 2 つ, 下げるコマ 2 つ
STAND, DEEP, LOW, CH = .15, .42, .22, 2.10  # 歩くとき・足を大きく開いて踏み込むとき・構えるときに腰を下げる m, 重心の高さ
TURN = 46  # 撃つ向き(正面から左へ °)
LEAN = .04  # 構えている間、支点を撃つ向きへ寄せる m(つま先の前の縁までは 8cm)
B, FIT, LEGS, END_FOOT, AH = begin(rig)  # END_FOOT = 最後の足の置き方(原画), AH = 足首の高さ
# 床に着くのはつま先だけ(前後 12cm)
STEPS = Steps(dict(L=(.60, 2.95, 7), R=(-.60, 2.86, -7)),
    [("R", 10, 26, (-.60, 2.12, -7)), ("L", 30, 47, (.60, 1.36, 7)), ("R", 51, 68, (-.64, .66, -8)), ("L", 72, 90, END_FOOT["L"]),
        ("R", 97, WALK, END_FOOT["R"])], sole=(-.351, -.227), ah=AH, lift=.17, half=.070)
LAND = [q[2] for q in STEPS.plan]
F = np.arange(1, END + 1)
# 銃の置き方 = (右肩の軸から見た手首の位置 m, 銃の向き 3x3)。ひじは 45° 曲げると前腕の頭が上腕の箱につかえるので、腕はいつも伸ばし気味にして、肩を中心に振る
FIT_C = np.linalg.inv(FIT["chest"])
HANG = FIT_C[:3, :3] @ (FIT["wrist_R"][:3, 3] - FIT["shoulder_R"][:3, 3]), FIT_C[:3, :3] @ FIT["gun"][:3, :3]  # 原画の置き方(胸の座標)
# 構え: 肩から手首まで(撃つ向きへ, 下へ, 外へ) m。ひじは -28°、反動で 5cm 押されても -42°。手首は -24° で、前腕の先の輪(前へ 24° 傾いている)のまん中を通る
HOLD = (1.095, .42, .05)
# 銃を脚から離すために、腕を外へ開く °。銃を下ろすときは大きく開いて、曲がっている右ももの外を回し、脚が伸びてから原画の位置へ寄せる
OUT = [(1, 5), (AIM[2], 5), (231, 22), (248, 14), (STILL, 0), (END, 0)]
LIFT = .7  # 腕の振り上げのうち、肩当てと腕の付け根がひとかたまりで回る割合(残りは肩で回る)
# 構えたときの翼の開き °: 根元(角度 3) と、下半分の折れ。根元を 10° より深く回すと、翼の首の箱が肩当ての頂に沈んでいく(26° で 10cm)。残りは下半分で開く
WING, WLOW = dict(L=(10, 5, 0), R=(10, -10, -6)), 33
# 腰の横の板の、後ろのひれを上げる角度 °: 腰をいちばん深く下げたとき, 構えたとき。持ち上がったひざの白い角が、ひれに当たらない量
FIN = (14, 3)
AX = np.array((math.sin(math.radians(TURN)), -math.cos(math.radians(TURN)), 0))  # 撃つ向き(世界)
BARREL = np.array((0.0, -1.0, 0.0))
MUZZLE = np.array((0.0, -1.586, -.2745))  # 銃身の向きと銃口(銃の座標。銃は中心の面について左右対称)


class Twin(Walker):
    """ひざが二重関節の脚。上の軸 kblk の角度は、下の軸 knee に比例する(歯車でつながった 2 本の軸)。比例の残りと、横への小さな傾きは、原画の姿勢の値に合わせた定数。"""
    GEAR = .8

    def __init__(s, *a):
        super().__init__(*a)
        s.T, s.rounds = {}, (14, 4)  # 最初のコマは、重心の位置が決まりきるまで繰り返す
        for k in s.legs:
            u, v = (np.array(rig.POSE[f"{j}_{k}"][:3], float) for j in ("kblk", "knee"))
            s.T[k] = [u[0] - s.GEAR * v[0], u[1], v[1]]
            t = np.arange(-25, 100, .05)
            d = np.array([np.linalg.norm(s.chain(k, a)[0]) for a in t])
            i = int(d.argmax())
            s.T[k] += [t[i:][::-1], d[i:][::-1]]

    def chain(s, k, a):
        """下の軸の角度 a → (股から見た足首の位置, すねの向き)。どちらも、ももの座標。"""
        c, y1, y2 = s.T[k][:3]
        R = eul((s.GEAR * a + c, y1, 0))
        Q = R @ eul((a, y2, 0))
        return np.array(s.O[f"kblk_{k}"]) + R @ np.array(s.O[f"knee_{k}"]) + Q @ np.array(s.O[f"ankle_{k}"]), Q

    def frame(s, k, a):
        """下の軸の角度 a のとき、股から足首への向きを -z、ひざの軸を x とした座標系(ももの座標で)と、すねの向き。"""
        u, Q = s.chain(k, a)
        return s.cast(u / np.linalg.norm(u), np.array((1.0, 0, 0))), Q

    @staticmethod
    def cast(w, x):
        x = square(x, w)
        return np.stack([x, np.cross(-w, x), -w], 1)

    def limb(s, p, k, H, ankle, foot, twist):
        """股・ひざ(上の軸と下の軸)・足首の角度を p に書き、脚の伸び率を返す。"""
        t, d = s.T[k][3:]
        v = np.asarray(ankle, float) - H[:3, 3]
        L = float(np.linalg.norm(v))
        a = float(np.interp(L, d, t))
        U, Q = s.frame(k, a)
        R = s.cast(v / L, hinge(v / L, foot, twist)) @ U.T
        hip, knee, ankle = s.legs[k]
        p[hip], p[ankle] = deg(H[:3, :3].T @ R, s.near[k][0]), deg((R @ Q).T @ foot, s.near[k][1])
        p[knee], p[f"kblk_{k}"] = (a, s.T[k][2], 0), (s.GEAR * a + s.T[k][0], s.T[k][1], 0)
        return L / d[-1]

    def twist(s, k, M, hip):
        a, h = M[s.legs[k][2]], s.hip(k, M[s.pel])
        v = a[:3, 3] - h[:3, 3]
        return turn(a[:3, :3], (h[:3, :3] @ eul(hip) @ s.frame(k, rig.POSE[f"knee_{k}"][0])[0])[:, 0], v / np.linalg.norm(v))


def carry(C, tip, out=0.0, near=0.0):
    """原画の置き方から、腕と銃をひとかたまりで、肩のまわりに前へ tip°・外へ out° 起こし、手を肩へ near m 寄せた置き方。C = 胸の向き。"""
    Q = C @ eul((-tip, out, 0))
    return Q @ HANG[0] * (1 - near / np.linalg.norm(HANG[0])), Q @ HANG[1]


def rise(v):
    """胸の座標で、腕(肩から手首)が真下から前へ上がっている角度 °。"""
    return math.degrees(math.atan2(-v[1], -v[2]))


def between(a, b, t):
    """2 つの置き方の間。手は肩を中心に回す(まっすぐ動かすと、途中で肩に近づき、ひじが曲がりすぎる)。向きは球面補間。"""
    (u, A), (v, Z) = a, b
    l, m = np.linalg.norm(u), np.linalg.norm(v)
    w = max(math.acos(min(1.0, u @ v / l / m)), 1e-6)
    return (math.sin((1 - t) * w) * u / l + math.sin(t * w) * v / m) / math.sin(w) * (l + (m - l) * t), slerp(A, Z, t)


def frames():
    fit = {k: six(v) for k, v in rig.POSE.items()}
    zero = np.zeros(6)
    back = np.array([ramp(f, RISE[0] + 4, RISE[1]) for f in F])
    stride, step = STEPS.gait(F)
    swing = follow(stride, 1.5, .6)
    air = follow(step, 2.2, .8)  # 脚の前後(+1 = 左足が前)と、それに遅れて付いてくる上体 / +1 = 左足が浮いている
    low = curve(F, [(1, STAND - .02), (10, STAND), (76, STAND), (100, DEEP), (110, DEEP), (BRACE[1], LOW), (RISE[0], LOW), (STILL, 0)])
    brace = curve(F, [(1, 0), (BRACE[0], 0), (BRACE[1], 1), (RISE[0], 1), (RISE[1], 0)])
    jolt = rings(F, LAND, 2.8, .34)
    rec = rings(F, SHOTS, 1.9, .5)
    hit = rings(F, SHOTS, 4.2, .5)
    hang = follow(5 * jolt + 4 * rec, 1.7, .35)
    fan = follow(np.array([ramp(f, 114, 138) * (1 - ramp(f, RISE[0] + 2, RISE[1] - 10)) for f in F]), 1.5, .55)
    fan2 = follow(fan, 1.6, .5)
    sway = follow(3.0 * jolt - 2.2 * rec, 1.2, .3)  # 翼: 根元から先へ、遅れて開く
    tip = curve(F, [(1, 9), (74, 9), (90, 20), (AIM[0] + 4, 20), (AIM[1], 0), (END, 0)])
    wide = curve(F, OUT)  # 筒先を前へ上げる °。腰を深く下げる所で、銃口が床に当たらないように
    # 支点の計画 → 重心の軌道。構えている間は撃つ向きへ少し寄せ、最後は原画の姿勢の重心の真下
    end = B.com(FIT)[:2]
    mid = sum(STEPS.center(s, END) for s in "LR") / 2
    fwd = mid + AX[:2] * LEAN
    z = STEPS.zmp(F, 5, [(BRACE[1] - 4, fwd), (RISE[0] + 2, fwd), (RISE[1] - 2, end), (END, end)])
    z[RISE[1] - 3:] = end
    C = pendulum(z, CH)
    W = Twin(B, rig.joints(), STEPS, LEGS)
    tw = W.twists(FIT, fit)
    P = []
    side = np.cross(AX, (0, 0, 1))  # 撃つ向きの、右(機体の外)
    for i, f in enumerate(F):
        w, b, sw, a = back[i], brace[i], swing[i], air[i]
        p = {"gun": fit["gun"]}
        put = lambda j, v: p.__setitem__(j, np.r_[np.asarray(v, float)[:3] * (1 - w) + fit.get(j, zero)[:3] * w, fit.get(j, zero)[3:]])
        base = lambda j: fit.get(j, zero)[:3]
        # 歩き: 前に出た足の側の腰が前へ、肩と手は逆へ(motion.walk)。構え: 腰と胸を半分ずつ左へひねる
        hp, ct, am = walk(sw, a, yaw=5, twist=8, roll=1.5, lean=1.8, arm=15, elbow=6)
        put("pelvis", hp + (3 + 2 * b, 0, 20 * b))
        put("chest", ct + (4 + 2 * b + 1.8 * jolt[i] - 2.4 * rec[i], 0, 24 * b - 2.0 * rec[i]))
        high = -low[i] - .03 * jolt[i] - .012 * rec[i]
        put("head", (2 - 1.2 * jolt[i] + 1.6 * rec[i], 0, -3 * sw + 3 * b))
        put("pauld_L", base("pauld_L") + (1.5 * jolt[i] - 5 * b, -4 * b, 0))
        put("shoulder_L", (2 + am["L"][0] * (1 - b) + 24 * b - hang[i], -20 - 12 * b, 8))
        put("elbow_L", (-6 + am["L"][1] * (1 - b) - 26 * b - .9 * hang[i], 6, 2))
        put("wrist_L", base("wrist_L") + (0, 0, 0))
        for s, g in SIDE:
            put(f"wing_{s}", base(f"wing_{s}") + np.array(WING[s]) * fan[i] + (sway[i] - 4.0 * hit[i] * b, 0, 0))
            put(f"wlow_{s}", base(f"wlow_{s}") + (WLOW * fan2[i] + .8 * sway[i] - 6.0 * hit[i] * b, 0, 0))
            put(f"hau_{s}", base(f"hau_{s}") + (-1.6 * sway[i] + FIN[0] * max(0.0,
                        low[i] - STAND) / (DEEP - STAND) + FIN[1] * b + 3 * g * sw, 0, 0))
        # 右腕: 銃の置き方(歩くとき a、構え z)を決めてから解く。反動は、銃を軸にそって 5cm 押し戻し、筒先を少し上げる。腕を上げるときは、肩当てと腕の付け根も一緒に上へ回る(rig.roll)
        H = B.fk({"pelvis": (*p["pelvis"][:3], 0, 0, high), "chest": p["chest"]})["chest"]
        k = ramp(f, AIM[0], AIM[1]) * (1 - ramp(f, AIM[2], AIM[3]))
        r = ramp(f, AIM[2], AIM[3])
        a = carry(H[:3, :3], tip[i] - .2 * am["R"][0] - .8 * jolt[i], wide[i], .012 * (1 - r) * (1 - jolt[i]))
        z = AX * (HOLD[0] - .05 * hit[i]) + side * HOLD[2] - (0, 0, HOLD[1]), eul((0, 0, TURN)) @ eul((-2.6 * hit[i] - .8 * rec[i], 0, 0))
        v, R = between(a, z, k)
        u = LIFT * (rise(H[:3, :3].T @ v) - rise(HANG[0]))
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = R, H[:3, :3] @ rig.roll(u) + H[:3, 3] + v - R @ rig.WRIST_G
        p["shoulder_R"], p["elbow_R"], p["wrist_R"] = (np.array(q) for q in rig.right(H, G, u))
        put("pauld_R", base("pauld_R") + (-u - 3.0 * hit[i], 4 * b, 0))
        W.solve(f, p, C[i], high, {s: tw[s] * w for s in "LR"})
        P.append(p)
    return W.plan(F, P, CH)
