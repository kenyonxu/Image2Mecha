"""動きの計画(描画はしない)。重い足取りで歩いて入る → 左手で盾の裏の取っ手を握り、左足を踏み込みながら大盾を肩から外して正面の地面へ突き立てる → 盾の横からライフルを 3 発 + 6 発連射 → 左足を引き、原画の姿勢に戻る。
frames() が、全コマの {関節: 角度と位置} と検査の数値を返す。
決め方: 足跡 → 倒れない重心の軌道(倒立振子) → 部品の重さから骨盤の位置を逆算 → 脚の逆運動学。盾と銃は世界座標で行き先を決め、腕の角度はそこから逆に解く。衝撃は減衰振動、腕の振りは 2 次遅れ。"""
import math
import numpy as np
import rig
from angle import axes
from motion import *
END = 324
SHOTS = [154, 158, 162, 176, 180, 184, 188, 192, 196]  # 発射コマ(4 コマおき = 毎秒 6 発)
PLANT, BACK = 133, (222, 274)  # 盾の下端が地面に当たるコマ, 原画の姿勢へ戻る
STOP, LIMIT = 300, .9942  # 重心が止まるコマ, 最後の姿勢での脚の伸びの上限(検査の上限は .995)
STAND, LOW = .13, .22  # 歩くとき・踏ん張るときに腰を下げておく m
CH = 2.3  # 重心の高さ(倒立振子の長さ)
O = {n: np.array(o, float) for n, _, o in rig.joints()}
B, FIT, LEGS, END_FOOT, _ = begin(rig)  # END_FOOT = 最後の足の置き方(原画)
F = np.arange(1, END + 1)
SHIELD, FOOT = np.array((.44, -1.40, 1.558)), 6.0
GUN = np.array((-.92, -.32, 2.40))  # 踏ん張りでの、盾の軸の位置(世界 m)と、銃の握りの位置(骨盤から横と前へ, 床からの高さ m)


class Feet(Steps):
    """体重を、足の中心より 8cm 内側に乗せる(脚を大きく開いた姿勢でも、反対の足が届く)。"""
    def center(s, k, f): return super().center(k, f) + (-.08 if k == "L" else .08, 0)


class Knee(Leg):
    """ひざが前へ曲がる脚。motion.Leg は、休みの姿勢がほぼまっすぐだと曲がる向きを決められず、ひざと足首の横のずれも見ないので、ここで厳密に解く。"""
    def __init__(s, knee, ankle):
        super().__init__(knee, ankle)
        k, a = s.k, s.a
        s.A, s.B = k[1] * a[1] + k[2] * a[2], k[2] * a[1] - k[1] * a[2]
        s.c = k @ k + a @ a + 2 * k[0] * a[0]
        s.top = math.sqrt(s.c + 2 * math.hypot(s.A, s.B))
    def solve(s, H, ankle, foot, twist=0.0, near=(None, None)):
        v = np.asarray(ankle, float) - H[:3, 3]
        L = np.linalg.norm(v)
        d = min(L, s.top * .9999)
        kn = math.atan2(s.B, s.A) + math.acos(max(-1, min(1, (d * d - s.c) / 2 / math.hypot(s.A, s.B))))
        X = eul((math.degrees(kn), 0, 0))
        u = s.k + X @ s.a
        w = v / L
        x = hinge(w, foot, twist)
        e = u / np.linalg.norm(u)
        y = square(np.array((1.0, 0, 0)), e)
        R1 = np.stack([w, x, np.cross(w, x)], 1) @ np.stack([e, y, np.cross(e, y)], 1).T
        return deg(H[:3, :3].T @ R1, near[0]), math.degrees(kn), deg((R1 @ X).T @ np.asarray(foot), near[1]), L / s.top


# 足跡: 1 歩 26 コマで足を運び、6 コマ両足で支える。最後の 2 つは、踏ん張りの踏み込みと、原画の位置への引き足
BRACE_FOOT = (.44, -.42, 10)
PLAN = [("R", 8, 34, (-.62, 1.40, -7), .10), ("L", 40, 66, (.50, .80, 6)), ("R", 72, 98, END_FOOT["R"]), ("L", 104, 128, BRACE_FOOT, .14),
    ("L", 228, 254, END_FOOT["L"], .10)]
# 全部の足跡(重心と脚の計算) / 歩きの 3 歩だけ(手足の振れを決め、動きの検査が見る範囲)
FEET, STEPS = (Feet(dict(L=(.56, 2.02, 6), R=(-.58, 2.26, -6)), q, sole=(-.583, .379), ah=FIT["ankle_L"][2, 3], lift=.12, half=.20)
    for q in (PLAN, PLAN[:3]))
LAND = [q[2] for q in FEET.plan]


def settle(W, fit, tw):
    """最後の姿勢。原画は脚がほぼ伸びきっている(左 99.83%・右 99.98%)ので、両脚が LIMIT 以下になるまで骨盤をずらして、ひざを曲げる。
    ずらし方は総当たりで選ぶ: どの関節も原画の位置から 59mm 以内で、原画のカメラで見たずれ(骨盤 + .35 × 両ひざ)が最小のもの。返り値 = (骨盤のずれ m, そのときの重心の x, y)"""
    A = axes(rig.FIT["camera"])[:2]
    best = None
    for x in np.arange(-.030, .0061, .003):
        for y in np.arange(.02, .0601, .004):
            v = np.array((x, y, 9.0))
            p = {k: q.copy() for k, q in fit.items()}
            # 両脚が上限以下になる、いちばん高い所
            for s in "LR":
                d = FIT[f"ankle_{s}"][:3, 3] - FIT[f"hip_{s}"][:3, 3]
                v[2] = min(v[2], d[2] + math.sqrt((LIMIT * W.ik[s].top) ** 2 - (d[0] - x) ** 2 - (d[1] - y) ** 2))
            p["pelvis"][3:6] += v
            H = B.fk({"pelvis": p["pelvis"]})["pelvis"]
            for s in "LR":
                a = FIT[f"ankle_{s}"]
                p[f"hip_{s}"][:3], k, p[f"ankle_{s}"][:3], _ = W.ik[s].solve(W.hip(s, H), a[:3, 3], a[:3, :3], tw[s])
                p[f"knee_{s}"][:3] = (k, 0, 0)
            M = B.fk(p)
            D = np.array([M[n][:3, 3] - FIT[n][:3, 3] for n in ("pelvis", "knee_L", "knee_R")])
            q = (np.linalg.norm(D, axis=1).max() > .059, float(np.linalg.norm(D @ A.T, axis=1) @ (1, .35, .35)))
            if best is None or q < best[0]: best = (q, v, B.com(M)[:2])
    return best[1:]


def recoil(f):
    """反動で銃が下がる割合。1 コマで下がり、ばねで戻る。連射では重なる。"""
    return sum(math.exp(-(f - t) / 2.6) for t in SHOTS if t <= f < t + 24)


def planted():
    """地面に突き立てた盾の世界行列。表の面(部品の +X)が正面を向き、上の端がわずかに手前へ寝る。黒い石突きの底は斜めに切られているので、その傾き FOOT だけ盾を回して、底の辺を床にぴったり付ける。"""
    x = np.array((.10, -1.0, .07))
    x /= np.linalg.norm(x)
    z = square(np.array((0, 0, 1.0)), x)
    y = np.cross(z, x)
    q = math.radians(FOOT)
    M = np.eye(4)
    M[:3, :3] = np.stack([x, y * math.cos(q) - z * math.sin(q), z * math.cos(q) + y * math.sin(q)], 1)
    M[:3, 3] = SHIELD
    return M


OPEN = {1: (22, 22), -1: (0, 0)}  # 腕を上げる・下げる途中で、脇を開く角度(右, 左)
DIP = .20  # 盾が体のそばを通る間、取っ手をさらに下げる量 m(ひじが曲がりきらない距離を保つ)
# 左手: 上げ始め, 取っ手の前に着く, 差し込み始め, 差し込み終わる / 抜き始め, 抜け終わる, 下ろし始め, 下ろし終わる。盾が肩から離れるのは、握っている間だけ
GRAB, LET = (72, 88, 97, 107), (262, 272, 282, 300)
# 盾を運ぶ途中で外へふくらませる量 m(立てるとき, 戻すとき。手と取っ手が、ももに当たらない量)と、ふくらみの形(2 = なだらかな山、大きいほど、最初に真横へ離れて最後に真横から戻る。盾が、吊る腕を突き抜けない)
ARC, BOW = (.24, .24), 8
# 大盾を下ろすと、重みが抜けた左の肩当てが上がる量: 外側を上へ °, 全体を上へ m。盾を吊る腕の先が、前へ出した上腕に当たらない量
PAD = (5, .05)
TURN = .2  # 盾は、吊る腕から離れるまで(道のりのこの割合まで)向きを変えない
SLOT = .30  # 差し込む前に、棒の軸に沿って手前で待つ距離 m
# 指のすき間に取っ手の棒が収まる位置と向き(手首の座標 m)。手の寸法と指の曲げから計算した値(tools/handfit.py)
HOLD, BAR = (np.array(q) for q in rig.BAR)
# 右の手首は、銃の後ろの枠が前腕の上にかぶさっているので、原画の角度(-6, 0, -4)から 10° ほどしか曲げられない
ARM_R = [("shoulder_R", 0, -75, 60, 10, .02), ("shoulder_R", 1, -5, 80, 30, .02), ("shoulder_R", 2, -50, 60, 10, .02),
    ("elbow_R", 0, -118, -4, -85, .01), ("elbow_R", 1, -22, 22, 0, .05), ("elbow_R", 2, -22, 22, 0, .05), ("wrist_R", 0, -14, 10, -4, .03),
    ("wrist_R", 1, -10, 10, 0, .03), ("wrist_R", 2, -14, 8, -4, .03)]
ARM_L = [("shoulder_L", 0, -95, 60, -30, .02), ("shoulder_L", 1, -80, 5, -36, .04), ("shoulder_L", 2, -60, 40, 0, .02),
    ("elbow_L", 0, -118, -4, -60, .02), ("elbow_L", 1, -22, 22, 0, .05), ("elbow_L", 2, -22, 22, 0, .05), ("wrist_L", 0, -40, 40, -10, .04),
    ("wrist_L", 1, -35, 35, 0, .04), ("wrist_L", 2, -35, 35, 0, .04)]


def frames():
    fit = {k: six(v) for k, v in rig.POSE.items()}
    back = np.array([ramp(f, *BACK) for f in F])
    W = Walker(B, rig.joints(), FEET, LEGS)
    W.ik = {k: Knee(O[v[1]], O[v[2]]) for k, v in LEGS.items()}
    tw = W.twists(FIT, fit)
    off, end = settle(W, fit, tw)  # 脚の解き方, 原画のひざの向き, 最後の姿勢での骨盤のずれと重心
    swing, air = STEPS.gait(F)
    # 脚の前後(+1 = 左足が前)・浮き(+1 = 左足が浮く)と、それに遅れて付いてくる上体と腕
    swing, air = follow(swing, 1.0, .6), follow(air, 2.0, .8)
    on = lambda a, b, c, d: np.array([ramp(f, a, b) * (1 - ramp(f, c, d)) for f in F])
    brace, lean, sh, gr, al = on(106, 134, 224, 266), on(106, 134, 214, 238), on(107, 131, 222, 261), on(112, 147, 222,
        262), on(*GRAB[:2], *LET[2:])
    low = curve(F, [(1, STAND), (104, STAND), (124, LOW), (214, LOW), (227, LOW + .035), (248, LOW + .035),
            (258, LOW + .02), (302, -off[2])])
    roll = curve(F, [(1, 0), (96, 0), (105, 5), (128, 4), (142, 0), (212, 0), (225, 5), (254, 6), (276, 0)])
    jolt = rings(F, LAND, 2.0, .34) + .8 * rings(F, [PLANT], 2.4, .34)
    rec = rings(F, SHOTS, 2.6, .5) * .5
    hang = follow(5 * jolt, 1.3, .35)
    # 盾を持ち上げる量。立てるときは最後の 7 コマで落とす
    lift = np.array([.34 * (1 - max(0, min(1, (f - PLANT + 7) / 7)) ** 2) * ramp(f, 107, 122) if f <= PLANT
            else .012 * abs(jolt[i]) * (f < 170) + .30 * ramp(f, 218, 236) * (1 - ramp(f, 240, 264)) for i, f in enumerate(F)])
    # 支点の計画 → 重心の軌道
    c = FEET.center
    mid = c("L", 150) * .5 + c("R", 150) * .5 + (0, .04)
    z = FEET.zmp(F, 7, [(131, c("L", 150) * .7 + c("R", 150) * .3), (PLANT + 9, mid), (212, mid), (END, end)])
    com = lambda: pendulum(z, CH)
    land = LAND[-1]
    Q = np.array([c("L", 300) * .95 + c("R", 300) * .05, c("L", 300) * .85 + c("R", 300) * .15, end, end])
    # 引いた左足で受け止めてから、最後の重心の真下へ
    z[land:] = np.stack([np.interp(F[land:], (land + 1, land + 10, land + 30, END), Q[:, i]) for i in range(2)], 1)
    bump = np.array([math.sin(math.pi * min(1, max(0, (f - land - 2) / (STOP - 6 - land)))) ** 2 for f in F])
    z += bump[:, None] * (end - com()[STOP - 1]) / pendulum(bump, CH)[STOP - 1]
    C = com()  # 止まり方: 重心が STOP でぴたりと止まるように、支点を行き過ぎさせる量を解く(式が線形なので 1 回で決まる)
    gz, gu, slot = on(80, 94, 277, 291), on(87, 98, 270, 281), SLOT * (1 - on(*GRAB[2:], *LET[:2]))
    P = []
    far = []
    R = {n: fit[n].copy() for n in ("shoulder_R", "elbow_R", "wrist_R")}
    L = {n: fit[n].copy() for n in ("shoulder_L", "elbow_L", "wrist_L")}
    near = fit["shield"][:3]
    for i, f in enumerate(F):
        w, b = back[i], brace[i]
        hips, body, arms = walk(swing[i] * (1 - b), air[i] * (1 - b), yaw=4, twist=6, arm=9, elbow=4.5)
        p = {}
        put = poser(p, fit, w)
        arm = lambda j, d: put(j, fit[j][:3] + d)
        put("pelvis", hips + (3 + 4 * b, roll[i], -9 * b))
        put("chest", body + (-1 + 8 * lean[i] + 1.8 * jolt[i] - 1.6 * rec[i], 0, -11 * b + 1.2 * rec[i]))
        high = -low[i] - .040 * jolt[i] - .012 * rec[i]
        for s, g in SIDE:
            a, e = arms[s]
            arm(f"shoulder_{s}", (a - .6 * hang[i], 4 if g < 0 else 0, 0))
            arm(f"elbow_{s}", (e - .8 * hang[i], 0, 0))
            arm(f"wrist_{s}", (0, 0, 0))
            up = sh[i] * (g > 0)
            arm(f"pauld_{s}", (.4 * a - .5 * hang[i], -PAD[0] * up, 0))
            p[f"pauld_{s}"][5] += PAD[1] * up
        arm("shield", (-.5 * hang[i], .5 * hang[i], 0))
        rest = {n: p[n].copy() for n in (*R, *L, "shield")}
        r = rig.RAIL
        zs = max(r["lo"][1], r["lo"][1] + (r["hi"][1] - r["lo"][1]) * sh[i] - lift[i] - DIP * 4 * sh[i] * (1 - sh[i]))
        z_ = r["park"] * (1 - gz[i]) + zs * gz[i]
        p["grip"] = np.array((0, 90 * gu[i], 0, 0, 0, 0))
        # 取っ手: ひじがレールの前から離れている間に下端まで滑らせて起こし、盾を立てながら上端へ。手の高さがほぼ変わらないように、持ち上げた分だけ下げる
        p["slide"] = np.array((0, 0, 0, 0, rig.rail(z_) - rig.rail(r["park"]), z_ - r["park"]))

        def blend(p):
            """歩きの腕と、銃・盾に合わせた腕の間。途中は脇を開いて、ももや胴をよける。"""
            for D, t, g in ((R, gr[i], 1), (L, al[i], -1)):
                for n in D: p[n] = rest[n] * (1 - t) + D[n] * t
                p[f"shoulder_{'R' if g > 0 else 'L'}"][1] += g * OPEN[g][int(f > PLANT)] * 4 * t * (1 - t)
        for turn in range(2):  # 腕と盾の位置で重心が変わるので 2 回
            blend(p)
            if turn:
                W.reach.pop()
                W.com.pop()
            M = W.solve(f, p, C[i], high, {s: tw[s] * w for s in "LR"})
            # 盾: 肩に吊った位置 → 正面の地面。いったん持ち上げ、最後の 7 コマで落とす
            H = M["pauld_L"] @ np.block([[eul(rest["shield"][:3]), (O["shield"] + rest["shield"][3:])[:, None]], [np.zeros((1, 3)), 1]])
            T = mix(H, planted(), sh[i], max(0.0, sh[i] - TURN) / (1 - TURN))
            T[2, 3] += lift[i]
            T[0, 3] += ARC[int(f > PLANT)] * (1 - abs(2 * sh[i] - 1) ** BOW)
            Q = np.linalg.inv(M["pauld_L"]) @ T
            near = np.array(deg(Q[:3, :3], near))
            p["shield"] = np.r_[near, Q[:3, 3] - O["shield"]]
            if gr[i] > 0:
                k = recoil(f)
                d = np.array((-.04, -1.0, .012 + .012 * k))
                d /= np.linalg.norm(d)
                p, _ = reach(B, {**p, **R}, ARM_R, [("at", "gun", (0, 0, 0), (*M["pelvis"][:2, 3], 0) + GUN - d * .040 * k, 1.0),
                        ("dir", "gun", (0, 0, -1), d, .8), ("dir", "gun", (0, -1, 0), (0, 0, 1), .25)], 8)
                R = {n: p[n].copy() for n in R}
            if al[i] > 0:  # 左手は、盾の裏の取っ手を握る。棒のまわりには自由に回れるので、位置と棒の向きだけを合わせる
                t = sh[i]
                h = T[:3, :3] @ np.array((r["hinge"] - r["arm"], rig.rail(zs) - slot[i], zs)) + T[:3, 3]
                way = T[:3, 0] * (.35 + .65 * t) - T[:3, 2] * (1 - t)
                p, miss = reach(B, {**p, **L}, ARM_L, [("at", "wrist_L", HOLD, h, 1.0), ("dir", "wrist_L", BAR, T[:3, 1], .5),
                        ("dir", "wrist_L", (0, 0, -1), way / np.linalg.norm(way), .10)], 10)
                L = {n: p[n].copy() for n in L}
                if slot[i] < .001 and turn:
                    far.append((miss, f, float(np.degrees(np.arccos(np.clip(B.fk(p)["wrist_L"][:3, :3] @ BAR @ T[:3, 1], -1, 1))))))
        blend(p)
        P.append(p)
    print("左手と取っ手",
        "  ".join(f"コマ {a}-{b}: ずれ 最大 {max(q)[0] * 1000:.0f}mm(コマ {max(q)[1]}) 棒の向きの差 {max(k[2] for k in q):.0f}°"
            for a, b in ((1, 133), (134, 214), (215, END)) for q in [[k for k in far if a <= k[1] <= b]] if q))
    return W.plan(F, P, CH)
