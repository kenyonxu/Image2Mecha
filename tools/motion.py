"""motion.py — 動きを力学と幾何で決める道具。勘でポーズを並べず、次の順に解く。
  1. 足跡(いつ・どこへ・どの向き)を決める           Steps
  2. 倒れない重心の軌道を倒立振子の式で解く            pendulum   x - (h/g) x'' = 支点
  3. 重さ(部品の体積)から骨盤の位置を逆算する          Body.com, Walker
  4. 骨盤と足から、股・ひざ・足首の角度を解く          Leg.solve, Walker
  5. 着地や発射の衝撃は減衰振動、腕の遅れは 2 次遅れ系   ring, follow
座標は rig.py と同じ(前 -Y, 上 +Z, 左 +X, m)。時間の単位はコマ。"""
import math
import bpy
import numpy as np
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Vector  # Vector は、機体の plan.py・anim.py が使う
from angle import bend, eul, local, square, world

FPS = 24
SIDE = ("L", 1), ("R", -1)  # 左右と、X の向き


def sm(t):
    """0→1 を加速度まで連続につなぐ(躍度最小の曲線)。"""
    t = min(1.0, max(0.0, t))
    return t * t * t * (10 - 15 * t + 6 * t * t)


def ramp(f, a, b):
    return sm((f - a) / (b - a))


def go(f, a, b, x, y):
    """a コマから b コマの間に、x から y へ。"""
    return x + (y - x) * ramp(f, a, b)


def ring(f, f0, hz, zeta, delay=0):
    """f0 コマ目の衝撃への減衰振動。最初の山が 1 になるようにそろえる。hz=固有振動数, zeta=減衰比(1 未満)。"""
    t = (f - f0 - delay) / FPS
    if t <= 0:
        return 0.0
    w = 2 * math.pi * hz
    d = math.sqrt(1 - zeta * zeta)
    tp = math.atan2(d, zeta) / (w * d)
    return math.exp(-zeta * w * t) * math.sin(w * d * t) / (math.exp(-zeta * w * tp) * math.sin(w * d * tp))


def rings(F, hits, hz, zeta):
    """hits のコマごとの衝撃を重ねた、F の全コマの列。"""
    return np.array([sum(ring(f, t, hz, zeta) for t in hits) for f in F])


def follow(x, hz, zeta):
    """2 次遅れ系で x を追う列。腕や頭が胴に遅れて付いてくる動き。"""
    w = 2 * math.pi * hz
    n = 8
    dt = 1 / FPS / n
    x = np.asarray(x, float)
    y, v, out = x[0], 0 * x[0], []
    for i in range(len(x)):
        a = x[max(i - 1, 0)]
        for k in range(n):
            u = a + (x[i] - a) * (k + 1) / n
            v = v + (w * w * (u - y) - 2 * zeta * w * v) * dt
            y = y + v * dt
        out.append(y)
    return np.array(out)


def pendulum(p, h, dt=1 / FPS, g=9.81):
    """床反力の中心(支点)の列 p から、その支点で釣り合う重心の列を解く(線形倒立振子)。両端は支点の真上で静止。p は (コマ) か (コマ, x と y)。"""
    p = np.asarray(p, float)
    if p.ndim > 1: return np.stack([pendulum(v, h, dt, g) for v in p.T], 1)
    n = len(p)
    k = h / g / dt ** 2
    A = np.zeros((n, n))
    i = np.arange(1, n - 1)
    A[i, i] = 1 + 2 * k
    A[i, i - 1] = A[i, i + 1] = -k
    A[0, 0] = A[-1, -1] = 1
    return np.linalg.solve(A, p)


def support(x, h, dt=1 / FPS, g=9.81):
    """重心の列 → 床反力の中心。検査用(pendulum の逆)。"""
    x = np.asarray(x, float)
    a = np.zeros_like(x)
    a[1:-1] = (x[2:] - 2 * x[1:-1] + x[:-2]) / dt ** 2
    return x - h / g * a


# ---------------------------------------------------------------- 足跡
class Steps:
    """start={足: (x, y, 向き°)}, plan=[(足, 上げるコマ, 着くコマ, (x, y, 向き°)[, 高さ])]。sole=(つま先 y, かかと y)(足首から), ah=足首の高さ, half=足裏の幅の半分, roll=かかとを上げ、つま先から下ろす傾きの倍率(球の足は 0)。"""
    def __init__(s, start, plan, sole=(-.7, .75), ah=.34, lift=.20, half=.44, roll=1.0):
        s.start, s.plan, s.sole, s.ah, s.lift, s.half, s.roll = start, plan, sole, ah, lift, half, roll

    def foot(s, k, f):
        """足首の (位置, 向き°, 上下の傾き°)。浮いている間だけ動き、接地中は 1mm も動かない。"""
        c = np.array(s.start[k], float)
        for q in s.plan:
            if q[0] != k or f <= q[1]:
                continue
            t = min(1, (f - q[1]) / (q[2] - q[1]))
            g = np.array(q[3], float)
            h = q[4] if len(q) > 4 else s.lift
            if t >= 1:
                c = g
                continue
            e = sm(min(1, max(0, (t - .10) / .82)))
            p = c + (g - c) * e
            tilt = 9 * math.sin(math.pi * min(1, t / .45)) * (t < .45) - 7 * math.sin(math.pi * min(1, max(0, (t - .55) / .45))) * (t > .55)
            tilt *= s.roll
            r = math.radians(tilt)
            low = min(-s.ah * math.cos(r) + y * math.sin(r) for y in s.sole)
            z = -low + h * math.sin(math.pi * t) ** 1.3 * (1 if t < .5 else 1 - .25 * (2 * t - 1))
            return np.array((p[0], p[1], z)), p[2], tilt
        return np.array((c[0], c[1], s.ah)), c[2], 0.0

    def ground(s, k, f):
        return not any(q[0] == k and q[1] < f < q[2] for q in s.plan)

    def center(s, k, f):
        """足裏の中心(床面)。"""
        p, yaw, _ = s.foot(k, f)
        a = math.radians(yaw)
        m = sum(s.sole) / 2
        return np.array((p[0] - m * math.sin(a), p[1] + m * math.cos(a)))

    def corners(s, k, f):
        """足裏の四隅(床面)。"""
        p, yaw, _ = s.foot(k, f)
        R = eul((0, 0, yaw))[:2, :2]
        return np.array([p[:2] + R @ np.array((x, y)) for x in (-s.half, s.half) for y in s.sole])

    def zmp(s, frames, shift=9, extra=()):
        """支点の計画。片足のときはその足の中心、両足のときは次の支え足へ移す。最初と最後は 2 点の中央。extra=[(コマ, (x, y))] で追加の通過点。最後のコマの点を extra に書けば、中央の代わりにそこで終わる。"""
        K = []
        feet = list(s.start)
        mid = lambda f: sum(s.center(k, f) for k in feet) / len(feet)
        K.append((frames[0], mid(frames[0])))
        for i, (k, a, b, *_) in enumerate(s.plan):
            o = [j for j in feet if j != k]
            c = sum(s.center(j, (a + b) / 2) for j in o) / len(o)
            if not i:
                K.append((a - shift, mid(a - shift)))
            K += [(a - 1, c), (b, c)]
        e = s.plan[-1][2] if s.plan else frames[0]
        K += [(e + shift * 1.4, mid(e + 1))] + [(frames[-1], mid(frames[-1]))] * all(f < frames[-1] for f, _ in extra)
        K = sorted(K + [(f, np.asarray(p, float)) for f, p in extra], key=lambda q: q[0])
        t = [q[0] for q in K]
        P = np.array([q[1] for q in K])
        return np.stack([np.interp(frames, t, P[:, i]) for i in range(2)], 1)

    def creep(s, frames, inset=.25, shift=4, extra=(), lean=(0, 0)):
        """脚が 3 本以上の機体の、支点の計画。体の真下(全部の足の平均)にできるだけ近く、接地している足を結んだ範囲から inset m 内側へ入った点。床に着くのが 2 本だけのとき(対角の足を同時に運ぶ歩き)は、2 本を結んだ線の上。浮く脚の組が変わる間は、前後 shift コマでならして移す。lean = 体の真下を、足の平均からずらす量(m。後ろが重い機体なら後ろへ)。extra は zmp と同じ。"""
        K = []
        T = sorted({frames[0], frames[-1], *(t for q in s.plan for t in (q[1] + 1, (q[1] + q[2]) / 2, q[2] - 1)),
                *(t for q in s.plan for t in (q[1] - shift, q[2] + shift) if s.stands(t))})
        for f in T:
            C = np.array([s.center(k, f) for k in s.start])
            G = C[[s.ground(k, f) for k in s.start]]
            p = C.mean(0) + lean
            if len(G) == 2:
                d = G[1] - G[0]
                p = G[0] + d * np.clip((p - G[0]) @ d / (d @ d), 0, 1)
            else:
                H, c = hull2(G), G.mean(0)
                for _ in range(60):  # 縁から inset 内側へ入るまで、範囲の重心へ寄せる
                    if margin(p, H) >= min(inset, margin(c, H) * .95): break
                    p = p + (c - p) * .05
            K.append((f, p))
        last = [f for f, _ in extra]
        K = sorted([k for k in K if not last or k[0] < min(last)] + [(f, np.asarray(p, float)) for f, p in extra], key=lambda q: q[0])
        P = np.array([p for _, p in K])
        return np.stack([np.interp(frames, [f for f, _ in K], P[:, i]) for i in range(2)], 1)

    def stands(s, f):
        """全部の足が床に着いているか。"""
        return all(s.ground(k, f) for k in s.start)

    def gait(s, frames, L="L", R="R", fade=(-8, 16)):
        """歩きの調子 (前後, 浮き)。前後: +1 = 左足がいちばん前, -1 = 右足が前。浮き: +1 = 左足が浮いている, -1 = 右足が浮いている。最後の着地の前後(fade コマ)で 0 へ消える。L, R = 比べる足(4 脚・6 脚なら左右の前足)。"""
        e = s.plan[-1][2]
        d = np.array([s.center(R, min(f, e))[1] - s.center(L, min(f, e))[1] for f in frames])
        return (d / max(np.abs(d).max(), 1e-6) * np.array([1 - ramp(f, e + fade[0], e + fade[1]) for f in frames]),
            np.array([(not s.ground(L, f)) * 1.0 - (not s.ground(R, f)) for f in frames]))


def march(teams, spot, end, stride, near, start, swing, both):
    """2 組の脚を交互に 3 歩ずつ運ぶ足跡(Steps の plan)。最初の組は半歩で始め、最後の 1 歩で end(原画の足の位置)へそろう。teams = 同時に運ぶ脚の組, spot(足, 残りの距離 m) → 足の置き場所, stride = 1 歩の長さ m,
    near = 最後の 1 歩の前に残す距離 m, start = 歩き始めのコマ, swing・both = 足を運ぶ・全部の脚で支えるコマ数。"""
    out, t, left = [], start, [2.5 * stride + near] * 2
    for i in range(6):
        n = i % 2
        left[n] -= stride * (1 if i else .5)
        out += [(k, t, t + swing, end[k] if i > 3 else spot(k, left[n])) for k in teams[n]]
        t += swing + both
    return out


def walk(sw, air=0.0, yaw=4.5, twist=7.0, roll=1.6, lean=2.0, arm=12, elbow=5):
    """歩くときの体の向き(度)。sw, air は Steps.gait の値(遅れを付けるなら follow を通す)。符号を手で書くと間違えやすいので、ここで決める。
    骨盤: 前に出た足の側が前へ回り、浮いた足の側が下がる。胸: 骨盤と逆にねじれて釣り合う。腕: 同じ側の足と逆に振れ、前に来た腕のひじが深く曲がる。
    返り値: 骨盤 (rx, ry, rz), 骨盤に対する胸 (rx, ry, rz), {L, R: (肩の rx, ひじの rx)}"""
    return np.array((0, roll * air, -yaw * sw)), np.array((0, -lean * air, twist * sw)), {s: (arm * g * sw, elbow * g * sw)
        for s, g in SIDE}


# ---------------------------------------------------------------- 骨格の計算(描画を通さず numpy で解く)
def six(v):
    """(角度 3) か (角度 3, 位置のずれ 3) → 6 つ組。"""
    return np.r_[np.asarray(v, float), np.zeros(6 - len(v))]


def poser(p, fit, w):
    """姿勢 p に関節の値を書く関数。値を、原画の姿勢 fit(6 つ組の表)へ w(0〜1)だけ寄せて書く。"""
    def put(j, v): p[j] = six(v) * (1 - w) + fit.get(j, np.zeros(6)) * w
    return put


def deg(R, near=None):
    """回転行列 → XYZ オイラー(度)。near を渡すと、連続する側の値を選ぶ。"""
    M = Matrix(np.asarray(R).tolist())
    e = M.to_euler("XYZ", Euler([math.radians(a) for a in near], "XYZ")) if near is not None else M.to_euler("XYZ")
    return tuple(math.degrees(a) for a in e)


def slerp(A, Z, t):
    """2 つの向き(3x3)の間。最短の回転で t(0〜1)だけ進む。"""
    q = [Matrix(np.asarray(R).tolist()).to_quaternion() for R in (A, Z)]
    return np.array(q[0].slerp(q[1], t).to_matrix())


def mix(A, Z, t, q=None):
    """2 つの置き方(4x4)の間。位置は直線で t、向きは最短の回転で q(書かなければ t)まで進む。"""
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = slerp(A[:3, :3], Z[:3, :3], t if q is None else q), A[:3, 3] * (1 - t) + Z[:3, 3] * t
    return M


def hinge(w, foot, twist):
    """ひざの軸の向き: 足の横の向きを、股から足首への向き w に直角に直し、w のまわりに twist° 回す。"""
    x, q = square(np.asarray(foot)[:, 0], w), math.radians(twist)
    return x * math.cos(q) + np.cross(w, x) * math.sin(q)


def turn(foot, a, w):
    """hinge の向きが a になる twist °。"""
    x = square(np.asarray(foot)[:, 0], w)
    return math.degrees(math.atan2(np.cross(x, a) @ w, x @ a))


class Leg:
    """股(3 軸)・ひざ(1 軸)・足首(3 軸)の逆運動学。knee, ankle = 直立姿勢での、親からの位置。ひざや足首の軸が股の真下から横へずれていてもよい。"""
    def __init__(s, knee, ankle):
        s.k, s.a = np.asarray(knee, float), np.asarray(ankle, float)
        s.l1, s.l2 = np.hypot(*s.k[1:]), np.hypot(*s.a[1:])
        s.t1 = math.atan2(s.k[1], -s.k[2])
        s.t2 = math.atan2(s.a[1], -s.a[2])
        s.reach = s.l1 + s.l2
        s.prev = None
        s.side = float(s.k[0] + s.a[0])  # side: 股から見た足首の横のずれ。ひざを曲げても変わらない

    def solve(s, H, ankle, foot, twist=0.0, near=(None, None)):
        """H=股関節の世界行列(回転は骨盤), ankle=足首の位置, foot=足の世界の向き(3x3), twist=ひざの向きを股と足首を結ぶ線まわりに回す角度(°)。(股の角度, ひざの角度, 足首の角度, 伸び率) を返す。"""
        v = np.asarray(ankle, float) - H[:3, 3]
        L = np.linalg.norm(v)
        flat = math.sqrt(max(L * L - s.side ** 2, 1e-9))
        d = min(max(flat, abs(s.l1 - s.l2) * 1.02), s.reach * .9985)
        w = v / L
        x = hinge(w, foot, twist)
        W = np.stack([x, np.cross(-w, x), -w], 1)
        t = math.atan2(s.side, d)
        W = W @ np.array(((math.cos(t), 0, math.sin(t)), (0, 1, 0), (-math.sin(t), 0, math.cos(t))))  # 横のずれの分だけ、脚の面を傾ける
        b = math.acos((s.l1 ** 2 + d * d - s.l2 ** 2) / (2 * s.l1 * d))
        g = math.acos((s.l1 ** 2 + s.l2 ** 2 - d * d) / (2 * s.l1 * s.l2))
        bend = 1 if s.t1 > s.t2 else -1  # もも側の開き, ひざの内角, ひざの曲がる向き
        th = bend * b - s.t1
        kn = -bend * (math.pi - g) - (s.t2 - s.t1)
        rx = lambda a: np.array(((1, 0, 0), (0, math.cos(a), -math.sin(a)), (0, math.sin(a), math.cos(a))))
        R1 = W @ rx(th)
        R2 = R1 @ rx(kn)
        return deg(H[:3, :3].T @ R1, near[0]), math.degrees(kn), deg(R2.T @ np.asarray(foot), near[1]), flat / s.reach

    def upright(s, H, ankle, foot):
        """脚の面が垂直に立つ(ひざが横へ倒れない)ときの、solve の twist。横へ張り出した脚で、足を床に置いたまま体が進むときに使う。"""
        w = np.asarray(ankle, float) - H[:3, 3]
        w /= np.linalg.norm(w)
        a = np.cross((0, 0, 1.0), -w)
        return turn(foot, a if a @ np.asarray(foot)[:, 0] > 0 else -a, w)

    def twist(s, H, ankle, foot, hip):
        """股の角度 hip で決まっているひざの向きを、solve の twist に直す。"""
        v = np.asarray(ankle, float) - H[:3, 3]
        return turn(foot, (H[:3, :3] @ eul(hip))[:, 0], v / np.linalg.norm(v))


def linked(P, link):
    """姿勢の列 P の、連動する関節の角度を埋めて返す(P を書き換える)。link = rig.LINK = {関節: (元の関節, 割合[, 定数 °])}。角度 = 元の関節の曲がり(angle.bend)× 割合 + 定数。"""
    for p in P:
        for n, (a, k, *z) in link.items(): p[n] = (bend(p.get(a, (0, 0, 0))) * k + sum(z), 0.0, 0.0)
    return P


class Body:
    """関節の表と部品の重さ。joints=[(名前, 親, 位置)]。heft={関節の名前(_L _R なし): 見かけの比重}。書かない関節は 1(機械がつまった部分)。中が空の翼や外板は 1 より小さく、鋼のかたまりの銃は大きくする。"""
    def __init__(s, joints, heft=None, link=None):
        s.J = list(joints)
        s.mass = {}
        s.heft = heft or {}
        s.link = link or {}

    def weigh(s, objs):
        """objs={関節: Blender の関節}。直下の部品の体積と重心を測り、見かけの比重 heft を掛けて重さにする。"""
        for n, e in objs.items():
            for o in e.children:
                if o.type == "MESH" and o.name.endswith("_geo"):
                    me = o.data
                    V = np.empty(len(me.vertices) * 3, np.float32)
                    me.vertices.foreach_get("co", V)
                    V = V.reshape(-1, 3).astype(float) * np.array(o.scale)
                    me.calc_loop_triangles()
                    T = np.empty(len(me.loop_triangles) * 3, np.int32)
                    me.loop_triangles.foreach_get("vertices", T)
                    a, b, c = (V[T[i::3]] for i in range(3))
                    v = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
                    m = abs(v.sum()) * s.heft.get(n.split("_")[0], 1.0)
                    s.mass[n] = (m, ((a + b + c) / 4 * v[:, None]).sum(0) / v.sum())
        return sum(m for m, _ in s.mass.values())

    def fk(s, pose):
        """pose={関節: (角度 3) か (角度 3, 位置のずれ 3)}。世界行列を返す。連動する関節(link)の角度は、元の関節から決める。"""
        return world(s.J, linked([dict(pose)], s.link)[0] if s.link else pose)

    def com(s, M):
        q = [(m, M[n][:3, :3] @ c + M[n][:3, 3]) for n, (m, c) in s.mass.items() if n in M]
        return sum(m * x for m, x in q) / sum(m for m, _ in q)


def reach(body, pose, dofs, goals, iters=14, damp=.04):
    """腕などの逆運動学(減衰最小二乗)。pose を書き換えて返す。
    dofs=[(関節, 成分 0〜2, 下限°, 上限°, 楽な角度°, 楽な角度へ戻す強さ)]。前のコマの角度から始めると、動きが滑らかにつながる。
    goals=[("at", 関節, 関節内の点, 世界の点, 重み) / ("dir", 関節, 関節内の向き, 世界の向き, 重み)]。例: 銃口を目標へ向けたまま、体の揺れを腕で吸収する。返り値 = (pose, 位置の誤差 m の最大)。"""
    P = {n: (p, o) for n, p, o in body.J}
    names = sorted({d[0] for d in dofs} | {g[1] for g in goals})
    def chain(n):
        r = []
        while n:
            r.append(n)
            n = P[n][0]
        return r[::-1]
    need = []
    [need.append(k) for n in names for k in chain(n) if k not in need]
    mov = {d[0] for d in dofs}
    Q = {n: six(pose.get(n, (0, 0, 0))) for n in need}
    fixed = {n: local(P[n][1], Q[n]) for n in need if n not in mov}
    def fk():
        M = {}
        for n in need:
            A = fixed[n] if n in fixed else local(P[n][1], Q[n])
            M[n] = M[P[n][0]] @ A if P[n][0] else A
        return M
    def err():
        M = fk()
        e = []
        for kind, n, v, w, k in goals:
            e.append(((M[n][:3, :3] @ np.asarray(v, float) + (M[n][:3, 3] if kind == "at" else 0)) - np.asarray(w, float)) * k)
        return np.concatenate(e)
    lo, hi, mid, soft = (np.array([d[i] for d in dofs], float) for i in (2, 3, 4, 5))
    get = lambda: np.array([Q[d[0]][d[1]] for d in dofs])
    def put(x):
        for d, a in zip(dofs, x): Q[d[0]][d[1]] = a
    x = np.clip(get(), lo, hi)
    put(x)
    for _ in range(iters):
        e = err()
        J = np.empty((len(e), len(x)))
        for i in range(len(x)):
            y = x.copy()
            y[i] += .2
            put(y)
            J[:, i] = (err() - e) / .2
        A = np.vstack([J * 57.3, np.diag(soft), np.eye(len(x)) * damp])
        b = np.r_[-e, soft * np.radians(mid - x), np.zeros(len(x))]
        free = np.ones(len(x), bool)
        # 限度に当たっていて、さらに外へ行こうとする成分は止め、残りで解き直す(止めずに切り捨てるだけだと、ほかの関節が代わりに動かず、そこで行き詰まる)
        while True:
            s = np.zeros(len(x))
            s[free] = np.degrees(np.linalg.lstsq(A[:, free], b, rcond=None)[0])
            out = free & (((x <= lo) & (s < 0)) | ((x >= hi) & (s > 0)))
            if not out.any() or out.sum() == free.sum(): break
            free &= ~out
        s = s * min(1, 25 / max(np.abs(s).max(), 1e-9))
        x = np.clip(x + s, lo, hi)
        put(x)
        if np.abs(s).max() < .01: break
    for n in mov: pose[n] = Q[n]
    M = fk()
    return pose, max([float(np.linalg.norm(M[n][:3, :3] @ np.asarray(v, float) + M[n][:3, 3] - w)) for k, n, v, w, _ in goals if k == "at"]
        or [0.0])


class Walker:
    """足跡どおりに足を置いたまま、重心が計画の位置に来るように骨盤の横位置と両脚の角度を解く。
    joints=rig.joints(), steps=Steps, legs={足: (股, ひざ, 足首) の関節名}, pelvis=脚の付け根の親。"""
    def __init__(s, body, joints, steps, legs, pelvis="pelvis"):
        s.b, s.st, s.legs, s.pel = body, steps, legs, pelvis
        s.O = {n: o for n, _, o in joints}
        s.ik = {k: Leg(s.O[v[1]], s.O[v[2]]) for k, v in legs.items()}
        s.near = {k: (None, None) for k in legs}
        s.xy, s.rounds = None, (3, 3)  # rounds = 重心を合わせる繰り返しの回数(最初のコマ, ほかのコマ)
        s.reach, s.slip, s.com = [], 0.0, []

    def hip(s, k, H):
        """骨盤の世界行列 H のときの、股関節の世界行列。"""
        h = H.copy()
        h[:3, 3] = (H @ np.r_[s.O[s.legs[k][0]], 1])[:3]
        return h

    def twist(s, k, M, hip):
        """世界行列の表 M と股の角度から、今のひざの向き(solve の twist)を読む。"""
        a = M[s.legs[k][2]]
        return s.ik[k].twist(s.hip(k, M[s.pel]), a[:3, 3], a[:3, :3], hip)

    def twists(s, M, pose):
        """全部の脚の twist。M と pose は同じ姿勢(世界行列の表と、関節の角度の表。書かない関節は 0 度)。"""
        return {k: s.twist(k, M, pose.get(v[0], (0, 0, 0))[:3]) for k, v in s.legs.items()}

    def upright(s, tw, w):
        """脚の面を垂直に立て、w(0〜1)だけ原画のひざの向き tw へ寄せる、solve の twist。"""
        return {k: (lambda h, q, R, k=k: s.ik[k].upright(h, q, R) * (1 - w) + tw[k] * w) for k in s.legs}

    def limb(s, p, k, H, ankle, foot, twist):
        """脚 1 本を解いて p に書き、伸び率を返す。"""
        a, b, c = s.legs[k]
        p[a], kn, p[c], e = s.ik[k].solve(H, ankle, foot, twist, s.near[k])
        p[b] = (kn, 0, 0)
        return e

    def solve(s, f, p, goal, high, twist=None):
        """f コマ目。p=上半身まで決めた姿勢(書き換える), goal=重心の (x, y), high=骨盤の上下のずれ。twist={足: 角度 °、または (股の行列, 足首の位置, 足の向き) → 角度 の関数}。"""
        s.xy = np.array(goal, float) if s.xy is None else s.xy
        r = np.asarray(p.get(s.pel, (0, 0, 0)), float)[:3]
        for _ in range(s.rounds[bool(s.com)]):  # 脚と腕の形で重心が変わるので反復
            p[s.pel] = np.r_[r, s.xy, high]
            H = s.b.fk({s.pel: p[s.pel]})[s.pel]
            e = []
            for k in s.legs:
                q, yaw, tilt = s.st.foot(k, f)
                h, R, t = s.hip(k, H), eul((0, 0, yaw)) @ eul((tilt, 0, 0)), (twist or {}).get(k, 0)
                e.append(s.limb(p, k, h, q, R, t(h, q, R) if callable(t) else t))
            M = s.b.fk(p)
            c = s.b.com(M)
            s.xy = s.xy + goal - c[:2]
        s.near = {k: (p[v[0]], p[v[2]]) for k, v in s.legs.items()}
        s.slip = max([s.slip] + [float(np.linalg.norm(M[v[2]][:3, 3] - s.st.foot(k, f)[0])) for k, v in s.legs.items()])
        s.reach.append(max(e))
        s.com.append(c)
        return M

    def report(s, F, P, h):
        """検査の数値。実際の重心の動きから床反力の中心を逆算し、接地している足の範囲に入っているかを測る。"""
        C = np.array(s.com)
        q = np.stack([support(C[:, i], h) for i in range(2)], 1)
        m = [margin(q[i], hull2(np.concatenate([s.st.corners(k, f) for k in s.legs if s.st.ground(k, f)]))) for i, f in enumerate(F)]
        J = np.array([[a for k in P[0] for a in p[k][:3]] for p in P])
        return dict(reach=max(s.reach), stretch=np.array(s.reach), slip=s.slip, margin=np.array(m), com=C, support=q,
            speed=np.abs(np.diff(J, axis=0)).max(1))

    def plan(s, F, P, h, **more):
        """frames() の締めくくり: (連動する関節も埋めた姿勢の列, 検査の数値)。P = コマごとの姿勢, h = 1 コマの秒数, more = 検査の数値に足す物。"""
        P = linked([{k: tuple(v) for k, v in p.items()} for p in P], s.b.link)
        return P, s.report(F, P, h) | more


def begin(rig, legs=("",)):
    """計画の土台を、骨格と原画の姿勢から作る: (体 Body, 原画の姿勢の世界行列, 脚 {足: (股, ひざ, 足首)}, 最後の足の置き方 {足: (x, y, 向き°)} = 原画, 足首の高さの平均)。
    legs = 脚の名前の頭(2 脚は "" だけ。4 脚なら "f", "r" で、足の名前は fL, rL, fR, rR)。"""
    B = Body(rig.joints(), getattr(rig, "HEFT", None), getattr(rig, "LINK", None))
    M = B.fk(rig.POSE)
    L = {q + s: tuple(f"{q}{j}_{s}" for j in ("hip", "knee", "ankle")) for s in "LR" for q in legs}
    return B, M, L, {k: (*M[v[2]][:2, 3], deg(M[v[2]][:3, :3])[2])
        for k, v in L.items()}, float(np.mean([M[v[2]][2, 3] for v in L.values()]))


def curve(F, keys):
    """[(コマ, 値)] を躍度最小でつないだ、F の全コマの列。"""
    def at(f):
        for (a, x), (b, y) in zip(keys, keys[1:]):
            if f <= b:
                return x + (y - x) * ramp(f, a, b)
        return keys[-1][1]
    return np.array([at(f) for f in F])


def hull2(P):
    """2D 点の凸包(反時計回り)。"""
    P = sorted(map(tuple, P))
    h = []
    for Q in (P, P[::-1]):
        k = len(h)
        for p in Q:
            while len(h) - k > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        h.pop()
    return np.array(h)


def margin(p, poly):
    """点 p から多角形の縁までの距離。内側が正。"""
    a, b = poly, np.roll(poly, -1, 0)
    d = b - a
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return float((((np.asarray(p) - a) * n).sum(1)).min())


# ---------------------------------------------------------------- キーフレーム
def bake(o, path, frames, V, interp="LINEAR"):
    """列 V をまとめてキーにする(1 個ずつ打つより桁違いに速い)。path は rotation_euler(度で渡す) / location / scale / color など。"""
    V = np.asarray(V, float)
    V = V.reshape(len(frames), -1)
    V = np.radians(V) if path == "rotation_euler" else V
    if path == "rotation_euler":
        V = np.unwrap(V, axis=0)
    now = getattr(o, path)
    setattr(o, path, V[0] if hasattr(now, "__len__") else type(now)(V[0, 0]))
    o.keyframe_insert(path, frame=frames[0], **(dict(group=o.name) if isinstance(o, bpy.types.PoseBone) else {}))
    ad = o.id_data.animation_data
    full = path if o == o.id_data else o.path_from_id(path)  # 材質の入力など、持ち主が別にある物にも使える
    for fc in anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves:
        if fc.data_path == full:
            k = fc.keyframe_points
            k.add(len(frames) - len(k))
            k.foreach_set("co", np.stack([np.asarray(frames, float), V[:, fc.array_index]], 1).ravel())
            k.foreach_set("interpolation", [dict(CONSTANT=0, LINEAR=1, BEZIER=2)[interp]] * len(frames))
            fc.update()
            if len(k) != len(frames):
                raise ValueError(f"{path}: 近すぎるキーが {len(frames) - len(k)} 個、1 つにまとめられた。0.01 コマより広く空ける")


def show(o, spans, last):
    """spans=[(コマ, コマ)] の間(両端を含む)だけ見せる。描画だけでなく、.blend を開いた画面でも同じコマだけ出る。"""
    F, H = [-1], [True]
    for a, b in spans:
        F += [a - .5, b + .5]
        H += [False, True]
    for k in ("hide_render", "hide_viewport"): bake(o, k, F + [last + 99], H + [True], "CONSTANT")
