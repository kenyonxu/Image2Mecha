"""grasp.py — 手に物を握らせる計算(numpy だけで動く。rig.py からも使える)。手の寸法は hand.py と同じ。
握りの位置を手で打ち込むと、腕の姿勢を直すたびに手とずれる。ここでは逆に、手首から見て「手のひらに背が当たり、指の輪の中に収まる」握りの位置を求め、指は 1 関節ずつ、物に当たるまで曲げる。
  G = hold(w, half=(.038, .055), side=.106, tilt=12)      # w=手のひらの幅 m, half=握りの断面(左右, 前後)の半分, side=手首から握りの中心の面まで(手のひらの側へ m), tilt=手首を小指の側へ曲げる角度°(ピストル型の握りの寝かせ角になる)
  with P.moved(G["hand"]): hand(P, w, G["pose"], thumb=G["thumb"], spread=G["spread"])      # 手(手首の座標、左手の形)
  G["grip"]      握りの行列(手首の座標): 原点=断面の中心, x=手の甲側(左右), y=指先と反対の側(後ろ), z=人差し指の側(上)
  G["trigger"]   引き金の面の点(手首の座標): 伸ばした人差し指の腹が、握りの中心の面に来る所
手の座標: 原点=手首, 指先 -Z, 手の甲 +X, 親指の側 -Y。
図や原画から測った手(反対の手が見えている機体など)は、human() と同じ形の寸法表を書いて、w の代わりに渡す。関節の位置が G["joints"] に入るので、その点に節を置けば、反対の手と同じ寸法で握る手になる(例: projects/unit09)。"""
import math
import numpy as np
# 手のひらの幅が 84mm の人の骨の長さ mm: 中手骨, 基節, 中節, 末節(先の肉 3.8mm を含む)
BONE = dict(index=(68.1, 39.8, 22.4, 19.6), middle=(64.6, 44.6, 26.3, 21.2), ring=(58.0, 41.4, 25.7, 21.1), little=(53.7, 32.7, 18.1, 19.7),
    thumb=(46.2, 31.6, 25.5))
NAMES = {4: ("index", "middle", "ring", "little"), 3: ("index", "middle", "ring")}


def rot(a, ax):
    c, s, M = math.cos(math.radians(a)), math.sin(math.radians(a)), np.eye(4)
    i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[ax]
    M[i, i] = M[j, j] = c
    M[i, j], M[j, i] = -s, s
    return M


def oval(a, b, p=2.6, n=48):
    """角の丸い長方形(スーパー楕円)の輪郭。半幅 a, b。"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return np.c_[a * np.sign(c) * np.abs(c) ** (2 / p), b * np.sign(s) * np.abs(s) ** (2 / p)]


def away(P, G):
    """点 P から凸多角形 G(左回り)までの距離(中なら負。角の近くでは少し短めに出る)。"""
    E = np.roll(G, -1, 0) - G
    N = np.c_[E[:, 1], -E[:, 0]]
    N /= np.linalg.norm(N, axis=1)[:, None]
    return ((np.atleast_2d(P)[:, None] - G[None]) * N[None]).sum(2).max(1)


def human(w, n=4):
    """手のひらの幅 w m の、人の手の比の寸法表。hand.py の hand() と同じ式。w が寸法表なら、そのまま返す。
    root={指: 付け根 (x, y, z)}, bone={指: [骨の (長さ, 厚み)]}, palm=手のひらの面の x, w=手のひらの幅。手の座標 m。thumb は親指(骨は何本でもよい)。"""
    if isinstance(w, dict): return w
    s, d, N = w / .084 / 1000, .30 * w, NAMES[n]
    f = lambda k: .88 if k == "little" else 1
    return dict(w=w, palm=-.62 * d, root={k: (0.0, ((i + .5) / len(N) - .5) * w, -BONE[k][0] * s * (1.0 if n == 4 else 1.02) - .02 * w)
            for i, k in enumerate(N)} | dict(thumb=(-d * .10, -w * .44, -BONE["middle"][0] * s * .22)),
                bone={k: [(BONE[k][1 + j] * s, d * .80 * f(k) * (1 - .07 * j)) for j in range(3)]
            for k in N} | dict(thumb=[(l * s, d * .86 * (1 - .06 * j)) for j, l in enumerate(BONE["thumb"])]))


def start(h, k):
    """寸法表 h の、指 k の付け根(手の XZ 面)。"""
    x, _, z = h["root"][k]
    return np.array((x, z))


def pad(o, A, l, t, tip, side=1, m=14):
    """骨 1 本の、手のひら側の面の上の点(手の XZ 面)。A=曲げの合計 rad。side=-1 は親指(向かい側から当たる)。"""
    u, n = np.array((-math.sin(A), -math.cos(A))), np.array((-math.cos(A), math.sin(A))) * side
    r = t * .46
    q = np.linspace(r * 1.05, l - (.12 * l if tip else r), m)
    return o + u * q[:, None] + n * .52 * t, o + u * l, r


def wrap(w, G, fingers=4, lim=(95, 110, 75), gap=.001):
    """断面 G(手の XZ 面の凸多角形)に巻き付けた、指ごとの曲げ角。"""
    out, h = [], human(w, fingers)
    for k in NAMES[fingers]:
        B, o, A, q = h["bone"][k], start(h, k), 0.0, []
        for j, (l, t) in enumerate(B):
            best = 0.0
            for c in np.arange(0, lim[j] + .1, .5):
                X, e, r = pad(o, A + math.radians(c), l, t, j == 2)
                if away(X, G).min() < gap or (j < 2 and away(e, G)[0] < r + gap): break
                best = float(c)
            A += math.radians(best)
            o = o + l * np.array((-math.sin(A), -math.cos(A)))
            q.append(best)
        out.append(tuple(q))
    return out


def thumb(w, G, gap=.001):
    """親指: 握りの後ろを回って、向かい側の面に沿わせる。骨ごとの向き °(指先の向き 0、手のひらの側 90、手首の側 180)。"""
    h = human(w)
    B, o, A, q = h["bone"]["thumb"], start(h, "thumb"), 120.0, []
    e_ = len(B) - 1
    for j, (l, t) in enumerate(B):
        best = A
        for a in np.arange(A, A - (120 if j == 0 else 80) - .1, -.5):
            X, e, r = pad(o, math.radians(a), l, t, j == e_, -1)
            if away(X, G).min() < gap or (j < e_ and away(e, G)[0] < r + gap): break
            best = float(a)
        A = best
        q.append(A)
        o = o + l * np.array((-math.sin(math.radians(A)), -math.cos(math.radians(A))))
    return q


def pull(w, side, turn, over=4.0, lim=(-20, 25), fingers=4, neck=0.0):
    """人差し指を引き金に掛けたときの曲げ角と、指の腹が当たる点(手の XZ 面)。先の節が銃身に直角(+over°)に向き、その腹のまん中が握りの中心の面(手首から side m)に来る形を探す。先の関節は中の関節の半分だけ曲がる(人の指と同じ)。付け根は lim° の範囲(- は反る向き。人の指も 20° は反る)。"""
    h = human(w, fingers)
    B, s0, q, best = h["bone"]["index"], start(h, "index"), math.radians(turn), None
    for b in np.arange(20, 106, .1):
        a = 90 + over - turn - 1.5 * b
        if not lim[0] <= a <= lim[1]: continue
        o, A = s0, 0.0
        for j, c in enumerate((a, b, b / 2)):
            A += math.radians(c)
            X, o, _ = pad(o, A, *B[j], j == 2)
        X = X[len(X) // 2]
        m = abs(X[0] * math.cos(q) + (X[1] - neck) * math.sin(q) + side)
        if best is None or m < best[0]: best = (m, (float(a), float(b), float(b) / 2), X)
    return best


def joints(w, pose, spread, up, fingers=4, lean=0.0):
    """握った手の、関節の位置 {指: [付け根, 関節, 関節, 指先]} m(手の座標)。up=親指の骨の向き(thumb の答え), lean=親指を、人差し指の側へ起こす角度 °。"""
    h = human(w, fingers)
    O = {}
    for k, a, c in zip(NAMES[fingers], spread, pose):
        M, A, q = rot(a, "X")[:3, :3], 0.0, [np.array(h["root"][k], float)]
        for (l, _), b in zip(h["bone"][k], c):
            A += math.radians(b)
            q.append(q[-1] + M @ (-l * math.sin(A), 0, -l * math.cos(A)))
        O[k] = np.array(q)
    q, u = [np.array(h["root"]["thumb"], float)], math.radians(lean)
    for (l, _), a in zip(h["bone"]["thumb"], np.radians(up)):
        q.append(q[-1] + l * np.array((-math.sin(a) * math.cos(u), -math.sin(u), -math.cos(a) * math.cos(u))))
    O["thumb"] = np.array(q)
    return O


def hold(w, half=(.038, .055), side=None, tilt=12.0, at=None, lift=18.0, p=2.6, gap=.002, fingers=4, neck=0.0, lean=0.0):
    """握り方を決める。at=手首から断面の中心までの距離(書かなければ、握りの背から手首までに親指の付け根が通る所)。neck=手首の軸から手のひらの上の端までの距離 m(前腕の先の縁と親指の付け根が当たらないように、手を先へ出す量。hand(neck=) と同じ値。寸法表の手は、手首から測ってあるので 0)。at は手のひらの上の端から数える。lift=人差し指を、銃身と平行になるように上へ開く角度°(下の中指とのあいだに、引き金の枠が通る)。lean=親指を上へ起こす角度°(中指の先とぶつからないように。joints だけに効く)。返り値は文書の先頭を参照。"""
    h_ = human(w, fingers)
    at = at or .33 * h_["w"] + half[1]
    Q, turn = oval(*half, p), 0.0
    # 手のひらに背が当たる位置 x と、握りの中心の面を side に合わせる手首の曲げ turn(手のひらの側へ °)を、交互に合わせる
    for _ in range(30):
        q = math.radians(turn)
        R = np.array(((math.cos(q), -math.sin(q)), (math.sin(q), math.cos(q))))
        G = Q @ R.T
        x = h_["palm"] - gap - G[:, 0].max()  # 断面は物の側の向きなので、手の座標では逆に turn だけ回って見える
        if side is None: side = -x
        h = math.hypot(x, at + neck)
        turn = math.degrees(math.asin(min(1, side / h)) - math.atan2(-x, at + neck))
    c = np.array((x, -at))
    G = G + c
    H = rot(tilt, "X") @ rot(turn, "Y")
    H[:3, 3] = -neck * H[:3, 2]
    K = rot(tilt, "X")
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = K[:3, 0], K[:3, 2], -K[:3, 1]
    M[:3, 3] = (H @ (c[0], 0, c[1], 1))[:3]
    n = len(NAMES[fingers])
    _, y, z = h_["root"]["index"]
    miss, a, X = pull(w, side, turn, fingers=fingers, neck=neck)
    D, u = z - X[1], math.radians(lift)
    P = wrap(w, G, fingers)
    P[0] = a  # 引き金は、開いた人差し指の腹が当たる所
    T, S = thumb(w, G), [-lift] + [(i - (n - 1) / 2) * 3.5 for i in range(1, n)]
    # thumb は hand(thumb=) に渡す (開き, 回し, 曲げ, 曲げ, 手のひらの側への倒し)
    return dict(hand=H, grip=M, pose=P, thumb=(0, -90, T[0] - T[1], T[1] - T[2], T[0]), spread=S, joints=joints(w, P, S, T, fingers, lean),
        trigger=(H @ (X[0], y - D * math.sin(u), z - D * math.cos(u), 1))[:3], miss=miss, turn=turn, at=at, section=G)


def turnto(a, b, t=0.0):
    """向き a を向き b に重ね、b のまわりに t° 回す 3x3。"""
    a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (a, b))
    K = lambda v: np.array(((0, -v[2], v[1]), (v[2], 0, -v[0]), (-v[1], v[0], 0)))
    c = K(np.cross(a, b))
    q, B = math.radians(t), K(b)
    return (np.eye(3) + math.sin(q) * B + (1 - math.cos(q)) * B @ B) @ (np.eye(3) + c + c @ c / (1 + a @ b))


def arm(S, W, upper, fore, side=(0.0, 0.0), lim=(-120, 0)):
    """銃などの握りの所(手首の行列 W、世界)へ、肩の位置 S から腕を届かせる。upper=肩から見たひじ, fore=ひじから見た手首 m, side=ひじの、曲がる軸のほかの角度 (Y, Z)°(一定), lim=ひじを曲げてよい範囲 °。
    ひじは 1 本の軸(X)で曲げ、腕全体は、肩と手首を結ぶ線のまわりに、手首がねじれなくなる(前腕の左右の軸が、握る物の左右の軸にそろう)まで回す。返り値 = (肩の向き 3x3(世界), ひじの曲げ °, 手首の向き 3x3(前腕から見た))。"""
    R = lambda t: (rot(side[1], "Z") @ rot(side[0], "Y") @ rot(t, "X"))[:3, :3]
    far = lambda t: float(np.linalg.norm(upper + R(t) @ fore))
    T = np.arange(lim[0], lim[1] + 40, .25)
    D = np.array([far(t) for t in T])
    i = int(D.argmax())
    d = W[:3, 3] - S
    L = float(np.linalg.norm(d))
    if not D[T <= lim[1]].min() < L < D[i]:
        raise ValueError(f"腕が届かない: 肩から手首まで {L:.3f}m、届く範囲 {D[T <= lim[1]].min():.3f}〜{D[i]:.3f}m")
    lo, hi = lim[0], float(T[i])
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if far(m) < L else (lo, m)
    F = R(lo)
    v = upper + F @ fore
    hand = lambda t: (turnto(v, d, t) @ F).T @ W[:3, :3]
    z = lambda t: math.atan2(hand(t)[1, 0], hand(t)[0, 0])
    Q = np.arange(-90, 90.1, 5)
    k = [(a, b) for a, b in zip(Q, Q[1:]) if z(a) * z(b) <= 0 and abs(z(a) - z(b)) < 1]
    if not k: raise ValueError("手首がねじれない置き方が無い")
    a, b = min(k, key=lambda q: abs(q[0] + q[1]))
    for _ in range(50):
        m = (a + b) / 2
        a, b = (a, m) if z(a) * z(m) <= 0 else (m, b)
    return turnto(v, d, a), lo, hand(a)


def hook(w, pose, spread, r, gap=.002, fingers=4):
    """指を軽く曲げた手(pose, spread は hand() と同じ)で、半径 r の棒を引っかけて持つとき、棒が通る所。→ (点, 向き, 指ごとのずれ m)。手の座標。
    指 1 本ごとに、第 1 節と第 2 節の腹の両方に触れる円の中心を求め、4 つの中心にいちばん合う直線を棒の軸にする。ずれが 1cm を超えるなら、指の曲げ角をそろえる。"""
    n, C, h = len(NAMES[fingers]), [], human(w, fingers)
    sp = spread if np.ndim(spread) else [(i - (n - 1) / 2) * spread for i in range(n)]
    for i, k in enumerate(NAMES[fingers]):
        B, o, A, L = h["bone"][k], np.zeros(2), 0.0, []
        for (l, t), c in zip(B[:2], pose[i]):
            A += math.radians(c)
            m = np.array((-math.cos(A), math.sin(A)))
            L.append((m, m @ (o + m * .52 * t) + r + gap))
            o = o + l * np.array((-math.sin(A), -math.cos(A)))
        c = np.linalg.solve(np.array([m for m, _ in L]), [q for _, q in L])
        C.append((rot(sp[i], "X") @ (c[0], 0, c[1], 1))[:3] + h["root"][k])
    C = np.array(C)
    p = C.mean(0)
    u = np.linalg.svd(C - p)[2][0]
    u = u * np.sign(u[1] or 1)
    return p, u, np.linalg.norm(np.cross(C - p, u), axis=1)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    for side in (None, .067, .106):
        g = hold(.225, side=side)
        print("side", side, "手首の曲げ", round(g["turn"], 1), "指", g["pose"], "親指", [round(float(v), 1) for v in g["thumb"]], "引き金",
            g["trigger"], "ずれ mm", round(g["miss"] * 1000, 1), "握りの中心", g["grip"][:3, 3])
