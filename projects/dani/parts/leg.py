"""脚。6 本とも、ひざから先は同じ形。脚の面 = 関節の YZ 面、外向き = -Y。前脚だけ、付け根が六角の箱で、ひざの上に筒が立つ。
ひざ・ふた・すねの寸法は、黒い球の中心を原点に、すねの向き u(球のそばのピン → 主の足先)と、面の中でそれに垂直な高さ v(+ = 上・外側)で書く。"""
from _da import *
from drape import Solid
from mathutils import Euler
K = np.array(rig.KNEE)
PIN = np.array(rig.PIN)
D = unit(np.array(rig.ANKLE) + np.array(rig.TOE) - PIN)
N = np.array((0, D[2], -D[1]))
N = N if N[2] > 0 else -N
at = lambda u, v, x=0.0: D * u + N * v + X * x
BALL = .165  # ひざの球の半径
# すね: 位置 u, 横の半幅, 上の縁, 下の縁。測った輪郭(写真 2 枚の後ろ脚。ほぼ真横に写っている)
SHIN = [(.36, .157, .205, -.232), (.44, .144, .215, -.229), (.56, .132, .222, -.192), (.69, .130, .234, -.155), (.82, .138, .246, -.128),
    (.94, .154, .264, -.112), (1.06, .178, .284, -.106), (1.18, .200, .330, -.110), (1.29, .208, .376, -.118), (1.38, .200, .388, -.112),
    (1.46, .176, .356, -.085), (1.53, .140, .305, -.050), (1.575, .100, .255, -.010), (1.59, .060, .205, .035)]
MOUTH = [((.150, .060), (.232, -.200), .140), ((.128, .062), (.222, -.214), .147), ((.122, .066), (.230, -.223), .156),
    ((.170, .120), (.262, -.228), .162),
    ((.262, .175), (.312, -.231), .162)]  # 球を受ける斜めの口: 上の点, 下の点, 横の半幅
# 前脚のすねは、ひざの輪から低く出て、ふくらみで同じ形になる(上の縁だけが違う)
SHIN_F = [(.36, .148, .020, -.150), (.44, .147, .045, -.160), (.56, .134, .105, -.162), (.69, .130, .160, -.148),
    (.82, .138, .212, -.128)] + SHIN[5:]
MOUTH_F = [((.150, .02), (.190, -.125), .130), ((.130, .02), (.176, -.136), .136), ((.130, .025), (.184, -.144), .144),
    ((.170, .03), (.225, -.148), .148),
    ((.262, .025), (.290, -.150), .149)]  # 前脚は、箱の外の面がすぐ内側にあるので浅い
# すねの覆い: 稜線(x = 0)
# いちばん後ろで角が付き、そこから先は、すねへ向かって細くなる
RIDGE = [(.10, .285), (.155, .300), (.200, .322), (.280, .340), (.345, .349), (.402, .347)]
WIDE = [(.08, .188), (.17, .195), (.30, .200), (.402, .200)]
TAPER = (.052, .112)  # 角から後ろの縁までに、横と高さが細くなる量
LIP = [(.155, 1), (.130, .225), (.160, .200), (.172, .173), (.176, .152), (.200, .141), (.233, .114), (.248, .077), (.240, .036),
    (.214, .003), (.170, -.012),
    (.127, -.018), (.103, -.045), (.081, -.086)]  # 前の縁(ピンのまわりの切り欠きと、その下の舌)
FLOOR = -.088  # 覆いの下の縁
# ひざのふた: 稜線と、横の下の縁。同じ番号どうしを、箱に近いアーチで結ぶ
CREST = [(-.174, .130), (-.140, .183), (-.080, .254), (-.030, .295), (.015, .315), (.055, .318), (.100, .310), (.155, .299)]
HEM = [(-.085, -.022), (-.045, .016), (-.010, .042), (.030, .043), (.080, .040), (.112, .046), (.136, .080), (.158, .128)]


def almond(st, n=64, q=2.4):
    """断面 [(中心, 横, 縦, 横幅, 高さ)] の輪。上下の弧が、左右の真ん中の稜で出会う。"""
    c = np.cos(np.linspace(0, 2 * math.pi, n, endpoint=False))
    s = np.r_[np.ones(n // 2), -np.ones(n // 2)]
    return [np.asarray(o) + np.outer(c * w, x) + np.outer(s * h * (1 - np.abs(c) ** q), z) for o, x, z, w, h in st]


def coxa(P):
    """中と後ろの脚の付け根: 稜線のある卵形の殻。端の口に、ひざの球が収まる。"""
    P.add(ball(.150, n=48), "dark")
    d, y = unit(K), np.linalg.norm(K)
    up = np.cross(X, d)
    up = up if up[2] > 0 else -up
    T = [(.105, .080, .095), (.130, .098, .118), (.20, .152, .182), (.30, .194, .230), (.40, .210, .245), (.50, .206, .235),
        (.58, .192, .211),
        (.612, .182, .196), (.645, .140, .144), (.652, .130, .134)]
    S = smooth(T[:8], 24).tolist() + [list(q) for q in T[8:]]
    r = loft(almond([(d * s, X, up, w, h) for s, w, h in S]), crease=(23,))
    P.add(r, "tan")
    e = y - .672  # 口の面から球の中心まで。球の断面(半径 √(BALL² - e²))と口の間を、すり鉢で埋める
    q = math.sqrt(BALL ** 2 - e ** 2)
    lathe(P, [(.60, 0), (.60, .126, .004), (.672, .126, .006), (.672, .112, .004), (.660, q + .004), (.655, 0)], "dark", (0, 0, 0), d, 56)
    for s in (.32, .39):
        P.groove([d * s + up * h + X * -3 for h in (.045, -.055)], X, .011, "hole", only=[r])
    knee(P)


def knee(P): P.add(ball(BALL, K, n=64), "dark")


def arch(lo, hi, w, p=3.4, n=40):
    """lo(横の下の縁)と hi(稜線)を結ぶ、横幅 w の箱に近いアーチ。(u, v) の列を受けて、格子にする。"""
    a = np.linspace(0, math.pi, n + 1)
    c, s = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / p), np.sin(a) ** (2 / p)
    return np.stack([at(*lo[i]) + np.outer(s, at(*(hi[i] - lo[i]))) + np.outer(c * w[i], X) for i in range(len(lo))])


def cap(P):
    """ひざの上のふた。球をまたいで、左右のピンへ下りる。原点はひざの球。"""
    t = np.linspace(0, 1, 19)
    A, B = (curve(np.linspace(0, 1, len(q)), np.array(q))(t) for q in (HEM, CREST))
    P.add(plate(arch(A, B, np.full(19, .180)), .026, up=lambda g: g), "tan")


def cover(P):
    """すねの上の覆い: ふたの後ろにつながる、丸い角の箱。ピンのまわりを丸く切り欠く。"""
    p = 4.0
    top, wide = (curve(*np.array(q).T) for q in (RIDGE, WIDE))
    L = np.array(LIP, float)
    L[0, 1] = top(L[0, 0])
    h = np.clip((L[:, 1] - FLOOR) / (top(L[:, 0]) - FLOOR), 0, 1)
    f = np.arcsin(h ** (p / 2))  # アーチの上の位置。0 = 下の縁, 90° = 稜線
    s = np.r_[0, np.cumsum(np.hypot(np.diff(L[:, 0]), np.diff(f) * .16))]
    q = np.linspace(0, s[-1], 44)
    q[np.abs(q[:, None] - s[1:-1]).argmin(0)] = s[1:-1]  # 折れ点を残す
    u, f = np.interp(q, s, L[:, 0]), np.interp(q, s, f)
    h = np.sin(f) ** (2 / p)
    end = curve((0, .45, .70, 1), (.452, .476, .480, .505))(h)
    G = []
    for t in np.r_[0, np.linspace(.04, 1, 14), 1.5, 2]:
        m, k = min(t, 1), max(t - 1, 0)
        a = u + (RIDGE[-1][0] - u) * m
        v, x = FLOOR + (top(a) - FLOOR - TAPER[1] * k) * h, (wide(a) - TAPER[0] * k) * np.cos(f) ** (2 / p)
        g = np.outer(a + (end - RIDGE[-1][0]) * k, D) + np.outer(v, N)
        G.append(np.r_[(g + np.outer(x, X))[::-1], (g - np.outer(x, X))[1:]])
    P.add(plate(np.stack(G), .024, up=lambda g: g - at(.30, 0)), "tan")


def collar(P):
    """前脚のすねの上の輪。軸が、すねの向きより立っている。"""
    r = math.radians(rig.COLLAR["tilt"])
    A, B = at(math.cos(r), -math.sin(r)), at(math.sin(r), math.cos(r))
    # lo = 内側(写真では隠れている。箱の外の面に当たらない所まで)
    T = [(*q, lo) for q, lo in zip(rig.COLLAR["rings"], (-.110, -.120, -.105))]
    t = np.linspace(0, 2 * math.pi, 65)[:-1]
    f = lambda v: np.sign(v) * np.abs(v) ** (2 / 3.0)
    G = []
    for a, b, w, lo in [np.array(T[k]) + (np.array(T[k + 1]) - T[k]) * q for k in (0, 1) for q in np.linspace(0, 1, 6)[(k > 0):]]:
        m, h = (b + lo) / 2, (b - lo) / 2
        G.append(A * a + np.outer(m + h * f(np.sin(t)), B) + np.outer(w * f(np.cos(t)), X))
    P.add(plate(np.stack(G), .026, wrap=True, up=lambda g: g - A * .25), "tan")


def shin(P, front=False):
    M = []
    for a, b, w in MOUTH_F if front else MOUTH:
        a, b = at(*a), at(*b)
        M.append(((a + b) / 2, X, unit(a - b), w, np.linalg.norm(a - b) / 2, np.linalg.norm(a - b) / 2))
    mid = curve((.36, .95, 1.36, 1.59), (-.065 if front else .02, .02, .02, .12))  # 断面のいちばん広い高さ
    S = [(at(u, float(mid(u))), X, N, w, a - float(mid(u)), float(mid(u)) - b) for u, w, a, b in smooth(SHIN_F if front else SHIN, 46)]
    r = P.add(loft(ovals(M + S, n=64, p=2.3), crease=(2,)), "tan")
    P.tint(r, -D, "dark", deg=40)
    s = [(.44, -.080), (.56, -.066), (.73, -.055), (.94, -.048), (1.15, -.044), (1.30, -.030), (1.42, .000)]
    for g in (-1, 1): P.groove([at(u, v, g) for u, v in s], X * -g, .008, "seam", only=[r])
    (collar if front else cover)(P)
    e = rig.PIN_W[front]
    lathe(P, [(-e, 0), (-e, .048, .006), (e, .048, .006), (e, 0)], "tan", PIN, X, 32)
    if not front:
        for g in (-1, 1):
            lathe(P, [(.10, 0), (.10, .098), (.152, .098, .004), (.152, 0)], "hole", PIN, X * g, 32)


def shin_f(P): shin(P, True)


def front(P):
    """前脚の付け根: 傾いた六角の箱と、その外の面で受けるひざの球。"""
    P.add(ball(.150, n=48), "dark")
    S = rig.SLAB
    M = np.array(Matrix.Translation(S["at"]) @ Euler([math.radians(a) for a in S["turn"]]).to_matrix().to_4x4())
    w = lambda s, e, z: M[:3, :3] @ (s, e, z) + M[:3, 3]
    e = M[:3, 1]
    b = Solid.extrude([(s, -z) for s, z in S["line"]], -S["thick"], 0,
        np.array(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1.)))).at(M)
    # 外の面の丸いくぼみ: 球と一緒に、筒のつばと、すねの輪の内側が動くための逃げ(ひざを 30° まで曲げても、輪が当たらない)
    for r, c in ((.285, K), (.285, K + (0, -.02, -.17))):
        q = ball(r, c, n=72)
        b = b - Solid(q.V, q.F)
    g = P.add(b.geo(c=.010, r=.005), "tan")
    a = w(.03, -.19, -.63) - K  # 球を支える短い軸。くぼみの下の、箱の厚い所へ入る
    lathe(P, [(0, 0), (0, .085), (np.linalg.norm(a), .085, .006), (np.linalg.norm(a), 0)], "dark", K, a, 36)
    # 付け根の球から、箱の内の面へ入る軸(太さごと、箱の縁より 5cm 以上内側へ入る向き)
    q = w(-.10, -.215, -.64)
    lathe(P, [(.08, 0), (.08, .105, .01), (np.linalg.norm(q), .105, .01), (np.linalg.norm(q), 0)], "dark", (0, 0, 0), q, 40)
    # 後ろの面の印: 丸と 3 本の線
    a, b = w(-.234, 0, -.027), w(0, 0, -.375)
    u = unit(b - a)
    n = np.cross(e, u)
    n = n if n @ (w(-1, 0, -.4) - a) > 0 else -n
    m = a + u * .20 - e * S["thick"] / 2
    lathe(P, [(-.02, 0), (-.02, .040, .002), (.010, .040, .004), (.010, 0)], "tan", m, n, 28)
    for t in (0, 120, 240):
        c = -u * math.cos(math.radians(t)) + e * math.sin(math.radians(t))
        P.groove([m + c * r + n for r in (.05, .09)], -n, .008, "seam", only=[g])
    knee(P)


def tube(P):
    """前脚のひざの上に立つ筒。原点はひざの球。正面と後ろに切り込み。"""
    lathe(P, [(-.090, .13), (-.090, .212, .008), (-.004, .256, .010), (.024, .256, .012), (.124, .186, .010), (.124, .13)], "tan",
        (0, 0, 0), Z, 64)
    A = np.linspace(-180, 180, 97)[:-1]
    G = np.stack([np.c_[r * np.sin(np.radians(A)), -r * np.cos(np.radians(A)), np.full(96, z)] for r, z in
            [(.182, .10), (.182, .12), *((.178, z) for z in np.linspace(.16, .405, 9)), (.176, .418), (.172, .425)]])
    mid = A + 1.875
    cut = np.zeros((len(G) - 1, 96), bool)
    for c in (-40, 140): cut[3:, np.abs((mid - c + 180) % 360 - 180) < 13] = True
    P.add(plate(G, .030, ~cut, wrap=True, up=lambda g: g * (1, 1, 0)), "tan")
    for c in (-40, 140):
        t = math.radians(c)
        u = np.array((math.sin(t), -math.cos(t), 0))
        P.add(Billet.box(-.026, .026, -.02, .24, -.02, .012).geo(c=.004, r=.003), "tan", basis(np.cross(Z, u), u, u * .169))
    lathe(P, [(.05, 0), (.05, .155), (.165, .155, .004), (.165, 0)], "tan", (0, 0, 0), Z, 40)


def foot(P):
    """足: 主の足先(角の台と太い棒)と、横から出る細い棒 2 本。原点はふくらみの中。"""
    a, b = np.zeros(3), np.array(rig.TOE)
    d, L = unit(b), np.linalg.norm(b)
    n = np.array((0, -d[2], d[1]))
    n = n if n[2] > 0 else -n
    f = lambda s, x, v: d * s + X * x + n * v
    hull(P, [f(.12, x, v) for x in (-.10, .10) for v in (-.07, .13)] + [f(.265, x, v) for x in (-.108, .108)
            for v in (-.02, .105)] + [f(.345, x, v) for x in (-.075, .075) for v in (-.045, .085)]
        + [f(.36, x, v) for x in (-.05, .05) for v in (-.06, .06)], "tan", .010)
    lathe(P, [(.30, 0), (.30, .060, .004), (L - .04, .060, .02), (L + .028, .046, .03), (L + .046, 0)], "rubber", a, d, 32)
    P.groove([f(s, 0, 1) for s in (.38, .55)], -n, .008, "seam")
    with P.pair():
        c, e = np.array((.125, .060, -.085)), np.array(rig.TOE2)
        q = unit(e - c)
        M = np.linalg.norm(e - c)
        P.add(ball(.055, c, n=32), "dark")
        lathe(P, [(.02, 0), (.02, .048, .006), (.052, .050, .006), (.056, .036, .004), (.075, .036, .004), (.08, .046, .004),
                (.098, .046, .004), (.102, .030, .003), (.13, .032, .003),
                (M - .02, .033, .01), (M + .012, .026, .012), (M + .021, 0)], "rubber", c, q, 24)
