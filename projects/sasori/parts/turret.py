"""砲塔。原点は黒い球の中心、寸法は世界座標のまま書いて下げる。軸は (0, AY)。"""
from _sa import *
from mathutils import Euler
AY = 2.667
O = np.array(rig.TURRET_W)
DN = Matrix.Translation(-Vector(O))


def drum(R, lo, hi, m=8, n=144, a0=-180, a1=180):
    """円筒の板の格子。R(z) = 太さ、lo, hi(方位°) = 下と上の縁の高さ。方位 0 = 正面、90 = 左。"""
    full = a1 - a0 >= 360
    A = np.linspace(a0, a1, n + 1)[:n if full else None]
    G = []
    for t in np.r_[0, .02, np.linspace(.08, .92, m), .98, 1]:
        z = np.array([lo(a) + (hi(a) - lo(a)) * t for a in A])
        r = np.array([R(q) for q in z]) - (.010 if t in (0, 1) else 0)
        G.append(np.c_[r * np.sin(np.radians(A)), AY - r * np.cos(np.radians(A)), z])
    return np.stack(G)


out = lambda G: G - (0, AY, 0) - np.eye(3)[2] * G[..., 2:]
step = lambda x, a, b: float(np.clip((x - a) / (b - a), 0, 1))


def make(P):
    with P.moved(np.array(DN)):
        P.add(ball(.572, O, n=80), "ball")
        R = lambda z: float(np.interp(z, (2.45, 2.80, 3.255, 3.26, 3.30, 3.80, 3.98), (.575, .695, .706, .690, .687, .680, .668)))
        rim = lambda a: 3.80 + .165 * (1 - step(abs(math.cos(math.radians(a))), .30, .46))
        up = P.add(plate(drum(R, lambda a: 3.27, rim), .045, wrap=True, up=out), "cream")
        R2 = lambda z: R(z) + (.020 if z < 3.3 else 0)
        P.add(plate(drum(R2, lambda a: 2.80, lambda a: 3.262, 5), .07, wrap=True, up=out), "cream")
        P.add(plate(tail_skirt(R2), .05, up=out), "cream")
        P.add(turned([(2.86, 0), (2.86, .64, .01), (3.62, .64, .01), (3.62, 0)], 72), "ball", Matrix.Translation((0, AY, 0)))
        lathe(P, [(3.262, .66), (3.262, .705, .001), (3.270, .705, .001), (3.270, .66)], "seam", (0, AY, 0), (0, 0, 1), 96)
        d = dome(P)
        boards(P)
        for y, m in ((-9, "hole"), (9, "hole")):
            vents(P, (0, AY + y, 3.49), (0, -np.sign(y), 0), (1, 0, 0), .028, .085, m, [up])
        with P.pair(): tubes(P)
        with P.odd("潜望鏡は、写真と原画のどれでも砲塔の左上に 1 つだけ"): scope(P)
        with P.odd("細いアンテナは、写真 3 枚と原画のどれでも砲塔の右上に 1 本だけ"): whip(P)


def tail_skirt(R):
    """後ろ半分だけの垂れ。下へ行くほど狭い。"""
    G = []
    for t in np.r_[0, .02, np.linspace(.1, .9, 6), .98, 1]:
        z = 2.485 + .335 * t
        w = 72 + 24 * t
        A = np.radians(np.linspace(180 - w, 180 + w, 60))
        r = R(z) - (.010 if t == 0 else 0)
        G.append(np.c_[r * np.sin(A), AY - r * np.cos(A), np.full(60, z)])
    return np.stack(G)


def dome(P):
    """頭の球。砲が上下するための切り欠きが、前と後ろに通っている。"""
    c, r, w = np.array((0, AY, 3.805)), .600, .185
    x = np.r_[-1, -.97, np.linspace(-.92, -w / r - .02, 12), -w / r, np.linspace(-w / r, w / r, 9)[1:-1], w / r,
        np.linspace(w / r + .02, .92, 12), .97, 1]
    hi = math.degrees(math.asin(.34 / math.sqrt(r * r - w * w)))
    lo = math.degrees(math.asin(.075 / math.sqrt(r * r - w * w)))  # 切り欠きの床
    a = np.r_[np.linspace(-14, lo, 5)[:-1], np.linspace(lo, hi, 7), np.linspace(hi, 180 - hi, 25)[1:-1], np.linspace(180 - hi, 180 - lo, 7),
        np.linspace(180 - lo, 194, 5)[1:]]
    X, A = np.meshgrid(x, np.radians(a))
    q = np.sqrt(np.maximum(1 - X * X, 1e-8))
    G = np.stack([X, -q * np.cos(A), q * np.sin(A)], -1) * r + c
    mx, ma = (x[1:] + x[:-1]) / 2, (a[1:] + a[:-1]) / 2
    keep = ~((np.abs(mx) < w / r)[None] & ((ma > lo) & (ma < hi) | (ma > 180 - hi) & (ma < 180 - lo))[:, None])
    g = P.add(plate(G, .055, keep, up=lambda G: G - c, back=c + (G - c) * (1 - .055 / r)), "cream")
    P.add(ball(.46, c), "black")
    # 切り欠きの上のひさし: 斜めに落ちる面
    for s in (-1, 1):
        y = lambda v: c[1] + s * v
        Q = [(sx * w, y(yy), c[2] + zz) for sx in (-1, 1) for yy, zz in ((.452, .335), (.40, .30), (.30, .335), (.36, .42))]
        P.add(Billet.hull(Q).geo(r=.004), "cream")
    p = turned([(-.004, .16), (.0015, .16, .001), (.0015, .152, .001), (-.004, .152)], 48)
    P.add(p.warp(lambda V: np.c_[V[:, :2], V[:, 2] + np.sqrt(np.maximum(r * r - V[:, 0] ** 2 - V[:, 1] ** 2, 0))]), "seam",
        Matrix.Translation(c))
    return g


def boards(P):
    """帯に留めた 4 枚の板(正面・左右・後ろ)。帯の丸みに沿って曲げてある。"""
    for a in (0, 90, 180, -90):
        t = math.radians(a)
        n = np.array((math.sin(t), -math.cos(t), 0))
        g = skin([(-.185, -.115, .012), (.185, -.115, .012), (.185, .115, .012), (-.185, .115, .012)], t=.02, c=.004, r=.003,
            h=.03).warp(roll(.745, "y"))
        M = basis((math.cos(t), math.sin(t), 0), n, np.array((0, AY, 3.03)) + n * .748)
        P.add(g, "cream", M)
        for x in (-.155, .155):
            for z in (-.085, .085):
                b = x / .745
                u = np.array((math.sin(t + b), -math.cos(t + b), 0))
                lathe(P, [(-.02, 0), (-.02, .017, .001), (.012, .017, .005), (.012, 0)], "cream",
                    np.array((0, AY, 3.03 + z)) + u * .748, u, 16)


def tubes(P):
    """発煙筒 5 本。台の腕から扇形に並ぶ。"""
    AY = 2.447
    M = basis((0, 1, 0), (1, 0, 0), (.692, AY - .02, 3.53))
    P.add(skin([(-.055, -.115, .01), (.055, -.115, .01), (.055, .115, .01), (-.055, .115, .01)], t=.03, c=.004, r=.003), "cream", M)
    P.add(Billet.box(.68, .79, AY - .03, AY + .02, 3.50, 3.55).geo(c=.006, r=.004), "cream")
    P.add(tube(spline([(.77, AY + .0, 3.525), (.79, AY + .15, 3.525), (.77, AY + .32, 3.525), (.71, AY + .47, 3.525)], .03), .022, 12),
        "cream")
    for (yt, zt), (yb, zb), x in (((.02, 3.645), (.07, 3.405), .80), ((.19, 3.665), (.175, 3.43), .815), ((.31, 3.655), (.28, 3.42), .81),
        ((.41, 3.645), (.37, 3.405), .785),
            ((.52, 3.61), (.44, 3.38), .745)):
        a, b = np.array((x - .02, AY + yb, zb)), np.array((x + .05, AY + yt, zt))
        L = np.linalg.norm(b - a)
        lathe(P, [(0, 0), (0, .036, .006), (L - .03, .036, .002), (L - .03, .041, .004), (L, .041, .010), (L, 0)], "cream", a, b - a, 24)


def scope(P):
    """潜望鏡: くさび形の台と、窓のある箱。窓のふたは lid。"""
    x0, x1 = .35, .65
    b = lambda q: Billet.hull(q)
    Q = lambda p, a=x0, e=x1: [(x, y, z) for x in (a, e) for y, z in p]
    k = len(P.items)
    P.add(b(Q([(2.40, 4.40), (2.72, 4.40), (2.725, 4.355), (2.41, 4.335)])).geo(c=.006, r=.004), "cream")
    P.add(b([(x, y, z) for x in (.37, .63) for y, z in ((2.42, 4.35), (2.70, 4.35))] + [(x, y, 4.12) for x in (.37, .56)
                for y in (2.52, 2.68)]).geo(c=.006, r=.004), "cream")
    box = Q([(2.42, 4.41), (2.725, 4.41), (2.665, 4.605), (2.40, 4.605)])
    P.add(b(box).geo(c=.010, r=.005), "cream")
    P.add(b(Q([(2.408, 4.44), (2.44, 4.44), (2.44, 4.57), (2.395, 4.57)], x0 + .03, x1 - .03)).geo(r=.003), "glass")
    c, (rx, ry, rz, dx, dy, dz, *s) = Vector(rig.SCOPE_AT), rig.SCOPE  # 形は写真のとおりに書き、原画の傾きに置き直す
    M = Matrix.Translation(c + Vector((dx, dy, dz))) @ Euler([math.radians(a)
            for a in (rx, ry, rz)]).to_matrix().to_4x4() @ Matrix.Diagonal((*s, 1)) @ Matrix.Translation(-c)
    for g, _ in P.items[k:]: g.at(np.array(M))


def lid(P):
    """潜望鏡の窓のふた。原点は上の縁の蝶番。0° で窓をふさぎ、開くと、ひさしになる。"""
    w, h = .276 / 2 * rig.SCOPE[6], .150 * rig.SCOPE[8]
    t = np.array(Matrix.Rotation(math.atan2(.020 * rig.SCOPE[7], .195 * rig.SCOPE[8]), 4, "X"))  # 箱の前の面は、上ほど前へ出ている
    P.add(Billet.box(-w, w, -.015, -.003, -h, -.002).geo(c=.004, r=.003), "cream", t)
    P.add(Billet.box(-w * .84, w * .84, -.019, -.013, -h * .86, -h * .16).geo(c=.003, r=.002), "cream", t)
    rod(P, (-w * .96, -.004, 0), (w * .96, -.004, 0), .009, "cream", n=16)


def whip(P):
    a = np.array((-.43, 2.63, 4.20))
    lathe(P, [(0, 0), (0, .046, .006), (.115, .046, .010), (.115, .036, .004), (.150, .036, .008), (.150, .042, .003), (.180, .042, .010),
            (.180, .012)], "cream", a, (-.02, 0, 1), 28)
    lathe(P, [(.17, 0), (.17, .011, .002), (.66, .006, .003), (.66, 0)], "steel", a, (-.02, 0, 1), 12)


def gun(P):
    """砲。原点は俯仰の軸。砲身は -Y。後ろへ駐退の筒が抜ける。"""
    y = lambda v: v - rig.GUN_W[1]
    g = lambda prof, m="cream", n=56: lathe(P, [(-(q[0] - rig.GUN_W[1]), *q[1:]) for q in prof], m, (0, 0, 0), (0, -1, 0), n)
    g([(1.60, 0), (1.55, .108, .004), (1.515, .108, .004), (1.512, .098, .002), (1.095, .104, .010), (1.082, .096, .008),
            (1.082, .066, .006), (1.30, .062, .002), (1.30, 0)])
    lathe(P, [(0, 0), (0, .06, .001), (.004, .06, .001), (.004, 0)], "hole", (0, y(1.299), 0), (0, -1, 0), 32)
    B = belt([(0, 0, .142), (0, .085, .152)], 64)
    P.add(skin(B, t=.33, c=.016, r=.008), "cream", basis((1, 0, 0), (0, -1, 0), (0, y(1.545), 0)))
    vents(P, (0, -3, .165), (0, 1, 0), (1, 0, 0), .013, .035)
    g([(2.60, 0), (2.60, .105, .01), (2.02, .105, .01), (2.01, .135, .008), (1.93, .135, .01), (1.86, .118, .01),
            (1.80, .118, .01), (1.80, 0)])
    for a, b, w in ((2.055, 2.085, .148), (2.095, 2.13, .150)):
        P.add(Billet.box(-w, w, y(a), y(b), -w, w).geo(c=.006, r=.004), "cream")
    for x in (-.115, .115):
        for z in (-.115, .115):
            lathe(P, [(0, 0), (0, .018, .001), (.018, .018, .005), (.018, 0)], "cream", (x, y(2.055), z), (0, -1, 0), 16)
    g([(3.40, 0), (3.40, .115, .01), (2.55, .115, .01), (2.55, 0)])
    rod(P, (-.18, 0, 0), (.18, 0, 0), .07, "black")
    for a, b, w in ((3.345, 3.38, .172), (3.39, 3.43, .174)):
        P.add(Billet.box(-w, w, y(a), y(b), -w, w).geo(c=.006, r=.004), "cream")
    for x in (-.145, .145):
        for z in (-.145, .145):
            lathe(P, [(0, 0), (0, .022, .001), (.022, .022, .006), (.022, 0)], "cream", (x, y(3.43), z), (0, 1, 0), 6)
    lathe(P, [(0, 0), (0, .125, .008), (.045, .125, .014), (.045, .085, .010), (.004, .080, .002), (.004, 0)], "cream",
        (0, y(3.43), 0), (0, 1, 0), 48)
    lathe(P, [(.004, 0), (.004, .079, .001), (.008, .079, .001), (.008, 0)], "hole", (0, y(3.43), 0), (0, 1, 0), 32)
