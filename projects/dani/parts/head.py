"""頭: 前後に長い箱。前に円筒のふくらみと青い目、上に掘り下げた溝と丸いつまみ、両脇の下に砲の架台を収める柱。
寸法は上体の座標(原点 = 円盤の球の中心)で書き、最後に関節(首の球)の座標へ移す。"""
from _da import *
W, TOP, FY = .53, .46, -2.80  # 半幅、上の面、前の面
HC, HR = -2.484, .445  # 前の円(ハッチ)の中心と半径
KC, KR = -1.12, .30  # 後ろのつまみの輪
SH = np.array(Matrix.Translation(rig.B2L))


def pts(cx, cy, r, a0, a1, n=16):
    return [(cx + r * math.sin(math.radians(a)), cy - r * math.cos(math.radians(a)), None) for a in np.linspace(a0, a1, n)]


def make(P):
    P.add(ball(.371, n=80), "dark")
    lathe(P, [(-.010, .36), (-.010, .375, .002), (.010, .375, .002), (.010, .36)], "hole", (0, 0, .055), Z, 80)
    with P.moved(SH):
        with P.even():
            block(P)
            drum(P)
            knob(P)
            eye(P)
            jaw(P)
            yoke(P)
        with P.pair():
            side(P)
            belt_(P)


def block(P):
    rear = [(W * math.sin(math.radians(a)), -1.25 + .485 * -math.cos(math.radians(a)), None) for a in np.linspace(90, 270, 28)]
    core = [(W - .01, FY + .01, .006), (W - .01, -1.25, None)] + [(x * .985, y - .005, None)
        for x, y, _ in rear[1:-1]] + [(-W + .01, -1.25, None), (-W + .01, FY + .01, .006)]
    P.add(skin(core, t=.10, c=.002, r=.002), "tan", basis(X, Z, (0, 0, .405)))
    a = math.degrees(math.asin(.313 / HR))
    b = 180 - math.degrees(math.asin(.275 / HR))
    top = [(W, FY, .010), (W, -1.25, None)] + rear[1:-1] + [(-W, -1.25, None), (-W, FY, .010), (-.313, FY, .004)] + pts(0,
        HC, HR, -a, -b)[1:]
    k = math.degrees(math.asin(.272 / KR))
    top += [(-.275, KC - KR * math.cos(math.radians(k)) - .012, .01)] + pts(0, KC, KR, -k, k,
        14)[1:-1] + [(.275, KC - KR * math.cos(math.radians(k)) - .012, .01)]
    top += pts(0, HC, HR, b, a)[:-1] + [(.313, FY, .004)]
    P.add(skin(top, t=.065, c=.012, r=.006, holes=[circle(0, KC, .262, 48)]), "tan", basis(X, Z, (0, 0, TOP)))
    # 胴体: 前は薄く、後ろは厚い
    prof = [(FY + .004, .40), (FY + .004, .31), (-2.45, .315), (-2.36, .10), (-1.85, .06), (-1.25, .14), (-1.10, .40)]
    hull(P, [(x, y, z) for x in (-.43, .43) for y, z in ((-2.45, .40), (-2.45, .16), (-1.90, .06), (-1.30, .14), (-1.0, .30), (-1.0, .40))],
        "tan")
    hull(P, [(x, y, z) for x in (-W + .004, W - .004) for y, z in ((FY + .004, .42), (FY + .004, .295), (-2.42, .315), (-2.42, .42))],
        "tan", .008)


def side(P):
    """横の板。下に、砲の架台の後ろを守る柱が下がる。"""
    Q = [(-2.46, .43, .004), (-2.455, .315, .004), (-2.52, -.02, .02), (-2.37, -.06, .03), (-1.93, -.115, .02), (-1.86, .085, .015),
        (-1.26, .150, .02), (-1.24, .43, .004)]
    P.add(skin(Q[::-1] if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(Q, Q[1:] + Q[:1])) < 0 else Q, t=.10, c=.006, r=.004), "tan",
        basis(Y, X, (W, 0, 0)))
    s = P.items[-1][0]
    P.groove([(2, -1.27, .395), (2, -2.25, .308)], (-1, 0, 0), .010, "seam", only=[s])
    P.groove([(2, -1.27, .280), (2, -2.28, .180)], (-1, 0, 0), .010, "seam", only=[s])
    # 前の角の大きなボルト
    o = np.array((.432, FY, .385))
    box(P, .432 - .078, .432 + .078, FY - .001, FY + .02, .385 - .030, .385 + .030, "hole", .002)
    mush(P, o, (0, -1, 0), .055, "steel", .034, .038)


def drum(P):
    """前の円筒と、上のハッチ。"""
    c = (0, HC, 0)
    lathe(P, [(.07, 0), (.07, .478, .010), (.12, .492, .02), (.40, .462, .01), (.452, .438, .006), (.460, .430, .003), (.460, 0)], "tan", c,
        Z, 96)
    d = P.items[-1][0]
    for s in (-1, 1):
        P.groove([(s * .285, HC + .325, 2), (s * .213, HC + .28, 2), (s * .213, HC - .355, 2)], (0, 0, -1), .008, "seam", only=[d])
        a = math.radians(26 * s)
        o = np.array((.49 * math.sin(a), HC - .49 * math.cos(a), .10))
        n = np.array((math.sin(a), -math.cos(a), 0))
        P.add(Billet.box(-.028, .028, -.045, .045, -.03, .004).geo(r=.002), "hole", basis((math.cos(a), math.sin(a), 0), n, o))
    lathe(P, [(-.04, 0), (-.04, .43), (.078, .43, .003), (.078, 0)], "black", c, Z, 64)


def knob(P):
    c = (0, KC, 0)
    lathe(P, [(.33, 0), (.33, .27), (.392, .27), (.392, 0)], "seam", c, Z, 64)
    lathe(P, [(.36, 0), (.36, .222, .004), (.425, .222, .010), (.440, .196, .004), (.446, .190, .004), (.446, 0)], "tan", c, Z, 64)
    M = basis((math.cos(math.radians(62)), math.sin(math.radians(62)), 0), Z, (.055, KC + .035, 0))
    with P.odd("つまみの取っ手は、原画では斜めを向いた 1 本だけ"):
        P.add(Billet.box(-.12, .12, -.022, .022, .43, .475).geo(c=.005, r=.003), "tan", M)
    for a in (45, 135, 225, 315):
        u = np.array((math.sin(math.radians(a)), math.cos(math.radians(a)), 0))
        P.add(Billet.box(-.035, .030, -.018, .018, .37, .448).geo(r=.003), "tan", basis(u, Z, np.array(c) + u * .245))


def eye(P):
    c = (0, HC - .01, 0)
    lathe(P, [(.45, 0), (.45, .098, .003), (.464, .098, .003), (.466, .088), (.466, 0)], "seam", c, Z, 48)
    lathe(P, [(.45, 0), (.45, .084, .003), (.530, .082, .004), (.535, .072, .003), (.535, 0)], "steel", c, Z, 48)
    g = ball(.070, n=48, lo=0)
    g.at(np.diag((1, 1, .85, 1.)))
    P.add(g, "blue", Matrix.Translation((*c[:2], .533)))


def jaw(P):
    """首の球をくわえる、あごの下の台。"""
    hull(P, [(x, y, z) for x in (-.38, .38) for y, z in ((-1.15, .12), (-1.18, -.04), (-1.30, -.11))]
        + [(x, y, z) for x in (-.45, .45) for y, z in ((-1.42, .12), (-1.45, -.10), (-1.72, -.055), (-1.86, .10))], "tan", .012)
    P.groove([(2, -1.46, .03), (2, -1.80, .035)], (-1, 0, 0), .008, "seam")
    P.groove([(-2, -1.46, .03), (-2, -1.80, .035)], (1, 0, 0), .008, "seam")
    lathe(P, [(-.30, 0), (-.30, .30, .01), (.05, .36, .01), (.05, 0)], "dark", (0, -1.38, -.02), Z, 56)


def yoke(P):
    """円盤の球へつながる腕。両端の箱が、頭の横へ少しはみ出す。"""
    box(P, -.585, .585, -1.26, -.875, .078, .33, "tan", .014)
    for s in (-1, 1):
        P.groove([(s * 2, -1.25, .185), (s * 2, -.88, .185)], (-s, 0, 0), .007, "seam")
    P.groove([(-.57, 3, .185), (.57, 3, .185)], (0, -1, 0), .007, "seam")
    hull(P, [(x, y, z) for x in (-.24, .24) for y, z in ((-.90, .29), (-.90, .06), (-.42, -.12), (-.42, .24))], "dark", .012)


def link(P, M, w, l, t=.042):
    P.add(Billet.box(-l / 2, l / 2, -w / 2, w / 2, -t / 2, t / 2).geo(c=.006, r=.004), "gun", M)
    P.add(Billet.box(-l * .30, l * .30, -w * .36, w * .36, t * .3, t * .72).geo(c=.004, r=.003), "gun", M)


def belt_(P):
    """弾帯: 柱の裏から外へ張り出し、下へ折り返して、砲身の外側の受け口に入る。通り道は measure/belt.py で解いた、値。左右でたれ方が違うので、よく見える左に寄せた。"""
    C = np.array([(.46, -2.08, -.02), (.62, -2.21, -.02), (.77, -2.36, -.03), (.875, -2.56, -.03), (.90, -2.78, -.02), (.82, -2.95, -.03),
            (.69, -3.05, -.055), (.565, -3.10, -.10)])
    Q = np.array(spline([tuple(c) for c in C], .01))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    k = int(s[-1] / .125)
    for i in range(k):
        m = (i + .5) * s[-1] / k
        a, b = (np.array([np.interp(m + e, s, Q[:, j]) for j in range(3)]) for e in (-.04, .04))
        x = unit(b - a)
        w = i / (k - 1)
        n = unit(np.array((.25 + .15 * w, .1 - .5 * w, 1.0)))  # 帯の平らな面の向き。先へ行くほど前を向く
        z = unit(n - x * (n @ x))
        link(P, basis(x, z, (a + b) / 2), .18, s[-1] / k * 1.0)
