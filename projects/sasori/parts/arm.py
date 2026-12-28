"""腕: 黒い球 2 つでつながる前腕と、3 本爪の手。前腕は -Y へ伸びる。左腕の図で書く(外側 = +X)。"""
from _sa import *


def upper(P):
    """球 1 と球 2。軸でつながった 1 つの部品で、前腕はひじの球 2 のまわりを回る。球 2 の輪は軸に直角(写真 2 か所と原画の輪の線が、どれもそうなる)。"""
    P.add(ball(.140, n=48), "ball")
    e = np.array(rig.ELBOW)
    rod(P, e * .2, e * .8, .075, "ball")
    P.add(ball(.150, e, n=56), "ball")
    lathe(P, [(-.015, .13), (-.015, .162, .003), (-.003, .162, .003), (0, .153, .001), (.003, .162, .003), (.015, .162, .003), (.015, .13)],
        "ball", e, unit(e), 56)


def forearm(P):
    P.add(ball(.155, (0, -.302, 0), n=56), "ball")  # 口の中の受け。先が球 2 に触れる
    # 前腕の殻。首(太さがくびれる所)から後ろは、内側が短い筒、外側が球の殻の形の椀。境目は型の継ぎ目(真上と真下)で角になり、
    # 切り口は、そこから斜めに後ろへ上がる。寸法は rig.py(measure/arm.py が、写真と原画の輪郭から測った)
    q = np.r_[np.arange(0, 24, 1.5), np.arange(24, 90, 5.5)]  # 継ぎ目から外へ測った角 °。切り口の所だけ細かく
    a = np.unique(np.radians(np.r_[q - 90, 90 - q[::-1], np.arange(95, 270, 5)]).round(9))
    co, si = np.cos(a), np.sin(a)
    f = np.degrees(np.arcsin(co.round(9)))
    ring = lambda y, r: np.stack([co * r, np.broadcast_to(-np.asarray(y), len(a)), si * r], -1)
    neck, back = rig.FORE_R[0][0], rig.rim(f)
    ys = np.linspace(neck, rig.FORE, 32)
    out = [ring(y, rig.fore(y)) for y in ys[::-1]]
    bowl = lambda t, d=0: ring(neck + (back - neck) * t, rig.bowl(neck + (back - neck) * t, f) - d)
    out += [bowl(t) for t in np.linspace(.1, 1, 10)]
    out += [ring(back - .006, rig.bowl(back, f) - .014)] + [bowl(t, .028) for t in (1, .8, .6, .4, .2)]
    out += [ring(neck + 0 * a, .15), ring(neck + .01 + 0 * a, .08)]
    k = len(ys) + 9
    g = P.add(loft(out, crease=(k, k + 1)), "cream")
    for z in (2, -2):  # 上下の型の継ぎ目。段は、椀から離れる側へ折れる
        P.groove([(0, -rig.RIM[0] - .012, z), *[(x, y, z) for x, y in rig.SEAM], (0, -1.17, z)], (0, 0, -z / 2), .005, "seam", only=[g])


def palm(P):
    """手首の輪・手のひら・黒い棒 3 本。"""
    f = lambda q, m="cream", n=48: lathe(P, q, m, (0, 0, 0), (0, -1, 0), n)
    f([(-.05, 0), (-.05, .135, .004), (-.012, .135, .001), (-.012, .152, .008), (.018, .152, .008), (.018, .130, .004), (.10, .112, .02),
            (.185, .088, .012), (.185, 0)])
    for s in (-.014, .019):
        f([(s - .004, .12), (s - .004, .1365 + (s < 0) * .001, .001), (s + .001, .1365, .001), (s + .001, .12)], "seam")
    f([(.18, 0), (.18, .074, .004), (.205, .074, .005), (.205, .064, .003), (.213, .064, .003), (.213, .072, .003),
            (.238, .072, .005), (.238, 0)])
    for i in range(3):
        t = math.radians(120 * i + 30)
        c = np.array((math.cos(t) * .034, 0, math.sin(t) * .034))
        lathe(P, [(.23, 0), (.23, .022, .002), (.285, .022, .003), (.287, .018, .002), (.293, .018, .002), (.295, .023, .003),
                (.40, .023, .005), (.40, 0)], "black", c, (0, -1, 0), 20)


def claw(P):
    """爪 1 本。関節の軸(X)で開閉する。外向き = +Z、先 = -Y。寸法は側面の写真から(手首の輪からの前後, 腕の軸からの高さ)。"""
    a0, r0 = rig.CLAW
    Q = [(.115, .095, .012), (.155, .185, .02), (.245, .240, .02), (.445, .222, .02), (.535, .100, .016), (.470, .055, .010),
        (.415, .135, .012), (.272, .150, .012), (.190, .085, .012)]
    M = basis((0, -1, 0), (-1, 0, 0), (-.036, 0, 0))
    L = [(a - a0, r - r0, f) for a, r, f in Q]
    area = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(L, L[1:] + L[:1]))
    P.add(skin(L if area > 0 else L[::-1], t=.072, c=.012, r=.006), "cream", M)
    q = [(.272, .150), (.415, .135), (.470, .055)]
    for (a, b), (c, d) in zip(q, q[1:]):  # 内側の黒い当て
        u = unit((c - a, d - b))
        m = np.array((u[1], -u[0])) if u[0] > 0 else np.array((u[1], -u[0]))
        p = [np.array((a, b)) + u * .010, np.array((c, d)) - u * .010]
        V = [(sx * .026, -(q0[0] - a0), q0[1] - r0) for sx in (-1, 1) for q0 in (p[0], p[1], p[1] + m * .012, p[0] + m * .012)]
        P.add(Billet.hull(V).geo(r=.002), "black")
    rod(P, (-.045, 0, 0), (.045, 0, 0), .022, "cream")
