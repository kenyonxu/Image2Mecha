"""円盤: 馬蹄形。前が開いて、黒い球を両脇からくわえる。原点は球の中心(上体の座標そのまま)。"""
from _da import *
RI = .560  # 開口の半幅
IY = .09  # 開口の奥の丸みの中心
YC = .19  # 外周の円の中心
FO, FI = -.415, -.535  # 前の面の y(外の角, 内の角)
R0, Z0, Z1 = 1.310, .33, .180  # 上の折れ目の半径と高さ、面取りの下の高さ
# 断面(外周の側): (半径, 高さ, 前の面の後退)。上から下へ
OUT = [(R0, Z0, 0), (1.462, Z1, 0), (1.474, Z1 - .012, 0), (1.500, .150, 0), (1.510, .070, 0), (1.505, .060, 0), (1.468, .052, 0),
    (1.468, -.088, 0), (1.505, -.096, 0),
    (1.510, -.106, 0), (1.490, -.215, 0), (1.475, -.225, 0), (1.405, -.235, 0), (1.385, -.350, 0), (1.20, -.375, 0)]


def inner(n):
    """開口の縁。右の前から奥を回って左の前まで。"""
    a = np.radians(np.linspace(180, 0, n - 24))
    s = np.linspace(FI, IY, 13)[:-1]
    A = np.c_[np.cos(a) * RI, IY + np.sin(a) * RI]
    return np.r_[np.c_[np.full(12, -RI), s], A, np.c_[np.full(12, RI), s[::-1]]]


def outer(r, n):
    k = 16  # 後ろ半分は円、そこから前の角までは、少し外へ開くまっすぐな側面
    a = np.linspace(-math.pi / 2, math.pi / 2, n - 2 * k)
    s = np.linspace(0, 1, k + 1)[1:]
    A = np.c_[r * np.sin(a), YC + r * np.cos(a)]
    L = np.c_[r + .038 * s, YC + (FO - YC) * s]
    return np.r_[(L * (-1, 1))[::-1], A, L]


def make(P):
    n = 132
    P.add(ball(.545, n=96, hi=26), "dark")
    I = inner(n)
    rows = [np.c_[I, np.full(n, -.36)], np.c_[I, np.full(n, .285)], np.c_[I * (1.0, 1.0) + (0, 0), np.full(n, .297)]]
    rows += [np.c_[outer(R0 - .010, n), np.full(n, .297)]] + [np.c_[outer(r, n), np.full(n, z)] for r, z, _ in OUT]
    G = np.stack(rows, 1)  # (周の位置, 断面, 3)
    shell = P.add(loft(G, crease=()), "olive")
    top = P.add(topskin(n), "olive")
    with P.even():
        liner(P)
        cap(P)
        rear(P, shell)
    with P.pair():
        fan(P)
        lobe(P, shell, top)
    P.text("R-3000", (0, -.19, 1), (0, 0, -1), .085, up=(0, 1, 0), mat="hole")
    return shell


def topskin(n):
    O, I = outer(R0, n), inner(n)
    L = [(*O[0], .004)] + [(*p, None) for p in I[1:-1]]
    Q = [(*p, None) for p in O[::-1][1:-1]]
    line = [(*O[-1], .004), *Q, (*O[0], .004), (*I[0], .004), *[(*p, None) for p in I[1:-1]], (*I[-1], .004)]
    H = [circle(s * .596, .925, .262, 56) for s in (-1, 1)] + [slot(0, 1.02, .062, .60)]
    return skin(line, t=.034, c=0, r=.004, holes=H).at(basis(X, Z, (0, 0, Z0)))


def liner(P):
    """開口の内側の壁。上の縁より一段下がって、球のまわりを囲む。"""
    pts, k = inner(80), 1
    G = [np.c_[pts * (.985, 1) + (0, -.010), np.full(len(pts), z)]
        for z in (.29, .255)] + [np.c_[pts * (.95, 1) + (0, -.03), np.full(len(pts), z)] for z in (.245, -.30)]
    P.add(plate(np.stack(G), .02, up=lambda g: np.stack([-g[..., 0], IY - g[..., 1], g[..., 2] * 0], -1)), "olive")


def cap(P):
    lathe(P, [(.20, 0), (.20, .40, .006), (.262, .40, .006), (.262, 0)], "hole", (0, 0, 0), Z, 80)
    lathe(P, [(.25, 0), (.25, .386, .006), (.292, .388, .010), (.405, .312, .006), (.412, .304, .004), (.412, 0)], "steel",
        (0, -.02, 0), Z, 96)


def fan(P):
    """換気口: 暗い底、細い桟、斜めの橋。"""
    c = np.array((.596, .925, 0))
    P.add(turned([(.28, 0), (.28, .258), (.300, .258), (.300, 0)], 48), "hole", Matrix.Translation(Vector(c)))
    a = math.radians(124)
    x, y = np.array((math.cos(a), math.sin(a), 0)), np.array((-math.sin(a), math.cos(a), 0))
    for k in range(-9, 10):
        v = k * .027
        h = math.sqrt(max(0, .256 ** 2 - v * v))
        P.add(Billet.box(-h, h, -.006, .006, .298, .318).geo(r=.002), "gun", basis(y, Z, c + x * v))
    h = .258
    P.add(skin([(-h, -.062, .004), (h, -.062, .004), (h, .062, .004), (-h, .062, .004)], t=.03, c=0, r=.003), "olive",
        basis(x, Z, c + Z * .3295))


def rear(P, shell):
    """後ろの帯に付く丸いふた 4 枚と、中央の下の小さな突起、面取りの継ぎ目。"""
    for a, r in ((8.4, .155), (25.5, .200)):
        for s in (-1, 1):
            t = math.radians(a * s)
            u = np.array((math.sin(t), math.cos(t), 0))
            o = np.array((0, YC, -.022)) + u * 1.500
            lathe(P, [(-.06, 0), (-.06, r, .002), (.012, r, .006), (.018, r * .9, .004), (.018, 0)], "olive", o, u, 56)
            M = basis((u[1], -u[0], 0), u, o)
            P.add(Billet.box(-.042, .042, -.010, .010, .012, .020).geo(r=.001), "hole", M)
    box(P, -.045, .045, YC + 1.36, YC + 1.51, -.33, -.225, "olive", .014)
    for a in (14, 52):
        for s in (-1, 1):
            t = math.radians(a * s)
            u = np.array((math.sin(t), math.cos(t), 0))
            P.groove([np.array((0, YC, 2)) + u * r for r in (1.325, 1.455)], (0, 0, -1), .007, "seam", only=[shell])


def lobe(P, shell, top):
    """前の開いた端: 上下にボルト、間にくさび形の張り出し。"""
    P.groove([(.578, -.134, 2), (1.292, -.042, 2)], (0, 0, -1), .009, "seam", only=[top])
    P.groove([(1.318, -.050, 2), (1.450, -.110, 2)], (0, 0, -1), .008, "seam", only=[shell])
    hull(P, [(.572, -.45, .098), (.572, -.690, .098), (.572, -.758, -.095), (.572, -.732, -.185), (.572, -.45, -.200), (1.30, -.36, .082),
            (1.30, -.452, .080),
            (1.30, -.462, -.150), (1.30, -.36, -.16)], "olive", .008)
    hull(P, [(.572, -.45, -.18), (.572, -.655, -.205), (.572, -.640, -.340), (.572, -.45, -.372), (1.44, -.33, -.15), (1.44, -.435, -.17),
            (1.415, -.425, -.335), (1.40, -.33, -.345)],
        "olive", .010)
    f = lambda x: FI + (FO - FI) * (x - .56) / .94
    n = unit((-(FO - FI) / .94, 1, 0)) * -1
    for x, z in ((.742, .215), (1.285, .200)): mush(P, (x, f(x), z), n, .040, "gun", .020)
    m = unit((.215 / .81, -1, .03))
    for x, z in ((.775, -.275), (1.275, -.250)):
        p, q = P.ray((x, -3, z), (0, 1, 0))
        mush(P, p, q, .040, "gun", .020)
    for z in (.040, -.075):
        p, q = P.ray((1.215, -3, z), (0, 1, 0))
        P.add(Billet.box(-.042, .042, -.016, .016, -.02, .002).geo(r=.001), "seam", basis(np.cross(Z, q), q, p))
