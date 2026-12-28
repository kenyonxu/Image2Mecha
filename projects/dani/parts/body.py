"""胴: 黒い八角の箱。上に首の球の受け(ボルトの並ぶ皿と、すり鉢)、後ろに機関の箱。原点は床から rig.HULL_Z の高さ。寸法は世界座標のまま書いて下げる。"""
from _da import *


def make(P):
    with P.moved(np.array(Matrix.Translation((0, 0, -rig.HULL_Z)))):
        with P.even():
            deck(P)
            neck(P)
            engine(P)
        with P.pair():
            for y in [h[1] for h in rig.HIPS.values()]: socket(P, y)


def deck(P):
    lo = [(-.50, -.62), (-.30, -1.02), (.30, -1.02), (.50, -.62), (.50, .72), (.36, .98), (-.36, .98), (-.50, .72)]
    mid = [(x * 1.16, y * 1.05) for x, y in lo]
    nose = [(x, -.68, z) for x in (-.36, .36) for z in (1.0, 1.10)]  # 底は前へ行くほど上がり、鼻先は薄い
    hull(P, [(x * .86, y * .92, .88) for x, y in lo if y > 0] + [(x, -.30, .92) for x in (-.42, .42)] + [(x, y, .95)
            for x, y in mid if y > 0]
        + [(x, -.45, z) for x in (-.56, .56) for z in (1.0, 1.12)] + [(x, y, 1.12) for x, y in mid if y > 0] + nose, "black")
    # 上の板: 首の受けから前へ下がる
    hull(P, [(x, y, 1.115) for x, y in mid if y > 0] + [(x, -.45, 1.115) for x in (-.56, .56)] + [(x, -.67, 1.095)
            for x in (-.35, .35)] + [(x * .9, y, z) for x, y, z in ((-.42, -.38, 1.30), (.42, -.38, 1.30), (.5, .60, 1.30),
                (-.5, .60, 1.30))],
        "black")
    for x in (-.13, .13): box(P, x - .03, x + .03, -.692, -.64, 1.025, 1.075, "dark", .003)
    P.bolts([(x, y, 3) for x in (-.28, .28) for y in (-.52, -.62)], (0, 0, -1), .018)


def neck(P):
    lathe(P, [(1.20, 0), (1.20, .60, .01), (1.315, .60, .012), (1.35, .56, .01), (1.36, .47, .006), (1.36, 0)], "black", (0, 0, 0), Z, 72)
    lathe(P, [(1.34, 0), (1.34, .455, .01), (1.40, .45, .02), (1.52, .37, .03), (1.60, .335, .012), (1.60, .30, .006), (1.50, 0)], "black",
        (0, 0, 0), Z, 72)
    for i in range(12):
        a = math.radians(30 * i + 15)
        lathe(P, [(-.02, 0), (-.02, .030), (.002, .030, .001), (.002, 0)], "hole", (.525 * math.sin(a), .525 * math.cos(a), 1.352),
            (.25 * math.sin(a), .25 * math.cos(a), 1), 20)


def engine(P):
    """後ろの箱。灯が 2 つ、下に斜めの面。"""
    hull(P, [(x, y, z) for x in (-.42, .42) for y, z in ((.50, 1.425), (1.10, 1.42), (1.15, 1.35), (1.16, 1.17), (.98, .95), (.50, .95))],
        "black", .012)
    hull(P, [(x, y, z) for x in (-.24, .24) for y, z in ((1.10, 1.16), (1.19, 1.13), (1.17, 1.03), (1.03, .97))], "black")
    box(P, -.30, .30, .55, 1.02, 1.41, 1.434, "black", .006)
    with P.pair():
        box(P, .235, .305, 1.14, 1.172, 1.215, 1.285, "white", .004)
        box(P, .40, .455, .80, 1.13, 1.00, 1.37, "black", .012)
    P.bolts([(x, 3, 1.352) for x in (-.36, -.12, .12, .36)], (0, -1, 0), .013)


def socket(P, y):
    """脚の付け根の球の受け。"""
    f = next(k for k, h in rig.HIPS.items() if h[1] == y)
    a, h = math.radians(rig.YAW[f]), np.array(rig.HIPS[f])
    d = np.array((math.sin(a), -math.cos(a), 0))
    lathe(P, [(-.30, 0), (-.30, .170, .01), (-.085, .170, .012), (-.085, .12, .006), (-.13, 0)], "black", h, d, 40)
