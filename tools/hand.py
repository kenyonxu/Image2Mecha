"""hand.py — 人の手の寸法比で作るロボットの手。骨の長さは解剖の実測値(手のひらの幅 84mm の人の、中手骨と指の骨の平均 mm)を、手のひらの幅 w に合わせて拡大する。
原点 = 手首。指先は -Z、手の甲は +X、親指は前(-Y)。左手の形で書き、右手は Part の左右反転で作る。"""
import math
import numpy as np
from mathutils import Matrix
from forge import Billet, basis, turned
from grasp import BONE  # 骨の長さ mm
# 人差し指から小指までの、3 関節の曲げ角 °
GRIP = dict(relax=((12, 22, 14), (16, 26, 18), (20, 30, 20), (24, 34, 22)), hold=((62, 78, 40), (66, 80, 42), (70, 82, 42), (74, 84, 42)),
    point=((6, 8, 5), (66, 80, 42), (70, 82, 42), (74, 84, 42)), trigger=((38, 52, 24), (66, 80, 42), (70, 82, 42), (74, 84, 42)),
    fist=((85, 95, 50),) * 4, flat=((3, 4, 3),) * 4)
rot = lambda a, ax: np.array(Matrix.Rotation(math.radians(a), 4, ax))
mov = lambda *v: np.array(Matrix.Translation(v))


def bone(P, M, l, w, d, mats, tip=False, first=False):
    """指の骨 1 本。M=付け根の関節(下へ伸びる), w=幅(前後), d=厚み。関節の円筒と、手の甲側の殻、内側の芯。"""
    r = d * .46
    P.add(turned([(-w * .47, 0), (-w * .47, r, .12 * r), (w * .47, r, .12 * r), (w * .47, 0)], 20), mats["joint"],
        M @ np.array(basis((1, 0, 0), (0, 1, 0))))
    P.add(Billet.box(-d * .34, d * .30, -w * .34, w * .34, -l * .96, 0).geo(c=.08 * w, r=0), mats["core"], M)
    b = Billet.box(-d * .22, d * .56, -w / 2, w / 2, -l + (0 if tip else r * .92), -r * (.55 if first else .80))
    b = b.cut((1, 0, .9), (d * .56, 0, -r * 1.25))
    if tip:
        b = b.cut((1, 0, -.75), (d * .50, 0, -l * .62)).cut((0, 1, -1.6), (0, w * .5, -l * .78)).cut((0, -1, -1.6),
            (0, -w * .5, -l * .78)).cut((-1, 0, -.6), (-d * .22, 0, -l * .86))
    else: b = b.cut((1, 0, -.8), (d * .56, 0, -l + r * 1.5))
    P.add(b.geo(c=.09 * w, r=.03 * w), mats["shell"], M)
    P.add(Billet.box(-d * .52, -d * .16, -w * .40, w * .40, -l + (.12 * l if tip else r), -r * 1.05).geo(c=.07 * w, r=0), mats["pad"], M)


def hand(P, w, pose="relax", mats=None, fingers=4, thumb=(38, 26, 14, 18), spread=3.5, cuff=True, neck=0.0):
    """手 1 つ。w=手のひらの幅 m, pose=GRIP の名前か、指ごとの曲げ角, fingers=親指以外の本数(3 なら太い指 3 本), thumb=(開き, 前へ回す, 曲げ 2 つ)°。
    cuff=手首の円筒("ball" なら玉。曲げても前腕の受け口との合わせ目が変わらない), neck=手のひらの上の端から手首の軸(玉の中心)までの距離 m。原点は手のひらの上の端のまま, thumb の 5 つ目は、手のひらの側へ倒す角度(物を握るとき)。spread は指の開き°(1 つか、指ごとの向き。- は親指の側)。物を握る pose と thumb は grasp.hold() が計算する。
    mats=dict(shell=甲側の殻, joint=関節, core=芯, pad=手のひら側, back=手の甲の板)。返り値 = 指の付け根から指先までの点(握る物の位置合わせ用)。"""
    m = dict(shell="slate", joint="steel_d", core="gun", pad="gun", back="slate") | (mats or {})
    s = w / .084 / 1000
    G = GRIP[pose] if isinstance(pose, str) else pose
    N = ("index", "middle", "ring", "little")[:4] if fingers == 4 else ("index", "middle", "ring")
    L = BONE["middle"][0] * s
    d = .30 * w
    n = len(N)
    fw = w / n * .90
    tips = {}
    # 手のひら: 付け根が狭い台形。甲の板は 2 枚割り
    q = [(-w * .50, -L * 1.02), (w * .50, -L * .90), (w * .42, -L * .16), (w * .30, 0), (-w * .34, 0), (-w * .50, -L * .30)]
    B = basis((0, 1, 0), (1, 0, 0))
    P.add(Billet.prism(q, -d * .50, d * .34, B, .05 * w).geo(r=.02 * w), m["core"])
    P.add(Billet.prism([(y * .92, z * .97 - .01 * w) for y, z in q], -d * .62, -d * .30, B, .05 * w).geo(r=0), m["pad"])
    g = Billet.prism([(y * .96, z * .96 - .02 * w) for y, z in q], d * .20, d * .56, B, .07 * w)
    lo, up = g.split((0, 0, 1), (0, 0, -L * .42), .008 * max(1, w / .3))
    a, b = up, lo
    h = P.add(a.geo(r=.02 * w), m["back"])
    P.add(b.geo(r=.02 * w), m["shell"])
    P.bolts([(1, y * w, -L * .26) for y in (-.26, .24)], (-1, 0, 0), .030 * w, only=[h])
    if cuff == "ball":
        r = .30 * w
        P.add(turned([(-.02 * w, 0), (-.02 * w, .22 * w, .004),
                    (neck - .19 * w, .22 * w, .004)] * (neck > .19 * w) + [(neck + r * math.sin(a), r * math.cos(a), .001)
                    for a in np.linspace(-1.5, 1.5, 17)], 40), m["joint"], basis((1, 0, 0), (0, 0, 1)))
    elif cuff:
        P.add(turned([(-.10 * w, 0), (-.10 * w, .34 * w, .02 * w), (.16 * w, .34 * w, .02 * w), (.18 * w, .28 * w, .01 * w), (.18 * w, 0)],
                36), m["joint"], basis((1, 0, 0), (0, 0, 1), (0, -.02 * w, 0)))
    for i, k in enumerate(N):
        y = (i - (n - 1) / 2) * w / n
        mc = BONE[k][0] * s * (1.0 if n == 4 else 1.02)
        M = mov(0, y, -mc - .02 * w) @ rot(spread[i] if np.ndim(spread) else (i - (n - 1) / 2) * spread, "X")
        f = 1 if k != "little" else .88
        for j, (l, c) in enumerate(zip(BONE[k][1:], G[i])):
            M = M @ rot(c, "Y")
            bone(P, M, l * s, fw * f * (1 - .05 * j), d * .80 * f * (1 - .07 * j), m, j == 2, j == 0)
            M = M @ mov(0, 0, -l * s)
        tips[k] = M[:3, 3]
    M = mov(-d * .10, -w * .44, -L * .22) @ rot(thumb[4] if len(thumb) > 4 else 0, "Y") @ rot(-thumb[0], "X") @ rot(thumb[1], "Z")
    b0, b1, b2 = (x * s for x in BONE["thumb"])
    P.add(turned([(-.15 * w, 0), (-.15 * w, .15 * w, .02 * w), (.15 * w, .15 * w, .02 * w), (.15 * w, 0)], 24), m["joint"],
        M @ np.array(basis((0, 1, 0), (1, 0, 0))))
    for j, (l, c) in enumerate(((b0, 0), (b1, thumb[2]), (b2, thumb[3]))):
        M = M @ rot(c, "X") if j else M
        bone(P, M @ rot(-90, "Z"), l, fw * (1.05 - .05 * j), d * .86 * (1 - .06 * j), m, j == 2, j == 0)
        M = M @ mov(0, 0, -l)
    tips["thumb"] = M[:3, 3]
    return tips
