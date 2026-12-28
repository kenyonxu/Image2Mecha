"""hardware.py — メカの規格部品。太さや間隔は、実物の設計の決まり(比率)から計算する。どれも Part に足すだけで、寸法は m。
点で書く物   piston(a, b) cable(pts) tank(a, b) link(a, b) hinge(a, b) barrel(a, b) antenna(p, 向き)
面に置く物   handle vent latch strip dial rail ribs nozzle — M = 置く場所の座標系(z=面の外向き, x=横)。forge.basis / off / aim で作る"""
import math
import numpy as np
from forge import Billet, aim, basis, belt, off, skin, slot, spline, tube, turned, unit


def _along(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    return np.array(aim(d / L, a)), L


def _eye(P, p, ax, r, w, mat, pin="steel"):
    """軸穴の付いた端金具。w=幅の半分。"""
    P.add(turned([(-w, 0), (-w, r, .1 * r), (w, r, .1 * r), (w, 0)], 24), mat, aim(ax, p))
    P.add(turned([(-w * 1.18, 0), (-w * 1.18, r * .55, .06 * r), (w * 1.18, r * .55, .06 * r), (w * 1.18, 0)], 18), pin, aim(ax, p))


def piston(P, a, b, r, ax=(1, 0, 0), body="steel_d", rod="steel", open_=.58, eyes=True):
    """油圧の筒。a=筒の根元, b=棒の先。棒の太さは筒の .55 倍、筒の長さは縮みきったときの全長(open_)に合わせる。"""
    M, L = _along(a, b)
    h = L * open_
    P.add(turned([(.6 * r, 0), (.6 * r, r * .92, .12 * r), (.9 * r, r, .08 * r), (h - .9 * r, r, .05 * r), (h - .9 * r, r * 1.14, .08 * r),
                (h, r * 1.14, .1 * r), (h, r * .62, 0), (h * .98, r * .60, 0), (h * .98, 0, 0)], 28), body, M)
    P.add(turned([(h * .96, 0), (h * .96, r * .55, 0), (L - .5 * r, r * .55, .05 * r), (L - .5 * r, 0)], 24), rod, M)
    if eyes:
        _eye(P, a, ax, r * .95, r * .9, body)
        _eye(P, b, ax, r * .85, r * .8, body)


def cable(P, pts, r, mat="gun", ends="steel_d", step=.02, n=12):
    """なめらかに垂れる電線・配管。ends=両端の口金の材質(None で付けない)。"""
    X = spline(pts, max(step, r))
    P.add(tube(X, r, n), mat)
    if ends:
        for p, q in ((X[0], X[min(3, len(X) - 1)]), (X[-1], X[max(-4, -len(X))])):
            P.add(turned([(-.6 * r, 0), (-.6 * r, 1.7 * r, .2 * r), (1.6 * r, 1.7 * r, .3 * r), (2.2 * r, 1.25 * r, .1 * r),
                        (3.2 * r, 1.25 * r, .1 * r), (3.2 * r, 0)], 16), ends, aim(q - p, p))


def tank(P, a, b, r, mat="steel", band="steel_d", bands=2):
    """圧力容器。鏡板は 2:1 の半楕円(実物の規格形)、胴に溶接の継ぎ目と締め付け帯。"""
    M, L = _along(a, b)
    t = np.linspace(0, math.pi / 2, 9)
    e = [(r * .5 * (1 - math.cos(q)), r * math.sin(q), 0) for q in t]
    P.add(turned(e + [(L - x, y, z) for x, y, z in e[::-1]], 48), mat, M)
    for x in (r * .5, L - r * .5):
        P.add(turned([(x - .012, r * .99), (x - .008, r * 1.012, .002), (x + .008, r * 1.012, .002), (x + .012, r * .99)], 48), mat, M)
    for i in range(bands):
        x = r * .5 + (L - r) * (i + 1) / (bands + 1) if bands != 2 else r * .75 + (L - 1.5 * r) * i
        w = .10 * r + .006
        P.add(turned([(x - w, r), (x - w, r * 1.05 + .004, .003), (x + w, r * 1.05 + .004, .003), (x + w, r)], 48), band, M)


def link(P, a, b, ra, rb, t, ax=(1, 0, 0), mat="steel_d", pins="steel", c=.010):
    """両端が丸い板のリンク。t=板厚(ax 方向の中央に置く)。輪郭は 2 つの円の共通接線。"""
    a, b, z = np.asarray(a, float), np.asarray(b, float), unit(ax)
    d = b - a
    d = d - z * (d @ z)
    M = basis(d, z, a)
    L = float(np.linalg.norm(d))
    P.add(skin(belt([(0, 0, ra), (L, 0, rb)], 40), t=t, c=c, r=.004), mat, off(M, t / 2))
    for p, r in ((a, ra), (a + d, rb)):
        P.add(turned([(-t * .62, 0), (-t * .62, r * .5, .004), (t * .62, r * .5, .004), (t * .62, 0)], 28), pins, aim(z, p))


def hinge(P, a, b, r, n=5, mats=("steel_d", "gun")):
    """ちょうつがい。奇数個の管が互い違いに並ぶ。"""
    M, L = _along(a, b)
    w = L / n
    for i in range(n):
        P.add(turned([(i * w + .0015, 0), (i * w + .0015, r, .15 * r), ((i + 1) * w - .0015, r, .15 * r), ((i + 1) * w - .0015, 0)], 20),
            mats[i % 2], M)


def antenna(P, p, d, L, r=.009, mat="gun", base="steel_d"):
    """棒アンテナ。根元のばねと台、先に向かって細くなる棒、先の玉。"""
    M = np.array(aim(d, p))
    P.add(turned([(-.01, 0), (-.01, 2.6 * r, .003), (2 * r, 2.6 * r, .003), (2.6 * r, 1.7 * r, .002), (7 * r, 1.7 * r, .002),
                (7.6 * r, 1.2 * r, .001), (7.6 * r, 0)], 20), base, M)
    P.add(turned([(7 * r, 0), (7 * r, r, .001), (L * .55, r * .8, .001), (L * .55, r * .55, .001), (L - 2 * r, r * .45, .001),
                (L - 2 * r, r * .9, .002), (L, r * .9, .003), (L, 0)], 14), mat, M)


def barrel(P, a, b, r, brake=True, mat="gun", sleeve="steel_d", slots=3, shroud=0.0, muzzle=1.35):
    """銃身。a=根元, b=銃口。口径は外径の .5。先に制退器(横穴 slots 段)。shroud=根元から覆う放熱筒の長さの割合。"""
    M, L = _along(a, b)
    m = min(.30 * L, 7 * r) if brake else 0
    P.add(turned([(0, 0), (0, r * 1.25, .003), (.10 * L, r * 1.25, .004), (.12 * L, r, .003), (L - m, r, .002), (L - m, 0)], 32), mat, M)
    if shroud:
        P.add(turned([(.02 * L, r), (.02 * L, r * 1.7, .004), (shroud * L, r * 1.7, .004), (shroud * L, r)], 36), sleeve, M)
    R = r * muzzle
    x = L - m
    e = m or .03
    P.add(turned([(x, r * .9), (x, R * .92, .003), (x + .12 * e, R * .92, .002), (x + .16 * e, R, .003), (L, R, .004), (L, r * .56, .003),
                (L - 2.2 * r, r * .5, 0), (L - 2.2 * r, 0, 0)], 36), sleeve, M)
    if brake:
        for i in range(slots):
            z = x + m * (.28 + .20 * i)
            for s in (1, -1):
                P.add(skin(slot(0, 0, R * .9, m * .12), t=.004, c=.0015, r=.0008), "ink",
                    np.array(M) @ np.array(basis((0, 1, 0), (s, 0, 0), (s * (R + .0006), 0, z))) @ np.diag((1., 1, 1, 1)))


def handle(P, M, w, h, r=.014, mat="steel_d", foot=True):
    """つかみ手。幅 w・高さ h のコの字の管。曲げ半径は管の太さの 3 倍以上(実物の曲げ加工の限界)。"""
    R = min(max(3 * r, .03), .45 * w, .8 * h)
    X = [(-w / 2, 0, -.01), (-w / 2, 0, h - R)] + [(-w / 2 + R * (1 - math.cos(a)), 0, h - R + R * math.sin(a))
        for a in np.linspace(.2, math.pi / 2, 6)]
    X = X + [(-x, y, z) for x, y, z in X[::-1]]
    P.add(tube(X, r, 14), mat, M)
    if foot:
        for s in (-1, 1):
            P.add(turned([(-.004, 0), (-.004, r * 1.9, .003), (.010, r * 1.9, .003), (.016, r * 1.3, .002), (.016, 0)], 20), mat,
                np.array(M) @ np.array(aim((0, 0, 1), (s * w / 2, 0, 0))))


def vent(P, M, w, h, n=4, mat="slate_d", frame=None, tilt=35):
    """よろい戸の通気口。横 w・縦 h の穴に、羽根を n 枚。羽根は隣の羽根の縁が正面から重なって見える角度。"""
    M = np.array(M)
    P.add(skin(slot(0, 0, w, h, .012), t=.012, c=.002, r=.001), "ink", off(M, .0012))
    f = .010 + .02 * min(w, h)
    P.add(skin(slot(0, 0, w + 2 * f, h + 2 * f, .016), t=.02, c=.006, r=.003, holes=[slot(0, 0, w, h, .010)], hole_r=.003),
        frame or mat, off(M, .010))
    for i in range(n):
        y = h * ((i + .5) / n - .5)
        q = Billet.box(-w / 2, w / 2, -h / n * .46, h / n * .46, -.003, .003).geo(r=.0015)
        a = math.radians(tilt)
        R = np.eye(4)
        R[1:3, 1:3] = ((math.cos(a), -math.sin(a)), (math.sin(a), math.cos(a)))
        R[1, 3], R[2, 3] = y, .006
        P.add(q, mat, M @ R)


def latch(P, M, w, h, mat=None, frame="steel_d", d=.028):
    """四角い留め金。枠・ふた・起こすための指掛け。mat を省くと、機体の palette.py に beige があればそれ、なければ cream。"""
    mat = mat or ("beige" if "beige" in P.mats else "cream")
    M = np.array(M)
    P.add(skin(slot(0, 0, w * 1.16, h * 1.16, .012), t=d * .8, c=.006, r=.003), frame, off(M, .010))
    P.add(Billet.box(-w / 2, w / 2, -h / 2, h / 2, -.01, d).cut((0, -.5, 1), (0, -h * .30, d)).geo(c=.007, r=.003), mat, M)
    P.add(Billet.box(-w * .22, w * .22, -h * .56, -h * .40, 0, d * .62).geo(c=.004, r=.002), frame, M)


def strip(P, M, w, h, mat="lamp", frame="gun", d=.010):
    """細い灯。縁より一段くぼんだ所が光る。"""
    f = .004 + .18 * min(w, h)
    P.add(skin(slot(0, 0, w + 2 * f, h + 2 * f, .3 * min(w, h) + f), t=.02, c=.004, r=.002, holes=[slot(0, 0, w, h, .3 * min(w, h))],
            hole_r=.002), frame, off(M, d))
    P.add(skin(slot(0, 0, w * .99, h * .99, .3 * min(w, h)), t=.008, c=.002, r=.001), mat, off(M, d * .45))


def dial(P, M, prof, mats="steel", n=48):
    """同心の段の付いた丸い蓋・軸頭。prof=[(高さ, 半径[, 丸め])] を外側の根元から中心へ。mats は 1 つか、[(ここから先の番号, 材質)] で途中から変える。"""
    P.add(turned([(p[0], p[1], p[2] if len(p) > 2 else .003) for p in prof], n), mats, M)


def rail(P, M, L, w=.05, pitch=.024, mat="gun"):
    """取り付けレール(溝と山が一定間隔)。x 方向に長さ L。"""
    P.add(Billet.box(-L / 2, L / 2, -w * .36, w * .36, -.004, .010).geo(r=.002), mat, M)
    for i in range(int(L / pitch)):
        x = -L / 2 + (i + .5) * pitch
        P.add(Billet.box(x - pitch * .28, x + pitch * .28, -w / 2, w / 2, .006, .018).geo(c=.003, r=0), mat, M)


def ribs(P, M, L, w, h=.018, pitch=.028, mat="slate_d", duty=.5):
    """放熱の板の列。x 方向に長さ L、板の幅 w、高さ h。"""
    n = max(2, round(L / pitch))
    p = L / n
    for i in range(n):
        x = -L / 2 + (i + .5) * p
        P.add(Billet.box(x - p * duty / 2, x + p * duty / 2, -w / 2, w / 2, -.006, h).geo(c=.003, r=0), mat, M)


def nozzle(P, M, r, L, mat="steel_d", hot=None):
    """噴射口。のどの半径 .55r、開き角 15 度前後の釣り鐘形。hot=奥で光る材質。"""
    P.add(turned([(0, 0), (0, r * .72, .006), (L * .25, r * .62, .01), (L * .9, r * .98, .02), (L, r, .003), (L, r * .90, .003),
                (L * .35, r * .54, .02), (L * .2, r * .52, 0), (L * .2, 0, 0)], 48), mat, M)
    if hot: P.add(turned([(L * .21, r * .5, 0), (L * .23, 0, 0)], 32), hot, M)
