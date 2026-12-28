"""blocks.py — 四面図の px で、塊・棒・円盤を書く窓口。見本は projects/unit24/parts と projects/unit44/parts。
  Q = Box(P, Sheet(m/px, 中心の x, 横の図の y, 高さ))     # px から m への換算は forge.Sheet
  Q.slab([(奥行き, 高さ), ...], x0, x1)                   # 側面図の輪郭 → 左右の厚み。face は正面図の輪郭 → 前後の厚み
  Q.rod((x, y, z), (x, y, z), 半径)  Q.axle(y, z, [(x, 半径, 丸め), ...])"""
import contextlib
import numpy as np
import rig
from comp import scale, true
from drape import Solid, slab
from forge import FRONT, Billet, aim, basis, turned, unit
OUT, IN, FWD, BAK, UP, DN = (np.array(v, float) for v in ((1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)))


def AXL(o=(0, 0, 0), s=1):
    """左右の軸に立つ円盤の座標系(z = +x。s=-1 なら -x)。"""
    return basis((0, 1, 0), (s, 0, 0), o)


@contextlib.contextmanager
def metric(P, j):
    """この中は実寸の座標で書く(関節 j の部品の倍率で割っておき、組み立てのときの倍率と打ち消し合わせる)。手や丸い物が、つぶれずに組める。"""
    with P.moved(np.diag((*(1 / scale(rig, j)), 1.0))): yield


class Box:
    """部品 1 つを書く窓口。P = 部品, S = 図の換算, mat = 塊の材質。b(...) で足した塊は、あとで型紙を張る相手(base)になる。
    k = 部品の倍率。幅・奥行き・高さで違うときに渡すと、丸い物が真円のまま組める。どの塊にも cuts=[(向き, (x, y, z) px)] で切り落とす面を渡せる。"""
    def __init__(s, P, S, mat="slate", k=1):
        s.P, s.S, s.mat, s.k, s.base = P, S, mat, k, []

    def b(s, g, m=None):
        s.base.append(s.P.add(g, m or s.mat))
        return g

    def _cut(s, q, m, c, r, cuts):
        for n, p in cuts: q = q.cut(n, s.S.p(*p))
        return s.b(q.geo(c=c, r=r), m)

    def slab(s, poly, x0, x1, m=None, c=.012, r=.005, cuts=()):
        """側面図の輪郭 → 左右 x0..x1 の塊。"""
        return s._cut(slab(s.S, poly, x0, x1), m, c, r, cuts)

    def face(s, poly, y0, y1, m=None, c=.012, r=.005, cuts=()):
        """正面図の輪郭 (x, z) → 前後 y0..y1 の塊。"""
        L = [q[:2] for q in s.S.front(poly)]
        a, b = -s.S.Y(max(y0, y1)), -s.S.Y(min(y0, y1))
        try: q = Billet.prism(L, a, b, FRONT)
        except ValueError: q = Solid.extrude(L, a, b, FRONT)
        return s._cut(q, m, c, r, cuts)

    def box(s, x0, x1, y0, y1, z0, z1, m=None, c=.012, r=.005, cuts=()):
        return s._cut(s.S.box(x0, x1, y0, y1, z0, z1), m, c, r, cuts)

    def hull(s, pts, m=None, c=.012, r=.005, x=None, cuts=()):
        """[(中心からの幅, 側面 y, 図の z)] を左右対称に包む塊。x = 中心の px(書かなければ図の中心)。"""
        x = s.S.cx if x is None else x
        return s._cut(Billet.hull([s.S.p(x + g * a, y, z) for a, y, z in pts for g in (1, -1)]), m, c, r, cuts)

    def pts(s, pts, m=None, c=.012, r=.005, cuts=()):
        """px の点 (x, y, z) を包む塊(左右対称にしない)。"""
        return s._cut(Billet.hull([s.S.p(*p) for p in pts]), m, c, r, cuts)

    def plank(s, a, b, w, t, m=None, c=.012, r=.005, side=(0, 1, 0), cuts=(), ends=(0, 0)):
        """px の 2 点 a(上)→b(下) を芯にした、傾いた角材。w=side 方向の幅 px, t=厚み px。cuts は芯の座標(幅, 上, 外) px で書く。返り値=(形, 座標系: x=幅の向き, y=上, z=外)。"""
        a, b = s.S.p(*a), s.S.p(*b)
        L, k = float(np.linalg.norm(b - a)), s.S.ky
        d = (b - a) / L
        u = np.asarray(side, float)
        u = unit(u - d * (u @ d))
        M = basis(u, np.cross(d, u), (a + b) / 2)
        q = Billet.box(-w * k / 2, w * k / 2, -L / 2 - ends[1] * k, L / 2 + ends[0] * k, -t * k / 2, t * k / 2)
        for n, p in cuts: q = q.cut(n, np.asarray(p, float) * k)
        return s.b(q.at(M).geo(c=c, r=r), m), M

    def turn(s, a, b, prof, m="gun", n=36, ends=False):
        """px の 2 点 a→b を軸にした回転体。prof=[(a からの距離 px, 半径 px, 丸め px)]。ends=True なら、距離を a〜b の割合(0〜1)で書く。"""
        a, b, k = s.S.p(*a), s.S.p(*b), s.S.ky
        L = float(np.linalg.norm(b - a)) if ends else k
        return s.P.add(turned([(t * L, r * k, (f[0] if f else 1) * k) for t, r, *f in prof], n), m, true(s.k, aim(unit(b - a), a)))

    def rod(s, a, b, r, m="gun", n=24, f=.12):
        """px の 2 点を結ぶ丸棒。r は px。"""
        return s.turn(a, b, [(0, 0), (0, r, f * r), (1, r, f * r), (1, 0)], m, n, True)

    def axle(s, y, z, prof, m="steel", side=1, n=48, x=None):
        """左右の軸に立つ円盤。prof=[(正面図の x, 半径 px, 丸め px)]。side=-1 なら内側(左右反転)。"""
        c, k = s.S.cx if x is None else x, s.S.kx
        R = float(np.sqrt(abs(s.S.ky * s.S.kz)))
        return s.P.add(turned([((q - c) * k, r * R, (f[0] if f else 1) * k) for q, r, *f in prof], n), m,
            true(s.k, AXL(s.S.p(c, y, z), side)))
