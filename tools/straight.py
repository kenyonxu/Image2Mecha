"""straight.py — まっすぐな軸を持つ左右対称の物(銃・砲・前腕・刀)を、その物の座標で書く窓口。
座標 m: x=左右(中心の面が 0), y=後ろ, z=上。部品の座標へは行列 N で置く。どの箱も軸に直角・中心の面について左右対称になるので、真上・真横・正面のどこから見ても歪まない。
  from straight import Straight
  G = Straight(P, N)                                             # N = その物の座標 → 部品の座標(4x4)。rig.SQUARE[名前]["frame"] をそのまま使える
  b = G.add(G.box(.077, .22, 1.03, -.12, .138, top=.046), "iron")     # 幅 ±.077。top, bot = 上と下の面の半幅(角を 45° に落とす)
  G.add(G.side([(y, z), ...], .05), "gun")                       # 横から見た輪郭を、左右へ押し出す(lo= を書くと片側だけ)
  G.add(G.hull((x, y, z), ...), "iron")                          # x > 0 の側の角だけ書く。反対側は自動
  G.ring("steel", (y, 半径, 丸め), ...)  G.axle("steel", (x, 半径, 丸め), ..., at=(y, z), both=True)      # 前後の軸の回転体、左右の軸の回転体
  G.line(b, "top", (x, y), (x, y))   G.bolts(b, "sides", (y, z))   G.mark(b, "top", x0, x1, y0, y1, "white")   G.text(b, "inner", "44", y, z, 高さ)
面の名前: top 上(x, y) / under 下(x, y) / inner +x の側面(y, z) / outer -x の側面(y, z) / sides 両側面 / front 前(x, z) / back 後ろ(x, z)。
寸法の出し方: 原画の角の px から、向きと寸法を一緒に解く(python tools/square.py projects/<名前> <物>)。解けた後の 1 点ずつの採寸も square.py でできる。"""
import numpy as np
from drape import Solid
from forge import FRONT, LEFT, TOP, Billet, basis, merge, turned

FAR = 5.0
FACE = {"top": lambda a, b: ((a, b, FAR), (0, 0, -1)), "under": lambda a, b: ((a, b, -FAR), (0, 0, 1)), "inner": lambda a,
    b: ((FAR, a, b), (-1, 0, 0)), "outer": lambda a, b: ((-FAR, a, b), (1, 0, 0)), "front": lambda a, b: ((a, -FAR, b), (0, 1, 0)),
    "back": lambda a, b: ((a, FAR, b), (0, -1, 0))}


class Straight:
    def __init__(s, P, N=None): s.P, s.N = P, np.eye(4) if N is None else np.array(N, float)
    def g(s, x, y, z): return (s.N @ (x, y, z, 1))[:3]
    def way(s, x, y, z): return s.N[:3, :3] @ np.array((x, y, z), float)
    def at(s, x, y, z, ax=(1, 0, 0), up=(0, 0, 1)): return s.N @ np.array(basis(ax, up, (x, y, z)))  # 小物を置く座標系(ax=x 軸, up=z 軸)

    # ---- 塊(その物の座標のまま。足し引きしてから add で置く)
    @staticmethod
    def box(w, y0, y1, z0, z1, top=None, bot=None, lo=None):
        """幅 ±w の箱。top, bot = 上と下の面の半幅(両方の角を 45° に落とす)。lo を書くと lo..w の片側だけ。"""
        q = Billet.box(*sorted((-w if lo is None else lo, w)), y0, y1, z0, z1)
        for t, z, k in ((top, z1, 1), (bot, z0, -1)):
            if t is not None:
                for g in (1, -1): q = q.cut((g, 0, k), (g * t, 0, z))
        return q

    @staticmethod
    def side(o, w, lo=None):
        """横から見た輪郭 [(y, z)](へこみ可)を、幅 ±w(lo を書けば lo..w)に押し出した塊。"""
        return Solid.extrude(o, *sorted((-w if lo is None else lo, w)), LEFT)

    @staticmethod
    def plan(o, z0, z1):
        """真上から見た輪郭の右半分 [(x, y)](x >= 0, 前から後ろへ)を、左右対称にして z0..z1 に押し出した塊。"""
        return Solid.extrude([*o, *((-x, y) for x, y in reversed(o) if x > 1e-6)], z0, z1, TOP)

    @staticmethod
    def cross(o, y0, y1):
        """前から見た断面の輪郭 [(x, z)] を、y0..y1 に押し出した塊(肩の切り欠きなど)。"""
        return Solid.extrude(o, -y1, -y0, FRONT)

    @staticmethod
    def hull(*pts): return Billet.hull([(g * x, y, z) for x, y, z in pts for g in (1, -1)])

    def add(s, q, m, c=.006, r=.003):
        """塊を置く。q を並び [a, b] にすると、重ねた別々の形を 1 個の部品にまとめる(境目に輪郭線が出ない)。"""
        return s.P.add(merge([v.geo(c=c, r=r) for v in q]) if isinstance(q, (list, tuple)) else q.geo(c=c, r=r), m, s.N)

    def ring(s, m, *q, at=(0, 0), n=48):
        """前後の軸の回転体 [(y, 半径, 丸め)]。at=軸の (x, z)。"""
        return s.P.add(turned([(y - q[0][0], r, *f) for y, r, *f in q], n), m, s.at(at[0], q[0][0], at[1], (1, 0, 0), (0, 1, 0)))

    def axle(s, m, *q, at, both=False, n=48):
        """左右の軸の回転体 [(x, 半径, 丸め)]。x の順に、+ へも - へも書ける。at=軸の (y, z)。both=True なら反対側にも付く。"""
        d = 1 if q[-2][0] > q[0][0] else -1
        return [s.P.add(turned([(abs(x - q[0][0]), r, *f) for x, r, *f in q], n), m, s.at(k * q[0][0], *at, (0, 1, 0), (k * d, 0, 0)))
            for k in ((1, -1) if both else (1,))]

    # ---- 細部: 面の名前と、その面の上の座標で書く。長方形は長方形のまま載る(px の四角を写すと、読み取りの誤差でひし形になる)
    def _do(s, g, face, fn):
        for f in ("inner", "outer") if face == "sides" else (face,):
            fn(FACE[f], s.way(*FACE[f](0, 0)[1]), g if isinstance(g, (list, tuple)) else [g])

    def line(s, g, face, *q, w=.005, mat="ink"):
        s._do(g, face, lambda F, d, o: s.P.groove([s.g(*F(*p)[0]) for p in q], d, w, mat, only=o))
    def bolts(s, g, face, *q, r=.007, style="sink"):
        s._do(g, face, lambda F, d, o: s.P.bolts([s.g(*F(*p)[0]) for p in q], d, r, style, o))
    def mark(s, g, face, a0, a1, b0, b1, mat, step=.02):
        s._do(g, face, lambda F, d, o: s.P.decal([s.g(*F(*p)[0]) for p in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))], d, mat,
                step=step, only=o))

    def text(s, g, face, t, a, b, h, mat="white", up=None, **k):
        """文字。up=文字の上の向き(その物の座標)。書かなければ、側面・前後は上、上下の面は前(持った人から読める向き)。"""
        up = up or ((0, -1, 0) if face in ("top", "under") else (0, 0, 1))
        s._do(g, face, lambda F, d, o: s.P.text(t, s.g(*F(a, b)[0]), d, h, s.way(*up), mat, only=o, **k))
