"""tug.py — IK の操作ボーンを、いろいろな向きへ引く試験。check_motion.py(機体ごと)と test_kit.py(試験用の骨格)が使う。
  U = tug.tug(arm)       {手足: 測った値}。キーは変えない(コマを送り直すと、元の姿勢に戻る)
  tug.ok(U)              (合格か, 1 行の説明)
測る値
  miss   先が来るはずの所(操作ボーンの位置。届かない所へ引いたら、その方向へ伸びきった所)と、実際の先との距離 mm
  turn   先の関節の向きと、操作ボーンの向きの差 °
  tilt   ひざ・ひじの、曲がる軸でないほうの角度の変わり °(0 でないと、ひざが横へ折れて見える)
  gear   二重関節の 2 本の軸の比率のずれ °
  side   ひざ・ひじの突き出る向きと、向きの目印の方向の差 °
  jump   操作ボーンを 5mm 動かすあいだに、関節が回る角度 °(大きいと、手足が跳んで見える)"""
import math
import bpy
import numpy as np
from mathutils import Matrix
import ik
# jump: 伸びきった腕を 5mm 縮めると、ひじは 10° 近く曲がる(幾何学的にそうなる)
LIMIT = dict(miss=.5, turn=.05, tilt=.1, gear=.05, side=1.0, jump=20)
gap = lambda A, B: math.degrees(2 * math.asin(min(1.0, float(np.linalg.norm(A[:3, :3] - B[:3, :3])) / 8 ** .5)))  # 2 つの向きの差 °


def tug(arm, only=None, frames=5, far=(.05, .15, .3, .6), tries=3, walk=50):
    """frames 個のコマで、far m ずつ tries 通りの向きへ引き、そのあと 5mm きざみで walk 歩動かす。"""
    P, B, sc = arm.pose.bones, arm.data.bones, bpy.context.scene
    L = [c for c in ik.chains(arm) if only is None or c["name"] in only]
    T = ik.times(arm)
    M = ik.fk(arm, ik.bones(L), T)
    R = np.random.default_rng(3)
    start, out = sc.frame_current, {}
    now = lambda n: np.array(P[n].matrix, float)
    up = bpy.context.view_layer.update

    def bends(c):  # 途中の関節の、直立から見た角度
        return [np.degrees(Matrix((np.linalg.inv(now(a) @ np.linalg.inv(ik.rest(B[a])) @ ik.rest(B[b])) @ now(b))[:3,
                    :3].tolist()).to_euler("XYZ")) for a, b in zip((c["root"], *c["mids"]), c["mids"])]

    def put(c, m, v):
        m = m.copy()
        m[:3, 3] += v
        P[c["ik"]].matrix = Matrix(m.tolist())
        up()

    for c in L:
        s = ik.Limb(arm, c, M)
        W = dict.fromkeys(LIMIT, 0.0)
        last = c["mids"][-1]
        out[c["name"]] = W
        note = lambda k, v: W.__setitem__(k, max(W[k], float(v)))
        for i in np.linspace(0, len(T) - 1, min(frames, len(T))).round().astype(int):
            f = T[i]
            sc.frame_set(math.floor(f), subframe=f % 1)
            m, was = now(c["ik"]), bends(c)
            for d in far:
                for v in R.normal(size=(tries, 3)):
                    put(c, m, v / np.linalg.norm(v) * d)
                    k = now(c["ik"])
                    h = now(c["root"])
                    g = k[:3, 3] - h[:3, 3]
                    q = now(last)
                    e = q[:3, :3] @ s.t + q[:3, 3] - h[:3, 3]
                    D = float(np.linalg.norm(g))
                    g = g / D * np.clip(D, s.close, s.V["m"][i])
                    note("miss", np.linalg.norm(e - g) * 1000)
                    b = bends(c)
                    note("tilt", max(abs(x[j] - y[j]) for x, y in zip(b, was) for j in (1, 2)))
                    if c["turn"]: note("turn", gap(now(c["end"]), k))
                    if s.gear:
                        note("gear", abs(b[0][0] - math.degrees(np.polyval(s.gear, math.radians(b[1][0])))))
                    n = e / np.linalg.norm(e)
                    flat = lambda w: ik.unit(w - n * (w @ n))
                    note("side", math.degrees(math.acos(np.clip(flat(h[:3, 0] * math.cos(s.angle) + h[:3,
                                2] * math.sin(s.angle)) @ flat(now(c["pole"])[:3, 3] - h[:3, 3]), -1, 1))))
            back = now(c["root"])[:3, 3] - m[:3, 3]
            for v in (back / np.linalg.norm(back), *np.eye(3) * (1 if i % 2 else -1)):
                before = None
                for j in range(walk):
                    put(c, m, v * .005 * j)
                    q = [now(x) for x in (c["root"], *c["mids"])]
                    if before: note("jump", max(gap(x, y) for x, y in zip(q, before)))
                    before = q
    sc.frame_set(start)
    return out


def ok(U, **limit):
    """(全部が LIMIT の内か, いちばん悪い値の説明)。limit = LIMIT と違う上限(gear=2 のように)"""
    lim = LIMIT | limit
    bad = [f"{n} の {k} {v:.2f}" for n, W in U.items() for k, v in W.items() if v > lim[k]]
    top = {k: max((W[k] for W in U.values()), default=0) for k in LIMIT}
    return bool(U) and not bad, f"{len(U)} 本: 先までの残り {top['miss']:.3f}mm  手首・足首の向き {top['turn']:.3f}°  横への傾き {top['tilt']:.3f}°  二重関節の比率 {top['gear']:.3f}°  ひざ・ひじの向き {top['side']:.2f}°  5mm ごとの回転 最大 {top['jump']:.1f}°" + (f"   だめな所 {' / '.join(bad[:4])}"
        if bad else "")
