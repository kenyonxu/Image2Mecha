"""photos.py — 同じ姿勢を写した何枚かの写真から、カメラと点の 3D の位置をまとめて解く(写真測量の束調整)。四面図の代わりに使う。
  python tools/photos.py projects/<名>              → measure/photos.json(カメラと点の位置 m)と、確認図 out/photos_<写真>.jpg
写真に写っている姿勢(関節の角度)は、骨格ができてから tools/silfit.py が解く。
入力は measure/points.py:
  SIZE = 1600                                       # 写真を正方形にそろえた一辺 px(refs/photos/<写真>.png)
  CAM = {"side": (方位, 仰角, ロール, px/m, 横, 縦, 1/距離)}   # 初めの見当(fit.py の camera と同じ 7 つ)
  P = {"点の名": {"side": (u, v), "front": (u, v)}}     # 名前の _L と _R は左右の同じ点。鏡写しの条件(_R の x = -_L の x)が掛かる。_M は対称面(x = 0)の上の点で、写真 1 枚でもよい
  FREE = ("lamp",)                                  # 頭がこの語の点には、鏡写しの条件を掛けない(左右で向きの違う物)
  LEVEL = [("foot_FL", …)]                          # 同じ高さの点の組(高さが決まるので、写真 1 枚でもよい)
  SCALE = ("top", "foot", 4.5)                      # 2 点の高さの差 m(縮尺を決める)
  FLOOR = .20                                       # SCALE の低いほうの点の、床からの高さ m
  ORIGIN = "点の名"                                  # y の原点にする点(ORIGIN_Y を書くと、その点の y をその値にする)
  DISCS = {"fan_L": {"side": [(u, v), …]}}          # 傾きの共通な面の上の真円と、その輪郭の px。円は円に見えるはず、という条件が、奥行きの伸び縮みを決める(写真が 2 方向しか無いと、点だけでは決まらない)
  DISC0 = {"fan": (x, y, z, 半径)}                   # 円の中心と半径の見当 m(_L の値。頭の語ごとに 1 つ)
  TILT = 23.5                                       # DISCS の面の、前下がりの角度の見当 °
  WEIGHT = {"語": .3}                               # 読み取りの粗い点の重さ(頭がこの語の点)
ほかの道具からは  from photos import Photos; V = Photos(proj)  で、V.at("名") 点の位置、V.px("side", 点) 点の写る px、V.lens("side") 写真の視線(lens.Lens と同じ使い方、座標は世界)。"""
import importlib.util, json, math, os, pathlib, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # スレッドの数で足し算の順が変わると、末尾の桁が揺れて、同じ答えにならない
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import say
CS = np.array((10, 10, 5, 60, 1, 1, .05))  # カメラの 7 つの値の、動く大きさの目安


def read(proj):
    f = pathlib.Path(proj) / "measure" / "points.py"
    sp = importlib.util.spec_from_file_location("points", f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def head(n, table):
    """名前 n の頭に当たる語の値。"""
    return next((table[k] for k in sorted(table, key=len, reverse=True) if n.startswith(k)), None)


class Photos:
    """解いた結果。点の位置は世界の座標 m(前 -Y, 上 +Z, 左 +X)。posed = 点の位置ではなく、写真の姿勢(rig.PHOTO)と合わせて使うとき。姿勢を解いたときに少し直したカメラになる。"""
    def __init__(s, proj, posed=False):
        J = json.load(open(pathlib.Path(proj) / "measure" / "photos.json", encoding="utf8"))
        s.cam, s.X, s.size = J["posed" if posed else "camera"], {k: np.array(v)
            for k, v in J["points"].items()}, J["size"]

    def at(s, n): return s.X[n]

    def px(s, photo, X):
        """世界の点 → 写真の px。"""
        from fit import project
        return project(s.cam[photo], np.atleast_2d(X), s.size)

    def lens(s, photo):
        from types import SimpleNamespace
        from lens import Lens
        rig = SimpleNamespace(FIT=dict(camera=s.cam[photo], size=s.size), POSE={}, SCALE={}, DIM=dict(one=1.0),
            joints=lambda: [("world", None, (0, 0, 0))])
        return Lens(rig, "world")


def dist(o, d, A, B):
    """視線(o, d)と、線分の軸 A→B の、いちばん近い所。(軸の上の位置 0〜1, 離れ m)。"""
    u = B - A
    w = np.cross(d, u)
    n = np.linalg.norm(w, axis=1)
    h = np.abs(((o - A) * w).sum(1)) / np.maximum(n, 1e-9)
    e = u - d * (d @ u)[:, None]
    return ((o - A) * e).sum(1) / np.maximum((e * u).sum(1), 1e-9), h


def turned(V, outs, knots, A, B, r=.3, fix=None, soft=.02):
    """写真に写った輪郭から、回転体の軸と太さを解く。輪郭の視線は回転体に接するので、視線と軸の離れ = その高さの半径。
    outs = [{写真: [px, …]}, …](同じ形の物が何本かあれば、1 本ずつ。軸は別々、太さは共通)、knots = 太さを決める軸の上の位置(0 = A, 1 = B)、A, B = 軸の両端の見当(1 本ごと)。
    fix = {(何本目, 0 か 1): 位置} で端を固定。返り値 = (軸の両端 (本, 2, 3), 太さ m, 残りのずれ m)。軸に沿った端の位置は輪郭からは決まらないので、見当の値のまま残る。"""
    from scipy.optimize import least_squares
    k = np.asarray(knots, float)
    E0 = np.stack([np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)], 1)
    rays = []
    for o in outs:
        R = [V.lens(c)(p) for c, L in o.items() for p in L]
        rays.append((np.array([a for a, _ in R]), np.array([b for _, b in R])))
    hold = np.array([[(i, j) in (fix or {}) for j in (0, 1)] for i in range(len(outs))])
    r0 = np.broadcast_to(np.asarray(r, float), k.shape)

    def f(v, raw=False):
        E, q = E0 + v[:E0.size].reshape(E0.shape) * ~hold[..., None], r0 * np.exp(v[E0.size:])
        e = []
        for (o, d), (a, b) in zip(rays, E):
            t, h = dist(o, d, a, b)
            e.append(h - np.interp(t, k, q))
        if raw: return E, q, np.concatenate(e)
        u = E0[:, 1] - E0[:, 0]
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        slide = ((E - E0) * u[:, None]).sum(-1)
        return np.r_[np.concatenate(e) / .01, slide.ravel() * 100, v * soft, np.diff(v[E0.size:]) * soft]
    s = least_squares(f, np.zeros(E0.size + len(k)), loss="soft_l1")
    return f(s.x, True)


def ball(V, out, c, r):
    """球の中心と半径。out = {写真: 輪郭の px}。"""
    from scipy.optimize import least_squares
    R = [V.lens(p)(q) for p, L in out.items() for q in L]
    o, d = np.array([a for a, _ in R]), np.array([b for _, b in R])
    e = lambda v: np.linalg.norm(np.cross(v[:3] - o, d), axis=1) - v[3]
    s = least_squares(lambda v: np.r_[e(v) / .01, (v - np.r_[c, r]) * .1], np.r_[c, r], loss="soft_l1")
    return s.x[:3], s.x[3], e(s.x)


def solve(proj):
    from scipy.optimize import least_squares
    from angle import axes
    from fit import project
    m = read(proj)
    N = {n: v for n, v in m.P.items() if len(v) > 1 or n.endswith("_M") or any(n in g for g in m.LEVEL)
        or (n[-2:] in ("_L", "_R") and n[:-1] + ("R" if n[-1] == "L" else "L") in m.P
        and head(n, dict.fromkeys(m.FREE, 1)) is None)}
    C = list(m.CAM)
    base, var = {}, []  # base = {点: (変数の番号, x の向き)}
    for n in N:
        o = n[:-2] + "_L"
        k = o if n.endswith("_R") and o in N and head(n, dict.fromkeys(m.FREE, 1)) is None else n
        if k not in var: var.append(k)
        base[n] = (var.index(k), -1.0 if k != n else 1.0)
    obs = [(C.index(c), n, uv, head(n, getattr(m, "WEIGHT", {})) or 1.0) for n, v in N.items() for c, uv in v.items()]
    ci, vi = np.array([o[0] for o in obs]), np.array([base[o[1]][0] for o in obs])
    sg = np.array([(base[o[1]][1], 1, 1) for o in obs])
    uv, w = np.array([o[2] for o in obs], float), np.array([o[3] for o in obs])
    q0 = np.array([m.CAM[c] for c in C], float)
    # 点の初めの位置: いちばん初めのカメラの、対称面の近くを通る視線の上
    X0 = np.zeros((len(var), 3))
    for i, n in enumerate(var):
        A, b = [], []
        for c, k, p, _ in obs:
            if base[k][0] == i:
                R, q = axes(q0[c]), q0[c]
                g = np.array((base[k][1], 1, 1))
                d = R.T @ np.array(((p[0] - m.SIZE / 2) / q[3], (m.SIZE / 2 - p[1]) / q[3], -1 / q[6])) * g
                o = (np.array((0, 0, 2.0)) + R.T @ np.array((-q[4], -q[5], 1 / q[6]))) * g
                T = np.eye(3) - np.outer(d, d) / (d @ d)
                A.append(T)
                b.append(T @ o)
        X0[i] = np.linalg.solve(sum(A) + np.eye(3) * 1e-3, sum(b) + np.array((0, 0, 2)) * 1e-3)
    mid = [i for i, n in enumerate(var) if n[-2:] == "_M"]
    a, b, h = m.SCALE
    # 真円: 変数は、面の傾きと、円ごとの (x, 上の点に対する前後, 高さ, 半径)。_L と _R は鏡写し
    K = getattr(m, "DISCS", {})
    ck = sorted({n[:-2] if n[-2:] in ("_L", "_R") else n for n in K})
    cobs = [(C.index(c), ck.index(n[:-2] if n[-2:] in ("_L", "_R") else n), -1.0 if n[-2:] == "_R" else 1.0, np.array(L, float), n)
        for n, v in K.items() for c, L in v.items()]
    c0 = np.array([m.DISC0[n] for n in ck], float).reshape(-1, 4)
    nv = 7 * len(C) + 3 * len(var)

    def rings(v, q):
        """円の輪郭を面へ落とした点の、半径とのずれ m(とそこでの px/m)。"""
        t, E = math.radians(m.TILT) + v[nv] * .1, []
        c = c0 + v[nv + 1:].reshape(-1, 4)
        n = np.array((0, -math.sin(t), math.cos(t)))
        for i, j, g, L, _ in cobs:
            R, p = axes(q[i]), q[i]
            d = np.c_[(L[:, 0] - m.SIZE / 2) / p[3], (m.SIZE / 2 - L[:, 1]) / p[3], np.full(len(L), -1 / p[6])] @ R
            o = np.array((0, 0, 2.0)) + np.array((-p[4], -p[5], 1 / p[6])) @ R
            e = c[j, :3] * (g, 1, 1)
            X = o + d * (((e - o) @ n) / (d @ n))[:, None]
            E.append((np.linalg.norm(X - e, axis=1) - c[j, 3]) * p[3])
        return E, t, c
    at = lambda X, n: X[base[n][0]] * (base[n][1], 1, 1)

    def res(v, soft=True):
        q, X = v[:7 * len(C)].reshape(-1, 7) * CS + q0, v[7 * len(C):nv].reshape(-1, 3)
        P = X[vi] * sg
        e = np.zeros((len(obs), 2))
        for c in range(len(C)):
            k = ci == c
            e[k] = project(q[c], P[k], m.SIZE) - uv[k]
        r = np.linalg.norm(e, axis=1)
        if not soft: return e, q, X
        e = e * (w / 2)[:, None]
        r = np.linalg.norm(e, axis=1)
        e = e * (np.sqrt(2 * (np.sqrt(1 + r ** 2) - 1)) / np.maximum(r, 1e-9))[:, None]  # 大きな読み違いに引きずられない
        L = [(at(X, n)[2] - at(X, g[0])[2]) * 40 for g in m.LEVEL for n in g[1:] if n in base and g[0] in base]
        return np.r_[e.ravel(), L, (at(X, a)[2] - at(X, b)[2] - h) * 1000, (at(X, b)[2] - m.FLOOR) * 1000,
            (at(X, m.ORIGIN)[1] - getattr(m, "ORIGIN_Y", 0)) * 1000,
            X[mid, 0] * 300, (q[:, 3] / q[:, 6] / (q0[:, 3] / q0[:, 6]) - 1) * .5, ((X - X0) * 1e-3).ravel(),
            *([np.arcsinh(np.concatenate(rings(v, q)[0]) / 4) * 2, v[nv:nv + 1], (v[nv + 1:].reshape(-1, 4) / (.5, .5, .5, .1)).ravel()]
                if K else [])]

    r = least_squares(res, np.r_[np.zeros(7 * len(C)), X0.ravel(), np.zeros(1 + c0.size if K else 0)], x_scale="jac", max_nfev=80)
    e, q, X = res(r.x, False)
    d = np.linalg.norm(e, axis=1)
    for i, c in enumerate(C):
        print(f"{c:10} 方位 {q[i][0]:.1f}° 仰角 {q[i][1]:.1f}° ロール {q[i][2]:.1f}° 縮尺 {q[i][3]:.1f}px/m 距離 {1 / q[i][6]:.1f}m 焦点距離 {q[i][3] / q[i][6]:.0f}px  RMS {np.sqrt((d[ci == i] ** 2).mean()):.1f}px  {(ci == i).sum()} 点")
    print(f"全体 RMS {np.sqrt((d ** 2).mean()):.2f}px  中央値 {np.median(d):.2f}px")
    if K:
        E, t, c = rings(r.x, q)
        print(f"真円の面の傾き {math.degrees(t):.1f}°  " + "  ".join(f"{n}@{C[i]} {np.sqrt((u ** 2).mean()):.1f}px"
                for (i, _, _, _, n), u in zip(cobs, E)))
        for n, u in zip(ck, c): print(f"  円 {n:8} 中心 {u[:3].round(3)}  半径 {u[3]:.3f}")
    print("ずれの大きい点: " + "  ".join(f"{obs[i][1]}@{C[obs[i][0]]} {d[i]:.0f}({e[i][0]:+.0f},{e[i][1]:+.0f})"
            for i in np.argsort(-d)[:14]))
    Q = {n: at(X, n) for n in N}
    out = pathlib.Path(proj) / "measure" / "photos.json"
    json.dump(dict(size=m.SIZE, camera={c: q[i].tolist() for i, c in enumerate(C)}, points={n: [round(float(t), 4) for t in p]
        for n, p in Q.items()}, rms_px=float(np.sqrt((d ** 2).mean()))), open(out, "w", encoding="utf8", newline="\n"), indent=1)
    from PIL import Image, ImageDraw
    o = pathlib.Path(proj) / "out"
    o.mkdir(exist_ok=True)
    for i, c in enumerate(C):
        im = Image.open(pathlib.Path(proj) / "refs" / "photos" / f"{c}.png").convert("RGB")
        g = ImageDraw.Draw(im)
        for n, p in Q.items():
            u = project(q[i], p[None], m.SIZE)[0]
            t = m.P[n].get(c)
            g.ellipse((*(u - 3), *(u + 3)), fill=(0, 90, 255) if t else (0, 170, 60))
            g.text((u[0] + 4, u[1] - 5), n, fill=(0, 60, 200) if t else (0, 120, 40))
            if t: g.ellipse((t[0] - 6, t[1] - 6, t[0] + 6, t[1] + 6), outline=(255, 0, 0), width=2)
        im.save(o / f"photos_{c}.jpg", quality=92)
    return Q


if __name__ == "__main__":
    for n, p in solve(sys.argv[1]).items():
        if "-v" in sys.argv: print(f"  {n:14} {p.round(3)}")
