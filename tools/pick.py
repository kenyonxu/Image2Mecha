"""原画の px を、部品の座標に読み替える(採寸)。カメラと姿勢は fit.json で解けているので、部品座標の平面を 1 つ決めれば 3D の点が決まる。
  python tools/pick.py projects/<名前> <関節> <平面> x,y x,y ...
平面: x=-.31(部品座標 m) / x=C-70, y=857, z=104(rig.py の SHEETS にある図の px)。右側の関節も、左側の図の座標で答える(左右反転ずみ)。
  python tools/pick.py projects/<名前> stereo wrist 名前=905,875/213,792 ...   左右の同じ部品を「2 方向から撮った写真」とみなす三角測量(左の px/右の px)
                                              胴などの真ん中の部品は、関節の名前(chest など)をそのまま書く
  python tools/pick.py projects/<名前> edge chest "578,212 591,202 597,195" "400,203 411,187 424,177"      左右の絵の「線」どうしの三角測量(lens.edge)。左の線の各点の 3D の位置が出る
  python tools/pick.py projects/<名前> draw chest out.png "540,150,650,250" "350,140,460,250" ".39,-1.0,.78 .40,-.93,.81" ...     部品座標の折れ線を、原画の左の範囲と右の範囲に重ねて描く。部品を書く前に、左右の両方に合うかを見る
  python tools/pick.py projects/<名前> disc elbow_L x 906,570 903,580 ...       軸 x に垂直な円盤の縁の点から、位置と半径を解く"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from angle import axes, world
from fit import load, project, scale


class Picker:
    def __init__(s, proj):
        s.proj = pathlib.Path(proj)
        s.rig = load(proj)
        F = json.load(open(s.proj / "fit.json", encoding="utf8"))
        s.q, s.size = F["camera"], F["size"]
        s.M = world(s.rig.joints(), s.rig.POSE)
        s.R = axes(s.q)
        s.sheets = getattr(s.rig, "SHEETS", {})
        for n, (j, A) in getattr(s.rig, "FRAMES", {}).items():  # 関節の中の追加の座標系
            s.M[n] = s.M[j] @ A

    def _j(s, j):
        b = j.split("_")[0]
        k = scale(s.rig, b)
        return s.M[j], k, np.array((-1 if j.endswith("_R") else 1, 1, 1)), s.sheets.get(b)

    def ray(s, px):
        """px を通る視線の (始点, 向き)。"""
        u, v = ((px[0] - s.size / 2) / s.q[3], (s.size / 2 - px[1]) / s.q[3])
        far = s.q[6] < .004
        if far:
            return np.array((0, 0, 2.0)) + s.R.T @ np.array((u - s.q[4], v - s.q[5], 30)), -s.R[2]
        D = 1 / s.q[6]
        o = np.array((0, 0, 2.0)) + s.R.T @ np.array((-s.q[4], -s.q[5], D))
        d = s.R.T @ np.array((u, v, -D))
        return o, d / np.linalg.norm(d)

    def local(s, j, px):
        """視線を部品座標(m、図の寸法)で返す。"""
        M, k, g, _ = s._j(j)
        o, d = s.ray(px)
        A = np.linalg.inv(M[:3, :3])
        return A @ (o - M[:3, 3]) / k * g, A @ d / k * g

    def plane(s, j, ax, val, pts):
        """平面(部品座標の軸 ax = val m)との交点。"""
        i = "xyz".index(ax)
        out = []
        for p in pts:
            o, d = s.local(j, p)
            out.append(o + d * (val - o[i]) / d[i])
        return np.array(out)

    def px(s, j, X):
        """部品座標(m) → 図の px。"""
        k, cx, cy, cz = s._j(j)[3]
        k = np.broadcast_to(k, 3)
        X = np.atleast_2d(X)
        return np.c_[cx + X[:, 0] / k[0], cy + X[:, 1] / k[1], cz - X[:, 2] / k[2]]

    def m(s, j, P):
        """図の px → 部品座標(m)。"""
        k, cx, cy, cz = s._j(j)[3]
        k = np.broadcast_to(k, 3)
        P = np.atleast_2d(P)
        return np.c_[(P[:, 0] - cx) * k[0], (P[:, 1] - cy) * k[1], (cz - P[:, 2]) * k[2]]

    def stereo(s, base, a, b):
        """関節 base_L の px a と base_R の px b が、部品の同じ点だとして、部品座標(m)と、2 本の視線の隙間(m, 小さいほど確か)を返す。"""
        (o, d), (p, e) = s.local(base + "_L", a), s.local(base + "_R", b)
        d, e = d / np.linalg.norm(d), e / np.linalg.norm(e)
        t = np.linalg.lstsq(np.stack([d, -e], 1), p - o, rcond=None)[0]
        x, y = o + d * t[0], p + e * t[1]
        return (x + y) / 2, float(np.linalg.norm(x - y))

    def twin(s, j, a, b):
        """左右の px の三角測量。手足(j=wrist など)は左右 2 つの関節、胴(j=chest など)は 1 つの関節の +x 側と -x 側。"""
        if j + "_L" in s.M: return s.stereo(j, a, b)
        from lens import Lens
        return s.__dict__.setdefault("_V", {}).setdefault(j, Lens(s.rig, j)).twin(a, b)

    def draw(s, j, out, boxes, lines, k=9):
        """部品座標の折れ線 lines を、原画の左の範囲 boxes[0] と右の範囲 boxes[1] に重ねた画。"""
        from PIL import Image, ImageDraw
        A = Image.open(s.proj / "refs" / "original.png").convert("RGB")
        f = max(A.size) / s.size
        C = ("#ff3030", "#2060ff", "#00b040", "#c040ff", "#ff9000", "#00b0c0")
        I = []
        for g, (x0, y0, x1, y1) in zip("LR", boxes):
            c = A.crop([int(v * f) for v in (x0, y0, x1, y1)]).resize((int((x1 - x0) * k), int((y1 - y0) * k)), Image.LANCZOS)
            d = ImageDraw.Draw(c, "RGBA")
            I.append(c)
            for v in range(int(-(-x0 // 10) * 10), int(x1), 10):
                d.line([((v - x0) * k, 0), ((v - x0) * k, c.height)], fill=(255, 0, 0, 90 if v % 50 == 0 else 35))
                d.text(((v - x0) * k + 2, 1), str(v), fill=(200, 0, 0, 255))
            for v in range(int(-(-y0 // 10) * 10), int(y1), 10):
                d.line([(0, (v - y0) * k), (c.width, (v - y0) * k)], fill=(0, 60, 255, 90 if v % 50 == 0 else 35))
                d.text((1, (v - y0) * k + 1), str(v), fill=(0, 60, 220, 255))
            for i, L in enumerate(lines):
                P = [((u - x0) * k, (v - y0) * k) for u, v in (s.proj_(f"{j}_{g}", L) if j + "_L" in s.M
                        else s.proj_(j, np.array(L) * ((1 if g == "L" else -1), 1, 1)))]
                d.line(P, fill=C[i % 6], width=2)
                for x, y in P: d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=C[i % 6])
        w = Image.new("RGB", (sum(c.width for c in I) + 12, max(c.height for c in I)), "white")
        w.paste(I[1], (0, 0))
        w.paste(I[0], (I[1].width + 12, 0))
        w.save(out)
        return out

    def outline(s, j, shape, pts, v0, soft=None):
        """原画の輪郭の点 pts に、部品座標の曲線 shape(v)→(N, 3) を写した線が重なるような v を解く。soft=[(番号, 目安, ばらつき)]。返り値 = (v, 各点の残差 px)。"""
        from scipy.optimize import least_squares
        pts = np.asarray(pts, float)
        def far(v):
            L = s.proj_(j, shape(v))
            a, b = L, np.roll(L, -1, 0)
            u = b - a
            w = pts[:, None] - a
            t = np.clip((w * u).sum(2) / np.maximum((u * u).sum(1), 1e-9), 0, 1)
            return np.linalg.norm(w - t[..., None] * u, axis=2).min(1)
        r = least_squares(lambda v: np.r_[far(v), [(v[i] - m) / d for i, m, d in soft or []]], v0)
        return r.x, far(r.x)

    def disc(s, j, ax, pts, guess=(0.0, .2)):
        """軸 ax に垂直な円盤の縁の点 → (軸方向の位置, 半径, 中心のずれ 2 つ), 残差 px。"""
        i = "xyz".index(ax)
        k = [a for a in range(3) if a != i]
        t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        def shape(v):
            X = np.zeros((120, 3))
            X[:, i] = v[0]
            X[:, k[0]] = v[2] + v[1] * np.cos(t)
            X[:, k[1]] = v[3] + v[1] * np.sin(t)
            return X
        return min((s.outline(j, shape, pts, (x, guess[1], 0, 0), [(2, 0, .05), (3, 0, .05)])
                for x in (guess[0], guess[0] - .3, guess[0] + .3)), key=lambda q: (q[1] ** 2).sum())

    def proj_(s, j, X):
        """部品座標(m) → 原画の px。"""
        M, k, g, _ = s._j(j)
        return project(s.q, np.atleast_2d(X) * k * g @ M[:3, :3].T + M[:3, 3], s.size)


if __name__ == "__main__":
    P = Picker(sys.argv[1])
    xy = lambda t: tuple(map(float, t.split(",")))
    if sys.argv[2] == "stereo":
        for q in sys.argv[4:]:
            n, r = q.split("=")
            X, e = P.twin(sys.argv[3], *map(xy, r.split("/")))
            print(f"{n:10} m ({X[0]:.3f}, {X[1]:.3f}, {X[2]:.3f})  2 本の視線の隙間 {e * 1000:.0f}mm")
        sys.exit()
    if sys.argv[2] == "edge":
        from lens import edge
        L, R = ([xy(q) for q in t.split()] for t in sys.argv[4:6])
        for a, (X, b, g) in zip(L, edge(lambda a, b: P.twin(sys.argv[3], a, b), L, R)):
            print(f"左 ({a[0]:.0f},{a[1]:.0f})  右 ({b[0]:.1f},{b[1]:.1f}) → m ({X[0]:.3f}, {X[1]:.3f}, {X[2]:.3f})  2 本の視線の隙間 {g * 1000:.0f}mm")
        sys.exit()
    if sys.argv[2] == "draw":
        print(P.draw(sys.argv[3], sys.argv[4], [tuple(map(float, t.split(","))) for t in sys.argv[5:7]],
                [[xy(q) for q in t.split()] for t in sys.argv[7:]]))
        sys.exit()
    if sys.argv[2] == "disc":
        v, e = P.disc(sys.argv[3], sys.argv[4], [xy(t) for t in sys.argv[5:]])
        print(f"{sys.argv[4]} = {v[0]:.3f} m  半径 {v[1]:.3f} m  中心のずれ ({v[2]:.3f}, {v[3]:.3f})  残差 平均 {e.mean():.1f}px 最大 {e.max():.1f}px")
        sys.exit()
    j, pl, *pts = sys.argv[2:]
    ax, v = pl.split("=")
    i = "xyz".index(ax)
    if "." in v:
        v = float(v)
    else:
        sh = P._j(j)[3]
        q = [sh[1], sh[2], sh[3]]
        q[i] = sh[1] + float(v[1:] or 0) if v[0] == "C" else float(v)
        v = P.m(j, [q])[0][i]
    pts = [xy(p) for p in pts]
    X = P.plane(j, ax, v, pts)
    S = P.px(j, X) if P._j(j)[3] else X * np.nan
    for a, x, z in zip(pts, X, S):
        print(f"原画({a[0]:.0f},{a[1]:.0f}) → m ({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f})   図 px (x {z[0]:.1f}, y {z[1]:.1f}, z {z[2]:.1f})")
