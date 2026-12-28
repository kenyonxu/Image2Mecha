"""前脚のもも(六角の箱)を、写真 2 枚の左右の角と辺から解く。  python projects/dani/measure/slab.py
条件: 横から見た多角形を、厚みの方向へまっすぐ押し出した角柱。左右は同じ形の鏡写しで、向きと位置だけが少し違う(球の関節なので)。
角を 1 点ずつ三角測量して包むと、読み取りの誤差のぶんだけ面がねじれる。ここでは直角と平行を式に入れて、全部の点を一度に合わせる。
箱の座標: e = 厚み(外向き), s = 前後(前が +), z = 上。原点は、外の面の前の上の角。"""
import pathlib, sys
H = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(H.parents[2] / "tools"), str(H.parent), str(H)]
import say
import numpy as np
import rig
from angle import world
from photos import Photos
from points import BOX
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

V = Photos(H.parent, posed=True)
# 辺: 2 つの角を結ぶ線の上に見える点。U = 後ろの面の下の端, V = 後ろの下の斜めの辺の上の端
LINES = [("L", "quater", "Ao", "Ko", (966, 875), (960, 905), (955, 930), (946, 1000)),
    ("L", "quater", "Ai", "Ki", (898, 850), (890, 900), (880, 965)),
    ("L", "quater", "Co", "Bo", (988, 1057), (1000, 1047)), ("R", "side", "Ao", "Ko", (780, 930), (800, 965), (820, 1002), (840, 1040)),
    ("R", "side", "Co", "Bo", (780, 1143), (740, 1152), (712, 1160)), ("R", "side", "To", "Uo", (723, 935), (731, 955), (740, 978)),
    ("R", "quater", "Ao", "Ko", (390, 836), (411, 770)), ("R", "quater", "Ci", "Bi", (500, 930.5), (520, 926), (532, 923)),
    ("L", "side", "Ci", "Bi", (1090, 1093.5), (1112, 1093)), ("R", "quater", "Ki", "Ci", (461, 925)),
    ("R", "quater", "Ko", "Ki", (374, 884.5), (408, 889.5)),
    ("L", "side", "Bi", "Vi", (1048, 1078), (1030, 1062))]
NAMES = ["W", "Ks", "Kz", "Cs", "Cz", "Ts", "Tz", "Bs", "Bz", "Us", "Vz"]
START = np.array([.24, .47, -.60, .30, -.80, -.22, 0, -.15, -.80, .15, -.62])  # U は z = -.40 の所, V は s = B - .15 の所


def shape(p):
    W, Ks, Kz, Cs, Cz, Ts, Tz, Bs, Bz, Us, Vz = p
    return dict(A=(0, 0), K=(Ks, Kz), C=(Cs, Cz), T=(Ts, Tz), B=(Bs, Bz), U=(Us, -.40), V=(Bs - .15, Vz)), W


N = len(NAMES)
e0 = np.array((.52, .85, 0)) / np.linalg.norm((.52, .85))  # 厚みの向きの見当(外・後ろ)
BASE = np.stack([e0, np.array((e0[1], -e0[0], 0)), (0, 0, 1)], 1)  # 列 = 厚み e(外が +), 前 s, 上 z


def place(v, side):
    """箱の座標 (e, s, z) → 世界。v = 回転 3(rad)+ 原点 3。機体の左で書き、右は鏡写し。"""
    R = BASE @ Rotation.from_rotvec(v[:3]).as_matrix()
    g = np.array((1 if side == "L" else -1, 1, 1))
    return lambda q: (np.atleast_2d(q) @ R.T + v[3:]) * g


def corner(S, W, n): return (0.0 if n[1] == "o" else -W, *S[n[0]])


def res(v, raw=False):
    S, W = shape(v[:N])
    P = dict(L=place(v[N:N + 6], "L"), R=place(v[N + 6:], "R"))
    px = lambda side, c, n: V.px(c, P[side](corner(S, W, n)))[0]
    a = [px(s, c, n) - (x, y) for s, c, n, x, y in BOX]
    b = []
    for s, c, m, n, *Q in LINES:
        p, q = px(s, c, m), px(s, c, n)
        d = (q - p) / np.linalg.norm(q - p)
        b += [(np.subtract(t, p) @ (-d[1], d[0])) for t in Q]
    if raw: return a, b
    dv = v[N:N + 6] - v[N + 6:]
    return np.r_[np.ravel(a) / 2, np.array(b) / 2, dv[:3] / np.radians(TURN), dv[3:] / SLIDE, (v[:N] - START) / .3 * .3]


TURN, SLIDE = 6, .06  # 左右の向き(°)と位置(m)の違いの目安
if __name__ == "__main__":
    best = None
    for yaw in (-25, 0, 25):
        for tip in (-15, 10):
            t = np.radians((0, tip, yaw))
            v0 = np.r_[START, t, 1.0, -.6, 1.70, t, 1.0, -.6, 1.70]
            r = least_squares(res, v0, loss="soft_l1", f_scale=2, x_scale="jac", max_nfev=60)
            print(f"  出発 {yaw:+d}° {tip:+d}°  費用 {r.cost:.2f}")
            if best is None or r.cost < best.cost: best = r
    r = best
    a, b = res(r.x, True)
    print("角のずれ px  " + "  ".join(f"{s}{c[0]}{n}({d[0]:+.0f},{d[1]:+.0f})" for (s, c, n, *_), d in zip(BOX, a)))
    print("辺のずれ px  " + " ".join(f"{d:+.1f}" for d in b), " RMS", round(float(np.sqrt(np.mean(np.r_[np.ravel(a), b] ** 2))), 2))
    print("形 m  " + "  ".join(f"{n}={x:.3f}" for n, x in zip(NAMES, r.x)))
    for s, i in (("L", N), ("R", N + 6)):
        R = BASE @ Rotation.from_rotvec(r.x[i:i + 3]).as_matrix()
        print(s, "原点", r.x[i + 3:i + 6].round(3), "厚みの向き e", R[:, 0].round(3), "前 s", R[:, 1].round(3), "上 z", R[:, 2].round(3))
    # rig.SLAB に書く値: 写真の姿勢の付け根の座標に直して、左右を平均する
    w, Q, g = world(rig.joints(), rig.PHOTO), [], np.diag((-1., 1, 1))
    for s, i in (("L", N), ("R", N + 6)):
        R, M = (BASE @ Rotation.from_rotvec(r.x[i:i + 3]).as_matrix())[:, [1, 0, 2]], w["fhip_" + s]
        h, o = (M[:3, :3], M[:3, 3]) if s == "L" else (g @ M[:3, :3] @ g, g @ M[:3, 3])
        Q.append((h.T @ R, h.T @ (r.x[i + 3:i + 6] - o)))
    m = Rotation.from_matrix([q[0] for q in Q])
    print("rig.SLAB  at", np.mean([q[1] for q in Q], 0).round(3).tolist(), "turn", m.mean().as_euler("xyz", degrees=True).round(1).tolist(),
        "  左右の向きの違い", round(float(np.degrees((m[0].inv() * m[1]).magnitude())), 1), "°")
    if len(sys.argv) > 1:  # 確認図: 解いた角柱の線を写真に重ねる
        from PIL import Image, ImageDraw
        S, W = shape(r.x[:N])
        I = []
        for c in ("quater", "side"):
            im = Image.open(H.parent / "refs" / "photos" / f"{c}.png").convert("RGB")
            im = im.resize((3200, 3200), Image.LANCZOS)
            g = ImageDraw.Draw(im)
            for side, i in (("L", N), ("R", N + 6)):
                to = place(r.x[i:i + 6], side)
                q = {n + k: tuple(V.px(c, to(corner(S, W, n + k)))[0] * 2) for n in S for k in "oi"}
                for k, col in (("o", (255, 0, 0)), ("i", (0, 90, 255))):
                    for m, n in ("AK", "KC", "CB", "BV", "AT", "TU"):
                        g.line((*q[m + k], *q[n + k]), fill=col, width=2)
                for n in "AKCBT": g.line((*q[n + "o"], *q[n + "i"]), fill=(0, 200, 0), width=2)
            I += [im.crop(b).resize((900, 900), Image.LANCZOS)
                for b in ((((680, 1500, 1100, 1920), (1700, 1540, 2140, 1980)) if c == "quater"
                        else ((1300, 1720, 1820, 2240), (2000, 1900, 2400, 2300))))]
        o = Image.new("RGB", (1800, 1800))
        for i, m in enumerate(I): o.paste(m, (i % 2 * 900, i // 2 * 900))
        o.save(sys.argv[1], quality=92)
