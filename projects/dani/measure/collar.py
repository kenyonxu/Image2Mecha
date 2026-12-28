"""前脚のすねの上の輪(覆い)を、写真 2 枚の左右の脚の縁から解く。  python projects/dani/measure/collar.py [確認図.jpg]
中と後ろの脚の覆いと違い、輪の軸が、すねの向きより立っている。上の縁・稜線・下の縁の 3 本を、同じ軸に垂直な、角の丸い輪として合わせる。
脚の姿勢の残りの誤差は、脚ごとの px のずれとして一緒に解く。横の半幅は、両端の輪郭(EDGE)から決める。
答え(rig.COLLAR)は、ひざの球が原点の、すねの座標で書く: tilt = すねの向きから下へ回した軸の角度, rings = (軸に沿った位置 a, 外への張り出し b, 横の半幅 w)。"""
import pathlib, sys
H = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(H.parents[2] / "tools"), str(H.parent), str(H)]
import say
import numpy as np
import rig
from angle import world
from photos import Photos
from scipy.optimize import least_squares

V = Photos(H.parent, posed=True)
W = world(rig.joints(), rig.PHOTO)
q = lambda *P: [(940 + .2692 * x, 880 + .2692 * y) for x, y in P]
s = lambda *P: [(560 + .24845 * x, 960 + .24845 * (y - 966)) for x, y in P]
# 輪の番号 → 縁の上の点(どの点がどこかは決めない)
LINES = [("fknee_L", "quater", 0, q((245, 392), (350, 382), (450, 365), (560, 350), (640, 332))),
    ("fknee_L", "quater", 1, q((770, 490), (640, 570), (500, 600), (330, 610))),
    ("fknee_L", "quater", 2, q((705, 690), (560, 695), (430, 725), (370, 735))),
    ("fknee_R", "side", 0, s((170, 1290), (250, 1268), (380, 1255), (480, 1265), (560, 1285))),
    ("fknee_R", "side", 1, s((80, 1480), (718, 1480))),
    ("fknee_R", "side", 2, s((290, 1612), (400, 1605), (480, 1625), (530, 1665)))]
# 輪の左右の端(輪郭)の x: いちばん左と右
EDGE = [("fknee_L", "quater", 1, (None, 940 + .2692 * 772)), ("fknee_R", "side", 0, (560 + .24845 * 108, 560 + .24845 * 700)),
    ("fknee_R", "side", 1, (560 + .24845 * 80, 560 + .24845 * 718)),
    ("fknee_R", "side", 2, (560 + .24845 * 158, 560 + .24845 * 615)), ("fknee_L", "quater", 2, (None, 940 + .2692 * 708))]
D, N = (np.array(rig._u(*a)) for a in ((1, 0, 0), (0, 1, 0)))
P0, B0 = 3.0, -.03  # 角の丸み(超楕円の指数)と、輪の中心の張り出し
t = np.linspace(-.12, np.pi + .12, 121)
c, z = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / P0), np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / P0)


def ring(v, i):
    r = np.radians(v[0])
    a, b, w = v[1 + 3 * i:4 + 3 * i]
    A, B = D * np.cos(r) - N * np.sin(r), D * np.sin(r) + N * np.cos(r)
    return A * a + np.outer(B0 + (b - B0) * z, B) + np.outer(w * c, (1, 0, 0))


def curve_px(v, j, cam, i):
    M = W[j]
    return V.px(cam, ring(v, i) @ M[:3, :3].T + M[:3, 3]) + v[10 + 2 * (j[-1] == "R"):][:2]


def res(v, raw=False):
    e = []
    for j, cam, i, Q in LINES:
        C = curve_px(v, j, cam, i)
        for p in Q:
            a, b = C[:-1], C[1:]
            k = np.clip(((p - a) * (b - a)).sum(1) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
            d = p - a - k[:, None] * (b - a)
            e.append(d[np.linalg.norm(d, axis=1).argmin()])
    f = [x - y for j, cam, i, (a, b) in EDGE for C in [curve_px(v, j, cam, i)[:, 0]] for x, y in ((C.min(), a), (C.max(), b))
        if y is not None]
    e = np.r_[np.array(e), np.c_[f, np.zeros(len(f))]]
    return e if raw else np.r_[e.ravel() / 3, (v[0] - 25) / 15, (v[1:10] - V0) / .08, v[10:] / 15]


V0 = np.array((.12, .24, .195, .24, .28, .21, .38, .20, .155))
if __name__ == "__main__":
    r = min((least_squares(res, np.r_[a, V0, 0, 0, 0, 0], loss="soft_l1") for a in (5, 25, 45)), key=lambda r: r.cost)
    e = np.linalg.norm(res(r.x, True), axis=1)
    print("縁のずれ px", e.round(0).tolist(), " RMS", round(float(np.sqrt((e ** 2).mean())), 1))
    print("rig.COLLAR  tilt", r.x[0].round(1), " rings", r.x[1:10].reshape(3, 3).round(3).tolist(), " 脚のずれ px",
        r.x[10:].round(0).tolist())
    if len(sys.argv) > 1:
        from PIL import Image, ImageDraw
        O = Image.new("RGB", (2000, 1000))
        for k, (j, cam, box) in enumerate((("fknee_L", "quater", (940, 880, 1200, 1140)), ("fknee_R", "side", (560, 960, 800, 1200)))):
            im = Image.open(H.parent / "refs" / "photos" / f"{cam}.png").convert("RGB").resize((6400, 6400), Image.LANCZOS)
            g = ImageDraw.Draw(im)
            for i, col in enumerate(((255, 0, 0), (0, 90, 255), (0, 220, 0))):
                g.line([tuple(p * 4) for p in curve_px(r.x, j, cam, i)], fill=col, width=3)
            for j_, c_, i, Q in LINES:
                if j_ == j:
                    [g.ellipse((x * 4 - 5, y * 4 - 5, x * 4 + 5, y * 4 + 5), outline=(255, 255, 0)) for x, y in Q]
            O.paste(im.crop([v * 4 for v in box]).resize((1000, 1000), Image.LANCZOS), (k * 1000, 0))
        O.save(sys.argv[1], quality=90)
