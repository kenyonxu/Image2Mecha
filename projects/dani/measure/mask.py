"""写真の機体を、色で切り抜く。灰色の床と壁に対して、機体は「黄みがある」か「床の影より暗い」。銀色と、床に紛れる所だけ、px の多角形で足し引きする。
  python projects/dani/measure/mask.py   → refs/photos/<写真>_mask.png と refs/mask.png(原画 = quater)"""
import pathlib
import cv2
import numpy as np
H = pathlib.Path(__file__).resolve().parent.parent
KEEP = dict(quater=[[(805, 285), (850, 250), (960, 245), (1010, 300), (1005, 360), (930, 385), (850, 380), (808, 350)],
        [(230, 1050), (275, 1000), (330, 1060), (290, 1095), (235, 1090)],
        [(500, 1140), (540, 1085), (600, 1140), (545, 1190), (490, 1180)], [(530, 640), (610, 640), (610, 715), (530, 715)],
        [(385, 715), (435, 715), (435, 765), (385, 765)]],
    side=[[(555, 540), (590, 525), (720, 555), (728, 600), (640, 590)], [(1090, 720), (1110, 685), (1160, 690), (1162, 735)],
        [(985, 830), (1030, 780), (1110, 800), (1110, 900), (1000, 915)],
        [(960, 940), (1080, 960), (1300, 1000), (1300, 1085), (1230, 1075), (960, 985)],
        [(1120, 920), (1220, 940), (1480, 1010), (1490, 1050), (1430, 1065), (1120, 960)],
        [(735, 815), (860, 800), (880, 860), (840, 960), (770, 945), (722, 880)],
        [(880, 840), (930, 840), (925, 870), (895, 905), (895, 940), (860, 940), (860, 880)]])
DROP = dict(quater=[[(0, 1560), (1600, 1560), (1600, 1600), (0, 1600)], [(0, 700), (70, 780), (0, 860)]],
    side=[[(0, 1545), (520, 1545), (560, 1570), (620, 1570), (650, 1545), (1600, 1545), (1600, 1600), (0, 1600)],
        [(1322, 1160), (1348, 1165), (1355, 1200), (1335, 1208)]])
LIM = dict(quater=(14, 82), side=(16, 88))  # 黄み(R - B)の下限、暗さの上限


def cut(n):
    im = cv2.imread(str(H / "refs" / "photos" / f"{n}.png"))
    g = cv2.bilateralFilter(im, 7, 30, 5).astype(int)
    m = ((g[..., 2] - g[..., 0] > LIM[n][0]) | (g.max(2) < LIM[n][1])).astype(np.uint8)
    for q in KEEP[n]: cv2.fillPoly(m, [np.array(q, np.int32)], 1)
    for q in DROP[n]: cv2.fillPoly(m, [np.array(q, np.int32)], 0)
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, e), cv2.MORPH_OPEN, e)
    k, L, st, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(L, [i for i in range(1, k) if st[i, 4] > 2500]).astype(np.uint8)
    k, L, st, _ = cv2.connectedComponentsWithStats(1 - m)
    for i in range(1, k):
        if st[i, 4] < 900: m[L == i] = 1  # 小さな穴は、照り返し
    return m * 255


if __name__ == "__main__":
    for n in KEEP:
        m = cut(n)
        cv2.imwrite(str(H / "refs" / "photos" / f"{n}_mask.png"), m)
        if n == "quater": cv2.imwrite(str(H / "refs" / "mask.png"), m)
        im = cv2.imread(str(H / "refs" / "photos" / f"{n}.png"))
        im[m == 0] = im[m == 0] // 4 + np.array((190, 60, 190), np.uint8)
        cv2.imwrite(str(H / "out" / f"mask_{n}.jpg"), im)
