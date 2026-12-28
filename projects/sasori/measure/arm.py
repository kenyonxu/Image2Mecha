"""腕の寸法を、写真 1 枚と原画から測る: python projects/sasori/measure/arm.py → rig.py の SHOULDER・ELBOW・SEAM・FORE_R・BOWL_R と、parts/arm.py の球の半径に書く値。
px は、写真 quater と原画の、それぞれ左右の腕(4 か所)から読んだ。姿勢とカメラは rig.py の今の答えを使うので、寸法を直したら flow.py fit で解き直し、もう一度ここで確かめる。"""
import pathlib, sys
import numpy as np
from scipy.optimize import least_squares
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from angle import axes, world
from fit import load, project
from photos import Photos
rig = load(HERE)
V = Photos(HERE, True)
CAM = dict(photo=(np.array(V.cam["quater"]), V.size, rig.PHOTO), art=(np.array(rig.FIT["camera"]), 1000, rig.POSE))
W = {k: world(rig.joints(), c[2]) for k, c in CAM.items()}
SIDE = [("photo", "L"), ("photo", "R"), ("art", "L"), ("art", "R")]
NAME = {("photo", "L"): "写真 左", ("photo", "R"): "写真 右", ("art", "L"): "原画 左", ("art", "R"): "原画 右"}

# 球 1 の中心
BALL1 = [(777, 1067), (579, 952), (459, 610), (312, 609)]
# 球の輪郭: (場所, 球の関節, 輪郭の px)
ROUND = [(0, "shoulder", [(806.7, 1066), (804, 1053.7), (800, 1045), (804, 1078.7), (797.5, 1086.2)]),
    (0, "elbow", [(758, 1118), (823.5, 1118), (800, 1087.5), (767, 1097), (815, 1096)]),
    (2, "shoulder", [(439, 598.6), (437, 605.7), (437, 614), (439.3, 620.7), (441.4, 624)]),
    (3, "shoulder", [(290, 608.7), (291, 615), (295, 621), (294, 596)]),
    (3, "elbow", [(302, 638), (297, 652), (270, 657), (280, 658.5), (258, 625)])]
# 球 2 の輪の、いちばん長い向きの両端
HOOP = [(0, (757.5, 1129), (825, 1107)), (1, (525, 947), (548, 1005)), (3, (262, 614), (293, 655))]
# 継ぎ目の段の角(名前は手首の側から a, a1, b1, b)。写真の左右
SEAM = [dict(b=(717.3, 1229.5), b1=(710.5, 1220), a1=(725.3, 1203.8), a=(737, 1208)),
    dict(b=(418.2, 1049.7), b1=(429.6, 1051.1), a1=(439.5, 1034.5), a=(433.7, 1028.4))]
# 前腕の輪郭: 上と下
EDGE = [([(715, 1153), (700, 1160), (685, 1177.5), (670, 1200), (657.5, 1222.5), (645, 1250), (632.5, 1280), (620, 1300)],
        [(800, 1215), (795, 1227.5), (782.5, 1245), (760, 1270), (735, 1295), (710, 1317.5)]),
    ([(438.1, 1007.7), (423.9, 1019.8), (411.7, 1038.1), (401.6, 1056.4), (389.4, 1076.7), (375.2, 1103.1), (363, 1127.5)],
        [(520.4, 1038.1), (519.4, 1050.3), (513.3, 1064.5), (501.1, 1082.8), (486.9, 1099.1), (466.6, 1119.4),
            (448.3, 1137.7), (432, 1153.9)]),
    ([(430, 629.5), (420, 630), (410, 632), (400, 636), (390, 641), (380, 646.5), (370, 655), (350, 669), (330, 686)],
        [(458, 692), (450, 699), (440, 706), (430, 711.5), (420, 717), (410, 721.5), (400, 725), (380, 731.5), (350, 740), (337, 744)]),
    ([(209, 637), (200, 641), (190, 647), (180, 654), (170, 663.5), (160, 674), (150, 687), (140, 700)],
        [(268, 677), (262, 686), (250, 699), (240, 706), (230, 711), (220, 718), (200, 729), (180, 739), (170, 743)])]
# 椀の輪郭
CUP = [[(838.8, 1118.8), (855, 1125), (870, 1137.5), (872.5, 1155), (865, 1175), (855, 1187.5), (835, 1205), (815, 1212)],
    [(492, 926.4), (478.8, 934.5), (466.6, 948.8), (458.4, 965), (455.4, 979.2), (453.4, 995.5)],
    [(480, 690), (490, 686), (500, 680), (510, 675), (520, 665), (527, 652), (528, 643)],
    [(245, 602), (236, 605), (228, 612), (220, 619), (214, 628)]]


def ray(i, joint, uv):
    """px を通る視線を、関節の座標で(通る点, 向き)。x は、右腕でも左の図の向き。"""
    k, s = SIDE[i]
    q, size, _ = CAM[k]
    a = np.array((uv[0] - size / 2, size / 2 - uv[1])) / q[3]
    P = [np.array([*(a * (1 - z * q[6]) - q[4:6]), z]) @ axes(q) + (0, 0, 2) for z in (1.5, -1.5)]
    M, g = np.linalg.inv(W[k][f"{joint}_{s}"]), np.array((1 if s == "L" else -1, 1, 1))
    o, e = ((M[:3, :3] @ p + M[:3, 3]) * g for p in P)
    return o, (e - o) / np.linalg.norm(e - o)


def near(i, uv):
    """前腕の軸に、視線がいちばん近づく所: (ひじの球からの長さ, 軸からの離れ)。輪郭の点なら、そこの太さ。"""
    o, d = ray(i, "elbow", uv)
    X = o - d * (o[0] * d[0] + o[2] * d[2]) / (d[0] ** 2 + d[2] ** 2)
    return -X[1], np.hypot(X[0], X[2])


def px(i, joint, p=(0, 0, 0)):
    k, s = SIDE[i]
    M = W[k][f"{joint}_{s}"]
    return project(CAM[k][0], (M[:3, :3] @ (np.array(p) * ((1 if s == "L" else -1), 1, 1)) + M[:3, 3])[None], CAM[k][1])[0]


def scale(i, joint):
    """その関節の奥行きでの縮尺 px/m。手で割らず、カメラの式から出す。"""
    k, s = SIDE[i]
    q = CAM[k][0]
    return q[3] / (1 - (axes(q)[2] @ (W[k][f"{joint}_{s}"][:3, 3] - (0, 0, 2))) * q[6])


def shoulder():
    pel = np.array((0, 0, rig.HIP_Z))

    def err(v):
        e = []
        for i, uv in enumerate(BALL1):
            k, s = SIDE[i]
            M = W[k]["pelvis"]
            e.append(project(CAM[k][0], (M[:3, :3] @ (v * ((1 if s == "L" else -1), 1, 1) - pel) + M[:3, 3])[None], CAM[k][1])[0] - uv)
        return np.array(e)
    s0 = np.array(rig.SHOULDER)
    r = least_squares(lambda v: np.r_[(err(v) * np.array((1, .5, 1, 1))[:, None] / 3).ravel(), (v - s0) / .2], s0).x
    print("球 1 の中心", r.round(3), "いまの値", s0, " 残り px", dict(zip(NAME.values(), np.hypot(*err(r).T).round(1).tolist())))


def balls():
    for i, j, pts in ROUND:
        P = np.array(pts, float)
        c = least_squares(lambda v: np.hypot(*(P - v[:2]).T) - v[2], [*P.mean(0), 25]).x
        print(f"{NAME[SIDE[i]]} {'球 1' if j == 'shoulder' else '球 2'} 半径 {c[2] / scale(i, j):.3f}")
    for i, a, b in HOOP:
        a, b = np.array(a), np.array(b)
        t = lambda v: np.degrees(np.arctan2(-v[1], v[0])) % 180
        print(f"{NAME[SIDE[i]]} 球 2 の輪 半径 {np.hypot(*(a - b)) / 2 / scale(i, 'elbow'):.3f}  画面での向き {t(b - a):.0f}°  "
            f"球 1 と球 2 を結ぶ線から {abs((t(b - a) - t(px(i, 'elbow') - px(i, 'shoulder')) + 90) % 180 - 90):.0f}°(90° = 輪は軸に直角)")


def seam():
    """継ぎ目の段の角。1 本の腕の 4 点がそろって外へずれていたら、それは前腕のひねりの残り。"""
    for i, S in enumerate(SEAM):
        for n, uv in S.items():
            o, d = ray(i, "elbow", uv)
            Q = o + np.linspace(0, 12, 60001)[:, None] * d
            y = -Q[:, 1]
            X = Q[np.argmax((np.hypot(Q[:, 0], Q[:, 2]) < rig.fore(np.clip(y, *rig.FORE_R[0][::8]))) & (y > .1) & (y < rig.FORE))]
            print(f"{NAME[SIDE[i]]} 段の角 {n:3} (外へ {X[0]:+.3f}, 前後 {X[1]:+.3f})")


def thick():
    ys = (.34, .42, .50, .60, .75, .95, 1.10)
    R = []
    for i, two in enumerate(EDGE):
        r = []
        for pts in two:
            y, d = np.array(sorted(near(i, p) for p in pts)).T
            r.append(np.interp(ys, y, d, left=np.nan, right=np.nan))
        R.append(np.mean(r, 0))  # 上と下の平均 = 軸のずれを除いた太さ
        print(NAME[SIDE[i]], "太さ", R[-1].round(3).tolist())
    print("ひじの球からの長さ", ys, "\n平均   ", np.nanmean(R, 0).round(3).tolist(), "\nいまの値", rig.fore(np.array(ys)).round(3).tolist())
    for i, pts in enumerate(CUP):
        print(NAME[SIDE[i]], "椀(長さ, 太さ)", [tuple(np.round(near(i, p), 2).tolist()) for p in pts])


for f in (shoulder, balls, seam, thick): f()
