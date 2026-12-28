"""sasori の骨格の表と、原画との対応点。サソリ形の 4 脚。Blender なしでも読める。
座標: 前 -Y, 上 +Z, 機体の左 +X, m。関節の回転は XYZ オイラー(度)。右側の部品は左側の X 反転。

形の寸法は、同じ姿勢の写真 3 枚(refs/photos)の測量(tools/photos.py、measure/)から取った。原画(refs/original.png)は別の姿勢なので、姿勢とカメラだけを fit.py で解く。
大きさは写真からは決まらない。砲塔の頭の高さを 4.4m と仮定した(measure/points.py の SCALE)。"""
import math, pathlib
import numpy as np
from angle import eul
from comp import angles, saved
from curve import curve
HERE = pathlib.Path(__file__).parent
FIT = saved(HERE / "fit.json")
BASE = dict(one=1.0)
DIM = BASE | FIT.get("dim", {})
SCALE = {}
ANKLE_H = .20  # 足の黒い球の中心の高さ(= 球の半径)
HIP_Z = 1.30  # 胴の原点の高さ
HIP, HIP_B = (.77, -.59, HIP_Z), (.77, .53, HIP_Z)  # 前と後ろの股
KNEE = (0, -1.0855, .2335)  # 股から見たひざ(脚の面の中。外向き -Y)
ANKLE = (0, -(1.70 - 1.0855), ANKLE_H - HIP_Z - .2335)  # ひざから見た足首
YAW = dict(f=57.0, r=123.0)  # 脚の開き(正面から機体の左へ)。前後対称
COLLAR = (.505, -1.262, 1.425)  # 腕の付け根の筒
SHOULDER, ELBOW = (.620, -1.199, 1.266), (.083, -.042, -.245)  # 黒い球 1、そこから見た球 2(間隔 .262)
# 前腕の形。長さはひじの球の中心から手首の側へ(measure/arm.py が、写真と原画の輪郭と継ぎ目の px から測った)
SEAM = [(0, -.53), (-.052, -.545), (-.052, -.64), (0, -.65)]  # 継ぎ目の段の角 (外へ, 前後)
FORE_R = (.285, .34, .42, .50, .60, .75, .95, 1.10, 1.20), (.197, .221, .239, .243, .239, .219, .180, .150, .138)  # 首から先の太さ
BOWL_R = (-.17, -.13, -.08, .0, .07, .15, .22, .285), (.218, .248, .274, .290, .287, .267, .235, .197)  # 外側の椀の太さ
RIM = (.22, -.17, 21)  # 椀の縁: 継ぎ目の角の位置、いちばん後ろの位置、そこまで外へ回る角 °
FORE, CLAW = 1.20, (.135, .085)  # 前腕の長さ(ひじの球〜手首の輪)。爪の軸(手首の輪からの前後, 腕の軸からの離れ)
fore = curve(*FORE_R)


def rim(f):
    """椀の縁の位置。f = 継ぎ目の面から外への角 °。"""
    return RIM[0] + (RIM[1] - RIM[0]) * np.clip(f / RIM[2], 0, 1)


def bowl(y, f):
    """首から後ろの太さ。内側は首の太さのまま、外側は椀。"""
    t = np.clip((np.asarray(f) + 4) / (RIM[2] + 5), 0, 1)
    return FORE_R[1][0] + (curve(*BOWL_R)(y) - FORE_R[1][0]) * t * t * (3 - 2 * t)


def on_seam(x, y):
    """継ぎ目の線の上の点(前腕の座標。x = 外へ, y = 前後)。"""
    return x, y, math.sqrt(float(fore(-y)) ** 2 - x * x)


def on_rim(y):
    """外側の椀の切り口の上の点(前腕の座標)。y = 縁の始まり RIM[0] から、いちばん後ろ RIM[1] まで。"""
    f = RIM[2] * (RIM[0] - y) / (RIM[0] - RIM[1])
    r = float(bowl(y, f))
    return r * math.sin(math.radians(f)), -y, r * math.cos(math.radians(f))


TAIL1_W, TAIL2_W, TURRET_W, GUN_W = (0, 1.353, 1.868), (0, 2.055, 2.133), (0, 2.68, 2.78), (0, 2.70, 4.040)  # 世界座標
SKIRT = (.905, -.13, 1.895)  # 横の板の蝶番の軸
# 潜望鏡の台の付け根(写真)と、原画での置き方: 傾き 3 つ °・位置のずれ 3 つ m・幅・奥行き・高さの倍率(measure/scope.py が解いた)
SCOPE_AT, SCOPE = (.465, 2.60, 4.12), (-17.8, .8, .9, -.052, .187, -.029, 1.076, .694, .874)
# 潜望鏡の窓のふたの蝶番(傾ける前の座標)と、いっぱいに開く角度 °(写真のひさしの向き)。0 = 閉じている(原画)
LID_AT, LID_OPEN = (.50, 2.392, 4.590), -75.0
ASYM = dict(lid="潜望鏡は、写真と原画のどれでも砲塔の左上に 1 つだけ")
LAMP, LAMP_TILT = (.80, -.60, 2.115), 24.0
MUZ = (0, 1.082 - GUN_W[1], 0)  # 砲口(砲の座標)
side_x = lambda y, d, z: (SKIRT[0] + d + (y - SKIRT[1]) * .36, y, z)


def scope_at(p):
    """潜望鏡の、傾ける前の点 p → 置いた後の点(世界座標)。"""
    return tuple((eul(SCOPE[:3]) @ (np.subtract(p, SCOPE_AT) * SCOPE[6:]) + SCOPE_AT + SCOPE[3:6]).tolist())


def lid(t=0.0):
    """窓のふたの角度。t = 0 閉じる, 1 いっぱいに開く。"""
    return SCOPE[0] + LID_OPEN * t, SCOPE[1], SCOPE[2]


def joints(d=DIM):
    """(名前, 親, 親からの位置)。"""
    sub = lambda a, b: tuple(x - y for x, y in zip(a, b))
    pel = (0, 0, HIP_Z)
    J = [("root", None, (0, 0, 0)), ("pelvis", "root", pel), ("tail1", "pelvis", sub(TAIL1_W, pel)),
        ("tail2", "tail1", sub(TAIL2_W, TAIL1_W)),
        ("turret", "tail2", sub(TURRET_W, TAIL2_W)), ("gun", "turret", sub(GUN_W, TURRET_W)),
        ("lid", "turret", sub(scope_at(LID_AT), TURRET_W))]
    for s, g in (("L", 1), ("R", -1)):
        m = lambda p: (g * p[0], *p[1:])
        for f, h in (("f", HIP), ("r", HIP_B)):
            J += [(f"{f}hip_{s}", "pelvis", m(sub(h, pel))), (f"{f}knee_{s}", f"{f}hip_{s}", KNEE),
                (f"{f}ankle_{s}", f"{f}knee_{s}", ANKLE)]
        J += [(f"skirt_{s}", "pelvis", m(sub(SKIRT, pel))), (f"lamp_{s}", "pelvis", m(sub(LAMP, pel))),
            (f"shoulder_{s}", "pelvis", m(sub(SHOULDER, pel))),
            (f"elbow_{s}", f"shoulder_{s}", m(ELBOW)), (f"wrist_{s}", f"elbow_{s}", (0, -FORE, 0))]
        for c, a in zip("abc", CLAWS):
            t = math.radians(a)
            J.append((f"claw{c}_{s}", f"wrist_{s}", m((math.sin(t) * CLAW[1], -CLAW[0], math.cos(t) * CLAW[1]))))
    return J


CLAWS = (0, 120, -120)  # 爪の付く向き(° 上から機体の左へ)


def stand(yaw=None):
    """基準の立ち姿。脚の開きだけを変えられる {脚: °}(左の図の値)。"""
    P = {"lid": lid()}
    for s, g in (("L", 1), ("R", -1)):
        for f in "fr":
            a = (yaw or {}).get(f"{f}{s}", YAW[f])
            P[f"{f}hip_{s}"] = (0, 0, g * a)
        P[f"elbow_{s}"] = (11.5, 0, 0)
        for c, a in zip("abc", CLAWS): P[f"claw{c}_{s}"] = (0, g * a, 0)
    return P


REST = stand()
# 採寸した写真 3 枚の姿勢(tools/silfit.py が解く)
PHOTO = REST | {"lid": lid(1)} | angles(saved(HERE / "measure/pose.json"))
POSE = REST | angles(FIT.get("pose", {}))  # 原画の姿勢(fit.py が解く)
FEET = [f"{f}ankle_{s}" for s in "LR" for f in "fr"]  # 床に着く関節
PHOTO_FREE, PHOTO_MARKS = [("turret", i, 5) for i in range(3)] + [("tail2", 1, 3), ("tail2", 2, 3)], {}
for _s, _g in (("L", 1), ("R", -1)):
    for _f, _F in (("f", "F"), ("r", "B")):
        PHOTO_FREE += [(f"{_f}hip_{_s}", 0, 4), (f"{_f}hip_{_s}", 1, 4), (f"{_f}hip_{_s}", 2, 12), (f"{_f}knee_{_s}", 0, 6)]
        PHOTO_MARKS |= {f"lug{_F}_{_s}": (f"{_f}hip_{_s}", (0, -1.252, .925)), f"hood{_F}_{_s}": (f"{_f}hip_{_s}", (0, -1.549, .564)),
            f"foot{_F}_{_s}": (f"{_f}ankle_{_s}", (0, 0, 0)), f"ank{_F}_{_s}": (f"{_f}ankle_{_s}", (0, .02, .13))}
    PHOTO_FREE += [(f"{j}_{_s}", i, 25) for j in ("shoulder", "elbow") for i in range(3)]  # どちらも球の関節
    PHOTO_MARKS |= {f"ball_{_s}": (f"shoulder_{_s}", (0, 0, 0)), f"elbow_{_s}": (f"elbow_{_s}", (0, 0, 0)),
        f"wrist_{_s}": (f"wrist_{_s}", (0, 0, 0)),
        f"cap_{_s}": (f"wrist_{_s}", (0, -.238, 0)),
        f"seam_a_{_s}": (f"elbow_{_s}", on_seam(*SEAM[0])), f"seam_b_{_s}": (f"elbow_{_s}", on_seam(*SEAM[3]))}
PHOTO_MARKS.pop("ball_R")
_t = lambda x, y, z: (x, y - TURRET_W[1], z - TURRET_W[2])
PHOTO_MARKS |= dict(tAntB=("turret", _t(-.43, 2.63, 4.375)), tMuz=("gun", (0, -1.60, 0)), tFlB=("turret", _t(.155, 1.95, 3.105)),
    tFrB=("turret", _t(-.155, 1.95, 3.105)),
    tFlC=("turret", _t(.155, 1.95, 2.955)), tFrC=("turret", _t(-.155, 1.95, 2.955)), tCap=("turret", _t(0, 2.667, 4.40)),
    tBlA=("gun", (0, .73, .172)))
IK = {f"{f}foot": dict(root=f"{f}hip", end=f"{f}ankle", parent="root", fold=104) for f in "fr"} | dict(hand=dict(fold=118))


# 前腕のひねりを決める点: (名前, 左腕の座標, 右腕の px, 左腕の px, 重み)。px の None は、隠れて読めない点。
# 原画の右前腕は、球 2 と手首の輪を結ぶ線から 6px 左上へ平行にずれて描かれているので、右の px は、読んだ値に (3.5, 4.6) を足してある
ARM = [("継ぎ目の段 b", on_seam(*SEAM[3]), (192.5, 658.6), (388, 649.5), 2),
    ("継ぎ目の段 b1", on_seam(*SEAM[2]), (201.5, 658.1), None, 1.5),
    ("継ぎ目の下", on_seam(0, -1.05), (154.5, 702.6), None, 1.5), ("継ぎ目の段 a1", on_seam(*SEAM[1]), (210.5, 650.6), None, 1.5),
    ("椀の切り口の始まり", on_rim(RIM[0]), (229.5, 637.6), (444, 625), .2),
    ("椀の切り口の中ほど", on_rim(.045), (248.5, 606.6), None, .2), ("椀の先", on_rim(RIM[1]), None, (489, 602), .5)]

# 右手首の回転と爪の開きを決める点: (爪, 角, 左の座標での幅の側 ±1, 原画の px)。角 = (手首の輪からの前後, 腕の軸からの離れ)。
# 原画の右手は、腕の線から (9, -15)px 離して描かれているので、合わせるときに引く。左手は 0° のままで 4px に合う
_K, _KI, _T, _TI = (.445, .222), (.415, .135), (.535, .100), (.470, .055)
HAND_R = [("b", _K, 1, (118.5, 795)), ("b", _KI, 1, (121, 780)), ("b", _T, 1, (102, 787)), ("c", _K, 1, (110, 752)),
    ("c", _K, -1, (118, 766)), ("a", _K, 1, (80, 741)), ("a", _KI, -1, (96, 740)), ("a", _T, 1, (84, 759)), ("a", _TI, -1, (98, 752))]


def landmarks():
    """[(関節, 名前, 部品座標 m, 原画 px, 重み)]。原画の姿勢を解くための点。"""
    t = math.radians(-10.3)  # 環 1 は、環 2 を前へ倒した物
    r = lambda x, y, z: (x, y * math.cos(t) - z * math.sin(t), y * math.sin(t) + z * math.cos(t))
    b = lambda x, y, z: (x, y, z - HIP_Z)
    A, B, C, F = (.54, -.085, .617), (.54, -.535, .247), (.64, .135, .197), (.62, -.105, -.07)
    L = [("pelvis", "鼻の上の角 右", b(-.325, -1.66, 1.72), (294, 531), 1),
        ("pelvis", "鼻の上の角 左", b(.325, -1.66, 1.72), (372, 530), 1),
        ("pelvis", "鼻の横の角 左", b(.500, -1.52, 1.45), (406, 577), 1), ("pelvis", "鼻の下の角 左", b(.346, -1.36, 1.145), (401, 626), 1),
        ("pelvis", "後ろの上の角 左", b(.797, .61, 2.330), (673, 435), 1),
        ("pelvis", "後ろの横の角 左", b(1.05, .61, 1.809), (706, 518), 1),
        ("pelvis", "後ろの棒の根元 左", b(.685, .52, 2.35), (648, 433), 1),
        ("pelvis", "前の棒の根元 右", b(-.40, -.655, 2.25), (397, 453), 1),
        ("pelvis", "前の棒の先 右", b(-.44, -.735, 2.615), (391, 394), 1),
        ("tail1", "環 1 後ろの折れ目", r(*A), (719, 432), 1), ("tail1", "環 1 後ろの下", r(*C), (732, 497), 1),
        ("tail2", "環 2 後ろの折れ目", A, (774, 373), 1), ("tail2", "環 2 前の折れ目", B, (739, 435), 1),
        ("tail2", "環 2 後ろの下", C, (816, 437), 1),
        ("tail2", "環 2 前の下", F, (795, 478), 1), ("gun", "砲口", MUZ, (656, 136), 1)]
    for n, (x, z), q in (("穴 右", (-.085, 3.5325), (714, 276)), ("穴 左", (.085, 3.5325), (736, 273.5)),
        ("穴 下", (0, 3.4305), (722.5, 290))):
        L.append(("turret", n, (x, 1.985 - TURRET_W[1], z - TURRET_W[2]), q, 1))
    L.append(("turret", "頂", (0, 2.667 - TURRET_W[1], 4.40 - TURRET_W[2]), (790, 176), .6))
    # 円筒の輪郭の左右の端(カメラの方位 42° から見た接点)。横の px だけが効く
    for n, x, y, z, w, q in (("帯", .547, .460, 3.0, 1, (673.5, 882.5)), ("上の縁", .522, .439, 3.75, 1, (690.5, 891.5))):
        for g, u in zip((-1, 1), q):
            L.append(("turret", f"{n} {'右' if g < 0 else '左'}の端", (g * x, g * y, z - TURRET_W[2]),
                    (u, {3.0: 366, 3.75: 262}[z] + g * 6), .6))
    for j, lug, hood, foot, top in (("f{}_L", (578, 476), (609, 547), (644.6, 843), (643, 816)),
        ("r{}_L", (862, 478), (906, 539), (893, 815), (891, 793)),
            ("f{}_R", (158, 471), (109, 525), (101, 799), (96, 778)), ("r{}_R", None, None, (447, 777), (447, 757))):
        if lug:
            L += [(j.format("hip"), "吊り輪の穴", (0, -1.252, .925), lug, 1), (j.format("hip"), "覆いの先", (0, -1.549, .564), hood, 1)]
        L += [(j.format("ankle"), "足の球", (0, 0, 0), foot, 1), (j.format("ankle"), "足の殻の上", (0, 0, .15), top, .4)]
    return L + [("wrist_L", "輪", (0, 0, 0), (323, 722.5), 1), ("wrist_L", "手のひらの端", (0, -.238, 0), (299, 734), 1),
        ("shoulder_L", "球 1", (0, 0, 0), (459, 610), 1), ("shoulder_R", "球 1", (0, 0, 0), (312, 609), 1),
        ("elbow_R", "球 2", (0, 0, 0), (278, 636), 1), ("wrist_R", "輪", (0, 0, 0), (151, 732), 1),
        ("wrist_R", "手のひらの端", (0, -.238, 0), (125.5, 745.5), 1),
        ("elbow_R", "前腕の軸 太い所", (0, -.58, 0), (216, 682.6), 1.5),
        ("elbow_R", "前腕の軸 細い所", (0, -1.0, 0), (172, 715.6), 1.5)] + [(f"elbow_{s}", n, p, q, w)
        for n, p, *Q, w in ARM for s, q in zip("RL", Q) if q] + [
            (f"claw{c}_R", f"爪の角 {i}", (g * .036, CLAW[0] - a, r - CLAW[1]), (u - 9, v + 15), .4)
        for i, (c, (a, r), g, (u, v)) in enumerate(HAND_R)]


def circles():
    return []


IMAGE = (HERE / "refs" / "original.png", 1000)
CAM0 = (38.0, 2.0, 0.0, 165.0, 0.0, 0.0, 0.08)
CAM_PRIOR = {6: (.04, .02)}  # 手前と奥の足の大きさの差から、写真 3 枚より遠い
SHEETS = {}
ZOOM = dict(turret=(620, 100, 940, 420), body=(260, 380, 740, 700), arms=(50, 580, 540, 850), leg=(480, 440, 940, 890))
SHADOW = []
SHIFT = {}
LIGHT = dict(key=(-28, 52, .78), fill=2.05, ue=1.2)  # tools/relight.py が解いた。ue は tools/uelight.py
FREE = [("pose", "pelvis", 0, 0, 3), ("pose", "pelvis", 1, 0, 3), ("pose", "pelvis", 5, 0, .08)]
for _j, _a in (("tail1", 8), ("tail2", 8), ("turret", 8)):
    FREE += [("pose", _j, i, 0, _a if i == 0 else 2.5 if i == 1 else 5 if _j != "turret" else 12) for i in range(3)]
FREE += [("pose", "turret", i, 0, .04) for i in (3, 5)] + [("pose", "gun", 0, 0, 25)]
for _s, _g in (("L", 1), ("R", -1)):
    for _f in "fr":
        FREE += [("pose", f"{_f}hip_{_s}", i, _g * YAW[_f] if i == 2 else 0, 15 if i == 2 else 6)
            for i in range(3)] + [("pose", f"{_f}knee_{_s}", 0, 0, 8),
            ("foot", f"{_f}ankle_{_s}", 2, _g * YAW[_f], 5)]
    # 前腕のひねり(軸まわり)は、肩のひねりとほとんど同じ見え方になるので、幅を 10° にして肩へ逃がさない。目安は、継ぎ目が原画と同じ側に出る値
    FREE += [("pose", f"shoulder_{_s}", i, 0, 40) for i in range(3)] + [("pose", f"elbow_{_s}", 0, 11.5, 40),
        ("pose", f"elbow_{_s}", 1, 10 if _s == "L" else 5, 10), ("pose", f"elbow_{_s}", 2, 0, 40)]
FREE += [("pose", "wrist_R", 1, 0, 60)]  # 手首は、輪のまわりに回る関節
for _c, _a in zip("abc", CLAWS):
    FREE += [("pose", f"claw{_c}_R", 0, 0, 15), ("pose", f"claw{_c}_R", 1, -_a, .05)]
