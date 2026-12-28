"""dani の骨格の表。ダニ形の 6 脚。Blender なしでも読める。
座標: 前 -Y, 上 +Z, 機体の左 +X, m。関節の回転は XYZ オイラー(度)。右側の部品は左側の X 反転。原点は首の球の真下の床。

原画(refs/original.png = 写真 quater)と写真 side は、同じ完成品を同じ姿勢で写した 2 枚。寸法も姿勢もカメラも、この 2 枚の測量(tools/photos.py、measure/)から取った。
大きさは写真からは決まらない。円盤の中央のふたの上面を高さ 3.0m と仮定した(measure/points.py の SCALE)。"""
import math, pathlib
from comp import angles, saved
HERE = pathlib.Path(__file__).parent
FIT = saved(HERE / "fit.json")
BASE = dict(one=1.0)
DIM = BASE | FIT.get("dim", {})
SCALE = {}
HULL_Z = 1.10  # 胴の原点の高さ
NECK, TILT = (0, 0, 1.746), 22.5  # 首の球の中心と、頭の前下がり °
B2L = (0, 1.380, .449)  # 頭の座標での、円盤の球の中心。頭と円盤と砲の寸法は、この球を原点にした「上体の座標」で書く
HIPS = dict(f=(.615, -.125, 1.095), m=(.515, .230, 1.10), r=(.535, .62, 1.245))  # 前・中・後ろの脚の付け根
YAW = dict(f=54.0, m=79.0, r=122.0)  # 脚の開き(正面から機体の左へ)
KNEE = (0, -.783, .158)  # 付け根から見た、ひざの黒い球の中心(脚の面の中。外向き -Y)
PIN = (0, -.167, -.068)  # 球の中心から見た、横のピンの軸。ふたとすねの覆いは、ここで留まる
PIN_W = (.204, .222)  # ピンの端の横の位置(中と後ろの脚, 前脚)
ANKLE_H = .46  # 足首(3 本の足先の集まる所。ふくらみの中)の高さ
ANKLE = (0, -.855 + PIN[1], ANKLE_H - 1.13 - KNEE[2])  # ひざの球から見た足首
TOE, TOE2 = (0, -.46, .0555 - ANKLE_H), (.395, .18, .0235 - ANKLE_H)  # 足首から見た、主の足先と、細い足先(左右 2 本)の先の丸みの中心
MOUNT, GUN = (.40, -2.70, .28), (.045, -.03, -.45)  # 砲の架台の首振りの軸(上体の座標)、そこから見た砲の俯仰の軸
MUZ = (0, -.96, 0)  # 砲口(砲の座標)
# 前脚の付け根の箱: 横から見た輪郭を、厚みの方向へまっすぐ押し出した角柱(measure/slab.py)。at = 外の面の前の上の角(付け根の座標), turn = 向き(列 = 前, 外, 上), line = (前, 上)
SLAB = dict(at=(-0.243, -0.723, 0.587), turn=(1.0, 7.1, -151.6), thick=.245,
    line=((0, 0), (.377, -.570), (.209, -.796), (-.200, -.910), (-.350, -.833), (-.400, -.580), (0, -.375), (-.234, -.027)))

# 前脚のすねの上の輪(measure/collar.py)。すねの座標。tilt = すねの向きから下へ回した軸の角度, rings = 上の縁・稜線・下の縁の (軸に沿った位置, 外への張り出し, 横の半幅)
COLLAR = dict(tilt=24.6, rings=((.095, .166, .221), (.275, .289, .235), (.401, .251, .149)))


def box(n):
    """前脚の付け根の箱の角。n = "Ao" など(measure/points.py の BOX)。付け根の座標。"""
    s, z = SLAB["line"]["AKCB...T".index(n[0])]
    (a, b), (c, d), (e, f) = ((math.cos(math.radians(t)), math.sin(math.radians(t))) for t in SLAB["turn"])
    M = ((c * e, b * d * e - a * f, a * d * e + b * f), (c * f, b * d * f + a * e, a * d * f - b * e), (-d, b * c, a * c))
    v = (s, -SLAB["thick"] if n[1] == "i" else 0, z)
    return tuple(o + sum(x * y for x, y in zip(r, v)) for o, r in zip(SLAB["at"], M))


def joints(d=DIM):
    """(名前, 親, 親からの位置)。"""
    sub = lambda a, b: tuple(x - y for x, y in zip(a, b))
    pel = (0, 0, HULL_Z)
    up = lambda p: tuple(a + b for a, b in zip(p, B2L))
    J = [("root", None, (0, 0, 0)), ("pelvis", "root", pel), ("head", "pelvis", sub(NECK, pel)), ("disc", "head", B2L)]
    for s, g in (("L", 1), ("R", -1)):
        m = lambda p: (g * p[0], *p[1:])
        for f, h in HIPS.items():
            J += [(f"{f}hip_{s}", "pelvis", m(sub(h, pel))), (f"{f}knee_{s}", f"{f}hip_{s}", KNEE),
                (f"{f}ankle_{s}", f"{f}knee_{s}", ANKLE), (f"{f}cap_{s}", f"{f}hip_{s}", KNEE)]
        J += [(f"mount_{s}", "head", m(up(MOUNT))), (f"gun_{s}", f"mount_{s}", m(GUN))]
    return J


def stand(yaw=None):
    """基準の立ち姿。脚の開きだけを変えられる {脚: °}(左の図の値)。"""
    P = {"head": (TILT, 0, 0)}
    for s, g in (("L", 1), ("R", -1)):
        for f in "fmr": P[f"{f}hip_{s}"] = (0, 0, g * (yaw or {}).get(f"{f}{s}", YAW[f]))
        P[f"gun_{s}"] = (-7.5, 0, 0)
    return P


# ひざの上のふた(中と後ろの脚)は、すねと一緒に回る(写真の 4 本とも、すねの覆いとの角度が同じだった)。前脚の筒は、ひざの角度の 3 割だけ回る(それより回すと、脚を伸ばしたときに筒の口が箱に当たる)
LINK = {f"{f}cap_{s}": (f"{f}knee_{s}", .3 if f == "f" else 1.0) for s in "LR" for f in "fmr"}
REST = stand()
# 写真 2 枚の両方に合う姿勢
PHOTO = REST | angles(saved(HERE / "measure/pose.json"))
POSE = REST | angles(FIT.get("pose", {}))  # 原画の姿勢
# 写真の姿勢の解き方(flow.py fit → tools/silfit.py)。原画は写真 quater そのもの。足は床に平らに置く
PHOTO_ART, PLANT = "quater", True
for _q in (PHOTO, POSE):
    _q |= {n: (_q[a][0] * k, 0.0, 0.0) for n, (a, k) in LINK.items() if a in _q}
FEET = [f"{f}ankle_{s}" for s in "LR" for f in "fmr"]  # 床に着く関節
PHOTO_FREE, PHOTO_MARKS = [("head", 0, 2), ("head", 1, 3), ("head", 2, 3), ("disc", 0, 2), ("disc", 1, 3), ("disc", 2, 4)], {}
_e = [a + b - c for a, b, c in zip(ANKLE, TOE, PIN)]
_h = math.hypot(*_e)
# すねの向き u と、それに垂直な高さ v(parts/leg.py の at と同じ)
_u = lambda u, v, x: (x, (_e[1] * u + _e[2] * v) / _h, (_e[2] * u - _e[1] * v) / _h)
for _s, _g in (("L", 1), ("R", -1)):
    for _f, _F in (("f", "F"), ("m", "M"), ("r", "B")):
        # 付け根は球の関節。もも自身の軸まわりのひねりで、ひざから先が横へ振れる
        PHOTO_FREE += [(f"{_f}hip_{_s}", 0, 12), (f"{_f}hip_{_s}", 1, dict(f=10, m=20, r=25)[_f]), (f"{_f}hip_{_s}", 2, 15),
            (f"{_f}knee_{_s}", 0, 12),
            (f"{_f}ankle_{_s}", 0, 10), (f"{_f}ankle_{_s}", 2, 12)]
        PHOTO_MARKS |= {f"toe{_F}_{_s}": (f"{_f}ankle_{_s}", TOE), f"toe{_F}a_{_s}": (f"{_f}ankle_{_s}", (-_g * TOE2[0], *TOE2[1:])),
            f"toe{_F}b_{_s}": (f"{_f}ankle_{_s}", (_g * TOE2[0], *TOE2[1:])),
            f"piv{_F}_{_s}": (f"{_f}knee_{_s}", (-_g * PIN_W[_f == "f"], *PIN[1:])),
            f"ball{_F}_{_s}": (f"{_f}knee_{_s}", (0, 0, 0)), f"sh{_F}_k_{_s}": (f"{_f}knee_{_s}",
                _u(*((.25, -.06) if _f == "f" else (.30, .09)), 0)), f"sh{_F}_h_{_s}": (f"{_f}knee_{_s}", _u(.87, .06, 0)),
            f"sh{_F}_b_{_s}": (f"{_f}knee_{_s}", _u(1.30, .13, 0))}
        if _f == "f":
            PHOTO_MARKS |= {f"pivG_{_s}": (f"fknee_{_s}", (_g * PIN_W[1], *PIN[1:])), f"hoodF_c_{_s}": (f"fknee_{_s}", _u(.370, .148, 0)),
                f"hoodF_e_{_s}": (f"fknee_{_s}", _u(.155, .111, 0))}
        else:  # ふたの角。ひざの横の向き(付け根のひねり)は、この点で決まる。ピンと球だけでは決まらず、26° ずれていた
            PHOTO_MARKS |= {f"hood{_F}_{n}_{_s}": (f"{_f}knee_{_s}", _u(*p, -_g * x))
                for n, (*p, x) in dict(s=(.155, .285, -.14), h=(-.010, .042, .18), f=(-.085, -.022, .18)).items()}
    for _n in ("Ai", "Ao", "Ko", "Ki", "Ci", "Co", "Ti", "To", "Bi"):
        _p = box(_n)
        PHOTO_MARKS[f"box_{_n}_{_s}"] = (f"fhip_{_s}", (_g * _p[0], *_p[1:]))
    PHOTO_FREE += [(f"mount_{_s}", 2, 6), (f"gun_{_s}", 0, 6)]
    PHOTO_MARKS |= {f"muz_{_s}": (f"gun_{_s}", MUZ)}
    # 頭と円盤の点(測量した上体の座標)
    for _n, _p in dict(hfT=(.522, -2.80, .462), hfB=(.525, -2.81, .294), hBolt=(.432, -2.82, .39), railF=(.272, -2.142, .461),
        railR=(.272, -1.251, .455),
            notch=(.54, -2.453, .312), lugT=(.582, -.888, .316)).items():
        PHOTO_MARKS[f"{_n}_{_s}"] = ("head", (_g * _p[0], _p[1] + B2L[1], _p[2] + B2L[2]))
    for _n, _p in dict(boltTO=(1.285, -.444, .197), boltTI=(.742, -.510, .220), boltBO=(1.278, -.458, -.231), dTopO=(1.348, -.421, .30),
        dTopI=(.556, -.537, .336),
            dSeamI=(.575, -.134, .34), dFaceO=(1.501, -.407, .173), dBotO=(1.403, -.429, -.342), fan=(.596, .925, .33)).items():
        PHOTO_MARKS[f"{_n}_{_s}"] = ("disc", (_g * _p[0], *_p[1:]))
IK = {f"{f}foot": dict(root=f"{f}hip", end=f"{f}ankle", parent="root", fold=88 if f == "r" else 90) for f in "fmr"}
# 動かしたときに重なってよい深さ cm と、その理由(tools/flex.py。--draw の画で見て確かめた所)
BURY = {f"{f}ankle": (8, "細い足先の根元の球が、すねのふくらみの中へ入る") for f in "fmr"}
IMAGE = (HERE / "refs" / "original.png", 1600)
SHEETS, SHADOW, SHIFT = {}, [], {}
ZOOM = dict(disc=(500, 100, 1380, 600), head=(360, 360, 1000, 960), guns=(200, 620, 960, 1200), legs=(840, 660, 1600, 1560))
LIGHT = dict(key=(-28, 52, 1.88), fill=.69, ue=1.2)
