"""潜望鏡の置き方を原画から解く: python projects/sasori/measure/scope.py → rig.py の SCOPE に書く値。
形は写真 3 枚から測った物(parts/turret.py の scope)のまま、傾き 3 つ・位置 3 つ・幅・奥行き・高さの倍率を、原画に写っている角の px に合わせる。台の付け根は、頭の球の面から数 cm までしか離れない。"""
import json, pathlib, sys
import numpy as np
from scipy.optimize import least_squares
HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from angle import eul, world
from fit import load, project
rig = load(HERE)
cam = json.load(open(HERE / "fit.json", encoding="utf8"))["camera"]
T = world(rig.joints(), rig.POSE)["turret"]
PIVOT, DOME, R = np.array(rig.SCOPE_AT), np.array((0, 2.667, 3.805)), .600  # 台の付け根の中心, 頭の球
# (部品の点 = 世界座標, 原画の px)。前の面・横の面の角
Q = [((.35, 2.40, 4.605), (836, 153)), ((.65, 2.40, 4.605), (876, 149)), ((.65, 2.665, 4.605), (886, 160)), ((.35, 2.42, 4.41), (831, 176)),
    ((.65, 2.42, 4.41), (870, 171)),
    ((.65, 2.41, 4.335), (869, 181)), ((.65, 2.725, 4.355), (883, 193)), ((.56, 2.52, 4.12), (850, 206)), ((.56, 2.68, 4.12), (865, 216))]
X, U = (np.array([q[i] for q in Q], float) for i in (0, 1))


def place(v, X): return (X - PIVOT) * v[6:9] @ eul(v[:3]).T + PIVOT + v[3:6]


def err(v):
    W = (place(v, X) - rig.TURRET_W) @ T[:3, :3].T + T[:3, 3]
    foot = place(v, np.array(((.56, 2.52, 4.12), (.56, 2.68, 4.12))))
    return np.r_[(project(cam, W, 1000) - U).ravel() / 1.5, (np.linalg.norm(foot - DOME, axis=1) - R) / .02, np.array(v[:3]) / 40,
        v[3:6] / .2, (np.array(v[6:9]) - 1) / .1]


s = min((least_squares(err, np.r_[0, a, b, 0, 0, 0, 1, 1, 1]) for a in (0, 20, 40) for b in (-30, 0, 30)), key=lambda s: s.cost)
e = (err(s.x)[:18] * 1.5).reshape(-1, 2)
print(f"SCOPE = ({', '.join(f'{a:.1f}' for a in s.x[:3])}, {', '.join(f'{a:.3f}' for a in s.x[3:])})  残り {np.sqrt((e ** 2).sum(1).mean()):.1f}px")
print(e.round(1).tolist())
