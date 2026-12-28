"""機体の組み立て表: WORK = [(関節, 部品の関数)]。render.py・match.py・anim.py などが build() を呼ぶ(姿勢の名前は assemble.whole)。"""
import pathlib, sys
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H), str(H / "parts"), str(H.parents[1] / "tools")]
import numpy as np
import assemble, rig
from forge import aim
from parts import arm, drum, leg, torso, waist


def tube(P):
    drum.make(P)
    for g, _ in P.items: g.at(np.array(aim(rig.DRUM[1])))


WORK = [("pelvis", waist.make), ("chest", torso.make)]
for s in "LR":
    WORK += [(f"hip_{s}", leg.thigh), (f"knee_{s}", leg.shin), (f"ankle_{s}", leg.foot), (f"drum_{s}", tube),
        (f"pauld_{s}", arm.pauldron), (f"shoulder_{s}", arm.upper), (f"elbow_{s}", arm.forearm), (f"wrist_{s}", arm.palm)]
for s in "LR":
    WORK += [(f"th{i}_{s}", fn) for i, fn in enumerate(arm.THUMB)] + [(f"{f}{i}_{s}", fn) for f in ("fa", "fb", "fc")
        for i, fn in enumerate(arm.FINGER_)]


def build(pose="fit", only=None): return assemble.whole(WORK, pose, only)
