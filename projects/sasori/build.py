"""機体の組み立て表: WORK = [(関節, 部品の関数)]。render.py・match.py・anim.py などが build() を呼ぶ(姿勢の名前は assemble.whole)。"""
import pathlib, sys
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H), str(H / "parts"), str(H.parents[1] / "tools")]
import assemble, rig
from parts import arm, body, leg, tail, turret

WORK = [("pelvis", body.make), ("tail1", tail.link1), ("tail2", tail.link2), ("turret", turret.make), ("gun", turret.gun),
    ("lid", turret.lid)]
for s in "LR":
    for f in "fr":
        WORK += [(f"{f}hip_{s}", leg.thigh), (f"{f}knee_{s}", leg.shin), (f"{f}ankle_{s}", leg.foot)]
    WORK += [(f"skirt_{s}", body.skirt), (f"lamp_{s}", body.lamp), (f"shoulder_{s}", arm.upper), (f"elbow_{s}", arm.forearm),
        (f"wrist_{s}", arm.palm)]
    WORK += [(f"claw{c}_{s}", arm.claw) for c in "abc"]


def build(pose="fit", only=None): return assemble.whole(WORK, pose, only)
