"""機体の組み立て表: WORK = [(関節, 部品の関数)]。render.py・match.py・anim.py などが build() を呼ぶ(姿勢の名前は assemble.whole)。"""
import pathlib, sys
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H), str(H / "parts"), str(H.parents[1] / "tools")]
import assemble, rig
from parts import arm, gun, leg, shield, torso, waist

WORK = [("pelvis", waist.make), ("chest", torso.make), ("shield", shield.make), ("slide", shield.slide), ("grip", shield.grip),
    ("gun", gun.make)]
for s in "LR":
    WORK += [(f"hip_{s}", leg.thigh), (f"kback_{s}", leg.back), (f"knee_{s}", leg.shin), (f"ankle_{s}", leg.foot),
        (f"pauld_{s}", arm.pauldron), (f"shoulder_{s}", arm.upper), (f"elbow_{s}", arm.forearm), (f"wrist_{s}", arm.palm)]


def build(pose="fit", only=None): return assemble.whole(WORK, pose, only)
