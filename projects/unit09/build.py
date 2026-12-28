"""機体の組み立て表: WORK = [(関節, 部品の関数)]。render.py・match.py・anim.py などが build() を呼ぶ(姿勢の名前は assemble.whole)。"""
import pathlib, sys
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H), str(H / "parts"), str(H.parents[1] / "tools")]
import assemble, rig
from parts import arm, gun, head, leg, pauld, torso, waist, wing

WORK = [("chest", torso.make), ("pelvis", waist.make), ("head", head.make)]
for s in "LR":
    WORK += [(f"hip_{s}", leg.thigh), (f"kblk_{s}", leg.knee), (f"knee_{s}", leg.shin), (f"ankle_{s}", leg.foot),
        (f"cuff_{s}", leg.cuff), (f"pauld_{s}", pauld.make), (f"hau_{s}", waist.haunch), (f"wing_{s}", wing.upper),
        (f"wlow_{s}", wing.lower), (f"shoulder_{s}", arm.upper), (f"elbow_{s}", arm.fore)]
WORK += [("wrist_L", arm.wrist), ("wrist_R", arm.wrist), ("gun", gun.make)]


def build(pose="fit", only=None): return assemble.whole(WORK, pose, only)
