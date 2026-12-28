"""機体の組み立て表: WORK = [(関節, 部品の関数)]。render.py・match.py・anim.py などが build() を呼ぶ(姿勢の名前は assemble.whole)。"""
import pathlib, sys
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H), str(H.parents[1] / "tools")]
import assemble, rig
from parts import arm, body, leg

WORK = [("pelvis", body.pelvis), ("chest", body.make)]
for s in "LR":
    WORK += [(f"hip_{s}", leg.thigh), (f"knee_{s}", leg.shin), (f"ankle_{s}", leg.foot), (f"shoulder_{s}", arm.upper),
        (f"elbow_{s}", arm.forearm)]


def build(pose="fit", only=None): return assemble.whole(WORK, pose, only)
