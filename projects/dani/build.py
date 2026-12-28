"""機体の組み立て表: WORK = [(関節, 部品の関数)]。render.py・match.py・anim.py などが build() を呼ぶ(姿勢の名前は assemble.whole)。"""
import pathlib, sys
H = pathlib.Path(__file__).parent
sys.path[:0] = [str(H), str(H / "parts"), str(H.parents[1] / "tools")]
import assemble, rig
from parts import body, disc, gun, head, leg

WORK = [("pelvis", body.make), ("head", head.make), ("disc", disc.make)]
for s in "LR":
    for f in "fmr":
        WORK += [(f"{f}hip_{s}", leg.front if f == "f" else leg.coxa), (f"{f}knee_{s}", leg.shin_f if f == "f" else leg.shin),
            (f"{f}ankle_{s}", leg.foot),
            (f"{f}cap_{s}", leg.tube if f == "f" else leg.cap)]
    WORK += [(f"mount_{s}", gun.mount), (f"gun_{s}", gun.gun)]


def build(pose="fit", only=None): return assemble.whole(WORK, pose, only)
