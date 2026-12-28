"""sasori だけの小さな飾り。曲面の道具は tools/surf.py。"""
from surf import *
import rig


def vents(P, o, d, x, r=.017, s=.05, mat="hole", only=None):
    """三つ穴の印。o へ向かう視線 d、横 x、間隔 s。"""
    d = unit(d)
    x = unit(np.asarray(x, float))
    y = np.cross(d, x)
    y = y if y[2] < 0 or abs(y[2]) < .3 else -y
    for a, b in ((-1, -.5), (1, -.5), (0, .7)):
        p, n = P.ray(np.asarray(o) + x * a * s + y * b * s, d, only)
        P.add(turned([(-.004, 0), (-.004, r, .001), (.0012, r, .001), (.0012, 0)], 20), mat, aim(n, p))


def spot(P, o, d, r, only=None):
    """丸い筋彫りと、その中のふた。"""
    p, n = P.ray(o, d, only)
    P.add(turned([(-.01, r + .006), (.0008, r + .006, .001), (.0008, r, .001), (-.01, r)], 28), "seam", aim(n, p))
    P.add(turned([(-.01, 0), (-.01, r * .93, .001), (.004, r * .93, .003), (.005, 0)], 28), "cream", aim(n, p))
