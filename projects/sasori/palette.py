"""sasori の色。原画から採取した値。"""
from finish import *


def colors():
    m = dict(cream=paint("cream", (214, 200, 193), chip=(205, 190, 182), wear=0, rough=.55),
        ball=paint("ball", (108, 109, 119), chip=(114, 115, 124), wear=0, rough=.5),
        white=paint("white", (222, 222, 221), chip=(214, 214, 212), wear=0, rough=.35))
    return m | dict(black=metal("black", (52, 52, 58), .45, .3), steel=metal("steel", (150, 148, 150), .4, .6),
        hole=flat("hole", (92, 52, 44), .8),
        seam=flat("seam", (92, 74, 68), .8), grid=flat("grid", (84, 80, 80), .6),
        glass=flat("glass", (150, 164, 172), .15, coat=1.0))
