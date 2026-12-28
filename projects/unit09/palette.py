"""unit09 の色。原画から採取した値(白は日なた (235,226,221)・日かげ (172,161,155)、炭色は日なた (124,118,125)・日かげ (57,53,53))。"""
from finish import *


@recipe
def coat(name, rgb, rough=.46, dirt=.80):
    """はげの無い塗装。原画のこの機体は、塗装のはげがほとんど無く、角の細い明るさとすき間の汚れだけがある。"""
    g = G(name)
    n1, n3 = g.noise(5.5, 5), g.noise(1.7, 3)
    col = g.worn(rgb, n3, 150, .71, .20)
    ao = g.node("AmbientOcclusion", out=1, props=dict(samples=6), Distance=.09)
    col = g.mix(g.ramp(ao, .30, .97, dirt, 0), col, lin((44, 38, 36)))
    return g.set(Base_Color=col, Roughness=g.ramp(n1, .3, .7, rough - .05, rough + .07), Coat_Weight=.18, Coat_Roughness=.28)


def colors():
    return dict(shell=coat("shell", (212, 203, 197)), slate=coat("slate", (77, 72, 77)), slate_d=coat("slate_d", (46, 42, 43)),
        gun=metal("gun", (44, 40, 39), .46, .6), steel=metal("steel", (84, 77, 75), .38, .7),
        steel_d=metal("steel_d", (72, 66, 65), .42, .7), brass=metal("brass", (142, 104, 68), .40, .8),
        bolt=metal("bolt", (112, 84, 58), .45, .8, turn=False), mark=flat("mark", (72, 68, 70), .6),
        white=flat("white", (226, 222, 218), .55), yellow=flat("yellow", (214, 150, 52), .55),
                lamp=flat("lamp", (120, 222, 240), .3, emit=1.0), visor=flat("visor", (14, 52, 62), .2, emit=.45),
        amber=flat("amber", (232, 146, 30), .3, emit=.45), core=flat("core", (30, 27, 27), .75, spec=.25))
