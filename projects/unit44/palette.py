"""unit44 の色。原画の、明るい面と影の面の中間から採取した値。"""
from finish import *


def colors():
    return dict(sand=paint("sand", (189, 163, 140), chip=(112, 94, 80), wear=-1),
        sand_d=paint("sand_d", (88, 74, 62), chip=(92, 78, 66), wear=-1), iron=paint("iron", (87, 82, 86), chip=(136, 126, 120), wear=-1),
        iron_d=paint("iron_d", (64, 57, 57), chip=(98, 88, 82), wear=-1),
                gun=metal("gun", (43, 38, 37), .5, .6), steel=metal("steel", (147, 138, 138), .42, .6),
        bronze=metal("bronze", (119, 104, 91), .42, .5), gold=metal("gold", (160, 108, 34), .4, .6),
        brass=metal("brass", (134, 93, 34), .42, .6), hose=flat("hose", (14, 13, 13), .62),
                white=flat("white", (238, 231, 226), .5), yellow=flat("yellow", (206, 164, 62), .5), red=flat("red", (198, 58, 44), .5),
        amber=flat("amber", (236, 142, 22), .3, emit=.75), ember=flat("ember", (238, 66, 24), .3, emit=1.05),
        cyan=flat("cyan", (0, 168, 170), .3, emit=.55), blue=flat("blue", (24, 116, 250), .3, emit=1.4))
