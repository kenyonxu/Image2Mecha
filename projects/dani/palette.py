"""dani の色。原画(写真)から採取した値。"""
from finish import *


def colors():
    m = dict(tan=paint("tan", (149, 133, 92), chip=(143, 127, 88), wear=0, rough=.5),
        olive=paint("olive", (163, 150, 108), chip=(157, 144, 103), wear=0, rough=.5),
        black=paint("black", (46, 43, 36), chip=(54, 51, 43), wear=0, rough=.45),
        gun=paint("gun", (47, 44, 37), chip=(130, 126, 118), wear=.35, rough=.4))
    return m | dict(steel=metal("steel", (176, 175, 172), .3, .75), dark=metal("dark", (74, 72, 70), .4, .5),
        hole=flat("hole", (24, 22, 20), .8),
        seam=flat("seam", (66, 54, 36), .8), rubber=flat("rubber", (44, 46, 50), .5), grid=flat("grid", (84, 80, 80), .6),
        blue=flat("blue", (20, 92, 210), .08, coat=1.0), white=flat("white", (214, 216, 218), .4))
