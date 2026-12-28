"""unit24 の色。原画から採取した値。"""
from finish import *


def colors():
    m = dict(slate=paint("slate", (98, 95, 98), chip=(70, 66, 66), rough=.56),
        slate_d=paint("slate_d", (57, 54, 53), chip=(98, 88, 80), rough=.56),
        crest=paint("crest", (106, 98, 98), chip=(66, 62, 62), rough=.6), vee=paint("vee", (101, 96, 92), chip=(70, 66, 66), rough=.5),
        beige=paint("beige", (187, 168, 148), rough=.56))
    return m | dict(gun=metal("gun", (37, 35, 34), .5, .6), steel=metal("steel", (133, 124, 117), .5, .45),
        steel_d=metal("steel_d", (92, 85, 80), .5, .5), tank=metal("tank", (157, 147, 140), .5, .4),
        cyl=metal("cyl", (92, 86, 82), .45, .6), white=paint("white", (206, 199, 193), chip=(120, 115, 112), rough=.6),
        yellow=flat("yellow", (178, 140, 62), .6), lamp=flat("lamp", (255, 214, 140), .3, emit=1.6),
        lamp_r=flat("lamp_r", (226, 116, 34), .4, emit=.9), gold=metal("gold", (142, 116, 62), .45, .6))
