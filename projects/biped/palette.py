"""biped の色。原画の、平らな面の中の色から採取した値(tools/relight.py --keep)。
shade は板の縁の、影に描かれた斜面(左右の絵とも cream の約 0.7 倍)。slate_m はあごの板と、ひさしの前の面(slate の約 0.74 倍)。ash_d はひさしの外の面(ash の 0.79 倍)。どれも、原画と作品の同じ場所の明るさの比から決めた。"""
from finish import *


def colors():
    return dict(cream=paint("cream", (191, 178, 166)), shade=paint("shade", (132, 121, 111)), ash=paint("ash", (170, 166, 163)),
        ash_d=paint("ash_d", (134, 131, 129)), slate=paint("slate", (79, 76, 74), chip=(96, 66, 48)),
        slate_d=paint("slate_d", (37, 35, 35), chip=(96, 72, 56)), slate_m=paint("slate_m", (56, 53, 50), chip=(96, 70, 54)),
        slate_dk=paint("slate_dk", (40, 39, 40), chip=(104, 78, 60)), sole=paint("sole", (91, 86, 81), chip=(60, 52, 46)),
        steel=metal("steel", (92, 84, 78)), steel_d=metal("steel_d", (69, 63, 58), .42), gun=metal("gun", (41, 38, 38), .45, .7),
                bronze=metal("bronze", (140, 104, 66), .4), orange=flat("orange", (170, 82, 10), .5, coat=.1),
        amber=flat("amber", (168, 84, 10), .4, coat=.2), lamp=flat("lamp", (226, 112, 10), .35, emit=.22))
