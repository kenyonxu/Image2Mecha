"""腕の仮の形。原点はそれぞれの関節の軸。"""
from forge import *


def upper(P):
    P.add(Billet.box(-.02, .16, -.10, .10, -.34, .08).geo(c=.025, r=.008), "slate")
    P.add(turned([(-.05, 0), (-.05, .08, .01), (.19, .08, .01), (.19, 0)], 48), "steel", aim((1, 0, 0), (0, .04, -.42)))


def forearm(P):
    P.add(Billet.box(-.04, .20, -.14, .12, -.52, -.06).geo(c=.03, r=.008), "cream")
