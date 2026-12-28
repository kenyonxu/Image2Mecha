"""proof.py — 検査の共通部分: 1 件ずつ OK か NG を印字し、done() で数えて終わる(NG があれば終了コード 1)。"""
import sys
import numpy as np
bad = []


def check(name, ok, info=""):
    print(("OK  " if ok else "NG  ") + name, info)
    ok or bad.append(name)


def done():
    print("不合格", len(bad), *(f"\n  NG: {n}" for n in bad))
    sys.exit(bool(bad))


def facing(g):
    """面の巻き方向と頂点法線が逆の面積の割合。"""
    N = g.normals()
    a = b = 0
    for f in g.F:
        p = g.V[list(f)]
        c = np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(0)
        s = np.linalg.norm(c)
        if s > 1e-12:
            a += s
            b += s * ((c / s) @ N[list(f)].mean(0) < 0)
    return b / a


def opened(g):
    """閉じていない辺の数(同じ位置の頂点は同一とみなす)。"""
    _, i = np.unique(np.round(g.V, 6), axis=0, return_inverse=True)
    e = {}
    for f in g.F:
        q = [i[k] for k in f]
        for a, b in zip(q, q[1:] + q[:1]):
            if a != b: e[(min(a, b), max(a, b))] = e.get((min(a, b), max(a, b)), 0) + 1
    return sum(v % 2 for v in e.values())
