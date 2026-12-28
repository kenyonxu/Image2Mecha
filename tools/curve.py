"""curve.py — 点を通るなめらかな曲線。numpy だけなので、Blender の外でも読める(rig.py に太さの表を置くとき)。"""
import numpy as np


def curve(t, y):
    """点 (t, y) を通る、行き過ぎの無いなめらかな曲線(単調 3 次。Fritsch–Carlson)。端の外は端の値。"""
    t, y = np.asarray(t, float), np.asarray(y, float)
    h = np.diff(t).reshape((-1,) + (1,) * (y.ndim - 1))
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    a, b = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"): q = (a + b) / (a / d[:-1] + b / d[1:])
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, q, 0)

    def fn(x):
        x = np.clip(x, t[0], t[-1])
        i = np.clip(np.searchsorted(t, x, "right") - 1, 0, len(t) - 2)
        e = (1,) * (y.ndim - 1)
        k, w = h[i], ((x - t[i]) / (t[i + 1] - t[i])).reshape(np.shape(x) + e)
        k = k.reshape(np.shape(x) + e)
        return (1 + 2 * w) * (1 - w) ** 2 * y[i] + w * (1 - w) ** 2 * k * m[i] + w * w * (3 - 2 * w) * y[i + 1] + w * w * (w - 1) * k * m[i + 1]
    return fn
