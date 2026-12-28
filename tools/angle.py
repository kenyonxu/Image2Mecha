"""angle.py — 角度・骨格・カメラの計算。numpy だけなので、ふつうの Python でも Blender の中でも同じ値になる。
角度は XYZ オイラー °(Blender と同じ)。カメラ q = (方位, 仰角, ロール, 画面の縮尺 px/m, 横, 縦, 1/距離)。"""
import math
import numpy as np

# 四面図の視点ごとの、画像の右と上の向き
AX = dict(front=((1, 0, 0), (0, 0, 1)), side=((0, 1, 0), (0, 0, 1)), back=((-1, 0, 0), (0, 0, 1)), right=((0, -1, 0), (0, 0, 1)),
    top=((1, 0, 0), (0, 1, 0)))


def rad(v): return [math.radians(a) for a in v]


def eul(q):
    """角度 3 つ(4 つ目からは読まない)→ 3x3。"""
    (a, b, c), (d, e, f) = np.cos(rad(q[:3])), np.sin(rad(q[:3]))
    return np.array(((c, -f, 0), (f, c, 0), (0, 0, 1))) @ np.array(((b, 0, e), (0, 1, 0), (-e, 0, b))) @ np.array(((1, 0, 0),
            (0, a, -d), (0, d, a)))


def ang(R):
    """3x3 → 角度 3 つ。"""
    return tuple(float(v) for v in np.degrees((np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)),
                np.arctan2(R[1, 0], R[0, 0]))))


def square(x, w):
    """向き x を、向き w(長さ 1)に直角に直した、長さ 1 の向き。"""
    x = x - w * (x @ w)
    return x / np.linalg.norm(x)


def level(n, o=(0, 0, 0)):
    """外向き n の面の座標系(4x4): z = n, x = 水平に近い向き, 原点 o。"""
    x = np.cross((0, 0, 1), n)
    x = square(np.array((1.0, 0, 0)) if np.linalg.norm(x) < .2 else x, n)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(n, x), n, o
    return M


def local(o, q):
    """関節の、親から見た行列。o = 親からの位置, q = 角度 3 つ(と位置のずれ m 3 つ)。"""
    M = np.eye(4)
    M[:3, :3] = eul(q)
    M[:3, 3] = np.add(o, q[3:6] if len(q) > 3 else 0)
    return M


def world(joints, pose, flat=()):
    """順運動学: 関節ごとの世界行列。joints = [(名前, 親, 親からの位置)]。flat の関節(足首)は、角度を世界での向きとして扱う(足裏を水平に保つ)。"""
    W = {}
    for n, p, o in joints:
        q = pose.get(n, (0, 0, 0))
        L = local(o, q)
        W[n] = W[p] @ L if p else L
        if n in flat: W[n][:3, :3] = L[:3, :3]
    return W


def bend(q):
    """角度 q のうち、X 軸(曲がる軸)まわりのねじれ °。ほかの軸が 0 なら q[0] と同じ。ボーンを X 軸まわりに回して付け直しても、この値は変わらない(連動する関節は、これで測る)。"""
    R = eul(q)
    return math.degrees(2 * math.atan2(R[2, 1] - R[1, 2], R[0, 0] + R[1, 1] + R[2, 2] + 1))


def axes(q):
    """カメラの向き。3 行 = 画面の右・上・手前(世界の向き)。"""
    (c, v, t), (s, u, w) = np.cos(rad(q[:3])), np.sin(rad(q[:3]))
    d = np.array((s * v, -c * v, u))
    x = np.cross((0, 0, 1), d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return np.array((t * x + w * y, -w * x + t * y, d))


def eye(q, D=None):
    """カメラ q の目の位置(世界 m)。D = 注視点 (0, 0, 2) からの距離(書かなければ q のとおり)。"""
    return np.array((0, 0, 2.0)) + axes(q).T @ np.array((-q[4], -q[5], D or 1 / q[6]))


def toward(az, el):
    """方位 az°(0 = 正面, 正で機体の左)・高さ el° の向き(長さ 1)。"""
    a, e = math.radians(az), math.radians(el)
    return math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)


def signed(P):
    """多角形の、符号つきの面積(反時計回りが正)。"""
    return (P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)).sum() / 2


def ccw(P):
    """多角形を反時計回りにそろえる。"""
    return P if signed(P) >= 0 else P[::-1]
