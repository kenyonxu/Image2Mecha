"""comp.py — 四面図と原画の比率の違いを受け持つ換算。形は四面図、位置と大きさは原画、という分担のための計算だけ(numpy のみ。Blender の中でも外でも使う)。
rig.py に  SCALE = {関節: 倍率の名前 か (幅, 奥行き, 高さ) の名前 3 つ}  と  COMP = {部位: ...}  を書くと、fit.py が倍率とずれを解き、部品側は同じ値で組める。"""
import json, pathlib
import numpy as np


def saved(f):
    """道具が解いて書いた JSON(fit.json など)。まだ無ければ、空の表。"""
    f = pathlib.Path(f)
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}


def angles(J):
    """JSON の中の姿勢 {関節: [角度 …]} を、姿勢の表にする。"""
    return {k: tuple(v) for k, v in J.items()}


def sheet(k, o):
    """四面図の px(x 右, y 奥, z 下)→ 関節の座標 m。k = m/px, o = 関節の中心の px。"""
    return lambda x, y, z: np.array(((x - o[0]) * k, (y - o[1]) * k, (o[2] - z) * k))


def scale(rig, b, dim=None):
    """関節 b の部品の倍率。SCALE の値が名前 3 つの組なら、(幅, 奥行き, 高さ) を別々に返す。"""
    v = rig.SCALE.get(b, "one")
    d = rig.DIM if dim is None else dim
    return np.full(3, d.get(v, 1.0)) if isinstance(v, str) else np.array([d[i] for i in v])


def comp(rig, name, dim=None):
    """部位 name の (中心 m, ずれ m, 倍率 3 つ)。rig.COMP[name] = dict(joint=関節, at=中心の部品座標, points=[対応点の名前], pair=左右対称の部位か)。
    ずれと倍率は、寸法の表の「name.x name.y name.z」(ずれ m)と「name.sx name.sy name.sz」(倍率。name.s なら 3 軸共通)で、FREE に書いたものだけが解かれる。"""
    c = rig.COMP[name]
    d = rig.DIM if dim is None else dim
    u = d.get(f"{name}.s", 1.0)
    return np.asarray(c["at"], float), np.array([d.get(f"{name}.{a}", 0.0)
            for a in "xyz"]), np.array([d.get(f"{name}.s{a}", u) for a in "xyz"])


def moved(rig, name, side=1, dim=None):
    """部位 name を原画の位置と大きさへ移す 4x4 行列(部品座標)。side=-1 は、左右対称の部位の右側。parts では  with P.moved(moved(rig, "tank")): ... と使う。"""
    o, t, k = comp(rig, name, dim)
    g = np.array((side if rig.COMP[name].get("pair") else 1, 1, 1))
    o, t = o * g, t * g
    M = np.diag((*k, 1.0))
    M[:3, 3] = o + t - k * o
    return M


def true(k, M):
    """部品に (幅, 奥行き, 高さ) で違う倍率 k を掛けても、M に置いた回転体(軸 = z)が真円のままになる置き方。軸の向きと長さは倍率どおり、太さは断面の 2 方向の倍率の相乗平均。車輪・円盤・筒に使う。"""
    M = np.array(M, float)
    S = np.diag(np.broadcast_to(np.asarray(k, float), 3))
    A = S @ M[:3, :3]
    z = A[:, 2]
    n = z / np.linalg.norm(z)
    x = A[:, 0] - n * (A[:, 0] @ n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x) * np.sign(np.linalg.det(A))
    r = np.sqrt(abs(np.linalg.det(A)) / np.linalg.norm(z))
    M[:3, :3] = np.linalg.inv(S) @ np.stack([x * r, y * r, z], 1)
    return M
