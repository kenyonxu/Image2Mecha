"""手に持つ物(銃など)の位置と向きが原画から分かっているとき、それを握れる腕の角度と、手の中での物の向きを解く。
  python tools/hold.py projects/<名前>        → projects/<名前>/hold.json   {"pose": {関節: 角度(とずれ)}, "rel": 手から見た物の (角度 3, 位置 3)}
rig.py に HOLD を書く:  HOLD = dict(item="gun", hand="wrist_R", world=(XYZ 度, 物の原点の世界座標 m), grip=((角度 3), (位置 3)),   # grip = 手の座標での、いつもの握り方
                                    free=[(関節, (楽な角度 3), (動く幅 3))],
                                    px={関節: (x, y)})   # 省ける。関節が原画で写っている所(ひじの円盤の中心など)。腕の途中の関節を、なるべくそこへ寄せる
手首から先は 1 本の鎖なので、腕の角度だけでは位置も向きもぴったりには合わない。残りは、手の中での物の持ち方(grip からのずれ)が受け持つ。"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from angle import local, world
from fit import load, project


def solve(proj):
    rig = load(proj)
    H = rig.HOLD
    a, o = H["world"]
    W = local(o, a)
    g0 = np.r_[H["grip"][0], H["grip"][1]].astype(float)
    base = {k: v for k, v in rig.POSE.items() if k != H["item"]}
    J = [j for j in rig.joints() if j[0] != H["item"]]
    fr = H["free"]
    mid = np.concatenate([f[1] for f in fr]).astype(float)
    wid = np.concatenate([f[2] for f in fr]).astype(float)
    gw = np.array(H.get("play", (6, 6, 6, .03, .03, .03)), float)
    n = len(mid)
    pj, pq = list(H.get("px", {})), np.array(list(H.get("px", {}).values()), float).reshape(-1, 2)
    def held(v):
        P = dict(base) | {f[0]: tuple((mid + v[:n] * wid)[3 * i:3 * i + 3]) for i, f in enumerate(fr)}
        g = g0 + v[n:] * gw
        A = world(J, P)
        return P, g, A[H["hand"]] @ local(g[3:], g[:3]), project(np.array(rig.FIT["camera"]), np.array([A[j][:3, 3] for j in pj]),
            rig.FIT["size"]) - pq if pj else pq
    def res(v):
        _, _, M, e = held(v)
        return np.r_[(M[:3, 3] - W[:3, 3]) / .001, Rot.from_matrix(M[:3, :3].T @ W[:3, :3]).as_rotvec(degrees=True) / .1, v, e.ravel() / 2]
    r = min((least_squares(res, np.random.default_rng(i).normal(0, .3, n + 6)) for i in range(6)), key=lambda q: q.cost)
    P, g, M, d = held(r.x)
    e = Rot.from_matrix(M[:3, :3].T @ W[:3, :3]).magnitude() * 57.3
    print(f"位置の残り {np.linalg.norm(M[:3, 3] - W[:3, 3]) * 1000:.1f}mm  向きの残り {e:.2f}°  無理の度合い(1 で目安いっぱい) 最大 {np.abs(r.x).max():.2f}")
    out = {f[0]: [float(a) for a in P[f[0]]] for f in fr}
    for k, v in out.items(): print(f"  {k:12} {np.round(v, 1).tolist()}")
    for k, v in zip(pj, d): print(f"  {k} の原画の位置からのずれ {np.linalg.norm(v):.1f}px")
    print(f"  手の中の {H['item']}  角度 {np.round(g[:3], 1).tolist()}  位置 {np.round(g[3:], 3).tolist()}")
    json.dump(dict(pose=out, rel=g.tolist()), open(pathlib.Path(proj) / "hold.json", "w", newline="\n", encoding="utf8"), indent=1)


if __name__ == "__main__":
    solve(sys.argv[1])
