"""原画 1 枚から、カメラ・体格・関節角をまとめて解く(写真測量の束調整と同じ最小二乗)。
  python tools/fit.py projects/<名前>          → projects/<名前>/fit.json と 確認図 out/fit.jpg
  python tools/fit.py projects/<名前> hip knee ankle fox foy foz an_y an_z     → 書いた関節と寸法だけを解き直す。カメラと残りは今の fit.json のまま(ほかの部位を原画に合わせ終えた後で使う)
rig.py の landmarks()(部品上の点 ↔ 原画の px)と FREE(解く変数と目安のばらつき)を使う。足裏は水平で地面に付く、という条件も入れる。
rig.py に LOOSE = .06 と書くと、四面図の形が原画と m 単位でそのくらい違ってもよい、として解く。左右で同じ点(右の関節に同じ座標で書いた点、中心の部品の ±x の点)は、同じだけ違うと考えるので、
その 2 つの px のくい違いだけが姿勢とカメラを決め、共通のずれは「形の違い」として fit.json の shape に出る(= 左右の三角測量で測った、原画での部品の位置)。
関節ごとに変えるときは LOOSE = {"": .06, "pauld": .01}("" がほかの全部)。もう原画に合わせて作った部品は小さくする。"""
import importlib.util, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from angle import axes, world
from comp import moved, scale


def load(proj):
    p = pathlib.Path(proj).resolve() / "rig.py"
    sp = importlib.util.spec_from_file_location("rig", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def project(q, X, size):
    c = (X - (0, 0, 2)) @ axes(q).T
    w = q[3] / (1 - c[:, 2] * q[6])
    return np.c_[size / 2 + (c[:, 0] + q[4]) * w, size / 2 - (c[:, 1] + q[5]) * w]


def same(a, b, tol=2e-4):
    """2 つの答え(辞書・列・数の入れ子)が、計算の末尾の桁のほかは同じか。"""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol if isinstance(a, float) and isinstance(b, (int, float)) else a == b


def save(f, J):
    """答えを書く。前と実質同じなら書き換えない(末尾の桁だけの違いで、あとの工程が全部やり直しになるのを防ぐ)。"""
    if f.exists() and same(J, json.loads(f.read_text(encoding="utf8"))): return
    f.write_text(json.dumps(J, indent=1), encoding="utf8", newline="\n")


def unpack(rig, v):
    dim, pose, foot = dict(rig.BASE), {}, set()  # 前回の答え(fit.json)は使わない。何度実行しても同じ答えになる
    for (kind, name, i, _, _), x in zip(rig.FREE, v):
        if kind == "dim":
            dim[name] = x
        else:
            v_ = pose.setdefault(name, [0, 0, 0])
            v_ += [0] * (6 - len(v_)) if i > 2 else []
            v_[i] = x  # i=0..2 角度, 3..5 ずれ m
            if kind == "foot":
                foot.add(name)
    return dim, pose, foot


def ellipses(q, X, A, r, size):
    """中心 X, 軸 A(世界座標の単位ベクトル), 半径 r の円が写る楕円の (中心 px, 半幅, 半高)。"""
    R = axes(q)
    return np.c_[project(q, X, size), q[3] * r * np.sqrt(np.maximum(1 - (A @ R[0]) ** 2, 1e-9)),
        q[3] * r * np.sqrt(np.maximum(1 - (A @ R[1]) ** 2, 1e-9))]


def points(rig, L, dim, M):
    out = []
    C = {(c["joint"], n): k for k, c in getattr(rig, "COMP", {}).items() for n in c["points"]}
    for j, n, p, *_ in L:
        b = j.split("_")[0]
        s = scale(rig, b, dim)
        if (b, n) in C:
            A = moved(rig, C[b, n], -1 if p[0] < 0 else 1, dim)
            p = A[:3, :3] @ p + A[:3, 3]
        dy, dz = getattr(rig, "SHIFT", {}).get((b, n), (None, None))
        p = np.asarray(p, float) + (0, dim.get(dy, 0), dim.get(dz, 0))
        p = p * s * ((-1, 1, 1) if j.endswith("_R") else (1, 1, 1))
        out.append(M[j][:3, :3] @ p + M[j][:3, 3])
    return np.array(out)


def twins(L):
    """左右で同じ点をまとめる。返り値 = [(番号の列, 各点の x の向き, 中心線上の点か)]。"""
    G = {}
    for i, (j, _, p, *_) in enumerate(L):
        b, _, side = j.partition("_")
        k = (b, *np.round((p[0] if side else abs(p[0]), p[1], p[2]), 4))
        G.setdefault(k, []).append((i, 1.0 if side or p[0] >= 0 else -1.0, not side and abs(p[0]) < 1e-6))
    return [([a[0] for a in g], [a[1] for a in g], g[0][2]) for g in G.values()]


def shape(rig, L, q, dim, M, r, w, loose, G=None):
    """部品の形が loose m くらい違ってよいときの、残りのずれ(ばらつき 1 に正規化)と、形の違い m。
    J = 点を部品座標で 1m 動かしたときの px。共分散 C = 1 + loose² J Jᵀ で白色化すると、形の違いを消去した最小二乗になる。"""
    R = axes(q)[:2] * ((1,), (-1,))
    G = G or twins(L)
    J = np.zeros((len(L), 2, 3))
    lo = lambda g: loose.get(L[g[0][0]][0].split("_")[0], loose.get("", 0.0)) if isinstance(loose, dict) else loose
    for i, (j, *_) in enumerate(L):
        J[i] = q[3] * w[i] / 3 * R @ M[j][:3, :3] * (scale(rig, j.split("_")[0], dim) * ((-1, 1, 1) if j.endswith("_R") else (1, 1, 1)))
    out = r.copy()
    D = {}
    for n in {len(g[0]) for g in G}:
        g_ = [g for g in G if len(g[0]) == n]
        I = np.array([g[0] for g in g_])
        A = J[I] * np.array([[(0.0 if g[2] else a, 1, 1) for a in g[1]] for g in g_])[:, :, None, :]
        A = A.reshape(len(g_), 2 * n, 3)
        y = r[I].reshape(len(g_), 2 * n, 1)
        k = np.array([lo(g) for g in g_])[:, None, None] ** 2
        C = np.eye(2 * n) + k * A @ A.transpose(0, 2, 1)
        out[I] = np.linalg.solve(np.linalg.cholesky(C), y).reshape(len(g_), n, 2)
        d = (-k * (A.transpose(0, 2, 1) @ np.linalg.solve(C, y)))[:, :, 0]
        for g, v in zip(g_, d): D[tuple(g[0])] = v
    return out, D


def solve(proj, only=()):
    rig = load(proj)
    L = rig.landmarks()
    size = rig.IMAGE[1]
    if len(L) < 6:
        sys.exit(f"対応点が {len(L)} 個しかありません。{proj}/rig.py の landmarks() に、部品の点と原画の px を書いてください(px は flow.py look で読む)")
    Q = np.array([l[3] for l in L], float)
    w = np.array([l[4] for l in L])
    init = np.array([f[3] for f in rig.FREE], float)
    sig = np.array([f[4] for f in rig.FREE], float)
    CI = rig.circles() if hasattr(rig, "circles") else []
    ext = np.array([c[4] for c in CI], float).reshape(-1, 4)
    E = np.c_[(ext[:, 0] + ext[:, 1]) / 2, (ext[:, 2] + ext[:, 3]) / 2, (ext[:, 1] - ext[:, 0]) / 2, (ext[:, 3] - ext[:, 2]) / 2]
    cw = np.array([c[5] for c in CI])
    nc = len(CI)
    r0 = E[:, 3] / getattr(rig, "CAM0", (0, 0, 0, 275))[3]
    def circ(q, dim, M, rad):
        C_ = [(c[0], c[1], c[2](dim) if callable(c[2]) else c[2]) for c in CI]
        A = np.array([M[c[0]][:3, :3] @ (c[3] * np.array((-1, 1, 1) if c[0].endswith("_R") else (1, 1, 1))) for c in CI])
        return ellipses(q, points(rig, C_, dim, M), A, rad, size)
    feet = sorted({f[1] for f in rig.FREE if f[0] == "foot"})
    C0 = np.array(getattr(rig, "CAM0", (38, 6, -2, 275, 0, 0, .02)), float)
    CS = np.array((20, 10, 4, C0[3] * 40 / 275, 2, 2, .02))
    loose = getattr(rig, "LOOSE", 0)
    G = twins(L)
    def read(v):
        """解く変数 → 変数(円の半径を除く), 円の半径 px, カメラ, 寸法, 姿勢, 足, 関節の世界行列。"""
        v, rad = v[:len(v) - nc], r0 * np.exp(v[len(v) - nc:])
        dim, pose, foot = unpack(rig, v[7:] * sig + init)
        return v, rad, v[:7] * CS + C0, dim, pose, foot, world(rig.joints(dim), pose, foot)
    def res(v):
        v, rad, q, dim, _, _, M = read(v)
        e = (project(q, points(rig, L, dim, M), size) - Q) * w[:, None] / 3
        if loose: e = shape(rig, L, q, dim, M, e, w, loose, G)[0]
        if nc:
            e = np.r_[e, ((circ(q, dim, M, rad) - E) * cw[:, None] / 3).reshape(-1, 2)]
        return np.r_[2 * np.sign(e.ravel()) * (np.sqrt(1 + (e.ravel() / 2) ** 2) - 1) ** .5 * 2 ** .5, v[7:] * .7, v[2] * .3, v[6] * .7,
            [(q[i] - m) / s for i, (m, s) in getattr(rig, "CAM_PRIOR", {}).items()],
            [(M[f][2, 3] - rig.ANKLE_H * scale(rig, "ankle", dim)[2]) / getattr(rig, "FOOT_TOL", .004) for f in feet]]
    best = None
    ref = np.zeros(7 + len(init) + nc)
    free = np.ones(len(ref), bool)
    if only:  # 一部だけ解き直す: 前回の答えを出発点にして、書かれた名前(関節は左右まとめて hip、片方だけなら hip_L)以外を固定する
        F = rig.FIT
        M_ = world(rig.joints(dict(rig.BASE) | F["dim"]), F["pose"])
        old = [F["dim"].get(n, v) if k == "dim" else (list(F["pose"].get(n, ())) + [0] * 6)[i] if i > 2
            else Rot.from_matrix(M_[n][:3, :3]).as_euler("xyz", degrees=True)[i] if k == "foot" else F["pose"].get(n, {i: v})[i]
            for k, n, i, v, _ in rig.FREE]
        ref[:7] = (np.array(F["camera"]) - C0) / CS
        ref[7:7 + len(init)] = (np.array(old) - init) / sig
        free[:7] = False
        free[7:7 + len(init)] = [f[1] in only or (f[0] != "dim" and f[1].split("_")[0] in only) for f in rig.FREE]
    def full(u):
        v = ref.copy()
        v[free] = u
        return v
    for az in ((-8, 7) if not only else (0,)):  # 方位の初期値を 2 通り試し、よく合う方を採る
        v0 = ref.copy()
        v0[0] += az / 20
        lo = np.full(len(v0), -np.inf)
        lo[6] = -.9999
        # 1/距離 >= 0 = 実在するカメラだけ
        r = least_squares(lambda u: res(full(u)), v0[free], bounds=(lo[free], np.inf), method="trf", x_scale=1.0, max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    best.x = full(best.x)
    v, rad, q, dim, pose, foot, M = read(best.x)
    P = project(q, points(rig, L, dim, M), size)
    e = np.linalg.norm(P - Q, axis=1)
    SH = {}
    if loose:  # 形の違いを足した点で測り直す
        D = shape(rig, L, q, dim, M, (P - Q) * w[:, None] / 3, w, loose, G)[1]
        L2 = list(L)
        for ix, sg, mid in G:
            d = D[tuple(ix)] * ((0, 1, 1) if mid else (1, 1, 1))
            for i, a in zip(ix, sg):
                L2[i] = (L[i][0], L[i][1], np.asarray(L[i][2], float) + d * (a, 1, 1), *L[i][3:])
            i = ix[int(np.argmax(sg))]
            SH[f"{L[i][0].split('_')[0]}.{L[i][1]}"] = [round(float(x), 4) for x in L2[i][2]]
        P = project(q, points(rig, L2, dim, M), size)
        e0, e = e, np.linalg.norm(P - Q, axis=1)
        print(f"形の違いを許す幅 {(max(loose.values()) if isinstance(loose, dict) else loose) * 1000:.0f}mm: 四面図どおりなら RMS {np.sqrt((e0 ** 2).mean()):.1f}px → 形の違いを除くと {np.sqrt((e ** 2).mean()):.1f}px")
    if nc:
        K_ = circ(q, dim, M, rad)
        print("円盤 " + "  ".join(f"{c[0]}.{c[1]} ずれ({k[0] - g[0]:.0f},{k[1] - g[1]:.0f}) 半幅 {g[2]:.0f}→{k[2]:.0f} 半高 {g[3]:.0f}→{k[3]:.0f} 半径 {r:.3f}m"
                for c, k, g, r in zip(CI, K_, E, rad)))
    # 足首は「世界での向き」から親に対する角度へ直す
    par = {n: p for n, p, _ in rig.joints(dim)}
    for f in foot:
        pose[f] = Rot.from_matrix(M[par[f]][:3, :3].T @ M[f][:3, :3]).as_euler("xyz", degrees=True).tolist() + list(pose[f][3:])
    print(f"カメラ 方位 {q[0]:.1f}° 仰角 {q[1]:.1f}° ロール {q[2]:.1f}° 縮尺 {q[3]:.1f}px/m 距離 {1 / max(q[6], 1e-6):.0f}m")
    print("全体 RMS %.1fpx (%.0fmm)  中央値 %.1fpx" % (np.sqrt((e ** 2).mean()), np.sqrt((e ** 2).mean()) / q[3] * 1000, np.median(e)))
    by = {}
    for (j, n, *_), d in zip(L, e):
        by.setdefault(j, []).append((d, n))
    for j, r in by.items():
        print(f"  {j:11} RMS {np.sqrt(np.mean([d * d for d, _ in r])):5.1f}px  最大 {max(r)[0]:.1f}px ({max(r)[1]})")
    print("  ずれの大きい点(原画の px から、解けた位置への向き): " + "  ".join(f"{L[i][0]}.{L[i][1]} {e[i]:.0f}({P[i][0] - Q[i][0]:+.0f},{P[i][1] - Q[i][1]:+.0f})"
            for i in np.argsort(-e)[:8]))
    print("体格", {k: round(float(v), 3) for k, v in dim.items()})
    print("姿勢", {k: [round(float(a), 1 if i < 3 else 3) for i, a in enumerate(v)] for k, v in pose.items()})
    save(pathlib.Path(proj) / "fit.json", dict(camera=q.tolist(), size=size,
            dim={f[1]: float(dim[f[1]]) for f in rig.FREE if f[0] == "dim"},
            pose={k: [float(a) for a in v] for k, v in pose.items()}, rms_px=float(np.sqrt((e ** 2).mean())),
            **(dict(shape=SH) if SH else {})))
    from PIL import Image, ImageDraw
    im = Image.open(rig.IMAGE[0]).convert("RGB")
    d = ImageDraw.Draw(im)
    for a, b in zip(Q, P):
        d.ellipse((*(a - 5), *(a + 5)), outline=(255, 0, 0), width=2)
        d.line((*a, *b), fill=(0, 90, 255), width=2)
        d.ellipse((*(b - 2), *(b + 2)), fill=(0, 90, 255))
    o = pathlib.Path(proj) / "out"
    o.mkdir(exist_ok=True)
    im.save(o / "fit.jpg", quality=92)
    return q, dim, pose


if __name__ == "__main__":
    rig = load(sys.argv[1])
    lock = getattr(rig, "FIT_LOCKED", "")
    if lock and not sys.argv[2:]:  # 部位ごとに合わせ終えた機体では、全体の解き直しが仕上げた姿勢を壊すので止める
        print(f"全体の解き直しはしません({lock})。一部だけ解くときは、関節や寸法の名前を書いてください")
        print(f"全体 RMS {rig.FIT['rms_px']:.1f}px(前回の答えのまま)")
        sys.exit()
    solve(sys.argv[1], sys.argv[2:])
