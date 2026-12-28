"""silfit.py — 写真に写っている姿勢を、読み取った点と、機体の輪郭の線から解く。写真ごとのカメラの小さな誤差も一緒に直す。
  python tools/silfit.py projects/<名>            measure/pose.json(写真の全部に合う姿勢)と、measure/photos.json の "posed"(そのときのカメラ)を書く。
                                                  rig.py に PHOTO_ART = "写真の名" とあれば(原画がその写真そのもの)、続けてその 1 枚だけに合わせ、fit.json(原画の姿勢とカメラ)も書く
  python tools/silfit.py projects/<名> --seed 3   確かめ用。出発点を十数度ずらして解き、いまの答えとの差を出す(書かない)
いつも rig.REST(基準の立ち姿)から始める。前の答えは読まないので、何度実行しても同じ答えになる。部品がまだ無ければ、点だけで解く。
入力: measure/points.py(点の px。photos.py と同じ。姿勢でだけ使う点は EXTRA、姿勢でだけ使う重さは WEIGHT_POSE)、measure/photos.json(photos.py が解いたカメラ)、refs/photos/<写真>.png と <写真>_mask.png(切り抜き)、
  rig.py の PHOTO_MARKS = {点の名: (関節, 関節の座標 m)}、PHOTO_FREE = [(関節, 成分, 立ち姿からのばらつきの目安 °)]、FEET(床に着く関節)。
  PLANT = True なら、足を床に平らに置く(ひざは足首の高さから、足首の傾きは水平から決まる。足首は向きだけを解く)。書かなければ、足首の高さを ANKLE_H に近づける。
やり方: 全部の関節とカメラを 1 度に、ずれの 2 乗の和がいちばん小さくなるように動かす(最小二乗)。
  1) 点だけで解く。  2) 模型の輪郭の線を 12px おきに取り、切り抜きの輪郭までの距離(OpenCV の距離変換)を足して解き直す。どの輪郭がどの部品の縁かは、動かすたびに取り直す。
  輪郭の面積(はみ出し + 不足)で合わせる方法は、出発点で答えが変わったのでやめた。機体の中の線(板の縁)や、点を角へ寄せ直すこと(cornerSubPix)は、試したが良くならなかった。"""
import argparse, json, os, pathlib, subprocess, sys, tempfile
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # スレッドの数で足し算の順が変わると、末尾の桁が揺れて、同じ答えにならない
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import say
import numpy as np
K = .5  # 塗る画の縮尺
STEP, NEAR = 12.0, 80.0  # 輪郭の点の間隔 px, 相手の輪郭を探す広さ px
SP, SS = 6.0, 6.0  # 点と輪郭の、ずれの目安 px
CAM = np.array((1, 1, .6, 4, .02, .02, .006)) * .3  # カメラの 7 つの値の、直してよい量の目安
ART = .5  # 原画の 1 枚だけに合わせるとき、写真全部に合う姿勢から離れてよい量(PHOTO_FREE の目安に掛ける)


def dump(proj, out):
    """(Blender の中)関節ごとの三角形を、関節の座標で書き出す。"""
    from flex import gather
    sys.path.insert(0, str(proj))
    import rig
    G = {}
    for j, L in gather(proj, [j for j, *_ in rig.joints() if j != "root"]).items():
        T = [L_.X[[f[0], f[i], f[i + 1]]] for L_ in L for f in L_.F for i in range(1, len(f) - 1)]
        if T: G[j] = np.round(np.array(T), 7).astype(np.float32)
    np.savez(out, **G)


def thin(T, g=.008):
    """三角形の頂点を g m の升目に寄せて、数を減らす。→ 頂点, 面"""
    X = T.reshape(-1, 3)
    _, i = np.unique(np.round(X / g).astype(np.int64), axis=0, return_inverse=True)
    i = i.ravel()
    V, F = np.stack([np.bincount(i, X[:, k]) / np.bincount(i) for k in range(3)], 1), i.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V.astype(np.float32), F[np.unique(np.sort(F, 1), axis=0, return_index=True)[1]]


def dense(V, F, g=.012):
    """頂点と、辺の途中の点(g m おき)。輪郭がどの部品のどこかを探すときの候補。"""
    E = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [0, 2]]], 1), axis=0)
    a, b = V[E[:, 0]], V[E[:, 1]]
    n = np.ceil(np.linalg.norm(b - a, axis=1) / g)
    P = np.concatenate([V] + [a[n > k] + (b - a)[n > k] * (k / n[n > k])[:, None] for k in range(1, int(n.max(initial=1)))])
    return P[np.unique(np.round(P / g).astype(np.int64), axis=0, return_index=True)[1]].astype(np.float32)


def outline(a, k, size):
    """2 値の画の輪郭の点(写真の px、STEP おき)。画の端で切れた所は除く。"""
    import cv2
    L = []
    for q in cv2.findContours(a, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        q = q[:, 0]
        if len(q) < 60 * k: continue
        q = q[np.linspace(0, len(q), max(int(len(q) * 1.1 / k / STEP), 1), endpoint=False).astype(int)]
        L.append(q[(q.min(1) > 2) & (q.max(1) < size * k - 3)])
    return np.concatenate(L) / k if L else np.zeros((0, 2))


class Mask:
    """切り抜き。at(px) = 輪郭までの距離 px(外が正)、P と N = 輪郭の点と外向き。"""
    def __init__(s, a):
        import cv2
        a = a.astype(np.uint8)
        s.a, d = a > 0, cv2.distanceTransform(1 - a, cv2.DIST_L2, 5) - cv2.distanceTransform(a, cv2.DIST_L2, 5)
        s.d = cv2.GaussianBlur(d, (0, 0), 1.5)
        s.P = outline(a, 1.0, len(a))
        u = np.round(s.P).astype(int)
        s.N = np.stack([cv2.Sobel(s.d, cv2.CV_32F, *k, scale=1 / 8)[u[:, 1], u[:, 0]] for k in ((1, 0), (0, 1))], 1)
        s.N /= np.maximum(np.linalg.norm(s.N, axis=1, keepdims=True), 1e-6)

    def at(s, u):
        import cv2
        return cv2.remap(s.d, u.astype(np.float32).reshape(1, -1, 2), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


class Pose:
    """rig = 骨格の表, obs = [(点の名, 関節, 関節の座標, 写真, px, 重さ)], cam = {写真: カメラ}, masks = {写真: Mask}, parts = {関節: 三角形(n, 3, 3)}(空なら点だけで解く)"""
    def __init__(s, rig, obs, cam, size, masks=None, parts=None):
        s.rig, s.obs, s.cam0, s.size, s.masks = rig, obs, {c: np.array(q, float) for c, q in cam.items()}, size, masks or {}
        s.J, s.link, s.plant = rig.joints(), getattr(rig, "LINK", {}), getattr(rig, "PLANT", False)
        s.see = {c: ([o[1] for o in L], np.array([np.r_[o[2], 1.0] for o in L]), np.array([o[4] for o in L]))
            for c in s.cam0 for L in [[o for o in obs if o[3] == c]]}
        s.up, s.off = {n: p for n, p, _ in s.J}, {n: o for n, _, o in s.J}
        s.mesh = {j: thin(T) for j, T in (parts or {}).items()} if masks else {}
        s.edge = {j: dense(*m) for j, m in s.mesh.items()}
        fixed = {s.up[f] for f in rig.FEET} if s.plant else ()  # 足を床に置くと決まる角度は、解かない
        s.free = [(j, i, a) for j, i, a in rig.PHOTO_FREE if j not in fixed and not (s.plant and j in rig.FEET and i != 2)]
        own = [*dict.fromkeys(j for j, *_ in rig.PHOTO_FREE)]
        # 解かない関節(開いたふたなど)は、rig.PHOTO に書いた角度のまま
        s.base = {j: tuple(a) for j, a in rig.PHOTO.items() if j not in own and j not in s.link} | {j: tuple(rig.REST.get(j, (0, 0, 0)))
            for j in own}

    def world(s, p):
        from angle import bend, world
        return world(s.J, p | {n: (bend(p.get(a, (0, 0, 0))) * k, 0, 0) for n, (a, k) in s.link.items()})

    def _chain(s, p, j):
        from angle import local
        M = np.eye(4)
        while j:
            M = local(s.off[j], p.get(j, (0, 0, 0))) @ M
            j = s.up[j]
        return M

    def land(s, p):
        """足を床に平らに置く。"""
        from angle import ang, eul
        for f in s.rig.FEET:
            k = s.up[f]
            for _ in range(8):
                h = s._chain(p, f)[2, 3] - s.rig.ANKLE_H
                if abs(h) < 1e-6: break
                a = p[k][0]
                p[k][0] = a + .5
                p[k][0] = a - float(np.clip(h * .5 / (s._chain(p, f)[2, 3] - s.rig.ANKLE_H - h), -8, 8))
            R = s._chain(p, k)[:3, :3]
            y = (R @ eul((0, 0, p[f][2]))[:, 1]) * (1, 1, 0)
            y /= np.linalg.norm(y)
            p[f][:3] = ang(R.T @ np.c_[np.cross(y, (0, 0, 1)), y, (0, 0, 1)])
        return p

    def pose(s, x):
        p = {j: list(a) for j, a in s.ref.items()}
        for (j, i, _), a in zip(s.free, x * s.sd):
            if i >= len(p[j]): p[j] += [0] * (6 - len(p[j]))  # 4 つ目からは、位置のずれ m
            p[j][i] += float(a)
        return s.land(p) if s.plant else p

    def cams(s, x): return {c: s.q[c] + x[7 * k:7 * k + 7] * CAM for k, c in enumerate(s.C)}

    def split(s, x):
        """変数 → 姿勢, 関節の行列, カメラ。"""
        p = s.pose(x[:len(s.free)])
        return p, s.world(p), s.cams(x[len(s.free):])

    def miss(s, W, Q, C=None):
        """点のずれ px(写真ごとに、obs の順)。"""
        from fit import project
        L = []
        for c in C or s.C:
            N, X, uv = s.see[c]
            L.append(project(Q[c], np.einsum("nij,nj->ni", np.stack([W[j][:3] for j in N]), X), s.size) - uv)
        return np.concatenate(L)

    def points(s, W, Q):
        e = s.miss(W, Q) * s.w / SP
        r = np.linalg.norm(e, axis=1, keepdims=True)
        e = e * np.sqrt(2 * (np.sqrt(1 + r ** 2) - 1)) / np.maximum(r, 1e-9)  # 読み違いに引きずられない
        foot = [] if s.plant else [(W[f][2, 3] - s.rig.ANKLE_H) / .02 for f in s.rig.FEET]
        return np.r_[e.ravel(), foot]

    def fill(s, j, W, q):
        import cv2
        from fit import project
        V, F = s.mesh[j]
        t = (project(q, V @ W[:3, :3].T + W[:3, 3], s.size) * K)[F]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        o = np.zeros((int(s.size * K),) * 2, np.uint8)
        for v in np.round(t[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > .1] * 16).astype(np.int32):
            cv2.fillConvexPoly(o, v, 1, 8, 4)
        return o

    def match(s, W, Q):
        """いまの姿勢の輪郭の点が、どの部品のどこか。写真の輪郭の点ごとの、いちばん近い相手も。→ {写真: (関節の番号, 関節の座標, 端数 px, 相手の番号, 相手が近いか)}"""
        import cv2
        from fit import project
        from scipy.spatial import cKDTree
        k, O = np.ones((7, 7), np.uint8), {}
        for c in s.C:
            I = {j: s.fill(j, W[j], Q[c]) for j in s.mesh}
            U = np.maximum.reduce(list(I.values()))
            r, inner, own, X, px = outline(U, K, s.size), cv2.erode(U, k), [], [], []
            for i, j in enumerate(s.mesh):  # 全体の縁であり、その部品自身の縁でもある所の点だけを候補にする
                u = project(Q[c], s.edge[j] @ W[j][:3, :3].T + W[j][:3, 3], s.size)
                t = np.clip(np.round(u * K).astype(int), 0, len(U) - 1)
                h = (inner[t[:, 1], t[:, 0]] == 0) & (cv2.erode(I[j], k)[t[:, 1], t[:, 0]] == 0)
                own.append(np.full(h.sum(), i))
                X.append(s.edge[j][h])
                px.append(u[h])
            own, X, px = map(np.concatenate, (own, X, px))
            d, i = cKDTree(px).query(r)
            i, r = i[d < 9], r[d < 9]
            d, n = cKDTree(r).query(s.masks[c].P)
            O[c] = own[i], X[i], r - px[i], n, d < NEAR
        return O

    def resid(s, x, O=None):
        """2 乗の和を小さくする値の列。O = match の答え(無ければ点だけ)。"""
        from fit import project
        _, W, Q = s.split(x)
        L, e = [s.points(W, Q)], []
        for c, (own, X, rest, n, ok) in (O or {}).items():
            R, m = np.stack([W[j] for j in s.mesh])[own], s.masks[c]
            u = project(Q[c], np.einsum("nij,nj->ni", R[:, :3, :3], X) + R[:, :3, 3], s.size) + rest
            e += [m.at(u), ((u[n] - m.P) * m.N).sum(1) * ok]  # 模型 → 写真, 写真 → 模型
        if e:
            e = np.concatenate(e) / SS
            L.append(np.sign(e) * np.sqrt(np.log1p((e / 2) ** 2)) * 2 * np.sqrt(STEP / 120))  # 大きく離れた所(形の違い)は効かせない
        return np.concatenate([*L, x])

    def solve(s, C, ref=None, q=None, k=1.0, x=None):
        """写真 C に合わせる。ref = 目安の姿勢, q = 目安のカメラ, k = 目安の幅の倍率, x = 出発点のずれ(幅を 1 とする)。→ 姿勢, カメラ"""
        from scipy.optimize import least_squares
        s.C, s.ref, s.q = list(C), {j: tuple(a) for j, a in (ref or s.base).items() if j not in s.link}, q or s.cam0
        s.sd = np.array([a * k for *_, a in s.free])
        s.w = np.array([o[5] for c in s.C for o in s.obs if o[3] == c])[:, None]
        n = len(s.free) + 7 * len(s.C)
        x = least_squares(s.resid, np.zeros(n) if x is None else np.r_[x, np.zeros(n - len(x))], diff_step=1e-3).x
        if s.mesh: x = s.rim(x)
        return s.split(x)[::2]

    def rim(s, x):
        near = lambda x: s.match(*s.split(x)[1:])

        def step(x, O, r):
            """対応を決めたままで、いちばんよく下がる向き。lam が大きいほど小さく動く。"""
            J = np.stack([(s.resid(x + e, O) - r) / .02 for e in np.eye(len(x)) * .02], 1)
            A = J.T @ J
            return lambda lam: np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), -J.T @ r)
        O, lam = near(x), 1e-2
        r = s.resid(x, O)
        for _ in range(40):
            go = step(x, O, r)
            for _ in range(6):
                y = x + np.clip(go(lam), -1, 1)
                Oy = near(y)
                ry = s.resid(y, Oy)
                if ry @ ry < r @ r: break
                lam = max(lam * 6, 1e-3)
            else: break
            gain, x, O, r, lam = r @ r - ry @ ry, y, Oy, ry, max(lam / 5, 1e-5)
            if gain < .01: break
        # 相手を取り直すたびに値が少し跳ねるので、最後は値の上下を見ずに進め、終わりの 6 回の平均を取る
        L = []
        for i in range(14):
            O = near(x)
            x = x + np.clip(step(x, O, s.resid(x, O))(1e-3), -.5, .5) * (.7 if i < 8 else .5)
            L.append(x)
        return np.mean(L[-6:], 0)

    def report(s, name, p, Q):
        """写真ごとの、輪郭の重なりと点のずれ。→ 点のずれの RMS"""
        W, d = s.world(p), []
        for c, q in Q.items():
            e, N = s.miss(W, Q, [c]), [o[0] for o in s.obs if o[3] == c]
            d.append(np.linalg.norm(e, axis=1))
            t = ""
            if s.mesh:
                import cv2
                a = cv2.resize(s.masks[c].a.astype(np.uint8) * 255, (int(s.size * K),) * 2, interpolation=cv2.INTER_AREA) > 127
                b = np.maximum.reduce([s.fill(j, W[j], q) for j in s.mesh]) > 0
                t = f"輪郭の重なり IoU {(a & b).sum() / (a | b).sum():.4f}  "
            print(f"{name} {c}: {t}点のずれ RMS {np.sqrt((d[-1] ** 2).mean()):.1f}px 中央値 {np.median(d[-1]):.1f}px  大きい点 "
                + " ".join(f"{N[i]}({e[i][0]:+.0f},{e[i][1]:+.0f})" for i in np.argsort(-d[-1])[:8]), flush=True)
        far = {f: round(float(W[f][2, 3] - s.rig.ANKLE_H) * 1000) for f in s.rig.FEET}
        if max(map(abs, far.values())) > (2 if s.plant else 20):
            print(f"  足首の高さが ANKLE_H と違う mm(床に届かない・沈む): {far}")
        return float(np.sqrt((np.concatenate(d) ** 2).mean()))


def load(proj):
    """機体のフォルダから Pose を作る。"""
    import cv2
    import fit
    from match import photo_mask
    from photos import Photos, head, read
    rig, m, V = fit.load(proj), read(proj), Photos(proj)
    P, w = {**m.P, **getattr(m, "EXTRA", {})}, {**getattr(m, "WEIGHT", {}), **getattr(m, "WEIGHT_POSE", {})}
    obs = [(n, j, np.array(x, float), c, np.array(uv, float), head(n, w) or 1.0) for n, (j, x) in rig.PHOTO_MARKS.items()
        for c, uv in P.get(n, {}).items() if c in V.cam]
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "silfit.py"), str(proj), "--dump", t + "/g.npz"], capture_output=True,
            encoding="utf8", errors="replace")
        if not pathlib.Path(t, "g.npz").exists(): sys.exit((r.stdout + r.stderr)[-3000:])
        with np.load(t + "/g.npz") as z: G = {k: z[k] for k in z.files}
    if not G: print("部品がまだ無いので、点だけで解く")
    return Pose(rig, obs, V.cam, V.size, {c: Mask(photo_mask(proj, rig, c)) for c in V.cam} if G else {}, G)


def main(proj, seed=None):
    import fit
    if not hasattr(fit.load(proj), "PHOTO_FREE"):
        print("写真の姿勢は、rig.py に PHOTO_FREE と PHOTO_MARKS を書くと解ける(骨格ができてから)")
        return
    s = load(proj)
    keep = lambda p: {j: [round(float(a), 3) + 0.0 for a in v] for j, v in p.items()}
    x = None if seed is None else np.random.default_rng(seed).normal(0, .7, len(s.free))
    p, Q = s.solve(s.cam0, x=x)
    if seed is not None:
        s.report("写真の姿勢", p, Q)
        A, B = s.world(p), s.world({j: v for j, v in s.rig.PHOTO.items() if j not in s.link})
        a = max((max(abs(u - v) for u, v in zip(p[j], s.rig.PHOTO[j])), j) for j in p)
        b = max((float(np.linalg.norm(A[j][:3, 3] - B[j][:3, 3])) * 1000, j) for j in A)
        print(f"出発点をずらした答えとの差: 角度 最大 {a[0]:.2f}°({a[1]})  関節の位置 最大 {b[0]:.1f}mm({b[1]})")
        return
    s.report("写真の姿勢", p, Q)
    f = proj / "measure" / "photos.json"
    J = json.loads(f.read_text(encoding="utf8"))
    f.write_text(json.dumps(J | dict(posed={c: [round(float(v), 6) for v in q] for c, q in Q.items()}), indent=1), encoding="utf8",
        newline="\n")
    own = {j for j, *_ in s.rig.PHOTO_FREE}  # 解いた関節だけを書く
    (proj / "measure" / "pose.json").write_text("{\n" + ",\n".join(f" {json.dumps(j)}: {v}" for j, v in keep(p).items() if j in own)
        + "\n}\n", encoding="utf8", newline="\n")
    art = getattr(s.rig, "PHOTO_ART", None)
    if not art: return
    p, Q = s.solve([art], ref=p, q=Q, k=ART)
    rms = s.report("原画の姿勢", p, Q)
    fit.save(proj / "fit.json", dict(camera=[round(float(v), 6) for v in Q[art]], size=s.size, dim={}, pose=keep(p), rms_px=round(rms, 3)))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("proj")
    a.add_argument("--seed", type=int)
    a.add_argument("--dump", help="(内部用)")
    a = a.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    D = pathlib.Path(a.proj).resolve()
    dump(D, a.dump) if a.dump else main(D, a.seed)
