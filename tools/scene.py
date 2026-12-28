"""scene.py — 機体・動き・材質の数値・カメラ・光・演出を、描画エンジンに渡すファイルに書き出す。ふだんは flow.py ue から呼ぶ。
  python tools/bl.py projects/<名>/anim.py --scene <フォルダ>
書く物(どれも、特定のエンジンに頼らない形):
  <名>.glb     機体。部品を 1 枚にまとめた骨付きのメッシュ 2 つ(body = 本体, line = 輪郭線の殻)と、骨格と、動き。glTF の標準の形式
  things.glb   弾と薬きょう。1 個 = 骨 1 本
  scene.json   カメラ(場面ごと)・太陽・材質の数値・光る強さの変化・床の目地・発射の光・煙の粒の一覧
  sky.hdr      環境の光(全方位の絵。studio.sky の式)
  puffs.exr    煙・砂ぼこり・炎の粒と、それを照らす発射の光の、コマごとの表(1 行 = 1 コマ。並びは puffs の説明)
座標は rig.py と同じ(前 -Y, 上 +Z, 左 +X, m)。glb の中だけ、glTF の決まり(上 +Y, 前 +Z)に直す。
UV: 0 = 工程座標 st, 1 = (角までの距離 m, 部品の番号), 2 と 3 = 部品の座標 x, y と z(塗装のむらや傷を、Blender と同じ場所に出すため)"""
import hashlib, json, pathlib, re, struct
import bpy
import numpy as np
from mathutils import Vector
import studio

Y = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)), float)  # (x, y, z) → glTF の (x, z, -y)
PAD = 3  # 動きの終わりに足すコマ。描く側は、ぶれを作るために、最後のコマの少し先まで見る
TYPE = dict(float32=5126, uint32=5125, uint16=5123, uint8=5121)
plain = lambda n: re.sub(r"\.\d{3}$", "", n)


class Glb:
    """glTF(バイナリ)を、配列から直接書く。"""
    def __init__(s):
        s.b, s.J = bytearray(), dict(asset=dict(version="2.0", generator="Image2Mecha"), scene=0, scenes=[dict(nodes=[])], nodes=[],
            meshes=[], skins=[], animations=[], materials=[], accessors=[], bufferViews=[])

    def put(s, A, target=None, box=False):
        A = np.ascontiguousarray(A)
        s.b += b"\0" * (-len(s.b) % 4)
        s.J["bufferViews"].append(dict(buffer=0, byteOffset=len(s.b), byteLength=A.nbytes) | (dict(target=target) if target else {}))
        s.b += A.tobytes()
        a = dict(bufferView=len(s.J["bufferViews"]) - 1, componentType=TYPE[A.dtype.name], count=len(A),
            type={1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[A.shape[1] if A.ndim > 1 else 1])
        if A.dtype == np.uint8 and box is None: a["normalized"] = True
        if box:
            a |= dict(min=np.atleast_1d(A.min(0)).tolist(), max=np.atleast_1d(A.max(0)).tolist())
        s.J["accessors"].append(a)
        return len(s.J["accessors"]) - 1

    def material(s, name, q):
        """ほかのソフトで開いたときに見る、だいたいの色。"""
        L = [m["name"] for m in s.J["materials"]]
        if name in L: return L.index(name)
        c = studio.lin(q.get("rgb") or q.get("colors", [[20, 17, 16]])[-1])
        m = dict(name=name, pbrMetallicRoughness=dict(baseColorFactor=[*c, 1], metallicFactor=q.get("metallic", 0.0),
                roughnessFactor=q.get("rough", .5)))
        if q.get("emit"): m["emissiveFactor"] = [v * min(1, q["emit"]) for v in c]
        s.J["materials"].append(m)
        return len(L)

    def bones(s, names, parents, bind):
        """骨の節点を作る。bind = 基準の姿勢の世界行列(rig.py の座標)。返り値 = スキンの番号。"""
        k = len(s.J["nodes"])
        W = [np.block([[Y @ m[:3, :3], (Y @ m[:3, 3])[:, None]], [np.zeros((1, 3)), 1]]) for m in bind]
        for i, (n, p) in enumerate(zip(names, parents)):
            t, q, _ = trs((np.linalg.inv(W[p]) @ W[i] if p >= 0 else W[i])[None])
            s.J["nodes"].append(dict(name=n, translation=t[0].tolist(),
                    rotation=q[0].tolist()) | ({"children": [k + j for j, r in enumerate(parents) if r == i]} if i in parents else {}))
        s.J["scenes"][0]["nodes"] += [k + i for i, p in enumerate(parents) if p < 0]
        s.J["skins"].append(dict(name="skin", joints=[k + i for i in range(len(names))], skeleton=k,
                inverseBindMatrices=s.put(np.stack([np.linalg.inv(m).T.ravel() for m in W]).astype(np.float32))))
        return len(s.J["skins"]) - 1

    def mesh(s, name, skin, parts, mats):
        """parts = {材質: dict(P, N, bone, tri, uv)}。材質ごとに 1 つの面の組にする。"""
        pr = []
        for m, q in parts.items():
            n = len(q["P"])
            N = q["N"] @ Y.T
            a = np.cross(N, np.eye(3)[np.abs(N).argmin(1)])
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            at = dict(POSITION=s.put((q["P"] @ Y.T).astype(np.float32), 34962, True), NORMAL=s.put(N.astype(np.float32), 34962),
                TANGENT=s.put(np.c_[a, np.ones(n)].astype(np.float32), 34962),
                JOINTS_0=s.put(np.c_[q["bone"], np.zeros((n, 3), int)].astype(np.uint8 if q["bone"].max() < 256 else np.uint16), 34962),
                WEIGHTS_0=s.put(np.tile(np.array([[255, 0, 0, 0]], np.uint8), (n, 1)), 34962, None))
            pr.append(dict(attributes=at | {f"TEXCOORD_{i}": s.put(u.astype(np.float32), 34962) for i, u in enumerate(q.get("uv", []))},
                    indices=s.put(q["tri"].ravel().astype(np.uint32), 34963), material=s.material(m, mats.get(m, {}))))
        s.J["meshes"].append(dict(name=name, primitives=pr))
        s.J["nodes"].append(dict(name=name, mesh=len(s.J["meshes"]) - 1, skin=skin))
        s.J["scenes"][0]["nodes"].append(len(s.J["nodes"]) - 1)

    def move(s, name, skin, parents, W, fps, size=None):
        """動き。W = [コマ, 骨, 4, 4] の世界行列(rig.py の座標)。0 秒 = 0 コマ目で、1 コマ目と同じ姿勢。終わりにも、最後と同じ姿勢を PAD コマ足す。size = [コマ, 骨, 3] の倍率(0 = そのコマには無い)。コマとコマの真ん中で、.2 コマのうちに次の値へ切り替わる(glTF の STEP は、ソフトによって切り替わる時刻が違うので、キーを 2 つずつ置く)。"""
        pad = lambda A: np.concatenate([A[:1], A, *[A[-1:]] * PAD])
        W = pad(W)
        k = np.arange(len(W))
        clock = lambda v: s.put((v / fps).astype(np.float32), box=True)
        t = clock(k)
        A = dict(name=name, samplers=[], channels=[])
        G = np.zeros((4, 4))
        G[:3, :3], G[3, 3] = Y, 1
        if size is not None:
            size, half = np.repeat(pad(size), 2, 0), clock(np.clip(np.repeat(k, 2) + np.tile((-.4, .4), len(k)), 0, k[-1]))
        for i, (j, p) in enumerate(zip(s.J["skins"][skin]["joints"], parents)):
            T, Q, S = trs(np.linalg.inv(W[:, p]) @ W[:, i] if p >= 0 else G @ W[:, i])
            for path, v in (("translation", T), ("rotation", Q), *([("scale", size[:, i])] if size is not None else [])):
                A["samplers"].append(dict(input=half if path == "scale" else t, output=s.put(v.astype(np.float32)), interpolation="LINEAR"))
                A["channels"].append(dict(sampler=len(A["samplers"]) - 1, target=dict(node=j, path=path)))
        s.J["animations"].append(A)

    def save(s, f):
        s.b += b"\0" * (-len(s.b) % 4)
        J = {k: v for k, v in s.J.items() if v != []} | dict(buffers=[dict(byteLength=len(s.b))])
        j = json.dumps(J, ensure_ascii=False).encode("utf8")
        j += b" " * (-len(j) % 4)
        f.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(s.b)) + struct.pack("<I4s", len(j),
                b"JSON") + j + struct.pack("<I4s", len(s.b), b"BIN\0") + s.b)


def sha(*b):
    return hashlib.sha1(b"".join(v if isinstance(v, (bytes, bytearray)) else json.dumps(v).encode() for v in b)).hexdigest()


def bag(parts):
    """形の指紋。頂点や面の並び順が違っても、同じ形なら同じ値になる(Blender の抜き型は、同じ形でも、並び順が毎回変わる)。1 点・1 面ごとの指紋を足し合わせる。法線は、計算の順番で末尾の桁が揺れるので入れない(なめらかさの設定を変えると頂点の数が変わるので、それで分かる)。"""
    out = {}
    k = np.uint64(0x9E3779B97F4A7C15)
    mix = lambda h: (h ^ (h >> np.uint64(29))) * k
    for m, q in parts.items():
        h = np.zeros(len(q["P"]), np.uint64)
        for c in np.c_[np.rint(q["P"] * 1e5), q["bone"], *(np.rint(u * 1e4) for u in q.get("uv", []))].astype(np.int64).astype(np.uint64).T:
            h = mix(h ^ c)
        out[m] = [len(h), len(q["tri"]), int(h.sum()), int(mix(h[q["tri"]].sum(1)).sum())]
    return out


def trs(M):
    """行列の列 → 位置・回転(x, y, z, w。前のコマと符号がつながる)・倍率。"""
    R = M[:, :3, :3]
    S = np.linalg.norm(R, axis=1)
    R = R / np.maximum(S, 1e-9)[:, None]
    q = np.empty((len(M), 4))
    a, b, c = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    K = np.stack([1 + a - b - c, 1 - a + b - c, 1 - a - b + c, 1 + a + b + c], 1)
    k = K.argmax(1)
    r = np.sqrt(np.maximum(K[np.arange(len(M)), k], 1e-12)) * 2
    d = lambda i, j, g: (R[:, i, j] + g * R[:, j, i]) / r  # 4 通りのうち、いちばん割り算が安定する式を選ぶ
    for v, L in enumerate((lambda: (r / 4, d(1, 0, 1), d(2, 0, 1), d(2, 1, -1)), lambda: (d(1, 0, 1), r / 4, d(2, 1, 1), d(0, 2, -1)),
            lambda: (d(2, 0, 1), d(2, 1, 1), r / 4, d(1, 0, -1)), lambda: (d(2, 1, -1), d(0, 2, -1), d(1, 0, -1), r / 4))):
        q[k == v] = np.stack(L(), 1)[k == v]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q *= np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])[:, None]
    return M[:, :3, 3], q, S


def exr(f, A):
    """浮動小数点の画像(高さ, 幅, 4)を、圧縮なしの EXR に書く。"""
    h, w, _ = A.shape
    at = lambda n, t, v: n.encode() + b"\0" + t.encode() + b"\0" + struct.pack("<i", len(v)) + v
    box = struct.pack("<4i", 0, 0, w - 1, h - 1)
    H = struct.pack("<2I", 20000630, 2) + at("channels", "chlist",
        b"".join(c + b"\0" + struct.pack("<iiii", 2, 0, 1, 1) for c in (b"A", b"B", b"G", b"R")) + b"\0") + at("compression", "compression",
        b"\0") + at("dataWindow", "box2i", box) + at("displayWindow", "box2i", box) + at("lineOrder", "lineOrder",
        b"\0") + at("pixelAspectRatio", "float", struct.pack("<f", 1)) + at("screenWindowCenter", "v2f",
        struct.pack("<2f", 0, 0)) + at("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0"
    n = w * 16
    o = len(H) + 8 * h
    B = np.ascontiguousarray(A[:, :, ::-1].transpose(0, 2, 1), "<f4")
    f.write_bytes(H + struct.pack(f"<{h}Q", *(o + i * (n + 8) for i in range(h))) + b"".join(struct.pack("<2i", i, n) + B[i].tobytes()
            for i in range(h)))


def hdr(f, A):
    """明るい所も切れない画像(高さ, 幅, 3)を、Radiance HDR に書く。"""
    m, e = np.frexp(np.maximum(A.max(2), 1e-9))
    f.write_bytes(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {A.shape[0]} +X {A.shape[1]}\n".encode() + np.c_[np.clip(A * (m * 256 / np.maximum(A.max(2),
                1e-9))[..., None], 0, 255), e[..., None] + 128].astype(np.uint8).tobytes())


def ambient(fill, w=1024):
    """環境の光(studio.sky)のまとめ。返り値 = 全方向の絵 [w/2, w, 3](横の位置 = +X から +Y へ回る角度), 全方向の平均の明るさ, 煙を見る向き(x, y, z)によって煙の受ける光がどれだけ変わるか [3, 3], 上を向いた面・下を向いた面が受ける光。
    煙の分 = 3 × 散り方の偏り .25 × 空の明るさの偏り。Blender(EEVEE)は、手前から来る光のほうを多く数えるので、符号は負になる(tools/test_scene.py が、煙の箱を描いて確かめる)"""
    h = w // 2
    el, az = np.meshgrid(np.pi / 2 - (np.arange(h) + .5) / h * np.pi, (np.arange(w) + .5) / w * 2 * np.pi, indexing="ij")
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    sky = studio.sky(d, fill)
    a = sky * np.cos(el)[..., None] * (np.pi / h) * (2 * np.pi / w)
    return sky, a.sum((0, 1)) / (4 * np.pi), -.75 * np.stack([(a * d[..., k:k + 1]).sum((0, 1))
            for k in range(3)]) / (4 * np.pi), (a * np.maximum(d[..., 2:], 0)).sum((0, 1)), (a * np.maximum(-d[..., 2:], 0)).sum((0, 1))


def lanes(L):
    """発射の光を、同じときに光る物どうしが重ならないように、少ない列に詰める。L = [光, コマ, 4] = (位置, 強さ)。返り値 = [列, コマ, 4]。光る前後の 1 コマも、位置を入れておく(コマの間を、なめらかにつなぐため)"""
    on = [np.convolve(q[:, 3] > 0, np.ones(3), "same") > 0 for q in L]
    busy, out = [], []
    for q, w in zip(L, on):
        k = next((i for i, b in enumerate(busy) if not (b & w).any()), len(busy))
        if k == len(busy):
            busy.append(np.zeros(len(w), bool))
            out.append(np.zeros((len(w), 4)))
        busy[k] |= w
        out[k][w] = q[w]
    return np.array(out).reshape(len(out), L.shape[1], 4)


def puffs(D, kind, dens, sun, flash=()):
    """煙の粒を、描く側が 1 点ずつ体積として計算できる表にする。D = [粒, コマ, 3, 4] = (位置, 濃さ)(大きさ, 溶け具合)(向き xyzw)。大きさ 0 = そのコマには無い。kind = 種類の番号, dens = 粒ごとの濃さ(1/m), sun = 太陽へ向かう向き, flash = [列, コマ, 4] = 発射の光の(位置, 強さ)。
    1 行 = 1 コマ。先頭の 1 画素 = (粒の数, 発射の光の列の数 K, 0, 0)。次の N/8 画素 = 近くの粒 8 個ずつを包む球(中心, 半径)。その後ろは 1 粒 6 画素(このコマか次のコマに有る粒): (位置, 濃さ) 次のコマの(位置, 濃さ) (大きさ, 溶け具合) 次のコマの(大きさ, 溶け具合) (向き) (太陽の光がほかの粒を通り抜けて届く割合, 次のコマの同じ値, 乱数, 種類)
    その後ろは発射の光: 1 列 2 画素 = (位置, 強さ) 次のコマの(位置, 強さ)。最後に 1 粒 ⌈K/2⌉ 画素 = 発射の光がほかの粒を通り抜けて届く割合(列 0, 次のコマの列 0, 列 1, 次のコマの列 1)
    次のコマの値も持つのは、コマとコマの間を、なめらかにつなぐため。濃さ・強さの -1 は「そのコマには無い」印で、描く側は、近いほうのコマに有れば、そのコマの値のまま見せる(なめらかにつなぐと、発射の 1 コマ前から光がにじむ)。濃さの合計でなく届く割合で持つのは、次のコマで濃い煙に埋まる光が、途中で消えてしまわないようにするため。返り値 = 表, N"""
    n, end = D.shape[:2]
    on = D[:, :, 1, 0] > 0
    N = int(-(-max(1, (on | np.c_[on[:, 1:], on[:, -1:]]).sum(0).max()) // 8) * 8)
    C = N // 8
    K = len(flash)
    H = (K + 1) // 2
    Q = 1 + C + 6 * N
    A = np.zeros((end, Q + 2 * K + H * N, 4), np.float32)
    seed = np.random.default_rng(3).random(n)
    kind, dens = np.asarray(kind), np.asarray(dens, float)
    A[:, 0, 1] = K
    ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
    r = np.hypot(*np.meshgrid(np.linspace(0, 1, 21), np.linspace(-1, 1, 81), indexing="ij"))
    body = lambda a: np.mean([ramp(1 - ramp(r, .15, .98) + g - .28 - .75 * a, 0, .34) for g in (-.24, -.1, 0, .1, .24)],
        0) * (1 - ramp(r, .80, .99))
    # 粒の真ん中からの離れ方(0〜1)と溶け具合ごとの、まっすぐ通り抜ける間の濃さ(fx.volume の式で、雑音は平均した物)
    chord = np.stack([body(a).sum(1) * 2 / 80 for a in np.linspace(0, 1, 11)])

    def shade(f, i, k, to, reach=np.inf, lead=0.0):
        """粒 i の中心から to の向きへ、lead から reach まで進む間に、ほかの粒 k を通り抜ける濃さの合計。to・reach・lead は 1 つか、粒ごと。"""
        v = D[k, f, 0, :3][None] - D[i, f, 0, :3][:, None]
        R = D[k, f, 1, 0]
        h = (v * np.broadcast_to(to, (len(i), 3))[:, None]).sum(-1)
        u = np.sqrt(np.maximum((v * v).sum(-1) - h * h, 0)) / R
        e = np.sqrt(np.maximum(1 - u * u, 1e-4)) * R
        far, h = np.broadcast_to(reach - lead, len(i))[:, None], h - np.broadcast_to(lead, len(i))[:, None]
        return (np.where((u < 1) & (i[:, None] != k), chord[np.rint(D[k, f, 1, 3] * 10).astype(int)[None],
                    np.minimum(20, np.rint(u * 20)).astype(int)], 0) * np.clip((h + e) / (2 * e), 0, 1) * np.clip((far - h + e) / (2 * e),
                0, 1) * R * D[k, f, 0, 3] * dens[k]).sum(1)
    sunny, lit = np.ones((n, end)), np.ones((n, K, end))
    for f in range(end):
        i = np.flatnonzero(on[:, f])
        k = i[dens[i] > 2]  # 影を落とすのは煙と砂ぼこりだけ(炎は薄い)
        if not len(k): continue
        sunny[i, f] = np.exp(-shade(f, i, k, sun))
        for c in range(K):
            # 煙の柱の、光の側の面が明るくなるように、中心でなく、半径の半分だけ光に寄った所で測る
            if flash[c][f].any():
                v = flash[c][f][:3] - D[i, f, 0, :3]
                w = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
                lit[i, c, f] = np.exp(-shade(f, i, k, v / w[:, None], w, np.minimum(D[i, f, 1, 0] * .5, w * .9)))
    def near(i, P):  # 近い粒が続くように並べる(いちばん長い向きで半分に切るのを、8 個になるまで続ける)
        if len(i) <= 8: return [i]
        i = i[np.argsort(P[i, np.ptp(P[i], axis=0).argmax()])]
        m = -(-len(i) // 16) * 8
        return near(i[:m], P) + near(i[m:], P)
    for f in range(end):
        m = min(f + 1, end - 1)
        i = np.flatnonzero(on[:, f] | on[:, m])
        A[f, 0, 0] = len(i)
        for c in range(K):
            A[f, Q + 2 * c], A[f, Q + 2 * c + 1] = flash[c][f], flash[c][m]
            A[f, Q + 2 * c, 3] -= flash[c][f][3] <= 0 < flash[c][m][3]
        if not len(i): continue
        g = near(np.arange(len(i)), D[i, np.where(on[i, f], f, m), 0, :3])
        i = i[np.concatenate(g)]
        u, w = on[i, f], on[i, m]
        p, q, b = D[i, f].copy(), D[i, m].copy(), D[i, max(f - 1, 0)]
        k = 0
        p[~u] = q[~u]
        p[~u, 0, 3] = -1
        q[~w] = p[~w]
        q[~w, 0, :3] += (p[:, 0, :3] - b[:, 0, :3])[~w] * on[i, max(f - 1, 0)][~w, None]
        q[~w, 0, 3] = -1
        # これから現れる粒は、現れた所で待つ。消える粒は、同じ速さで進む
        both = lambda V: np.stack([np.where(u, V[i, f], V[i, m]), np.where(w, V[i, m], V[i, f])], 1)
        A[f, 1 + C:1 + C + 6 * len(i)] = np.stack([p[:, 0], q[:, 0], p[:, 1], q[:, 1], p[:, 2], np.c_[both(sunny), seed[i], kind[i]]],
            1).reshape(-1, 4)
        for c in range(K):
            A[f, Q + 2 * K + c // 2:Q + 2 * K + H * len(i):H, c % 2 * 2:c % 2 * 2 + 2] = both(lit[:, c])
        for c, j in enumerate(g):
            x = np.concatenate([p[k:k + len(j), 0, :3], q[k:k + len(j), 0, :3]])
            r_ = np.concatenate([p[k:k + len(j), 1, :3].max(1), q[k:k + len(j), 1, :3].max(1)])
            o = (x.min(0) + x.max(0)) / 2
            A[f, 1 + c] = (*o, (np.linalg.norm(x - o, axis=1) + r_).max())
            k += len(j)
    return A, N


def pieces(O, bone, uv=True):
    """部品のオブジェクト O を、世界の座標の頂点の表にして、材質ごとに束ねる。bone(o) = 骨の番号。"""
    out = {}
    for k, o in enumerate(O):
        me = o.data
        me.calc_loop_triangles()
        n, t = len(me.vertices), len(me.loop_triangles)
        g = lambda c, a, m, d=np.float32: (lambda x: (c.foreach_get(a, x), x)[1])(np.empty(m, d))
        co = g(me.vertices, "co", n * 3).reshape(-1, 3).astype(float)
        mi = g(me.polygons, "material_index", len(me.polygons), np.int32)[g(me.loop_triangles, "polygon_index", t, np.int32)]
        v, c = g(me.loops, "vertex_index", len(me.loops), np.int32), g(me.corner_normals, "vector", len(me.loops) * 3).reshape(-1, 3)
        # まわりの面の向きが打ち消し合って、向きの決まらない角は、その面の向きにする
        if len(x := np.flatnonzero((c * c).sum(1) < .25)):
            f = g(me.polygon_normals, "vector", len(me.polygons) * 3).reshape(-1,
                3)[np.repeat(np.arange(len(me.polygons)), g(me.polygons, "loop_total", len(me.polygons), np.int32))[x]]
            c[x] = np.where((f * f).sum(1, keepdims=True) > .25, f, (0, 0, 1))
        N = np.empty((n, 3), np.float32)
        N[v] = c
        e = np.arange(n)
        # 面ごとに向きの違う法線を持つ頂点は、向きの数だけに分ける(glTF の頂点は、法線を 1 つしか持てない)
        if len(x := np.flatnonzero(np.abs(c - N[v]).max(1) > .01)):
            q, i, j = np.unique(np.c_[v[x], np.rint(c[x] * 100).astype(int)], axis=0, return_index=True, return_inverse=True)
            e = np.r_[e, v[x[i]]]
            N = np.r_[N, c[x[i]]]
            v[x] = n + j.ravel()
        tri = v[g(me.loop_triangles, "loops", t * 3, np.int32)].reshape(-1, 3)
        co = co[e]
        W = np.array(o.matrix_world)
        P = co @ W[:3, :3].T + W[:3, 3]
        N = N @ np.linalg.inv(W[:3, :3])
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        U = []
        if uv:
            d, st = g(me.attributes["dist"].data, "value", n), g(me.attributes["st"].data, "vector", n * 3).reshape(-1, 3)
            U = [st[e, :2], np.c_[d[e], np.full(len(e), k)], co[:, :2], np.c_[co[:, 2], np.zeros(len(e))]]
        for i in np.unique(mi):
            T = tri[mi == i]
            v, T = np.unique(T, return_inverse=True)
            q = out.setdefault(plain(me.materials[i].name), dict(P=[], N=[], bone=[], tri=[], uv=[[] for _ in U], n=0))
            q["P"].append(P[v])
            q["N"].append(N[v])
            q["bone"].append(np.full(len(v), bone(o)))
            q["tri"].append(T.reshape(-1, 3) + q["n"])
            q["n"] += len(v)
            [a.append(u[v]) for a, u in zip(q["uv"], U)]
    return {m: {k: [np.concatenate(u) for u in v] if k == "uv" else np.concatenate(v) for k, v in q.items() if k != "n"}
        for m, q in sorted(out.items())}


def write(out, name, end, fps, bg):
    out = pathlib.Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    cam = sc.camera
    F = range(1, end + 1)
    body = [o for o in arm.children_recursive if o.type == "MESH" and o.name.endswith("_geo")]
    line = [o for o in arm.children_recursive if o.type == "MESH" and o.name.endswith("_line")]
    mats = {plain(m.name): json.loads(m["recipe"]) for m in bpy.data.materials if m.get("recipe") and m.users}
    B = [b for b in arm.data.bones if b.use_deform]
    names = [b.name for b in B]
    parents = [names.index(b.parent.name) if b.parent else -1 for b in B]
    bone = lambda o: names.index((o if o.parent_type == "BONE" else o.parent).parent_bone)
    # ---- 形と骨格(直立)
    arm.data.pose_position = "REST"
    vl.update()
    A = np.array(arm.matrix_world)
    g = Glb()
    k = g.bones(names, parents, [A @ np.array(b.matrix_local) for b in B])
    used, shape = {}, {}
    for n, O, uv in (("body", body, True), ("line", line, False)):
        q = pieces(O, bone, uv)
        used[n] = {m: len(v["tri"]) for m, v in q.items()}
        shape[n] = bag(q)
        g.mesh(n, k, q, mats)
    seal = {f"{name}.glb": [sha(g.J["nodes"][:len(B)], shape)]}
    n0 = len(g.b)  # 指紋 = [形と骨格, 動き]。取り込む側は、前と違う物だけを入れ替える
    arm.data.pose_position = "POSE"
    # ---- コマごとの値
    smoke = sorted((o for o in bpy.data.objects if re.fullmatch(r"fx_\d+", o.name)), key=lambda o: int(o.name[3:]))
    things = [o for o in bpy.data.objects if re.match(r"fx_(shell|case)", o.name)]
    lights = [o for o in bpy.data.objects if o.name.startswith("fx_light")]
    shine = {m: next(n.inputs["Emission Strength"] for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED") for m in bpy.data.materials
        if m.get("recipe") and m.node_tree.animation_data and not m.name.startswith("fx_")}
    fl = bpy.data.materials.get("fx_floor")
    lines = fl and next(n for n in fl.node_tree.nodes if n.type == "VALUE").outputs[0]
    W = np.empty((end, len(B), 4, 4))
    D = np.zeros((len(smoke), end, 3, 4), np.float32)
    TW, TS = np.tile(np.eye(4), (end, len(things), 1, 1)), np.zeros((end, len(things), 3))
    L = [[] for _ in lights]
    E = {m: [] for m in shine}
    amt = []
    for f in F:
        sc.frame_set(f)
        A = np.array(arm.matrix_world)
        W[f - 1] = [A @ np.array(arm.pose.bones[n].matrix) for n in names]
        for i, o in enumerate(smoke):
            if o.hide_render: continue
            p, q, r = o.matrix_world.decompose()
            D[i, f - 1] = (*p, o.color[3]), (*r, o.color[0]), (q.x, q.y, q.z, q.w)
        for i, o in enumerate(things):
            if o.hide_render: continue
            M = np.array(o.matrix_world)
            r = np.linalg.norm(M[:3, :3], axis=0)
            TS[f - 1, i] = r
            TW[f - 1, i] = M
            TW[f - 1, i, :3, :3] = M[:3, :3] / np.maximum(r, 1e-9)
        for q, o in zip(L, lights): q.append([*o.matrix_world.translation, o.data.energy])
        for m, s in shine.items(): E[m].append(s.default_value)
        if lines: amt.append(lines.default_value)
    # 見えない間は、次に現れる所(もう現れないなら、消えた所)で待つ。原点のままだと、コマの間をつないだときに、原点から飛んで来る
    for i in range(len(things)):
        if len(q := np.flatnonzero(TS[:, i, 0])):
            TW[:, i] = TW[q[np.searchsorted(q, np.arange(end)).clip(max=len(q) - 1)], i]
    g.move("motion", k, parents, W, fps)
    seal[f"{name}.glb"].append(sha(g.b[n0:]))
    g.save(out / f"{name}.glb")
    if things:  # 形は骨の座標のまま(基準の姿勢 = 原点)。見えないコマは大きさ 0
        h = Glb()
        n = ["things_root", *(o.name.replace(".", "_") for o in things)]
        up_ = [-1] + [0] * len(things)
        one = np.tile(np.eye(4), (end, 1, 1, 1))
        k = h.bones(n, up_, [np.eye(4)] * len(n))  # 骨は 1 本の根元にまとめる(根元が何本もある骨格は、読めないソフトがある)
        for o in things:
            o.animation_data_clear()
            o.parent = None
            o.matrix_world.identity()
            o.location, o.rotation_euler, o.scale = (0, 0, 0), (0, 0, 0), (1, 1, 1)
        vl.update()
        q = pieces(things, lambda o: things.index(o) + 1, False)
        h.mesh("things", k, q, mats)
        n0 = len(h.b)
        h.move("things_motion", k, up_, np.concatenate([one, TW], 1), fps, np.concatenate([np.ones((end, 1, 3)), TS], 1))
        seal["things.glb"] = [sha(h.J["nodes"][:len(n)], bag(q)), sha(h.b[n0:])]
        h.save(out / "things.glb")
    # ---- カメラ: 場面ごとに、切り替わりの .4 コマ外側まで
    def shot(f):
        sc.frame_set(int(np.floor(f)), subframe=float(f - np.floor(f)))
        M = np.array(cam.matrix_world)
        return [round(float(f), 3), *M[:3, 3], *-M[:3, 2], *M[:3, 1], cam.data.lens]
    S = list(sc["shots"])
    shots = [dict(first=u, last=v, keys=[shot(f) for f in (u - .4, *range(u, v + 1), v + .4)]) for u, v in zip(S[::2], S[1::2])]
    key = bpy.data.objects["key"]
    q = studio.light()
    sky, amb, lean, up, down = ambient(q["fill"])
    hdr(out / "sky.hdr", sky)
    vol = {k: v for k, v in mats.items() if v["kind"] == "volume"}
    kinds = sorted(vol)
    kind = [kinds.index(plain(o.material_slots[0].material.name)) for o in smoke]
    N = 0
    to = -np.array(key.matrix_world.to_3x3() @ Vector((0, 0, -1)))
    if smoke:
        A, N = puffs(D, kind, [vol[kinds[k]]["dens"] for k in kind], to,
            lanes(np.reshape(np.array(L, float), (len(L), end, 4)) * (1, 1, 1, 1 / (4 * np.pi))))
        exr(out / "puffs.exr", A)
    # 上を向いた面が太陽から受ける光(空からは up)。light は、それぞれが床を照らした明るさ。bounce = 下を向いた面が Blender と同じ明るさになる、床の色
    sunny = key.data.energy * np.array(key.data.color) * to[2]
    J = json.dumps(dict(name=name, fps=fps, end=end, seal=seal,
            probe={int(f): W[f - 1, :, :3, 3].round(6).tolist() for f in np.linspace(1, end, 9).round().astype(int)},
            unit="m。前 -Y, 上 +Z, 左 +X", size=[round(v, 4) for v in arm.dimensions], bones=dict(zip(names, parents)), faces=used,
            materials={m: mats[m] for m in sorted({*used["body"],
                *used["line"]} | {plain(s.material.name) for o in things for s in o.material_slots if s.material} & set(mats))},
            sensor=cam.data.sensor_width, shots=shots, bg=list(map(float, bg)),
                   sun=dict(dir=[float(v) for v in key.matrix_world.to_3x3() @ Vector((0, 0, -1))], energy=key.data.energy,
                color=list(key.data.color), angle=float(np.degrees(key.data.angle))),
            shine={plain(m.name): [round(v, 4) for v in e] for m, e in E.items()}, lines=[round(v, 4) for v in amt],
            lights=[dict(color=list(o.data.color), radius=o.data.shadow_soft_size, haze=o.data.volume_factor,
                keys=[[f, *map(float, k)] for f, k in zip(F, q) if k[3] > 0]) for o, q in zip(lights, L)], things=[o.name for o in things],
                   puffs=dict(count=len(smoke), slots=N, kinds=[vol[k] for k in kinds]), sky=list(amb), lean=lean.tolist(), gain=q["ue"],
            floor=(sc["floor"].to_dict() if "floor" in sc else {}) | dict(light=[float(.8 / np.pi * v @ (.2126, .7152, .0722))
                for v in (sunny, up)], bounce=list(down / (sunny + up)))), ensure_ascii=False, default=float)
    (out / "scene.json").write_text(J, encoding="utf8")
    print(f"書き出し: 骨 {len(B)} 本  本体 {sum(used['body'].values())} 面  輪郭線 {sum(used['line'].values())} 面  材質 {len(used['body'])}  場面 {len(shots)}  粒 {len(smoke)}(同時に {N} まで)  弾と薬きょう {len(things)}  {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f}MB")
