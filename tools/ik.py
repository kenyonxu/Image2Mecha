"""IK と FK をそろえるスクリプト
手足の動かし方は 2 通りある。

 IK … 操作ボーンを動かすと、手足が付いてくる
  foot_ik(足) hand_ik(手)
  knee_pole(ひざの向き)
  elbow_pole(ひじの向き)
 FK … もも・すね・上腕などを 1 本ずつ回す

foot_ik か hand_ik を選び、右の欄(N キー)の
「プロパティ」を開くと「IK」がある。
1 にすると IK、0 にすると FK で動く。

▶ を押すと、いま見えている動きを、
使っていないほうにも書き写す。
そのあと切り替えても、姿勢は変わらない。

(この文章の元は tools/ik.py)"""
import json, math
import bpy
import numpy as np
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Quaternion
# IK を付ける手足。項目の意味は find
LIMBS = dict(foot=dict(root="hip", end="ankle", parent="root", out=-1), hand=dict(root="shoulder", end="wrist", out=1))
CHAINS, MARK = "ik_chains", "ik"  # 骨格に控える手足の一覧 / IK のために足したボーンの印
STIFF = .99  # 傾きの混ざる関節で、曲がる軸のほかの 2 軸の固さ(Blender の上限)
# 曲げてよい角度の上限。付け根から先への線が、もも(上腕)の骨から見た「ひざの突き出る向き」と重なると、ひざの向きが決まらず裏返るので、その 6° 手前でも止める
FOLD, FLIP = 150, math.sin(math.radians(84))
side = lambda n: n[-2:] if n[-2:] in ("_L", "_R") else ""
bare = lambda n: n[:len(n) - len(side(n))]
inv, unit, dot = np.linalg.inv, lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True),
    1e-12), lambda a, b: (a * b).sum(-1, keepdims=True)
rest = lambda b: np.array(b.matrix_local, float)
now = lambda T: int(np.argmin(np.abs(np.array(T) - bpy.context.scene.frame_current_final)))  # コマの列 T の中で、今のコマの番号
varies = lambda v: np.ptp(v) >= 1e-6


# ---------------------------------------------------------------- 手足の一覧
def find(arm, over=None):
    """IK を付ける手足を、ボーンの名前と親子から見つける。over = rig.py の IK = {"foot"(左右とも)か "hand_L"(片方): {項目: 値}}。None と書けば付けない。
    項目  root   付け根の関節
          end    先の関節。無ければ、最後のボーンの先を引く
          parent 操作ボーンの親。書かなければ、付け根の親(腕なら胸)
          turn   False なら、先の関節は腕と一体(操作ボーンの回転は使わない)
          fold   曲げてよい角度の上限 °(いちばん伸ばした所から。書かなければ 150)。それより近くへ引いても、そこで止まる。部品が食い込み始める角度は python tools/flex.py projects/<名> --fold で測れる
          out    ひざ・ひじの突き出る側(-1 前, 1 後ろ)。動きの中で一度も曲がらない手足でだけ使う"""
    B, over, out = {b.name: b for b in arm.data.bones}, over or {}, []
    top = next(n for n, b in B.items() if not b.parent)
    for k in dict.fromkeys((*LIMBS, *map(bare, over))):
        for s in ("_L", "_R", ""):
            both, one = [LIMBS.get(k, {}), over.get(k, {})], over.get(k + s, {}) if s else {}
            if None in (*both, one): continue
            both = both[0] | both[1]
            o = both | one
            r, e = o.get("root", "") + s, o.get("end", "") + s
            path = [e] if e in B else [b.name for b in B[r].children if side(b.name) == s][:1] if r in B else []
            while path and path[0] != r and B[path[0]].parent:
                path.insert(0, B[path[0]].parent.name)
            mids = path[1:-1] if e in B else path[1:]
            if not mids or path[0] != r: continue
            hold, p = [q if q in B else top if q else B[r].parent.name for q in (both.get("parent"), o.get("parent"))]
            if r in (p, *(b.name for b in B[p].parent_recursive)):
                raise ValueError(f"{k + s}: 操作ボーンの親 {p} が、動かす手足の中にある")
            # up = 付け根の親, hold = ひざ・ひじの向きの目印の親
            out.append(dict(name=k + s, root=r, mids=mids, end=e if e in B else None, up=B[r].parent.name, parent=p, hold=hold,
                    turn=bool(o.get("turn", True) and e in B), fold=o.get("fold", FOLD), out=o.get("out", 1), ik=f"{k}_ik{s}",
                    pole=f"{bare(mids[-1])}_pole{s}", tip=f"{k}_tip{s}", base=f"{k}_base{s}", goal=f"{k}_goal{s}"))
    lost = [k for k, v in over.items() if v is not None and not any(k in (c["name"], bare(c["name"])) for c in out)]
    if lost: raise ValueError(f"rig.py の IK に書いた {' '.join(lost)} に当たる手足が、骨格に無い")
    return out


def bones(L):
    return {n for c in L for n in (c["root"], *c["mids"], c["end"], c["up"], c["parent"], c["hold"]) if n}


def chains(arm):
    """骨格に控えてある手足。機体のボーンを消したり名前を変えたりした手足は、外す。"""
    return [c for c in json.loads(arm.get(CHAINS, "[]")) if all(n in arm.data.bones for n in bones([c]))]


# IK のためのボーンが消されている(sync か fit で作り直せる)
def lost(arm, c):
    return any(c[k] not in arm.data.bones for k in ("ik", "pole", "tip", "base", "goal"))


# ---------------------------------------------------------------- キーの読み書き(骨格の座標の行列で受け渡す)
def curves(arm):
    ad = arm.animation_data
    bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot) if ad and ad.action and ad.action_slot else None
    return bag, {(c.data_path, c.array_index): c for c in bag.fcurves if c.data_path.startswith("pose.bones[")} if bag else {}


def times(arm):
    """動きを読み取るコマ。最初のキーから最後のキーまで、毎コマ。動きが付いていなければ、今のコマだけ。"""
    K = {round(k.co.x, 3) for c in curves(arm)[1].values() for k in c.keyframe_points}
    return sorted(K | {float(f) for f in range(math.ceil(min(K)),
                math.floor(max(K)) + 1)}) if K else [bpy.context.scene.frame_current_final]


def fk(arm, names, T):
    """キーだけから計算した、コマ T でのボーンの行列。IK などの仕掛けの効果は入らない。{名前: (コマ, 4, 4)}"""
    C, out = curves(arm)[1], {}

    def val(q, k):
        p, v = q.path_from_id(k), getattr(q, k)
        return np.stack([[C[p, i].evaluate(t) for t in T] if (p, i) in C else [x] * len(T) for i, x in enumerate(v)], 1)

    def get(n):
        if n not in out:
            q = arm.pose.bones[n]
            b = q.bone
            quat = q.rotation_mode == "QUATERNION"
            m = np.tile(np.eye(4), (len(T), 1, 1))
            m[:, :3, 3] = val(q, "location")
            m[:, :3, :3] = [(Quaternion(v).normalized() if quat else Euler(v, q.rotation_mode)).to_matrix()
                for v in val(q, "rotation_quaternion" if quat else "rotation_euler")]
            out[n] = (get(b.parent.name) @ inv(rest(b.parent)) @ rest(b) if b.parent else rest(b)) @ m
        return out[n]

    return {n: get(n) for n in names}


def thin(V, tol):
    """直線で結べば同じになるキーを省く(床に着いている足など)。残すキーの番号。"""
    keep, i = [0], 0
    while i < len(V) - 1:
        j = i + 1
        while j + 1 < len(V) and np.abs(V[i] + (V[j + 1] - V[i]) * (np.arange(1, j + 1 - i) / (j + 1 - i))[:,
                None] - V[i + 1:j + 1]).max() < tol:
            j += 1
        keep.append(j)
        i = j
    return keep[:1] if np.abs(V - V[0]).max() < tol else keep


def write(bag, C, path, i, name, T, V, I):
    """F カーブ 1 本に、番号 I のコマの値を入れる。"""
    c = C.get((path, i)) or bag.fcurves.new(path, index=i, group_name=name)
    k = c.keyframe_points
    k.clear()
    k.add(len(I))
    k.foreach_set("co", [float(x) for j in I for x in (T[j], V[j])])
    k.foreach_set("interpolation", [1] * len(I))
    c.update()


def put(arm, n, T, M, parent, turn=True, move=True):
    """ボーン n が M(コマ, 4, 4)になるキーを打つ。parent = 親のボーンの行列。"""
    q = arm.pose.bones[n]
    b = q.bone
    m = inv(parent @ inv(rest(b.parent)) @ rest(b)) @ M
    quat = q.rotation_mode == "QUATERNION"
    bag, C = curves(arm)
    V, R = {}, []
    e = (q.rotation_quaternion if quat else q.rotation_euler).copy()
    for a in m[:, :3, :3] if turn else ():
        a, last = Matrix(a.tolist()), e
        e = a.to_quaternion() if quat else a.to_euler(q.rotation_mode, last)
        e = -e if quat and last.dot(e) < 0 else e
        R.append(tuple(e))  # 前のコマにつながる側の値を選ぶ
    if turn: V["rotation_quaternion" if quat else "rotation_euler"] = np.array(R)
    if move: V["location"] = m[:, :3, 3]
    I = thin(np.concatenate(list(V.values()), 1), 2e-6)
    for k, X in V.items():
        setattr(q, k, X[now(T)])
        for i in range(X.shape[1]) if bag else ():
            write(bag, C, q.path_from_id(k), i, n, T, X[:, i], I)


def prop(arm, n, k, T, v):
    """ボーン n の項目 k に、コマごとの値 v を入れる。v が None なら、項目もキーも消す。"""
    q = arm.pose.bones[n]
    bag, C = curves(arm)
    p = f'{q.path_from_id()}["{k}"]'
    if v is None:
        if (p, 0) in C: bag.fcurves.remove(C[p, 0])
        if k in q: del q[k]
        return
    q[k] = float(v[now(T)])
    if bag: write(bag, C, p, 0, n, T, v, thin(v[:, None], 1e-7))


# ---------------------------------------------------------------- 手足の形と曲がり方
class Limb:
    """手足 1 本。M = FK の動き。骨の寸法と曲がり方を調べて、IK に要る値を出す。
    曲げる角度は、Blender のソルバー(繰り返し計算)に任せない。伸びきった姿勢では計算が効かず、ひじがねじれたり跳んだりする。付け根から先までの距離だけで決まるので、式で出す。ソルバーがするのは、向きを合わせることだけになる。"""
    KEYS = "m", "f", "r", "c", "g", "e", "w"  # 仕掛けの式に入れる値 V の名前

    def __init__(s, arm, c, M):
        B = arm.data.bones
        last = c["mids"][-1]
        N = [c["root"], *c["mids"]]
        s.c, s.M, s.gear, s.X, s.V = c, M, c.get("gear"), None, {}
        s.E = rest(B[c["end"]])[:3, 3] if c["end"] else np.array(B[last].tail_local, float)
        s.t = (inv(rest(B[last])) @ np.r_[s.E, 1])[:3]
        s.O = [inv(rest(B[a])) @ rest(B[b]) for a, b in zip(N, N[1:])]
        # 直立での、E = 先の関節の位置, t = それを最後の骨から見た位置, O = 次の骨。reach = 伸ばした長さ
        s.reach = np.linalg.norm(s.t) + sum(np.linalg.norm(o[:3, 3]) for o in s.O)
        m = [inv(M[a] @ o) @ M[b] for a, b, o in zip(N, N[1:], s.O)]
        s.at = [q[:, :3, 3] for q in m]
        s.A = [np.stack([np.arctan2(R[:, 2, 1], R[:, 2, 2]), -np.arcsin(np.clip(R[:, 2, 0], -1, 1)), np.arctan2(R[:, 1, 0], R[:, 0, 0])], 1)
            for R in m]
        # 動きの中での、at = 位置のずれ(コマ, 3), A = 関節の角度(コマ, 3)。R = Rz Ry Rx。hinge = 1 軸だけで曲がる
        s.hinge = [bool(np.abs(a[:, 1:]).max() < 1e-5) for a in s.A]
        s.hip = M[N[0]][:, :3, 3]
        s.end = M[last][:, :3, :3] @ s.t + M[last][:, :3, 3]
        s.dist = np.linalg.norm(s.end - s.hip, axis=1)
        a = s.A[-1][:, 0]
        far, close = np.full(len(a), s.reach), .3 * s.reach
        if len(s.A) == 2 and np.ptp(a) > .05:  # 二重関節で、2 本の軸の角度がいつも比例しているなら、歯車でつながっている
            g = np.polyfit(a, s.A[0][:, 0], 1)
            s.gear = g.tolist() if max(np.abs(np.polyval(g, a) - s.A[0][:, 0]).max(),
                *(np.ptp(q[:, 1:], axis=0).max() for q in s.A)) < 2e-4 else None
        if len(s.A) == 1 or s.gear:
            k = 1 + (s.gear[0] if s.gear else 0)
            X = np.radians(np.arange(-180, 180, .25)) / k
            top = X[np.argmax(np.linalg.norm(s.shape(X)[-1], axis=1))]
            x = a[np.argmin(s.dist)] - top
            s.way = int(np.sign(x)) if abs(x) > .02 else s.fold(top, np.pi / 2 / k, rest(B[N[0]])[:3, :3])
            X = top + s.way * np.radians(np.arange(0, s.c.get("fold", FOLD), .5)) / k
            *Q, P = s.shape(X)
            D = np.linalg.norm(P, axis=1)
            # いちばん伸びる角度から、曲がる側(way)へ。X = 最後の関節の角度, D = そのときの付け根から先までの距離, w = 90° 曲げたときに、途中の関節が突き出る向き(伸ばした姿勢で測ると、曲がる面ではなく、関節の横へのずれを拾ってしまう)
            w = sum(s.off(q, P) for q in Q)[min(len(X) - 1, 180)]
            n = max(2, int(np.argmin(np.r_[np.abs(P @ unit(w * (1, 0, 1))) < FLIP * D, False])))
            s.X, s.D = X[:n], D[:n]
            far, close = far * 0 + D[0], D[n - 1]
            if s.gear:  # 関節の中心を直した骨では、位置のずれがコマごとに違う(部品の動きを変えないため)。w = そのぶんの、表を引く距離の補正
                far = np.linalg.norm(s.shape(np.full(len(a), X[0]), s.at)[-1], axis=1)
                w_ = np.linalg.norm(s.shape(a)[-1], axis=1) - s.dist
                if np.abs(w_).max() > 1e-5: s.V["w"] = w_
            else: far = s.solve(inv(M[N[0]]) @ M[last], a)
        else:
            w = np.einsum("nji,nj->ni", M[N[0]][:, :3, :3], sum(s.off(M[n][:, :3, 3] - s.hip, s.end - s.hip) for n in c["mids"])).mean(0)
        s.angle = math.atan2(w[2], w[0])
        s.V["m"] = np.maximum(far * .9995, s.dist + 1e-5)
        # angle = ひざ・ひじの突き出る向き(付け根のボーンの X-Z 平面での角度)。m, close = 先が届く距離の上限と下限。伸びきる 0.05% 手前(あと 4° ほど曲がった所)で止める
        s.close = float(min(close, s.dist.min() - 1e-5))

    # 付け根から見た点 p の、「付け根 → 先」の線 line からの、直角なずれ
    off = staticmethod(lambda p, line: p - unit(line) * dot(p, unit(line)))

    def fold(s, top, x, R):
        """動きの中で曲がらない手足の、曲がる側。x だけ曲げたときに、ひざ・ひじが c["out"] の側(前 -Y か後ろ +Y)へ出るほう。R = 付け根のボーンの、直立での向き。"""
        y = [(R @ s.off(q[-2], q[-1])[0])[1] * s.c["out"] for q in (s.shape(np.array([top + g * x])) for g in (-1, 1))]
        return 1 if y[1] > y[0] else -1

    def solve(s, Q, x):
        """曲がる軸が 1 本の手足: |付け根 → 先|² = c + r cos(x - f)。x = 軸の角度。f, r, c はほかの軸の傾きで決まるので、コマごとに出す。Q = 付け根から見た最後の骨。返り値 = コマごとの、伸ばした長さ。"""
        z = np.zeros(len(x))
        X = np.stack([z + 1, z, z, z, np.cos(x), np.sin(x), z, -np.sin(x), np.cos(x)], 1).reshape(-1, 3, 3)
        o = np.einsum("nji,nj->ni", Q[:, :3, :3] @ X, Q[:, :3, 3])  # o = 付け根から見たひじの位置を、傾きだけ戻した座標で
        t = s.t
        a, b = o[:, 1] * t[1] + o[:, 2] * t[2], o[:, 2] * t[1] - o[:, 1] * t[2]
        f = np.arctan2(b, a)
        f = x + (f - x + np.pi) % (2 * np.pi) - np.pi
        r = 2 * np.hypot(a, b)
        c = (o ** 2).sum(1) + t @ t + 2 * o[:, 0] * t[0]
        # g = 式との差。計画した姿勢で、ひじが逆へ少し反っているコマにだけ残る
        g = x - f - s.way * np.arccos(np.clip((s.dist ** 2 - c) / r, -1, 1))
        s.V |= dict(f=f, r=r, c=c) | (dict(g=g, e=s.dist) if np.abs(g).max() > 1e-4 else {})
        return np.sqrt(c + r)

    def bend(s):
        """距離 d → 曲がる角度 の式(ドライバーに書く)。計画した距離 e から 2cm 離れると、g の分は消えて正しい側へ曲がる。"""
        return f"{{f}} {'-+'[s.way > 0]} acos(max(-1, min(1, (d*d - {{c}}) / {{r}})))" + (" + {g} * max(0, 1 - abs(d - {e}) / 0.02)"
            if "g" in s.V else "")

    def shape(s, x, at=None):
        """最後の関節の角度が x(n) のときの、途中の関節と先の位置 [(n, 3), …]。付け根のボーンの座標。ほかの軸の傾きは、動きの中での平均。at = 関節ごとの位置のずれ(n, 3)。書かなければ、動きの中での平均。"""
        R, p, out = np.eye(3)[None], np.zeros((1, 3)), []
        for o, a, d, q in zip(s.O, s.A, at or [d.mean(0)[None] for d in s.at], [np.polyval(s.gear, x), x] if s.gear else [x]):
            p = p + (R @ (o[:3, 3] + d @ o[:3, :3].T)[..., None])[..., 0]
            out.append(np.broadcast_to(p, (len(x), 3)))
            c, n, z = np.cos(q), np.sin(q), np.zeros(len(x))
            R = R @ o[:3, :3] @ np.array(Euler((0, *a[:, 1:].mean(0))).to_matrix()) @ np.stack([z + 1, z, z, z, c, -n, z, n, c],
                1).reshape(-1, 3, 3)
        return [*out, p + R @ s.t]

    def pole(s, M=None, end=None):
        """ひざ・ひじの向きの目印の位置(コマ, 3)。最後の関節の高さで、突き出る側へ、手足の長さの 0.6 倍離す。"""
        M, end = s.M if M is None else M, s.end if end is None else end
        R, h = M[s.c["root"]][:, :3, :3], M[s.c["root"]][:, :3, 3]
        d = unit(end - h)
        u = R[:, :, 0] * math.cos(s.angle) + R[:, :, 2] * math.sin(s.angle)
        return h + d * dot(M[s.c["mids"][-1]][:, :3, 3] - h, d) + unit(s.off(u, d)) * .6 * s.reach


# ---------------------------------------------------------------- 組み立て
def fit(arm, over=None, only=None):
    """操作ボーンと仕掛けを作り、FK の動きをキーに写す。もうあれば、いまのボーンと FK に合わせて作り直す。only = 作り直す手足の名前(書かなければ全部)。返り値 = 手足の一覧。"""
    L = chains(arm) if CHAINS in arm else find(arm, over)
    K = [c for c in L if only is None or c["name"] in only]
    if not K: return L
    T = times(arm)
    M = fk(arm, bones(K), T)
    S = [Limb(arm, c, M) for c in K]
    build(arm, S)

    # 位置 p(と R の向き)→ 行列
    def at(p, R=None):
        W = np.tile(np.eye(4), (len(T), 1, 1)) if R is None else R.copy()
        W[:, :3, 3] = p
        return W

    for s in S:
        c = s.c
        c["gear"] = s.gear
        put(arm, c["ik"], T, at(s.end, M[c["end"] or c["mids"][-1]]), M[c["parent"]])
        put(arm, c["pole"], T, at(s.pole()), M[c["hold"]], turn=False)
        put(arm, c["base"], T, at(s.hip), M[c["up"]], turn=False)
        # 動かない値は、式に数字で書く
        for k in s.KEYS:
            v = s.V.get(k)
            prop(arm, c["tip"], k, T, v if v is not None and varies(v) else None)
    wire(arm, S)
    dress(arm, S)
    arm[CHAINS] = json.dumps(L)
    arm.update_tag()
    bpy.context.view_layer.update()
    return L


def build(arm, S):
    """IK のためのボーンを置く。
      操作ボーン(先の関節と同じ位置と向き)と、ひざ・ひじの向きの目印
      しくみ(隠しておく): tip = 先が、先の関節にぴったり届く / base = 付け根の位置に残る / goal = 操作ボーンの位置を、届く範囲に収めたもの"""
    a, mode = arm.data, arm.mode
    B = a.bones
    R = {n: rest(B[n])[None] for s in S for n in (s.c["root"], *s.c["mids"])}
    Q = []

    def add(n, M, p, l, parent):
        W = M.copy()
        W[:3, 3] = p
        Q.append((n, W, l, parent))

    for s in S:
        c = s.c
        last, root = rest(B[c["mids"][-1]]), rest(B[c["root"]])
        W, l = (rest(B[c["end"]]), B[c["end"]].length) if c["end"] else (last, .3)
        add(c["ik"], W, s.E, l, c["parent"])
        add(c["goal"], W, s.E, .1, c["up"])
        add(c["base"], root, root[:3, 3], .1, c["up"])
        add(c["tip"], last, s.E - last[:3, 1] * .1, .1, c["mids"][-1])
        add(c["pole"], np.eye(4), s.pole(R, s.E[None])[0], .15, c["hold"])
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    mirror, a.use_mirror_x = a.use_mirror_x, False
    E = a.edit_bones
    for n, W, l, p in Q:
        b = E.get(n) or E.new(n)
        b.head, b.tail = (0, 0, 0), (0, l, 0)
        b.matrix = Matrix(W.tolist())
        b.parent = E[p]
        b.use_connect = b.use_deform = False
    a.use_mirror_x = mirror
    bpy.ops.object.mode_set(mode=mode if mode != "EDIT" else "OBJECT")
    G = {k: a.collections.get(k) or a.collections.new(k) for k in ("IK", "しくみ")}
    G["しくみ"].is_visible = False
    show = {s.c[k] for s in S for k in ("ik", "pole")}
    for n, *_ in Q:
        b = a.bones[n]
        b[MARK] = True
        G["IK" if n in show else "しくみ"].assign(b)
        b.color.palette = dict(_L="THEME04", _R="THEME01").get(side(n), "THEME09")


def wire(arm, S):
    """制約とドライバーを付ける。どの手足も、操作ボーンの「IK」の値 1 つで切り替わる。ドライバーは、Python の自動実行が切ってあっても動く式だけにする。"""
    P = arm.pose.bones

    def con(n, kind, name, **v):
        q = P[n].constraints
        k = q.get(name) or q.new(kind)
        k.name = name
        [setattr(k, a, b) for a, b in v.items()]
        if hasattr(k, "target"): k.target = arm
        return k

    def link(k, path, expr, **V):
        """k の値 path を式で決める。V = {名前: 数 か (ボーン, 項目) か (ボーン, ボーン)}。2 本のボーンなら、その距離。"""
        k.driver_remove(path)
        f = k.driver_add(path)
        d = f.driver
        d.type = "SCRIPTED"
        d.expression = expr.format(**{n: f"({v:.9g})" if isinstance(v, float) else n for n, v in V.items()})
        for n, v in V.items():
            if isinstance(v, float): continue
            q = d.variables.new()
            q.name = n
            gap = v[1] in P
            q.type = "LOC_DIFF" if gap else "SINGLE_PROP"
            for t, b in zip(q.targets, v if gap else v[:1]):
                t.id = arm
                if gap: t.bone_target = b
                else: t.data_path = f'pose.bones["{b}"]["{v[1]}"]'
        return f

    for s in S:
        c = s.c
        ik, tip, on = c["ik"], c["tip"], dict(on=(c["ik"], "IK"))
        gap = (c["base"], c["goal"])
        V = {k: (tip, k) if varies(v) else float(v[0]) for k, v in s.V.items()}
        q = P[ik]
        q.rotation_mode = "QUATERNION"
        q.lock_scale = (True,) * 3
        q.lock_rotation = (not c["turn"],) * 3
        q["IK"] = float(q.get("IK", 1))
        q.id_properties_ui("IK").update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0,
            description="1 = この操作ボーンで手足を引く(IK)。0 = 関節を 1 本ずつ回す(FK)")
        q = P[c["pole"]]
        q.lock_rotation = q.lock_scale = (True,) * 3
        con(c["goal"], "COPY_LOCATION", "操作ボーンへ", subtarget=ik)
        con(c["goal"], "LIMIT_DISTANCE", "近すぎない", subtarget=c["base"], limit_mode="LIMITDIST_OUTSIDE", distance=s.close)
        link(con(c["goal"], "LIMIT_DISTANCE", "遠すぎない", subtarget=c["base"], limit_mode="LIMITDIST_INSIDE"),
            "distance", "{m}", m=V["m"])
        for i, n in enumerate(c["mids"]):
            q = P[n]
            q.lock_ik_y = q.lock_ik_z = s.hinge[i]
            q.ik_stiffness_y = q.ik_stiffness_z = 0 if s.hinge[i] else STIFF
            k = q.constraints.get("曲げる")
            if s.X is None:  # 曲がる軸が 2 本あって、角度が比例していない: 曲げる角度もソルバーに任せる
                if k:
                    [k.driver_remove(p) for p in ("influence", "min_x", "max_x")]
                    q.constraints.remove(k)
                continue
            k = con(n, "LIMIT_ROTATION", "曲げる", use_limit_x=True, owner_space="LOCAL", euler_order="XYZ")
            link(k, "influence", "on", **on)
            for p in ("min_x", "max_x"):
                if s.gear:
                    table(link(k, p, "(d + {w}) * 1000", d=gap, w=V.get("w", 0.0)), s.D, np.polyval(s.gear, s.X) if i == 0 else s.X)
                else: link(k, p, s.bend(), d=gap, **{a: b for a, b in V.items() if a not in "mw"})
        q = P[tip]
        q.lock_ik_x = q.lock_ik_y = q.lock_ik_z = True
        # 部品が伸び縮みしてはいけない
        link(con(tip, "IK", "IK", subtarget=c["goal"], pole_target=arm, pole_subtarget=c["pole"], pole_angle=s.angle,
                chain_count=len(c["mids"]) + 2, use_tail=True, use_stretch=False), "influence", "on", **on)
        if c["turn"]:
            link(con(c["end"], "COPY_ROTATION", "IK の向き", subtarget=ik), "influence", "on", **on)


def table(f, D, A):
    """ドライバー f を、距離 D(m)→ 角度 A(rad)の表にする(二重関節は、式では解けない)。表は mm で引く(Blender は .01 より近いキーを 1 つにまとめる)。"""
    for m in list(f.modifiers): f.modifiers.remove(m)
    I = np.argsort(D)
    I = I[np.r_[True, np.diff(D[I]) > 2e-5]]
    k = f.keyframe_points
    k.clear()
    k.add(len(I))
    k.foreach_set("co", np.stack([D[I] * 1000, A[I]], 1).ravel())
    k.foreach_set("interpolation", [1] * len(I))
    f.extrapolation = "CONSTANT"
    f.update()


def dress(arm, S):
    """操作ボーンに、つかみやすい形を付ける。足と手は、付いている部品をちょうど囲む 8 角の籠。ひざ・ひじの向きの目印は 8 面体。"""
    def mesh(n, V, E):
        o = bpy.data.objects.get(n) or bpy.data.objects.new(n, bpy.data.meshes.new(n))
        m = o.data
        m.clear_geometry()
        m.from_pydata(np.asarray(V).tolist(), E, [])
        return o  # どの入れ物にも入れない(操作ボーンの形としてだけ使う)

    for s in S:
        c = s.c
        n = c["end"] or c["mids"][-1]
        Q = [np.zeros((0, 3))]
        r = .025 * s.reach
        for o in arm.children:
            if o.type == "MESH" and o.parent_type == "BONE" and o.parent_bone == n and not o.name.startswith("fx_"):
                v = np.empty(len(o.data.vertices) * 3, np.float32)
                o.data.vertices.foreach_get("co", v)
                W = np.array(o.matrix_parent_inverse @ o.matrix_basis)
                Q.append(v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3])
        P = np.concatenate(Q)
        W = rest(arm.data.bones[c["ik"]])
        foot = c["parent"] == LIMBS["foot"]["parent"]
        z = np.array((0, 0, 1.0)) if foot else W[:3, 1]  # z = 籠の軸。足は上下、手はボーンの向き
        x = unit(np.cross(z, W[:3, 2] if abs(z @ W[:3, 2]) < .9 else W[:3, 0]))
        y = np.cross(z, x)
        P = P if len(P) else s.E + np.array([a * x + b * y + d * z for a in (-3, 3) for b in (-3, 3) for d in (-3, 3)]) * r
        A = np.radians(np.arange(8) * 45)
        N, U = np.outer(np.cos(A), x) + np.outer(np.sin(A), y), np.outer(-np.sin(A), x) + np.outer(np.cos(A), y)
        h = (P @ N.T).max(0) + r
        K = N * h[:, None] + U * ((np.roll(h, -1) - h * math.cos(math.pi / 4)) / math.sin(math.pi / 4))[:, None]
        # 45° ごとの 8 方向で、部品のいちばん外に接する線を引き、隣どうしの交点を結ぶ
        lo, hi = (P @ z).min() - r * (not foot), (P @ z).max() + r
        V = np.concatenate([K + z * lo, K + z * hi])
        I = inv(W)
        O = np.eye(3)
        a, b = arm.pose.bones[c["ik"]], arm.pose.bones[c["pole"]]
        a.custom_shape = mesh(f"ik_{c['name']}", V @ I[:3, :3].T + I[:3, 3],
            [e for i in range(8) for e in ((i, (i + 1) % 8), (i + 8, (i + 1) % 8 + 8), (i, i + 8))])
        b.custom_shape = mesh(f"ik_{c['pole']}", np.concatenate([O, -O]) * 1.6 * r,
            [(i, j) for i in range(6) for j in range(i) if j != i - 3])
        for q in (a, b):
            q.use_custom_shape_bone_size = False
            q.custom_shape_wire_width = 2.5


# ---------------------------------------------------------------- 動きの書き写し
def loose(arm):
    """今のコマで、動かしたまま、まだキーを打っていない所。[(F カーブ, 値)]"""
    f, R = bpy.context.scene.frame_current_final, []
    for (p, i), c in curves(arm)[1].items():
        if p.split('"')[1] not in arm.pose.bones: continue  # 消されたボーンのキー
        v = arm.path_resolve(p)
        v = v[i] if hasattr(v, "__len__") else v
        if abs(v - c.evaluate(f)) > 1e-5: R.append((c, v))
    return R


def apart(arm):
    """IK と FK の動きが食い違っている手足の名前。操作ボーン・関節・胴体のどれかの動きを直すと、食い違う。"""
    A, T = chains(arm), times(arm)
    L = [c for c in A if not lost(arm, c)]
    M = fk(arm, bones(L) | {c[k] for c in L for k in ("ik", "pole")}, T)
    out = [c["name"] for c in A if c not in L]
    for c in L:
        s = Limb(arm, c, M)
        W = M[c["ik"]]
        v = W[:, :3, 3] - s.hip
        goal = unit(v) * np.clip(np.linalg.norm(v, axis=1), s.close, s.V["m"])[:, None]
        line = s.end - s.hip
        e = [goal - line, unit(s.off(M[c["pole"]][:, :3, 3] - s.hip, line)) - unit(s.off(s.pole() - s.hip, line))] + ([W[:, :3,
                    :3] - M[c["end"]][:, :3, :3]] if c["turn"] else [])
        if max(np.abs(x).max() for x in e) > 2e-4: out.append(c["name"])
    return out


def sync(arm):
    """いま見えている動きを、使っていないほうにも写す。IK で動いている手足は FK のキーへ、FK で動いている手足は操作ボーンのキーへ。使っているほうのキーは変えない。返り値 = 読み取ったコマの数。"""
    sc = bpy.context.scene
    f = sc.frame_current_final
    # キーを打っていない姿勢は、コマを送ると消えてしまうので、先に打つ
    for c, v in loose(arm):
        c.keyframe_points.insert(f, v).interpolation = "LINEAR"
        c.update()
    L, T, C, on = chains(arm), times(arm), curves(arm)[1], {}
    for c in L:
        # 操作ボーンが消された手足は、FK を正として作り直す
        if lost(arm, c):
            on[c["name"]] = [0.0]
            continue
        q = arm.pose.bones[c["ik"]]
        p = f'{q.path_from_id()}["IK"]', 0
        on[c["name"]] = [C[p].evaluate(t) for t in T] if p in C else [q["IK"]]
    A = [c for c in L if max(on[c["name"]]) > 0]
    S = {n: [] for n in bones(A)}
    for t in T if A else ():
        if len(T) > 1: sc.frame_set(math.floor(t), subframe=t % 1)
        for n, v in S.items(): v.append(np.array(arm.pose.bones[n].matrix, float))
    if A and len(T) > 1: sc.frame_set(math.floor(f), subframe=f % 1)
    for c in A:
        N = [c["up"], c["root"], *c["mids"], *([c["end"]] if c["turn"] else [])]
        for p, n in zip(N, N[1:]): put(arm, n, T, np.array(S[n]), np.array(S[p]), move=False)
    K = [n for n, v in on.items() if min(v) < 1]
    arm.update_tag()
    bpy.context.view_layer.update()
    if K: fit(arm, only=K)
    return len(T)


def busy(arm):
    """ボーンを直している途中か(編集モード・直立の表示・直した骨がまだ動きに反映されていない)。このときの姿勢を書き写すと、動きが壊れる。"""
    return arm.mode == "EDIT" or arm.data.pose_position == "REST" or any("rest" in b
        and np.abs(rest(b) - np.reshape(b["rest"], (4, 4))).max() > 1e-4 for b in arm.data.bones)


if __name__ == "__main__":
    A = [o for o in bpy.context.view_layer.objects if o.type == "ARMATURE" and CHAINS in o]
    o = bpy.context.view_layer.objects.active
    o = o if o in A else A[0] if A else None
    L = ["IK の付いた骨格がありません"] if not o else ["ボーンを直している途中です",
        "先に「ボーン調整」のタブの ▶ を押して、終えてください"] if busy(o) else [f"{sync(o)} コマの動きを書き写し、IK と FK をそろえました",
        "「IK」を切り替えても、姿勢は変わりません"]
    print(o.name if o else "", " / ".join(L))
    if not bpy.app.background:
        bpy.context.window_manager.popup_menu(lambda m, _: [m.layout.label(text=s) for s in L] and None, title="IK と FK",
            icon="CON_KINEMATIC")
