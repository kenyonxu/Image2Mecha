"""ボーンを直すスクリプト
上の ▶ を押すたびに、1 と 2 を行き来する。

1. ▶ を押す
 ・機体がまっすぐ立ち、骨と部品が重なる
 ・編集モードに入るので、骨を好きに直す
 ・右上の X を入れると、左右が鏡写しで動く
 ・IK の操作ボーンは、直す間は隠れる

2. 直したら、もう一度 ▶ を押す
 ・付いている動きが、直した骨に合わせて
  書き直され、元の姿勢に戻る
 ・IK も、直した骨に合わせて作り直される
 ・部品の形・位置・動きは変わらない

次に組み直すときにも使うには、
.blend を別の名前で保存して
python flow.py bones 機体名 保存した.blend

(この文章の元は tools/rebone.py)"""
import json, math
import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Vector
# 連動するボーンに付いている制約の名前(tools/bones.py の link) / この .blend に入っている、IK の道具の名前(元は tools/ik.py)
LINK, TOOL = "連動", "IKとFKをそろえる.py"
# 機体の骨。IK のために足したボーンは、機体の骨に合わせて作り直すので、数えない
own = lambda arm: [b for b in arm.data.bones if "ik" not in b]


def remember(arm):
    """いまのボーンの基準の向きを控える(直したあとに、どれだけ変わったかを知るため)。"""
    for b in own(arm): b["rest"] = [x for r in b.matrix_local for x in r]


def moved(arm):
    """控えた置き方から変わった骨 {名前: 控えた行列}。0.1mm 未満は直していない(親を直すと、その先のボーンも丸めで 0.01mm ほど変わる)。"""
    R = {b.name: Matrix([list(b["rest"])[i:i + 4] for i in (0, 4, 8, 12)]) for b in own(arm) if "rest" in b}
    return {n: A for n, A in R.items() if max(abs(x) for r in A.inverted() @ arm.data.bones[n].matrix_local - Matrix() for x in r) >= 1e-4}


def place(arm, R):
    """骨の置き方を R = {名前: (行列, 長さ)} にする。"""
    a = arm.data
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    x, a.use_mirror_x = a.use_mirror_x, False
    for n, (M, l) in R.items():
        e = a.edit_bones[n]
        e.matrix = M
        e.length = l
    a.use_mirror_x = x
    bpy.ops.object.mode_set(mode="OBJECT")


def tied(arm):
    """曲がる軸(X)を変えられない骨: 連動する骨、その元の骨、二重関節の 2 本(歯車でつながったように、いつも同じ比で回る)。"""
    return {n for q in arm.pose.bones if LINK in q.constraints for n in (q.name, q.constraints[LINK].subtarget)} | {n
        for c in json.loads(arm.get("ik_chains", "[]")) if c.get("gear") for n in c["mids"]}


def hinge(arm, A):
    """直した骨 A のうち、tied の骨の曲がる軸を、直す前の向きに戻す(先は、軸に直角な所へ動く)。軸がずれると、つながった骨の回り方が変わってしまうため。返り値 = 軸が 1° を超えて変わっていた骨。"""
    R, off = {}, []
    for n in sorted(tied(arm) & set(A)):
        b = arm.data.bones[n]
        x, y = A[n].col[0].xyz, b.matrix_local.col[1].xyz
        y = y - x * x.dot(y)
        y = (y if y.length > .3 else A[n].col[1].xyz).normalized()
        M = Matrix((x, y, x.cross(y))).transposed().to_4x4()
        M.translation = b.head_local
        R[n] = M, b.length
        if x.angle(b.matrix_local.col[0].xyz) > math.radians(1): off.append(n)
    if R: place(arm, R)
    return off


def rebone(arm):
    """控えた向きから変わったボーンの、キーとポーズを書き直す。返り値 = 直したボーンの名前。
    基準の向きが A から B に変わったら、D = A⁻¹B。ポーズの行列 m を D⁻¹ m D に置き換えると、部品の動きは変わらない。"""
    if arm.mode == "EDIT":
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="OBJECT")
    hinge(arm, moved(arm))
    A = moved(arm)
    ad, done = arm.animation_data, []
    bag = anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot) if ad and ad.action else None
    for b in (arm.data.bones[n] for n in A):
        D = A[b.name].inverted() @ b.matrix_local
        q = arm.pose.bones[b.name]
        quat = q.rotation_mode == "QUATERNION"
        turn, move = [q.path_from_id(k) for k in ("rotation_quaternion" if quat else "rotation_euler", "location")]
        n = 4 if quat else 3
        Di = D.inverted()
        C = {(p, i): bag.fcurves.find(p, index=i) if bag else None for p, k in ((turn, n), (move, 3)) for i in range(k)}
        T = sorted({round(k.co.x, 3) for c in C.values() if c for k in c.keyframe_points})
        now = {turn: list(q.rotation_quaternion if quat else q.rotation_euler), move: list(q.location)}
        R, L, last = [], [], None

        def swap(r, l, last):
            """(回転, 位置) → 直したあとのボーンでの (回転, 位置)。"""
            if quat:
                from mathutils import Quaternion
                m = Quaternion(r).to_matrix().to_4x4()
            else: m = Euler(r, q.rotation_mode).to_matrix().to_4x4()
            m = Di @ Matrix.Translation(l) @ m @ D
            e = m.to_quaternion() if quat else m.to_euler(q.rotation_mode, last) if last else m.to_euler(q.rotation_mode)
            if quat and last and last.dot(e) < 0: e = -e
            return e, m.translation.copy()

        for t in T:
            g = lambda p, k: [C[p, i].evaluate(t) if C[p, i] else now[p][i] for i in range(k)]
            last, l = swap(g(turn, n), g(move, 3), last)
            R.append(list(last))
            L.append(list(l))
        e, l = swap(now[turn], now[move], None)
        setattr(q, turn.rsplit(".", 1)[1], e)
        q.location = l
        for p, k, X in ((turn, n, R), (move, 3, L)):
            if not T or p == move and not any(C[move, i] for i in range(3)) and max(abs(x) for r in L for x in r) < 1e-6:
                continue
            for i in range(k):
                c = C[p, i] or bag.fcurves.new(p, index=i, group_name=b.name)
                y = [r[i] for r in X]
                same = max(y) - min(y) < 1e-7
                F = T[:1] if same else T
                c.keyframe_points.clear()
                c.keyframe_points.add(len(F))
                c.keyframe_points.foreach_set("co", [x for t, v in zip(F, y) for x in (t, v)])
                c.keyframe_points.foreach_set("interpolation", [1] * len(F))
                c.update()
        done.append(b.name)
    remember(arm)
    bpy.context.view_layer.update()
    return done


def uneven(arm):
    """左右で置き方が違うボーン(名前の _L を除いた部分)。鏡写し(X)を入れて片側を動かすと、反対側はその鏡写しの位置にそろい、元の置き方が失われる。"""
    B = {b.name: b for b in own(arm)}
    P = [(b, B[b.name[:-1] + "R"]) for b in B.values() if b.name.endswith("_L") and b.name[:-1] + "R" in B]
    far = lambda p, q: (Vector((-p.x, p.y, p.z)) - q).length
    return [b.name[:-2] for b, c in P if max(far(b.head_local, c.head_local), far(b.tail_local, c.tail_local)) > 1e-3]


def tool(arm):
    """IK の道具(tools/ik.py)。IK の付いていない骨格なら None。"""
    if "ik_chains" not in arm: return None
    if TOOL in bpy.data.texts: return bpy.data.texts[TOOL].as_module()
    import ik
    return ik


def turn(arm):
    """▶ 1 回ぶん。骨と部品が重なる姿勢(直立)にして編集モードに入る ⇄ 直した骨を動きに反映して、元の姿勢に戻す。返り値 = 画面に出す文。
    編集モードの骨は、いつも直立の向きで表示される。機体も直立にしないと、骨だけが離れた所に見えて直せない。"""
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    if arm.mode != "OBJECT": bpy.ops.object.mode_set(mode="OBJECT")
    a, k, A = arm.data, tool(arm), moved(arm)
    up = a.pose_position == "REST"
    new = {n: (a.bones[n].matrix_local.copy(), a.bones[n].length) for n in A}
    say = []
    # 骨を直すと、IK は FK のキーから作り直される。IK で動かした分が消えないように、先に FK へ写しておく。▶ を押さずに直してあった骨は、その間だけ元の置き方に戻す
    if k and not up:
        if new: place(arm, {n: (A[n], l) for n, (_, l) in new.items()})
        if k.loose(arm) or k.apart(arm):
            k.sync(arm)
            say = ["IK で動かした分は、FK のキーにも写しました"]
        if new: place(arm, new)
    off = hinge(arm, A)
    N = rebone(arm)
    L = [c["name"] for c in k.chains(arm) if k.bones([c]) & set(N)] if k and N else []
    [setattr(a.collections[g], "is_visible", bool(N or up)) for g in ("IK",) if g in a.collections]
    if N or up:
        a.pose_position = "POSE"
        if L: k.fit(arm, only=L)
        return [f"{len(N)} 本のボーンに合わせて、動きを書き直しました" if N else "変わったボーンはありません",
            *([", ".join(N[:6]) + (" …" if len(N) > 6 else "")] if N else []), *([f"IK も作り直しました: {' '.join(L)}"] if L else []),
            *([f"曲がる軸(X)は元に戻した骨: {' '.join(off)}(ほかの骨と連動しているため)"] if off else []), "元の姿勢に戻しました"]
    a.pose_position = "REST"
    bpy.ops.object.mode_set(mode="EDIT")
    U = uneven(arm)
    X = a.use_mirror_x
    return ["骨と部品を重ねました(編集モード)", *say, f"左右の鏡写しは{'入' if X else '切'}(右上の X で切り替え)",
        *([f"左右で違う骨: {' '.join(U)}" + (" ← 動かすと左右がそろいます" if X else "")] if U else []),
        "直し終えたら、もう一度 ▶ を押してください"]


if __name__ == "__main__":
    A = [o for o in bpy.context.view_layer.objects if o.type == "ARMATURE" and any("rest" in b for b in o.data.bones)]
    o = bpy.context.view_layer.objects.active
    o = o if o in A else A[0] if A else None
    L = turn(o) if o else ["調整できる骨格がありません"]
    print(o.name if o else "", " / ".join(L))
    if not bpy.app.background:
        bpy.context.window_manager.popup_menu(lambda m, _: [m.layout.label(text=s) for s in L] and None, title="ボーンの調整",
            icon="ARMATURE_DATA")
