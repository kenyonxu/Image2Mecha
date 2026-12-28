"""骨格の表と、原画との対応点。Blender なしでも読める(fit.py と build.py の両方が使う)。
座標: 前 -Y, 上 +Z, 機体の左 +X, m。関節の回転は XYZ オイラー(度)。右側の部品は左側の X 反転。

書き換える順番
  1. joints()     関節の数と親子。BASE に寸法の目安(四面図から)
  2. landmarks()  部品の上の点が、原画のどこに写っているか。1 部品 3 点以上、全部で 30 点ほど。px は flow.py look で読む
  3. FREE         解く変数。迷ったら、原画で点を打てた関節の角度だけにする
  → flow.py fit で、カメラ・寸法・関節角がまとめて解ける(fit.json)"""
import pathlib
from comp import angles, saved
HERE = pathlib.Path(__file__).parent
FIT = saved(HERE / "fit.json")
BASE = dict(hip_x=.35, hip_z=1.20, chest_z=.30, sh_x=.62, sh_z=.55, one=1.0)  # 寸法の目安 m(四面図から)
# 寸法の動ける幅の倍率。部品を作り終えたら flow.py lock。解けた値を BASE に書いて .05 にし、合わせ直しても寸法が変わらないようにする
LOCK = 1.0
DIM = BASE | FIT.get("dim", {})  # 実際に使う寸法(fit.py が解いた値を優先)
SCALE = {n: "one" for n in ("pelvis", "chest", "hip", "knee", "ankle", "shoulder", "elbow")}  # 関節 → 部品の倍率(DIM の名前)
ANKLE_H = .20  # 足首の軸の高さ(足裏が地面に付くとき)


def joints(d=DIM):
    """(名前, 親, 親からの位置)。"""
    J = [("root", None, (0, 0, 0)), ("pelvis", "root", (0, 0, d["hip_z"])), ("chest", "pelvis", (0, 0, d["chest_z"]))]
    for s, g in (("L", 1), ("R", -1)):
        J += [(f"hip_{s}", "pelvis", (g * d["hip_x"], 0, 0)), (f"knee_{s}", f"hip_{s}", (0, -.06, -.5)),
            (f"ankle_{s}", f"knee_{s}", (0, .06, -.5)), (f"shoulder_{s}", "chest", (g * d["sh_x"], 0, d["sh_z"])),
            (f"elbow_{s}", f"shoulder_{s}", (0, .04, -.42))]
    return J


REST = {}  # 直立姿勢(書かない関節は 0 度)
POSE = angles(FIT.get("pose", {}))  # 原画の姿勢(fit.py が解く)


def landmarks():
    """[(関節, 名前, 部品座標 m, 原画 px, 重み)]。右側も、左側の図の座標のまま書く。"""
    return [
        # ("chest", "左目", (.18, -.36, .52), (640, 210), 1),
        # ("ankle_L", "つま先", (.0, -.42, -.12), (702, 980), 1),
    ]


def circles():
    """[(関節, 名前, 中心(部品座標 m か、寸法→座標 の関数), 軸, 原画での (左, 右, 上, 下) px, 重み)]。円盤は向きと奥行きを教える強い手がかり。"""
    return []


IMAGE = (HERE / "refs" / "original.png", __SIZE__)  # 原画(正方形に整えたもの)と一辺の px
CAM0 = __CAM0__  # カメラの初期値: 方位°(0=正面, 正=機体の左側から), 仰角°, ロール°, px/m, 横, 縦, 1/距離
CAM_PRIOR = {}  # カメラの目安。例 {0: (35, 3)} = 方位は 35°±3°
# 光: 太陽の (方位, 仰角, 強さ) と環境光。flow.py light が原画から解いて書く。ue = Unreal での環境光の倍率
LIGHT = dict(key=(-28, 52, 3.1), fill=1.0)
SHEETS = {}  # 関節 → 四面図の換算 (m/px, 原点の px 3 つ)。pick.py が図の px でも答えるようになる
ZOOM = {}  # match.py が拡大して並べる範囲。例 dict(head=(300, 0, 820, 520))
SHADOW = []  # 床の影など、輪郭の比較から外す多角形(px)
# 部品の中で、寸法に合わせて動く点。{(関節, 対応点の名): (前後 y に足す寸法の名, 上下 z に足す寸法の名)}。寸法は BASE の名前。足さない向きは None。関節の _L _R は付けない
SHIFT = {}
# 必要になったら書く設定(見本は projects/unit24/rig.py。ほかの機体が見本のものは、そう書いてある)
#   LOOSE = .06               四面図の形が原画と違ってよい幅 m。姿勢とカメラは、左右で同じ点の px のくい違いだけから決まる(biped)
#   SCALE の値を ("幅", "奥行き", "高さ") の 3 つ組にすると、四面図と原画の比率の違いを 3 方向別々に解ける。円盤や筒は、置き方を comp.true(倍率, M) に通すと真円のまま
#   COMP = {部位: dict(joint=関節, at=中心の部品座標, points=[対応点の名前], pair=左右対称か)}   部品の中の一部だけ、位置と大きさを原画に合わせる
#   ASYM = {"gun": "理由"}    左右でわざと違える関節と、その理由(tools/sides.py)。関節の中の一部だけなら、parts の with P.odd("理由"):
#   FOOT_TOL = .03            原画の足が完全に水平でないとき、足首の高さに許す幅 m
#   KEEP / DROP = [多角形]    機体の切り抜き(cutout.py)の手直し
#   HOLD = dict(item=..., hand=..., px=...)     手に持つ物の位置と、原画に写っている関節の px から、腕の角度を解く(tools/hold.py)
#   SQUARE = {"gun": dict(...)}         直角・左右対称の物の向きと寸法を、角の px から同時に解く(tools/square.py。unit09, unit44)
#   GRASP = grasp.hold(...)   手と握りの位置を計算で合わせる。手と銃の両方の部品が、これを読む(tools/grasp.py)
#   HANDS = dict(wrist_L=...)           原画に写っている手の形を解く(tools/handfit.py。unit44)
#   HEFT = dict(gun=3.3)      体積から出した重さと違う物の、見かけの比重。仮定なので、報告に書く(unit09)
#   bones.json                ボーンの置き方の手直し(rig.py の隣に置く。tools/bones.py)
#   LINK = {"kback_L": ("knee_L", .7)}  ほかの関節に連動して回る関節: {関節: (元の関節, 割合[, 定数 °])}。曲げると食い込む所に、間の部品として入れる(unit44 のひざの裏, unit09 の足首の輪)。plan.py では Body(joints, HEFT, rig.LINK) と linked(P, rig.LINK)
#   IK = dict(hand_L=dict(parent="grip"), foot=dict(fold=74))   IK の付け方(項目は tools/ik.py の find)。書かなくても、hip → … → ankle と shoulder → … → wrist には付く。fold = 引いたときに曲げてよい角度の上限。部品が食い込み始める角度は python tools/flex.py projects/<名> --fold で測れる(unit44)
#   BURY = {"hip": (12, "理由"), "wing+pauld": (6, "理由")}     動かしたときに、部品どうしが重なってよい深さ cm。つながった部品は子の関節の名前、離れた部品は 2 つを + でつなぐ。画で見て、自然だと確かめてから書く(tools/flex.py)
#   PHOTO_FREE, PHOTO_MARKS, PHOTO   同じ姿勢の写真が何枚かあるとき(measure/points.py)、その姿勢の解き方と答え(tools/silfit.py。dani, sasori)
#   PHOTO_ART = "写真の名"    原画が、その写真の 1 枚そのもののとき。landmarks()・FREE・CAM0 は要らない(dani)
#   FIT_LOCKED = "理由"       部位ごとに合わせ終えたら書く。以後、全体の解き直しはせず、名前を書いた関節・寸法だけを解く
# 解く変数: (種類, 名前, 成分, 初期値, ばらつきの目安)。dim=寸法 m, pose=角度°, foot=足の向き°(足裏は水平に保つ)
FREE = [("dim", k, 0, BASE[k], .08 * LOCK) for k in ("hip_x", "hip_z", "chest_z", "sh_x", "sh_z")] + [("pose", "pelvis", i, 0, 6)
    for i in range(3)] + [("pose", "chest", i, 0, 6) for i in range(3)]
for _s in "LR":
    FREE += [("pose", f"hip_{_s}", i, 0, 20) for i in range(3)] + [("pose", f"knee_{_s}", 0, 0, 20),
        ("foot", f"ankle_{_s}", 2, 0, 25)] + [("pose", f"shoulder_{_s}", i, 0, 25) for i in range(3)] + [("pose", f"elbow_{_s}", 0, 0, 25)]
