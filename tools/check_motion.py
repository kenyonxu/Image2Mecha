"""動きの検査(描画しない)。 python tools/bl.py tools/check_motion.py projects/<名前> [何コマおき=5]
  接地中の足が動かないか・床から浮いていないか / 足以外の部品が床に入らないか / 倒れないか(床反力の中心が足の範囲にあるか) / 脚が伸びきらないか / 1 コマの回転が速すぎないか / 歩きで手と足が逆に振れるか / ボーンに打ったキーが、FK でも IK でも計画どおりに再生されるか / IK で引いても手足が付いてくるか / 原画の姿勢で終わるなら、最後に止まっているか
部品どうしの食い込みは、flex.py が調べる(形を 1 つずつの閉じた塊で測るので、時間がかかる)。"""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).parent)]
import bpy
import numpy as np
A = sys.argv[sys.argv.index("--") + 1:]
proj = pathlib.Path(A[0]).resolve()
step = int(A[1]) if len(A) > 1 else 5
sys.path.insert(0, str(proj))
import build, film, ik, plan, tug
from proof import check, done


J = build.build("fit")
plan.B.weigh(J)
P, c = plan.frames()
P = [{**build.rig.POSE, **p} for p in P]
F, m = plan.F, c["margin"]
print(f"{len(F)} コマ ({len(F) / 24:.1f} 秒)")
check("接地中の足が動かない", c["slip"] < .001, f"最大のずれ {c['slip'] * 1000:.2f}mm")
check("倒れない(支点が足の範囲に入る)", m.min() >= 0,
    f"縁までの余裕 最小 {m.min() * 1000:.0f}mm(コマ {F[m.argmin()]})  平均 {m.mean() * 1000:.0f}mm")
check("脚が伸びきらない", c["reach"] < .995, f"最大 {c['reach'] * 100:.1f}%" + (f"(コマ {F[int(np.argmax(c['stretch']))]})"
        if len(c.get("stretch", ())) == len(F) else ""))
v = c["speed"]
check("回転が速すぎない", v.max() < 20, f"1 コマ最大 {v.max():.1f}°(コマ {F[v.argmax()]})")


def gait():
    """歩いている間、腰は同じ側の足と一緒に前へ出て、手は同じ側の足と逆に振れる(ねじりの釣り合い)。相関で見る。ほとんど動かない所(銃を持つ手など)は数えない。"""
    st = getattr(plan, "STEPS", None)
    if st is None or not st.plan: return [], "歩きなし"
    if set(plan.LEGS) != {"L", "R"}:
        return [], f"脚が {len(plan.LEGS)} 本なので見ない(倒れないかは、支点の検査で見る)"
    M = [plan.B.fk(P[i]) for i, f in enumerate(F) if f <= st.plan[-1][2]]
    y = lambda n: np.array([m[n][1, 3] for m in M])
    r = lambda a, b, lo: np.corrcoef(a, b)[0, 1] if min(a.std(), b.std()) > lo else None
    hip, foot = [{s: y(plan.LEGS[s][k]) for s in "LR"} for k in (0, 2)]
    d = foot["L"] - foot["R"]
    R = {"腰": (r(hip["L"] - hip["R"], d, .004), 1)}
    for s, g in (("L", 1), ("R", -1)):
        h = next((f"{k}_{s}" for k in ("wrist", "elbow") if f"{k}_{s}" in M[0]), None)
        if h and "chest" in M[0]:
            R["左手" if s == "L" else "右手"] = (r(y(h) - y("chest"), g * d, .02), -1)
    return [k for k, (v, g) in R.items() if v is not None and v * g < .2], " ".join(f"{k} {v:+.2f}" if v is not None else f"{k} 動かさない"
        for k, (v, g) in R.items()) + "(同じ側の足との相関。腰は +, 手は - が正しい)"


w, t = gait()
check("歩きで手と足が逆に振れる", not w, t)


def floor():
    """全コマで、部品ごとのいちばん低い点の高さ。形は、500 方向のいちばん外の点だけで足りる(誤差 1mm 未満)。"""
    a = np.arange(500) + .5
    q, w = np.arccos(1 - a / 250), np.pi * (1 + 5 ** .5) * a
    D = np.stack([np.cos(w) * np.sin(q), np.sin(w) * np.sin(q), np.cos(q)])
    G = {}
    for n, e in J.items():
        for o in (o for o in e.children if o.type == "MESH" and o.name.endswith("_geo")):
            V = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", V)
            V = V.reshape(-1, 3).astype(float) * np.array(o.scale)
            G[n] = V[np.unique((V @ D).argmax(0))]
    M = [plan.B.fk(p) for p in P]
    G = {n: V for n, V in G.items() if n in M[0]}
    return {n: np.array([(V @ m[n][2, :3]).min() + m[n][2, 3] for m in M]) for n, V in G.items()}, M


Z, M = floor()
st = getattr(plan, "FEET", getattr(plan, "STEPS", None))
feet = {}
for s, v in plan.LEGS.items():  # 足 = 足首と、その先に付く関節(つま先など)
    N = [v[2]] + [c.name for c in J[v[2]].children_recursive if c.name in Z]
    feet[s] = np.min([Z.pop(n) for n in N if n in Z], axis=0)
g = {s: z[[i for i, f in enumerate(F) if st is None or st.ground(s, f)]] for s, z in feet.items()}
check("接地中の足が床に付いている", all(np.abs(z).max() < .012 for z in g.values()),
    "  ".join(f"{s} 床から {z.min() * 1000:+.1f}〜{z.max() * 1000:+.1f}mm" for s, z in g.items()))
k = min(Z, key=lambda n: Z[n].min())
low = {n: z for n, z in (*Z.items(), *((f"足 {s}", z) for s, z in feet.items())) if z.min() < (-.012 if n.startswith("足 ") else -.003)}
check("床に入る部品が無い", not low,
    f"足以外でいちばん低いのは {k} の {Z[k].min() * 1000:.0f}mm(コマ {F[Z[k].argmin()]})" + "".join(f"\n    {n}: コマ {F[z.argmin()]} で {-z.min() * 1000:.0f}mm 沈む"
        for n, z in low.items()))
E = plan.B.fk(build.rig.POSE)
d = max(np.linalg.norm(M[-1][n][:3, 3] - E[n][:3, 3]) for n in E)
if d < .06 and len(F) > 12:
    q = np.array([m["chest" if "chest" in m else "pelvis"][:3, 3] for m in M[-12:]])
    check("最後に止まっている", np.ptp(q, axis=0).max() < .010,
        f"最後の 12 コマの胸の動き {np.ptp(q, axis=0).max() * 1000:.1f}mm  原画の姿勢との差 {d * 1000:.0f}mm")
film.keys(J, P, F)
arm = J["root"].rig
C = ik.chains(arm)


def replay():
    """ボーンに打ったキーを再生して、計画と比べる(保存する .blend の中身の検査)。差 = 関節の位置のずれ + 関節から 50cm 先での、向きのずれ。(差 m, 関節, コマ)"""
    e = (0.0, "", 0)
    d = lambda A, B: float(np.linalg.norm(A[:3, 3] - B[:3, 3]) + .5 * np.linalg.norm(A[:3, :3] - B[:3, :3], axis=0).max())
    for i in sorted({*range(0, len(F), step * 3), len(F) - 1}):
        bpy.context.scene.frame_set(int(F[i]))
        e = max([e, *((d(np.array(o.matrix_world), M[i][n]), n, int(F[i])) for n, o in J.items())])
    return e


for on in (1, 0) if C else (0,):
    for c in C: arm.pose.bones[c["ik"]]["IK"] = float(on)
    arm.update_tag()
    e = replay()
    check(f"ボーンのキーが計画どおりに再生される({'IK' if on else 'FK'})", e[0] < 1e-3,
        f"50cm 先でのずれ 最大 {e[0] * 1000:.3f}mm({e[1]} コマ {e[2]})  ボーン {len(J)} 本")
if C:
    for c in C: arm.pose.bones[c["ik"]]["IK"] = 1.0
    arm.update_tag()
    check("IK で引いても、手足が正しく付いてくる", *tug.ok(tug.tug(arm)))
done()
