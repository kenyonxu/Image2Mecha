"""square.py — 直角・左右対称の機械(銃・箱・樋)の向きと寸法を、1 枚の絵の角の px から同時に解く。 python tools/square.py projects/<名> <表の名前>
解けたあとは、同じ条件のまま 1 点ずつ採寸できる(姿勢は動かさない)。答えは表の座標(横, 後ろ, 上) m。tools/straight.py の数値にそのまま使う:
  python tools/square.py projects/<名> gun --at "x=.077: 148,921 151,927; z=.138: 141,880; pair: 123,893 137,897; ring: 94,991 116,1002"
    x= y= z=  その平面の上にあるとして px を直す / pair  左(-x)の角と右(+x)の角の px → 半幅・後ろ・上(残りが大きければ、対の角ではない) / ring  前後の軸の円の、左右の輪郭の px → 後ろ・半径
根元と先端を結んだ線を軸の向きにすると、箱が段違いに並ぶぶんだけ曲がり、面に下ろした角がひし形になる。代わりに「どの箱も軸に直角で、中心の面について左右対称」を式で書き、px とのずれが最小になる向き・寸法を出す。
rig.py に表を書く:
  SQUARE = {"gun": dict(joint="gun", free="rx ry rz x0", start=dict(w1=(.05, .05)), pts='''
    前の箱 +w1 y1 z1 228,894.5              # 部品の名  x の式  y の式  z の式  px,py  [重み]。同じ名の寸法は同じ値になる。左右の対は +w1 と -w1 と書く
    前の箱 -w1 y1 z1+k*(y1-y0) 212,890 .7   # 式には四則が書ける(傾いた面など)。空白は入れない。x には、中心のずれ x0 が自動で足される
    @銃身 0 z5 r1 165,994 1                 # 前後の軸(y)の丸棒の輪郭:  x の式  z の式  半径  px,py  側(前へ進む向きの右=1, 左=-1)
    @円 .25 .05                             # 前後の軸の円が、短径/長径 .25(±.05)の楕円に見える
  ''')}
free = 動かしてよい向き(関節の x, y, z まわり)と中心のずれ x0。書かないものは、いまの姿勢のまま。start = 寸法の {名: (はじめの値, 動いてよい幅)}。
座標は関節の部品座標(m): 前 -Y、上 +Z。右側の関節(_R)なら、部品と同じ「左の座標」。解いた向きは POSE に、寸法は部品の数値に使う。
frame = 表の座標(横, 後ろ, 上)から部品座標への 4x4。部品の軸の取り方が違うときや、原点を銃口に置いて測りたいときに書く。"""
import pathlib, sys
import numpy as np
H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H))
TURN = ("rx", "ry", "rz", "x0")


def read(text):
    """表 → [(種類, 部品, 式の列, px, 重み・側・比)]。"""
    out = []
    for l in text.splitlines():
        q = l.split("#")[0].split()
        if not q: continue
        if q[0] == "@円": out.append(("ring", "円", (), (0, 0), (float(q[1]), float(q[2]))))
        else:
            out.append(("rod" if q[0][0] == "@" else "pt", q[0].lstrip("@"), tuple(compile(e, e, "eval") for e in q[1:4]),
                    tuple(float(v) for v in q[4].split(",")), float(q[5]) if len(q) > 5 else 1.0))
    return out


def solve(rig, joint, pts, free="rx ry rz x0", start=None, frame=None):
    """→ dict(R=表の座標(横, 後ろ, 上)の世界での新しい向き, pose=親から見た新しい角度°, dim=寸法, rms=px, err=[(部品, px, ずれ)], lens=Lens)。"""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from angle import eul
    from lens import Lens
    V = Lens(rig, joint)
    B0 = V.B.copy()
    s = np.linalg.norm(B0[:3, :3], axis=0) * (np.sign(np.linalg.det(B0[:3, :3])), 1, 1)
    A = B0[:3, :3] / s
    O = read(pts)
    start = start or {}
    free = free.split()
    M = np.eye(4) if frame is None else np.array(frame, float)
    X = lambda Q: np.asarray(Q, float) @ M[:3, :3].T + M[:3, 3]
    names = free + sorted({n for o in O for e in o[2] for n in e.co_names} - set(TURN))
    w0 = [start.get(n, (0, .3 if n in TURN else 3.0)) for n in names]
    v0, sd = np.array([a for a, _ in w0], float), np.array([b for _, b in w0], float)
    P = [o for o in O if o[0] == "pt"]

    def model(v):
        d = dict.fromkeys(TURN, 0.0) | dict(zip(names, map(float, v)))
        R = A @ Rotation.from_rotvec([d["rx"], d["ry"], d["rz"]]).as_matrix()
        V.B = B0.copy()
        V.B[:3, :3] = R * s
        ev = lambda E: [eval(e, {}, d) for e in E]
        r, info = [], []
        for o, c in zip(P, V.px(X(np.array([ev(o[2]) for o in P]) + (d["x0"], 0, 0))) if P else ()):
            e = c - o[3]
            r += list(e * o[4])
            info.append((o[1], o[3], e))
        for k, n, E, p, w in O:
            if k == "rod":
                x, z, h = ev(E)
                q = lambda *y: V.px(X([(x + d["x0"], t, z) for t in y]))
                a, b = q(0, -1)
                y = -((np.subtract(p, a) @ (b - a)) / ((b - a) @ (b - a)))
                m, b = q(y, y - .1)
                u = (b - m) / np.linalg.norm(b - m)
                e = np.subtract(p, m) @ (-u[1], u[0]) - np.sign(w) * h * s[1] * V.q[3]
                r.append(e)
                info.append((n, p, np.array((e, 0.0))))
            elif k == "ring": r.append((abs(R @ M[:3, 1] @ V.R[2]) - w[0]) / w[1])
        return np.array(r, float), info, R, d
    f = lambda v: np.r_[model(v)[0], (v - v0) / sd * .3]
    n = len(free)
    v = v0.copy()
    v[n:] = least_squares(lambda t: f(np.r_[v[:n], t]), v[n:], x_scale="jac").x  # まず寸法だけ、次に向きも一緒に
    v = least_squares(f, v, loss="soft_l1", f_scale=1.5, x_scale="jac").x
    _, info, R, d = model(v)
    V.B = B0
    L = eul(rig.POSE.get(joint, (0, 0, 0))) @ A.T @ R
    E = np.array([e for _, _, e in info])
    return dict(R=R @ M[:3, :3], pose=tuple(float(x) for x in np.degrees((np.arctan2(L[2, 1], L[2, 2]), -np.arcsin(np.clip(L[2, 0], -1, 1)),
                np.arctan2(L[1, 0], L[0, 0])))), dim={k: d[k] for k in names}, rms=float(np.sqrt((E ** 2).sum(1).mean())), err=info, lens=V)


def seen(V, R):
    """向き R(列 = 横・後ろ・上)を、画面での向きにする: 前の向き (u, v) px、手前へ傾く角 °、上の面から横の面へ見ている向きの角 °。"""
    f = -R[:, 1]
    x, y, d = V.R
    l = np.array((f @ x, -(f @ y)))
    return l / np.linalg.norm(l) * 100, float(np.degrees(np.arcsin(f @ d))), float(np.degrees(np.arctan2(R[:, 0] @ d, R[:, 2] @ d)))


def probe(rig, t, text):
    """いまの姿勢のまま、原画の px を表の座標(横, 後ろ, 上)に直して表示する。"""
    from scipy.optimize import least_squares
    from lens import Lens
    V = Lens(rig, t["joint"])
    F = np.array(t.get("frame", np.eye(4)), float)
    I = np.linalg.inv(F)
    to = lambda *q: V.px(np.array(q, float) @ F[:3, :3].T + F[:3, 3])
    m = abs(np.linalg.det(V.B[:3, :3])) ** (1 / 3) * V.q[3]
    near = lambda f, x0: least_squares(f, x0)
    for q in filter(str.strip, text.split(";")):
        a, b = q.split(":")
        a = a.strip()
        P = [np.array([float(v) for v in p.split(",")]) for p in b.split()]
        if a == "pair":
            for l, r in zip(P[::2], P[1::2]):
                o = near(lambda v: np.r_[to((-v[0], v[1], v[2]))[0] - l, to((v[0], v[1], v[2]))[0] - r], (.05, .5, .1))
                print(f"  対 {l[0]:g},{l[1]:g} | {r[0]:g},{r[1]:g}: 半幅 {o.x[0]:.4f}  後ろ {o.x[1]:.3f}  上 {o.x[2]:.3f}   残り {np.abs(o.fun).max():.1f}px" + ("  ← 対の角ではなさそう"
                        if np.abs(o.fun).max() > 2.5 else ""))
        elif a == "ring":
            for l, r in zip(P[::2], P[1::2]):
                o = near(lambda v: to((0, v[0], 0))[0] - (l + r) / 2, (.1,))
                print(f"  円 {l[0]:g},{l[1]:g} | {r[0]:g},{r[1]:g}: 後ろ {o.x[0]:.3f}  半径 {np.linalg.norm(r - l) / 2 / m:.4f}")
        else:
            k, v = a.split("=")
            i = "xyz".index(k)
            e = np.eye(3)[i]
            X = V.on(F[:3, :3] @ e, F[:3, :3] @ e * float(v) + F[:3, 3], *P)
            print(f"  {k}={float(v):g}  " + "  ".join(f"{p[0]:g},{p[1]:g} → ({', '.join(f'{c:.3f}' for c in I[:3, :3] @ x + I[:3, 3])})"
                    for p, x in zip(P, X)))


if __name__ == "__main__":
    from fit import load
    rig = load(sys.argv[1])
    t = dict(rig.SQUARE[sys.argv[2]])
    if "--at" in sys.argv:
        probe(rig, t | {"joint": t.get("joint", sys.argv[2])}, sys.argv[sys.argv.index("--at") + 1])
        sys.exit()
    j = t.pop("joint", sys.argv[2])
    q = solve(rig, j, **t)
    l, a, b = seen(q["lens"], q["R"])
    by = {}
    print(f"{len(q['err'])} 点  ずれ RMS {q['rms']:.2f}px")
    [by.setdefault(n, []).append((float(np.linalg.norm(e)), p, np.round(e, 1).tolist())) for n, p, e in q["err"]]
    for n, L in by.items():
        L.sort(key=lambda t: -t[0])
        print(f"  {n:8} {len(L):2} 点  平均 {np.mean([t[0] for t in L]):.2f}px" + "".join(f"  ({p[0]:g},{p[1]:g}) {e}"
                for r, p, e in L[:4] if r > 1))
    print("寸法 m  " + "  ".join(f"{k}={v:.4f}" for k, v in q["dim"].items() if k not in TURN[:3]))
    print("いまの姿勢からの回転 " + (" ".join(f"{k} {np.degrees(q['dim'][k]):+.2f}°" for k in TURN[:3] if k in q["dim"])
            or "なし(向きは固定)"))
    print(f"POSE[\"{j}\"] の角度 = ({', '.join(f'{v:.2f}' for v in q['pose'])})   画面では 前=({l[0]:.2f}, {l[1]:.2f}) 手前へ {a:.2f}° 上の面から横の面へ {b:.2f}°")
