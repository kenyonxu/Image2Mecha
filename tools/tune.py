"""tune.py — 動きの計画(plan.py)の値を何通りか試して、部品どうしの食い込みがどう変わるかを 1 行ずつ比べる。flex.py で NG が出たあと、直す値を選ぶのに使う。plan.py は書き換えない。
  python tools/tune.py projects/<名> "pauld_L:shoulder_L,chest:pauld_L" 100-140/4
        式を書かなければ、関節の組ごとに、コマごとの深さと、いちばん深いコマで食い込んでいる部品(書いた行)
  python tools/tune.py projects/<名> "pauld_L:shoulder_L,chest:pauld_L" 100-140/4,220 "" "PAD=(0,0)" "PAD=(8,.05); LOW=.2"
        試す値ごとに 1 行: 組ごとのいちばん深い所(原画の姿勢より深くなった分 cm@コマ)、手が目標に届かない量 m、いちばん速い回転(°/コマ)。式は plan.py のいちばん外で決めている名前への代入。"" は変更なし
コマは 100-140/4(4 コマおき)や 100,104 のように書く。関節に /語 を付けると、書いた行か関数の名前にその語のある部品だけを見る(pauld_L/hanger:shoulder_L)。
コマを間引くと、山を見逃すことがある。決めた値は plan.py に書き、最後に flex.py と check_motion.py で全部のコマを確かめる。"""
import argparse, ast, contextlib, io, pathlib, subprocess, sys, types
H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import say


def frames(s):
    """「100-140/4,220」→ [100, 104, …, 140, 220]"""
    F = []
    for q in s.split(","):
        r, _, step = q.partition("/")
        a, _, b = r.partition("-")
        F += range(int(a), int(b or a) + 1, int(step or 1))
    return F


def variant(src, change):
    """plan.py の中身 src に、値の変更(例 "PAD=(5,.05); LOW=.2")を、その名前を決めている行のすぐ後へ差し込んだコード。後の行で、その値から計算している物も変わる。"""
    T = ast.parse(src)
    names = lambda n: {v.id for g in n.targets for v in ast.walk(g) if isinstance(v, ast.Name)} if isinstance(n, ast.Assign) else set()
    for n in ast.parse(change.strip()).body:
        k = [i for i, q in enumerate(T.body) if names(q) & names(n)]
        if not names(n) or names(n) - {v for i in k for v in names(T.body[i])}:
            raise SystemExit(f"plan.py のいちばん外で決めている名前への代入ではない: {ast.unparse(n)}")
        T.body.insert(k[-1] + 1, n)
    return compile(T, "plan.py", "exec")


def load(proj, change, J):
    """値を変えた plan。部品の重さも量り直す。"""
    m = types.ModuleType("plan")
    m.__file__ = str(proj / "plan.py")
    sys.modules["plan"] = m
    exec(variant((proj / "plan.py").read_text("utf8"), change), m.__dict__)
    m.B.weigh(J)
    return m


def tune(proj, pairs, F, tries):
    import numpy as np
    sys.path[:0] = [str(proj), str(proj / "parts")]
    import build, flex, rig
    T = [n for n, _, _ in rig.joints()]
    pairs = [[t.partition("/")[::2] for t in s.split(":")] for s in pairs]
    if bad := [j for s in pairs for j, _ in s if j not in T] or [s for s in pairs if len(s) != 2]:
        raise SystemExit(f"関節の組の書き方が違う: {bad}。関節は {' '.join(T)}")
    D = flex.gather(proj, T)
    J = build.build("fit")  # gather は機体を組み直すことがあるので、先に集める
    big = lambda j, w: [q for q in D[j] if w in q.src and np.ptp(q.X, axis=0).max() > .06]
    K = [(a, b, big(*a), big(*b)) for a, b in pairs]
    rel = lambda M, a, b: np.linalg.inv(M[a]) @ M[b]
    for e in tries or [""]:
        plan = load(proj, e, J)
        with contextlib.redirect_stdout(io.StringIO()): P, c = plan.frames()  # 計画が自分で出す検査の文は、ここでは要らない
        W0, W = plan.B.fk(rig.POSE), {f: plan.B.fk({**rig.POSE, **P[f - 1]}) for f in F}
        row = []
        for a, b, A, B in K:
            name = ":".join("/".join(filter(None, q)) for q in (a, b))
            L = flex.grow(A, B, {"": rel(W0, a[0], b[0]), **{str(f): rel(m, a[0], b[0]) for f, m in W.items()}})
            more = lambda r, f: 100 * (r.get(str(f), (0,))[0] - r.get("", (0,))[0])
            d = np.array([max([0.0, *(more(r, f) for *_, r in L)]) for f in F])
            i = int(d.argmax())
            row.append(f"{name} {d[i]:.1f}cm@{F[i]}")
            if tries: continue
            print(f"{name}  コマ:深さ cm  " + "  ".join(f"{f}:{v:.1f}" for f, v in zip(F, d)))
            for v, x, y in sorted(((more(r, F[i]), x, y) for _, x, y, r in L), key=lambda q: -q[0])[:6]:
                if v > .5: print(f"    コマ {F[i]}  {v:4.1f}cm  {x.m} {x.src}  ×  {y.m} {y.src}")
        if tries:
            far, w = np.max(c.get("grip", 0.0)), np.asarray(c["speed"])
            print(f"{e or '(変更なし)':40}  " + "   ".join(row) + f"   届かない {far:.3f}m   速さ {w.max():.1f}°@{int(plan.F[w.argmax()])}",
                flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("proj")
    a.add_argument("pairs")
    a.add_argument("frames")
    a.add_argument("tries", nargs="*")
    inside = "--" in sys.argv
    v = a.parse_args(sys.argv[sys.argv.index("--") + 1:] if inside else None)
    if inside: tune(pathlib.Path(v.proj), v.pairs.split(","), frames(v.frames), v.tries)  # Blender の中
    else:
        r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "tune.py"), str(pathlib.Path(v.proj).resolve()), v.pairs, v.frames,
                *v.tries], text=True, encoding="utf8", errors="replace", capture_output=True)
        print((r.stdout + r.stderr).strip())
        sys.exit(r.returncode)
