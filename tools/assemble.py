"""assemble.py — 関節の表(rig.joints())と部品の関数から、機体を組む。"""
import hashlib, importlib, json, os, pathlib, sys
import bpy
import numpy as np
import bones, deps, forge
from comp import scale
from forge import MISSES, Part


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def skeleton(joints, pose):
    """骨格(アーマチュア)を作り、姿勢を付ける。pose = {関節: (角度° 3 つ) か (角度° 3 つ, 位置のずれ m 3 つ)}。返り値 = {関節の名前: bones.Joint}。"""
    R = sys.modules.get("rig")
    J = bones.make(joints, getattr(R, "REST", {}), getattr(R, "POSE", {}), bones.load(R),
        f"{pathlib.Path(R.__file__).parent.name if R else 'mecha'}_rig")
    bones.pose(J, {n: pose.get(n, (0, 0, 0)) for n in J})
    return J


def materials():
    """材質の一式。機体のフォルダに palette.py があれば、その colors() で足す・上書きする。"""
    import finish
    M = finish.library()
    try:
        import palette
    except ImportError:
        return M
    return M | palette.colors()


def wanted(only=None):
    """作る関節を絞る。環境変数 PARTS=hip,knee でも指定できる。"""
    only = only or (set(os.environ["PARTS"].split(",")) if os.environ.get("PARTS") else None)
    return lambda n: not only or n.split("_")[0] in only


def _stamp(fn, extra=""):
    """部品の形を決めるもの(部品のファイル・道具・寸法・型紙)が変わったかを見分ける印。"""
    import rig
    P = pathlib.Path(rig.__file__).parent
    F = deps.closure([fn.__code__.co_filename, __file__], P, run=False)
    h = hashlib.sha1(deps.stamp([*F, P / "build.py", *sorted(P.glob("measure/*.json")), *sorted(P.glob("measure/*.npz"))],
            more=extra).encode())
    # 原画から採寸した部品(lens.py)は、カメラと姿勢が変われば形も変わる
    if any(f.name == "lens.py" for f in F):
        h.update(json.dumps(getattr(rig, "FIT", {}), sort_keys=True).encode())
    h.update(json.dumps(getattr(rig, "DIM", {}), sort_keys=True).encode())
    return P / "out" / "cache" / f"{h.hexdigest()[:16]}.npz"


def part(j, M, fn, scale=1, name=None):
    """関節 j に部品 fn(P) を作って付ける。元が変わっていなければ、前に作った形を使い回す(環境変数 NOCACHE=1 で毎回作る)。name=同じ関数で別の形を作るときの区別。"""
    R = j.name.endswith("_R")
    P = Part(j, M, R)
    f = _stamp(fn, f"{fn.__module__}.{fn.__qualname__}/{name}/{'R' if R else ''}")
    d = None
    if f.exists() and not os.environ.get("NOCACHE"):
        try:
            with np.load(f) as z: d = {k: z[k] for k in z.files}
            MISSES.extend(str(m) for m in d.pop("misses"))
        except Exception: d = None  # 書きかけ・壊れたファイルは作り直す
    if d is None:
        n = len(MISSES)
        forge.rng = np.random.default_rng(7)
        fn(P)
        d = P.pack()
        f.parent.mkdir(parents=True, exist_ok=True)
        t = f.with_suffix(f".{os.getpid()}.tmp")
        np.savez(open(t, "wb"), **d, misses=np.array(MISSES[n:], dtype=str))
        try: os.replace(t, f)
        except OSError: t.unlink(missing_ok=True)
    g = P.build(d)
    g.scale = np.broadcast_to(scale, 3).tolist()
    return g


def place(J, M, work, want=lambda n: True):
    """work = [(関節, 部品の関数, 倍率(1 つか、幅・奥行き・高さの 3 つ))]。右側(_R)は、左側の図のまま書いた部品を左右反転して置く。"""
    for n, fn, s in work:
        if want(n):
            part(J[n], M, fn, s)
    if MISSES:
        print("MISS 合計", len(MISSES))
    prune()
    bpy.context.view_layer.update()
    return J


def load(proj):
    """機体のフォルダの build.py(build.rig が、その rig.py)。"""
    sys.path.insert(0, str(proj))
    sys.modules.pop("build", None)
    return importlib.import_module("build")


def whole(work, pose="fit", only=None):
    """機体を 1 体組む。work = [(関節, 部品の関数)]。pose = "fit"(原画の姿勢 rig.POSE)・"rest"(直立・基準の立ち姿 rig.REST)・"photo"(採寸した写真の姿勢 rig.PHOTO)か、角度の表。
    only={"chest", ...} で一部の関節だけ。部品の倍率は rig.SCALE(comp.scale)。"""
    import rig
    if isinstance(pose, str):
        pose = getattr(rig, dict(fit="POSE", rest="REST", photo="PHOTO")[pose])
    reset()
    M = materials()
    return place(skeleton(rig.joints(), pose), M, [(n, fn, scale(rig, n.split("_")[0])) for n, fn in work], wanted(only))


def prune(keep=600):
    """使い回しの控えは、新しい 600 個だけ残す。同時に走る別の Blender が先に消したり読んだりしていても止まらない。"""
    L = []
    for p in (pathlib.Path(__file__).parents[1] / "projects").glob("*/out/cache/*.npz"):
        try: L.append((p.stat().st_mtime, p))
        except OSError: pass
    for _, p in sorted(L, key=lambda q: q[0])[:-keep]:
        try: p.unlink()
        except OSError: pass
