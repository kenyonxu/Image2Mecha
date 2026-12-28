"""deps.py — 工程の結果が、どのファイルで決まるかを調べ、指紋を作る。指紋が前と同じなら、作り直さなくてよい(flow.py と assemble.py が使う)。
ファイルの一覧は手で書かない。import の文と、コードの中の道具の名前("sheet.py" のような文字列)をたどって集める。
Python のファイルは式の木で比べるので、注釈や改行だけの直しでは変わらない。"""
import ast, functools, hashlib, json, pathlib, re
T = pathlib.Path(__file__).resolve().parent
# 工程 → 始めに動くファイル(tools/ の物 / 機体の物)と、ほかに読む物
SHAPE, MOVE = ("build.py", "parts/*.py"), ("anim.py", "parts/*.py")
# 写真の姿勢には部品の輪郭も少し効くが、fit の数には入れない: 部品を 1 つ直すたびに全身の姿勢まで動くのを防ぐ。形を大きく変えたら flow.py fit <名>
STEPS = dict(fit=(("fit.py", "photos.py", "silfit.py"), ("rig.py",), ("refs/original.png", "measure/points.py", "refs/photos/*.png")),
    match=(("match.py",), SHAPE, ("refs/*.png", "refs/photos/*.png")),
    check=(("check.py", "sides.py", "loose.py"), SHAPE, ()), bones=(("bones.py",), SHAPE, ()), turn=(("render.py",), SHAPE, ()),
    anim=(("check_motion.py", "loose.py", "flex.py"), MOVE, ()), blend=((), MOVE, ()), gui=(("gui.py",), MOVE, ()),
    ue=(("ue.py",), MOVE, ("../../unreal/Content/Python/*.py", "../../unreal/Shaders/*.ush")))
STEPS["final"] = STEPS["anim"]
# rig.py の中で、その工程の結果を変えない名前(検査の決まりや、光など)
_LOOK = {"BURY", "ASYM"}
SKIP = dict(fit=_LOOK | {"LIGHT", "IK", "ZOOM", "HEFT"}, check={"LIGHT.ue"}, anim={"LIGHT.ue"}, ue=_LOOK,
    final=_LOOK) | {k: _LOOK | {"LIGHT.ue"} for k in ("match", "bones",
    "turn", "blend", "gui")}


def tree(n):
    """式の木を文字にする。Python の ast.dump は、空の欄を書くかどうかが版で違う(3.13 から書かない)ので、どの版でも同じになる物を使う。"""
    if isinstance(n, list): return "[" + ", ".join(map(tree, n)) + "]"
    if not isinstance(n, ast.AST): return repr(n)
    F = [(k, getattr(n, k, None)) for k in n._fields]
    return f"{type(n).__name__}({', '.join(f'{k}={tree(v)}' for k, v in F if v != [] and not (v is None and getattr(type(n), k, 0) is None))})"


@functools.lru_cache(None)
def _read(f, when, size, skip):
    """→ (中身の指紋, import している名前, 別のプログラムとして動かす道具の名前)"""
    b = f.read_bytes()
    if f.suffix != ".py": return hashlib.sha1(b).hexdigest(), set(), set()
    t = ast.parse(b)
    if skip:
        base = lambda n: next((v.id for v in ast.walk(n) if isinstance(v, ast.Name)), None)
        t.body = [n for n in t.body if not (isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
                and {base(g) for g in getattr(n, "targets", None) or [n.target]} <= skip)]
        for n in t.body:  # 環境光の倍率 LIGHT.ue は、Unreal の画だけを変える
            if isinstance(n, ast.Assign) and base(n) == "LIGHT" and isinstance(n.value, ast.Call) and "LIGHT.ue" in skip:
                n.value.keywords = [k for k in n.value.keywords if k.arg != "ue"]
    use, run = set(), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Import): use |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom): use.add((n.module or "").split(".")[0])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and re.fullmatch(r"\w+\.py", n.value):
            run.add(n.value[:-3])
    return hashlib.sha1(tree(t).encode()).hexdigest(), use, run


def read(f, skip=()):
    s = f.stat()
    return _read(f, s.st_mtime_ns, s.st_size, frozenset(skip))


def closure(starts, proj, tools=T, run=True):
    """starts から、使っている物をたどって届くファイル全部。同じ名前の物は、機体のフォルダにある方を取る。run = 別のプログラムとして動かす道具もたどる。"""
    out, todo = [], [pathlib.Path(f) for f in starts]
    while todo:
        f = todo.pop()
        if f in out or f == tools / "deps.py": continue  # このファイルは工程の名前を並べているだけで、結果を変えない
        out.append(f)
        todo += [g for n in read(f)[1] | (read(f)[2] if run else set())
            for g in [next((q for q in (proj / "parts" / f"{n}.py", proj / f"{n}.py", tools / f"{n}.py") if q.exists()), None)]
            if g]
    return sorted(out)


def data(proj):
    """部品が読む値: 解いた答え(fit.json など)と、型紙。"""
    return [f for g in ("*.json", "measure/*.json", "measure/*.npz") for f in sorted(proj.glob(g))]


def stamp(files, skip=(), more=""):
    """ファイルの名前と中身の指紋。置き場所や、渡す順にはよらない。"""
    L = sorted(f.name + read(f, skip if f.name == "rig.py" else ())[0] for f in files)
    return hashlib.sha1("\n".join([more, *L]).encode()).hexdigest()[:16]


def key(step, proj, tools=T):
    """機体 proj の工程 step の、いまの指紋。"""
    a, b, c = STEPS[step]
    F = closure([tools / n for n in a] + [f for g in b for f in sorted(proj.glob(g))], proj, tools)
    return stamp(F + ([] if step == "fit" else data(proj)) + [f for g in c for f in sorted(proj.glob(g))], SKIP.get(step, ()))


def fresh(step, proj, tools=T):
    """工程 step が、いまのファイルで済んでいるか。"""
    f = proj / "out" / "status.json"
    q = json.loads(f.read_text(encoding="utf8")).get(step) if f.exists() else None
    return bool(q and q["ok"] and q.get("key") == key(step, proj, tools))
