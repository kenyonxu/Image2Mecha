"""same.py — 道具やソースを直しても、機体の形・動き・カメラ・見た目(材質と光)が変わっていないかを確かめる。
  python tools/same.py [--since 版] [名前…]
        git の版(書かなければ HEAD = 最後のコミット)のソースで組んだ物と、いまのソースで組んだ物を比べる。名前を書かなければ全部の機体
        同じだった機体で、描く道具も同じなら、画や動画を作り直さなくてよいので、済んだ工程の記録(out/status.json)を、いまのソースの指紋に付け替える
頂点の並び順では比べない。Blender の bmesh は、同じソースでも実行のたびに並び順が変わることがある。頂点(位置と塗装の値)と面(中心・面積・材質)を点の集まりと見て、
いちばん近い相手までの差を測る。溝の線が 2 枚の面の境目に当たる所は並び順で .07mm ほど動くので、.1mm までは同じとみなす。"""
import argparse, json, os, pathlib, runpy, shutil, subprocess, sys
import numpy as np
H = pathlib.Path(__file__).resolve().parent
R = H.parent
# 同じとみなす差: 頂点 m, 面の中心 m(頂点が同じでも、平らな面の三角の割り方は並び順で変わる), 動き(角度 ° か位置 m)
NEAR, FACE, TURN = 1e-4, 2e-3, .02
# 組み上がる物が同じで、描く側の道具(右の列)も同じなら、結果も同じ工程。検査は、測り方が変わると結果も変わるので入れない
UNREAL = ("tools/ue.py", "tools/scene.py", "unreal/Content/Python/*.py", "unreal/Shaders/*.ush")
SEEN = dict(match=("tools/match.py",), bones=("tools/bones.py",), turn=("tools/render.py",),
    blend=tuple(f"tools/{n}.py" for n in ("film", "bones", "rebone", "ik")),
    ue=UNREAL, final=UNREAL)


def snap(proj, out, tools):
    """Blender の中で動く側。anim.py を描く直前まで走らせ、部品の形・全部のキー・物の位置を書き出す。"""
    sys.path[:0] = [str(proj), str(tools)]
    sys.argv = ["blender", "--", "--preview", "--list", "1"]
    import bpy, film
    from bpy_extras import anim_utils
    o = {}

    def get(c, k, n, t):
        v = np.empty(len(c) * n, t)
        c.foreach_get(k, v)
        return v

    def look(n):
        """節(材質・光・背景の計算の部品)に書いてある数。"""
        E = [[ord(c) for k in ("bl_idname", "operation", "blend_type") for c in getattr(n, k, "")]] + [np.ravel(v.default_value)
            for v in n.inputs
            if hasattr(v, "default_value") and not isinstance(v.default_value, (str, bpy.types.ID, type(None)))]
        if hasattr(n, "color_ramp"):
            E += [np.r_[c.position, c.color[:]] for c in n.color_ramp.elements]
        return E

    def shoot(a, sc, end, where, preview):
        for q in (*bpy.data.materials, *bpy.data.worlds, *bpy.data.node_groups):
            t = q if q.id_type == "NODETREE" else q.node_tree
            if t and q.users:
                o["見た目|" + q.name] = np.concatenate([[len(t.links)],
                        *(v for n in sorted(t.nodes, key=lambda n: n.name) for v in look(n))]).astype(float)
        for q in bpy.data.lights:
            o["見た目|" + q.name] = np.r_[q.energy, q.color[:], getattr(q, "angle", 0), getattr(q, "size", 0)]
        for g in bpy.data.actions:
            for s in g.slots:
                b = anim_utils.action_get_channelbag_for_slot(g, s)
                for f in b.fcurves if b else ():
                    o[f"キー|{g.name}|{s.identifier}|{f.data_path}|{f.array_index}"] = get(f.keyframe_points, "co", 2, float)
        for q in bpy.data.objects:
            if q.name.startswith("fx"): continue
            o["位置|" + q.name] = np.r_[np.ravel(q.matrix_local), q.hide_render].astype(float)
            if q.type != "MESH": continue
            m = q.data
            E = [get(m.vertices, "co", 3, float).reshape(-1, 3)]
            for t in sorted(m.attributes, key=lambda t: t.name):
                k, w = dict(FLOAT=("value", 1), FLOAT_COLOR=("color", 4), BYTE_COLOR=("color", 4)).get(t.data_type, (0, 0))
                if k and t.domain == "POINT" and not t.name.startswith("."):
                    E.append(get(t.data, k, w, float).reshape(-1, w) * .1)
            o["頂点|" + q.name] = np.hstack(E).astype(np.float32)
            o["面|" + q.name] = np.c_[get(m.polygons, "center", 3, float).reshape(-1, 3), get(m.polygons, "area", 1, float),
                get(m.polygons, "material_index", 1, float)].astype(np.float32)
    film.shoot = shoot
    runpy.run_path(str(proj / "anim.py"))
    np.savez(out, **o)


def compare(a, b):
    """→ (形の差 m, 動きと見た目の差, 違う物の名前)。"""
    from scipy.spatial import cKDTree as Tree
    near, turn, bad = 0.0, 0.0, sorted(set(a.files) ^ set(b.files))
    for k in sorted(set(a.files) & set(b.files)):
        x, y = a[k], b[k]
        if k[:2] in ("頂点", "面|"):
            if x.shape != y.shape:
                bad.append(f"{k} {len(x)} → {len(y)}")
                continue
            d = 0.0 if np.array_equal(x, y) else float(max(Tree(x).query(y)[0].max(), Tree(y).query(x)[0].max()))
            near, lim = (max(near, d), NEAR) if k[0] == "頂" else (near, FACE)
        else:
            if k.startswith("キー|"):  # 間引いたキーの数だけが違う曲線は、線の上の値で比べる
                p, q = x.reshape(-1, 2), y.reshape(-1, 2)
                u = np.union1d(p[:, 0], q[:, 0])
                x, y = (np.interp(u, *v.T) for v in (p, q))
            d = float(np.abs(x - y).max()) if x.shape == y.shape else np.inf
            turn, lim = max(turn, d), TURN if k[:2] in ("キー", "位置", "場面") else 1e-4
        if d > lim: bad.append(f"{k} {d:.1e}")
    return near, turn, bad


def git(*a, text=True):
    r = subprocess.run(["git", *a], cwd=R, capture_output=True)
    if r.returncode: sys.exit(r.stderr.decode("utf8", "replace"))
    return r.stdout.decode("utf8") if text else r.stdout


def link(a, b):
    """写しを増やさずに、同じファイルを置く。つなげない形式のドライブ(exFAT など)では、写す。"""
    try: os.link(a, b)
    except OSError: shutil.copy2(a, b)


def old(since, names, D):
    """フォルダ D に、版 since のソース一式を作る。いまのファイルをつなぎ、since から変わった物だけを git の中身に差し替える。"""
    want = ["flow.py", "tools", "unreal/Content/Python", "unreal/Shaders", *(f"projects/{n}" for n in names)]
    F = [pathlib.Path(f) for f in git("-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", *want).splitlines()]
    out = lambda f: f.parts[0] == "projects" and f.parts[2:3] == ("out",)
    gone = {pathlib.Path(q) for q in git("-c", "core.quotepath=off", "ls-files", "-o", "--exclude-standard", *want).splitlines()}
    was = {pathlib.Path(q): s for s, q in (l.split("\t", 1)
            for l in git("-c", "core.quotepath=off", "diff", "--no-renames", "--name-status",
                since, "--", *want).splitlines())}
    for f in {*F, *was}:
        if out(f) or f in gone or was.get(f) == "A": continue
        (D / f).parent.mkdir(parents=True, exist_ok=True)
        if f in was:
            (D / f).write_bytes(git("cat-file", "--filters", f"{since}:{f.as_posix()}", text=False))
        elif f.suffix in (".png", ".jpg", ".npz"): link(R / f, D / f)
        else: shutil.copy2(R / f, D / f)
    for n in names:  # 形の控えは、中身の指紋で引くので、版が違っても使い回せる
        c = pathlib.Path("projects") / n / "out" / "cache"
        (D / c).mkdir(parents=True, exist_ok=True)
        for f in (R / c).glob("*.npz"):
            if not f.name.startswith("same"): link(f, D / c / f.name)


def shot(proj, tools, f):
    """機体 1 つを組んで控える。→ 失敗したときの文(できたら空)"""
    f.parent.mkdir(parents=True, exist_ok=True)
    f.unlink(missing_ok=True)
    r = subprocess.run([sys.executable, str(H / "bl.py"), __file__, str(proj), str(f), str(tools)], capture_output=True, encoding="utf8",
        errors="replace")
    return "" if f.exists() else (r.stdout + r.stderr)[-1500:]


def main(names, since):
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    import deps, say
    names = names or sorted(p.parent.name for p in (R / "projects").glob("*/anim.py"))
    names = [n for n in names if subprocess.run(["git", "cat-file", "-e", f"{since}:projects/{n}/anim.py"], cwd=R,
            capture_output=True).returncode == 0
        or print(f"--  {n} は {since} に無い(新しい機体)")]
    sha = git("rev-parse", "--short=12", since).strip() + "_" + deps.stamp([H / "same.py"])[:6]  # 控えの取り方を直したら、取り直す

    def one(n):
        p, q, c = R / "projects" / n, D / "projects" / n, R / "projects" / n / "out" / "cache"
        a, b = c / f"same_{sha}.npz", c / "same_now.npz"
        for f in c.glob("same_*.npz"): f in (a, b) or f.unlink()
        for f, proj, tools in ((a, q, D / "tools"), (b, p, H)):
            if (f == b or not f.exists()) and (bad := shot(proj, tools, f)):
                return f"NG  {n} 組めない({'前の版' if f == a else 'いまのソース'})\n{bad}"
        with np.load(a) as x, np.load(b) as y: near, turn, bad = compare(x, y)
        s = p / "out" / "status.json"
        J, moved = json.loads(s.read_text(encoding="utf8")) if s.exists() and not bad else {}, []
        own = lambda r, k: deps.stamp([f for g in SEEN[k] for f in sorted(r.glob(g))])
        for k in SEEN:
            if k in J and J[k].get("key") and J[k]["key"] == deps.key(k, q, D / "tools") != deps.key(k, p) and own(D, k) == own(R, k):
                J[k]["key"] = deps.key(k, p)
                moved.append(k)
        if moved:
            s.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
        return (f"{'NG' if bad else 'OK'}  {n} 形の差 {near * 1000:.3f}mm  動き・見た目の差 {turn:.0e}" + (f"  作り直さなくてよい工程: {' '.join(moved)}"
                if moved else "")
            + "".join(f"\n      違う {b}" for b in bad[:12]))
    with tempfile.TemporaryDirectory(prefix=".same_", dir=R, ignore_cleanup_errors=True) as t:  # 控えをつなげるよう、同じドライブに作る
        D = pathlib.Path(t)
        old(since, names, D)
        with ThreadPoolExecutor(3) as E: L = list(E.map(one, names))
    print("\n".join(L))
    n = sum(q.startswith("NG") for q in L)
    print("不合格", n)
    sys.exit(n > 0)


if __name__ == "__main__":
    if "bpy" in sys.modules: snap(*map(pathlib.Path, sys.argv[sys.argv.index("--") + 1:]))
    else:
        a = argparse.ArgumentParser()
        a.add_argument("names", nargs="*")
        a.add_argument("--since", default="HEAD")
        a = a.parse_args()
        main(a.names, a.since)
