"""flow.py — 1 枚の絵からメカを作る工程を、順に呼べる 1 本のコマンドにまとめたもの。Image2Mecha/ で実行する。

  python flow.py new    <名> <原画>              1. 新しい機体のフォルダを作る(雛形つき)
  python flow.py views  <名> [部位=説明 ...]     2. 四面図を画像生成で描いてもらう(原画は OpenAI に送られ、Codex の利用枠を使う)。--api = LLM を通さず、画像 API を直接呼ぶ(要 OPENAI_API_KEY。API の料金がかかる)
  python flow.py trace  <名> [図 ...]            2b. 原画の機体を切り抜き、四面図の線から型紙(板の輪郭・分割線・ボルト)を起こす。番号入りの地図 out/pattern/
  python flow.py look   <名> [x0,y0,x1,y1]       3. 原画に座標の目盛りを重ねる(rig.py に書く対応点を読むため)
  python flow.py fit    <名>                     4. 原画から、カメラ・寸法・関節角をまとめて解く。採寸した写真(measure/points.py)があれば、写真のカメラ・点の位置・姿勢も解く
  python flow.py part   <名> [部品 ...]          5. 部品を四面図と比べる(省略すると全部を並列に)
  python flow.py hero   <名> 部品 [方位,仰角 ...]  5b. 部品 1 つを好きな向きから大きく描く(out/hero_<部品>.jpg)。部品の代わりに build と書くと全身
  python flow.py match  <名> [版]                6. 原画と同じカメラで描いて重ねる(版の例: v03。段階の記録になる。next と書くと、次の番号)
  python flow.py light  <名> [sun=.25]           6b. 原画から光の強さを解いて、rig.py の LIGHT に書く(sun = 太陽の強さの倍率を決めて、環境光だけを解く)。ue と書くと、Unreal での環境光の倍率を解いて書く
  python flow.py lock   <名>                     6c. 部品を作り終えたら。解けた寸法を rig.py の BASE に書き写し、合わせ直しても寸法が動かないようにする
  python flow.py check  <名>                     7. 形の検査(左右対称・接地・重心・面の裏返り・飛ばした部品・宙に浮いた部品)
  python flow.py bones  <名> [直した.blend]      7b. 骨格(アーマチュア)の図と一覧。Blender で直したボーンを読み取って bones.json に残す
  python flow.py turn   <名>                     8. 4 方向の画、360° 動画、段階の比較
  python flow.py anim   <名>                     9. 動きの検査と一覧の画。検査は 3 つ: 動き(IK を含む)/ 途中で離れる部品 / 動かしたときに食い込む部品(画で見るには python tools/flex.py projects/<名> --draw)。--final で、本番の mp4 と .blend を Blender で描く(Unreal が無いとき)
  python flow.py blend  <名>                     9b. .blend だけを保存し直す(動画は描かない。bones.json を直したあとなどに)
  python flow.py ue     <名> [コマ ...]          10. Unreal Engine 5.8 で見る。形・動き・材質・カメラ・光・煙を書き出してエディタに入れ、本番と同じ光と影で再生する。エディタが開いていれば、変わった物だけを入れ替える。コマの番号を書くと、窓を出さずにそのコマだけを描く(out/ue.jpg)。shots と書くと、場面ごとの真ん中・発射・最後のコマを選んで描く
                        --final = 動きの検査をして、本番の mp4 を描く   --fresh = エディタで手で直したレベルとシーケンスも作り直す(直した物は写しを残す)
  python flow.py gui    <名>                     11. 保存した .blend を画面で開き、ボーンを直す手順と IK で動かす手順を、模擬のマウスとキーで試す(20 秒ほどウィンドウが開く)
  python flow.py all    <名>                     部品や動きを直したあとの作り直し。4 と 6〜11 のうち、元のファイルが変わった工程だけを順に実行し、最後に作例の一覧も直す(--again = 全部やり直す)
  python flow.py status <名>                     どこまで済んだか、どれが古くなったか、次に何をするか
  python flow.py env                             要る物(Blender・ffmpeg・Python の部品など)が、この PC にそろっているか。足りない物は入れ方を出す
  python flow.py leak [--all]                    リポジトリに、この PC だけのパスや、鍵・パスワードが入っていないか。--all = 過去のコミットの物も全部
  python flow.py clean [--dry]                   作り直せる途中の物を消して、場所を空ける。--dry = 消さずに大きさだけ
  python flow.py test                            道具そのものの検査(と leak)。test all = tools/ を直したあとの確認を全部: 道具の検査 → 形と動きが前のコミットと同じか(tools/same.py)→ 全部の機体の check と anim
  python flow.py <工程> all                      その工程を、全部の機体で実行して、結果を 1 行ずつ出す(例: check all, status all)。flow.py all だけなら、全部の機体の作り直し
  python flow.py gallery                         完成した機体を 1 枚に並べ(projects/gallery.jpg)、README の作例の表を測った値に直す
  python flow.py pick   <名> ...                 採寸: 原画の px を部品の寸法に直す(平面 / stereo / edge / draw / disc。使い方は tools/pick.py)

部品の形(projects/<名>/parts/*.py)と骨格の表(rig.py)を書くのは Claude の仕事。Claude Code で「この絵を立体化して」と頼むと、
スキル image-to-mecha がこの順に進める。"""
import argparse, json, pathlib, re, shutil, subprocess, sys, time
H = pathlib.Path(__file__).resolve().parent
T = H / "tools"
PY = sys.executable
sys.path.insert(0, str(T))
import deps, pc, say
from ver import ver, versions
QUIET = re.compile(r"^\s*$|^Info: Saved")


def go(jobs, cwd=H, brief=()):
    """[(名前, コマンド)] を同時に走らせ、終わったものから結果を表示する。全部成功なら True。brief = 成功したら、最後の行だけを出す物の名前。"""
    P = [(n, subprocess.Popen([str(x) for x in c], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8",
                errors="replace"), time.time()) for n, c in jobs]
    ok = True
    logs = {}
    for n, p, t in P:
        out = p.communicate()[0]
        L = [l for l in out.splitlines() if not QUIET.search(l)]
        q = [float(m[1]) for m in (re.fullmatch(r"コマ \d+  ([\d.]+)秒", l) for l in L) if m]
        L = [l for l in L if not l.startswith("コマ ")] + ([f"{len(q)} コマを描いた(1 コマ平均 {sum(q) / len(q):.1f} 秒)"] if q else [])
        logs[n] = out = "\n".join(L)
        ok &= p.returncode == 0
        print(f"── {n}  {time.time() - t:.0f} 秒 {'' if p.returncode == 0 else '【失敗】'}\n{L[-1] if L and n in brief and p.returncode == 0 else out[-3500:]}",
            flush=True)
    return ok, logs


bl = lambda script, *a: [PY, T / "bl.py", script, *a]


class Project:
    def __init__(s, name):
        s.name, s.dir = name, H / "projects" / name
        s.out = s.dir / "out"
        s.log = s.out / "status.json"
        if not s.dir.exists():
            sys.exit(f"projects/{name} がありません。先に python flow.py new {name} <原画>")
        s.begin()

    def begin(s):
        """工程を始める前の、元のファイルの指紋を控える(途中で直されたら、その結果は古い物として扱う)。"""
        s.keys = {k: deps.key(k, s.dir) for k in deps.STEPS} if (s.dir / "rig.py").exists() else {}

    def note(s, step, ok, text=""):
        """工程の結果を残す(status で読む)。"""
        s.out.mkdir(exist_ok=True)
        J = s.read()
        J[step] = dict(ok=bool(ok), when=time.strftime("%Y-%m-%d %H:%M"), text=text) | ({"key": s.keys[step]} if step in s.keys else {})
        s.log.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf8", newline="\n")
        return ok

    def read(s, f=None):
        f = f or s.log
        return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}


def new(name, image):
    from PIL import Image
    d = H / "projects" / name
    if d.exists():
        sys.exit(f"projects/{name} は既にあります(上書きしません)")
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", name) or name == "all":
        sys.exit("名前は半角の英数字にしてください(Blender とファイル名で使うため。all は「全部の機体」の意味なので使えません)")
    im = Image.open(image).convert("RGB")
    S = max(im.size)
    sq = Image.new("RGB", (S, S), im.getpixel((3, 3)))
    sq.paste(im, ((S - im.width) // 2, (S - im.height) // 2))
    shutil.copytree(T / "template", d, ignore=shutil.ignore_patterns("__pycache__"))
    (d / "refs").mkdir()
    sq.save(d / "refs" / "original.png")
    shutil.copy(image, d / "refs" / ("source" + pathlib.Path(image).suffix))
    cam = [30.0, 8.0, 0.0, round(S * .86 / 2.5, 1), 0.0, .72, .04]
    r = d / "rig.py"
    r.write_text(r.read_text(encoding="utf8").replace("__SIZE__", str(S)).replace("__CAM0__", repr(tuple(cam))),
        encoding="utf8", newline="\n")
    json.dump(dict(camera=cam, size=S, dim={}, pose={}, rms_px=None), open(d / "fit.json", "w", newline="\n"), indent=1)
    p = Project(name)
    p.note("new", True, f"原画 {im.width}x{im.height} → {S}px の正方形")
    print(f"作りました: {d}\n次: python flow.py views {name} torso=胴体と頭だけ leg=左脚だけ arm=左腕だけ")


def views(p, specs, api=False):
    jobs = []
    for s in specs or ["whole=機体全体"]:
        k, _, t = s.partition("=")
        jobs.append((f"四面図 {k}", [PY, T / "views.py", "--image", p.dir / "refs/original.png", "--part", t or k, "--out",
                    p.dir / "refs" / k / "views.png", *(["--api"] if api else [])]))
    print(f"原画を OpenAI({'画像 API' if api else 'Codex の画像生成'})へ送ります。1 枚あたり 1〜3 分かかります。", flush=True)
    ok, _ = go(jobs)
    return p.note("views", ok, " ".join(sorted(q.parent.name for q in p.dir.glob("refs/*/views.png"))))


def trace(p, names):
    ok, _ = go([("切り抜き", [PY, T / "cutout.py", p.dir]), ("なぞり", [PY, T / "pattern.py", p.dir, *names])])
    print(f"見る: {p.out / 'mask.jpg'}  {p.out / 'pattern'}")
    return p.note("trace", ok, " ".join(sorted(q.stem for q in p.dir.glob("measure/*.json"))))


def hero(p, name, *views):
    src = p.dir / "build.py" if name == "build" else p.dir / "parts" / f"{name}.py"
    o = p.out / f"hero_{name}.jpg"
    p.out.mkdir(exist_ok=True)
    ok, _ = go([(name, [PY, T / "hero.py", src, o, *(views or ("37,12", "150,12"))])])
    return ok


def look(p, box=None):
    from PIL import Image
    f = p.dir / "refs/original.png"
    w, h = Image.open(f).size
    box = box or f"0,0,{w},{h}"
    b = list(map(int, box.split(",")))
    p.out.mkdir(exist_ok=True)
    o = p.out / "look.jpg"
    ok, _ = go([("目盛り", [PY, T / "grid.py", f, o, ",".join(map(str, b))])])
    return ok


def fit(p, only=()):
    """原画の姿勢を解く。採寸した写真があれば、その姿勢も。only = 解き直す関節や寸法の名前(原画 1 枚から解く機体で、一部だけを解くとき)。"""
    from fit import load
    art = getattr(load(p.dir), "PHOTO_ART", None)  # 原画が、採寸した写真そのものなら、写真の姿勢から続けて決まる
    photo = (p.dir / "measure" / "points.py").exists() and (art or not only)
    ok, L = go(([("写真の測量", [PY, T / "photos.py", p.dir])] if photo else []) + ([] if art else [("原画の姿勢", [PY, T / "fit.py", p.dir,
                        *only])]))
    if photo and ok:
        ok, M = go([("写真の姿勢", [PY, T / "silfit.py", p.dir])])
        L |= M
    m = re.search(r"原画の姿勢 .*?中央値 \S+" if art else r"全体 RMS.*", L.get("写真の姿勢" if art else "原画の姿勢", ""))
    return p.note("fit", ok, m[0] if m else ("\n".join(L.values()).strip().splitlines() or ["失敗"])[-1][:160])


def part(p, names):
    F = [f for f in sorted((p.dir / "parts").glob("*.py")) if (not names or f.stem in names)
        and re.search(r"^VIEWS", f.read_text(encoding="utf8"), re.M)]
    if not F:
        print("VIEWS(四面図の中の位置)を書いた部品がありません。projects/unit24/parts/torso.py が見本です")
        return False
    sheet = lambda f: p.dir / "refs" / (m[1] if (m := re.search(r'^REF\s*=\s*"([^"]+)"', f.read_text(encoding="utf8"), re.M))
        else f.stem) / "views.png"
    no = [f.stem for f in F if not sheet(f).exists()]
    F = [f for f in F if f.stem not in no]
    if no: print(f"四面図が無いので比べない部品(原画から採寸した物): {' '.join(no)}")
    if not F: return True
    ok, _ = go([(f.stem, [PY, T / "compare.py", f]) for f in F])
    r = {q.parent.name: json.load(open(q)) for q in sorted(p.out.glob("parts/*/compare.json"))}
    return p.note("part", ok, "  ".join(f"{k} {min(v['iou'] for v in q.values()):.2f}〜{max(v['iou'] for v in q.values()):.2f}"
            for k, q in r.items()))


def match(p, tag="work"):
    V = versions(p.out)
    tag = ver(int(V[-1].name[1:]) + 1 if V else 1) if tag == "next" else ver(tag)
    ok, L = go([("原画との比較", [PY, T / "match.py", p.dir, "--tag", tag])])
    m = re.search(r"原画との重なり.*", L["原画との比較"])
    print(f"見る: {p.out / tag / 'pair.jpg'}  {p.out / tag / 'overlay.jpg'}")
    return p.note("match", ok, f"{tag}: {m[0] if m else ''}")


def light(p, *how):
    """光の強さを原画から解いて、rig.py に書く。"""
    if "ue" in how: return go([("Unreal の環境光", [PY, T / "uelight.py", p.dir])])[0]
    return go([("いまの光での画", [PY, T / "match.py", p.dir, "--tag", "work"])])[0] and go([("光",
                [PY, T / "relight.py", p.dir, "work", "--write",
                    *how])])[0]


def lock(p):
    """解けた寸法(fit.json の dim)を rig.py に書き写し、合わせ直しで動ける幅を狭める。"""
    from fit import load
    from put import Hand, put
    rig, hand = load(p.dir), []
    for k, v in [*rig.FIT.get("dim", {}).items(), (None, .05)]:
        d = next((d for d in ("PART", "BASE") if k in getattr(rig, d, {})), None)
        try:
            if k and not d:
                raise Hand(f"rig.py の {k} = {v:.4f} は手で書いてください(BASE にも PART にも無い。FREE の目安の値も、同じ値に)")
            print(put(p.dir / "rig.py", (d, k) if k else "LOCK", round(v, 4)))
        except Hand as e: hand.append(str(e))
    print("\n".join(hand))
    return not hand


def bones(p, blend=None):
    """骨格の図。直した .blend を渡すと、先にそのボーンの置き方を bones.json へ読み取る。"""
    ok, L = go([("骨格", [PY, T / "bones.py", p.dir, *([blend] if blend else [])])])
    m = re.search(r"ボーン (\d+) 本", L["骨格"])
    return p.note("bones", ok, f"ボーン {m[1] if m else '?'} 本" + (f"  {pathlib.Path(blend).name} から読み取った" if blend else ""))


# 道具そのものの検査。答えの分かっている形・カメラ・動き・絵・煙で確かめる(5 本を同時に走らせて 15 秒ほど)
TESTS = [("形の道具の検査", bl(T / "test_forge.py")), ("部品集・採寸・動き・演出の道具の検査", bl(T / "test_kit.py")),
    ("IK・連動・骨の手直しの検査", bl(T / "test_ik.py")), ("画像を読む道具の検査", [PY, T / "test_image.py"]),
    ("Unreal へ渡すファイルの検査", bl(T / "test_scene.py"))]

LEAK = ("パスや秘密の漏れの検査", bl(T / "leak.py"))


TESTED = H / ".tested"  # 道具の検査に合格したときの、道具の指紋
passed = lambda L, n: "不合格 0" in L.get(n, "")


def tests(more=(), again=True):
    """道具の検査と、ほかの検査 more を同時に走らせる。again=False なら、前に合格したときから tools/ が変わっていない道具の検査は、くり返さない。"""
    k = deps.stamp([*sorted(T.glob("*.py")), *sorted((H / "unreal").glob("Shaders/*.ush")),
            *sorted((H / "unreal").glob("Content/Python/*.py"))])
    new = TESTS if again or not TESTED.exists() or TESTED.read_text() != k else []
    if not new: print("── 道具の検査は済んでいる(tools/ が前と同じ)")
    ok, L = go([*new, *more], brief=[n for n, _ in new])
    if new and all(passed(L, n) for n, _ in new): TESTED.write_text(k)
    return ok, L


def check(p):
    ok, L = tests([("形の検査", bl(T / "check.py", p.dir)), ("左右対称の検査", [PY, T / "sides.py", p.dir]),
            ("浮いた部品の検査", bl(T / "loose.py", p.dir))],
        again=False)
    if not passed(L, "左右対称の検査"):
        go([("左右で違う所の画", [PY, T / "sides.py", p.dir, "--draw"])])
    return p.note("check", ok, "不合格 " + " / ".join(re.findall(r"不合格 (\d+)", "\n".join(L.values()))))


def around(p):
    return bl(T / "render.py", p.dir / "build.py", p.out / "views", "--views", "front,side,back,top", "--samples", 48)


def turn(p, n=72):
    b = p.dir / "build.py"
    o = p.out / "views"
    ok, _ = go([("4 方向", around(p)),
            ("360°", bl(T / "render.py", b, p.out / "turn", "--turn", n, "--size", 900, "--samples", 24))])
    shutil.rmtree(p.out / "turn/turn", ignore_errors=True)
    ok &= go([("一覧", [PY, T / "sheet.py", p.out / "views.jpg", "--cols", 4, "--h", 620,
                *(f"{o / v}.png={t}" for v, t in (("front", "正面"), ("side", "左側面"), ("back", "背面"), ("top", "真上")))])])[0]
    V = versions(p.out, "pair.jpg")
    if V:
        ok &= go([("段階の比較", [PY, T / "sheet.py", p.out / "history.jpg", "--cols", 4, "--h", 560, f"{p.dir / 'refs/original.png'}=原画",
                    *(f"{q / 'pair.jpg'}@R={q.name}" for q in V)])])[0]
    print(f"見る: {p.out / 'views.jpg'}  {p.out / 'turn/turn.mp4'}  {p.out / 'history.jpg' if V else ''}")
    return p.note("turn", ok, f"{n} コマ")


def moves(p):
    """動きの検査 3 つ(go に渡す形)。"""
    return [("動きの検査", bl(T / "check_motion.py", p.dir)), ("途中で離れる部品の検査", bl(T / "loose.py", p.dir, "--plan", 4)),
        ("部品どうしの食い込みの検査", [PY, T / "flex.py", p.dir])]


def anim(p, final=False, jobs=3, size="1920x1080"):
    A = p.dir / "anim.py"
    o = p.out / "anim"
    shutil.rmtree(o / "preview", ignore_errors=True)
    ok, L = go(moves(p) + [(f"一覧 {i + 1}/{jobs}", bl(A, "--preview", "--part", f"{i}/{jobs}")) for i in range(jobs)])
    bad = re.findall(r"不合格 (\d+)", "\n".join(L[k] for k, _ in moves(p)))
    I = sorted((o / "preview").glob("*.png"))
    if I:
        go([("一覧", [PY, T / "sheet.py", o / "preview.jpg", "--cols", 5, "--h", 230, *(f"{f}={int(f.stem)}" for f in I)])])
    print(f"見る: {o / 'preview.jpg'}")
    if not passed(L, "部品どうしの食い込みの検査"):
        go([("食い込んだ所の画", [PY, T / "flex.py", p.dir, "--draw"])])
    p.note("anim", ok, f"動きの検査 不合格 {' / '.join(bad) or '?'}")
    if not final:
        return ok
    if not ok:
        print("検査に落ちたので、本番の描画はしません。plan.py を直してください")
        return False
    shutil.rmtree(o / "frames", ignore_errors=True)
    ok, L = go([(f"本番 {i + 1}/{jobs}", bl(A, "--part", f"{i}/{jobs}", "--size", size,
                *(["--save", p.out / f"{p.name}.blend"] if i == 0 else []))) for i in range(jobs)])
    p.note("blend", ok, f"{p.name}.blend")
    m = re.search(r"場面の最初のコマ ([\d ]+)", "\n".join(L.values()))
    return encode(p, first=m[1].split()[1:] if m else ()) if ok else p.note("final", False, "描画に失敗")


def encode(p, by="Blender", first=()):
    """描いたコマを mp4 にして、調べる。by = 描いた道具の名前(記録用), first = 2 つ目からの場面の、最初のコマの番号(検査用)。"""
    F = sorted((p.out / "anim/frames").glob("*.png"))
    n = len(F)
    if not n or int(F[-1].stem) != n:
        return p.note("final", False, f"コマが抜けています({n} 枚)")
    v = p.out / f"{p.name}.mp4"
    ok, _ = go([("動画", [pc.tool("ffmpeg"), "-v", "error", "-y", "-framerate", "24", "-i", p.out / "anim/frames/%04d.png",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", v])])
    print(f"見る: {v}")
    if ok:  # 1080p のコマは数百 MB になるので、動画にできたら消す
        shutil.rmtree(p.out / "anim/frames")
        ok, L = go([("動画の検査", [PY, T / "check_video.py", v, n, *first])])
        bad = re.search(r"不合格 (\d+)", L["動画の検査"])
        return p.note("final", ok, f"{n} コマ {n / 24:.1f} 秒 {v.name}({by})  動画の検査 不合格 {bad[1] if bad else '?'}")
    return p.note("final", False, "動画にできませんでした")


def shots(src):
    """画で確かめるコマを選ぶ: 場面ごとの真ん中、ひと続きの発射の始まり、最後のコマ。"""
    J = json.loads((src / "scene.json").read_text(encoding="utf8"))
    fire = sorted({l["keys"][0][0] for l in J["lights"]})
    fire = [int(f) + 1 for i, f in enumerate(fire) if i == 0 or f - fire[i - 1] > 12]
    mid = [(s["first"] + s["last"]) // 2 for s in J["shots"]]
    return sorted({*fire, *(m for m in mid if all(abs(m - f) > 6 for f in fire)), J["end"]})


def scene(p):
    """Unreal へ渡す物(形・動き・材質・カメラ・光・演出)を out/scene/ に書き出す命令。元のファイルが前と同じなら、前に書き出した物を使う(命令は空)。返り値 = (フォルダ, 命令, 終わったら指紋を残す関数)"""
    src = p.out / "scene"
    src.mkdir(parents=True, exist_ok=True)
    key = deps.key("ue", p.dir)
    old = src / "key.txt"
    return src, [] if old.exists() and old.read_text() == key else [("書き出し",
            bl(p.dir / "anim.py", "--scene", src))], lambda: old.write_text(key)


def ue(p, frames=(), final=False, fresh=False, size="1920x1080", checked=False):
    """Unreal Engine で見る。Blender で組んだ機体・動き・カメラ・光・演出を書き出し、エディタの中身を入れ替えて再生する。frames = 窓を出さずに描くコマ。final = 動きの検査のあと、本番の動画を描く。checked = 動きの検査は済んでいる。"""
    import ue as U
    src, jobs, done = scene(p)
    if jobs or final and not checked:
        ok, L = go(jobs + (moves(p) if final and not checked else []))
        bad = re.findall(r"不合格 (\d+)", "\n".join(L.values()))
        if jobs and "書き出し: " in L["書き出し"]: done()
        if not ok:
            print("ここで止めました。上の【失敗】を直してください")
            return p.note("ue", False, "書き出しか、動きの検査に失敗" + (f"(不合格 {' / '.join(bad)})" if bad else ""))
    if tuple(frames) == ("shots",): frames = shots(src)
    try:
        with U.editor(hidden=bool(frames or final)) as e:
            t = time.time()
            print(e.load(p.name, src, look=not (frames or final), fresh=fresh), flush=True)
            size = tuple(map(int, size.split("x")))
            n = 0
            if frames: n = e.shoot(p.name, p.out / "ue", [(int(f), int(f)) for f in frames], size)
            if final: n = e.shoot(p.name, p.out / "anim/frames", None, size)
            if n: print(f"  {n} コマを描いた({time.time() - t:.0f} 秒)")
            if n and not e.hidden: e.run(f"import mecha; mecha.show({p.name!r}, play=False)")
            if e.mine: e.quit()  # 窓の無いエディタは、起動した側が片付ける
    except (U.Lost, RuntimeError) as x:
        print(x)
        return p.note("ue", False, str(x).strip().splitlines()[-1][:160])
    p.note("ue", not frames or n == len(frames), "本番の動画を描けた" if final else f"{n} / {len(frames)} コマを描けた"
        if frames else "再生できた")
    if frames:
        go([("一覧", [PY, T / "sheet.py", p.out / "ue.jpg", "--cols", min(3, len(frames)), "--h", 480 if len(frames) > 1 else 1080,
                    *(f"{f}={int(f.stem)}" for f in sorted((p.out / "ue").glob("*.png")))])])
        print(f"見る: {p.out / 'ue.jpg'}")
        return n == len(frames)
    if final:
        return encode(p, "Unreal Engine", [k["first"] for k in json.loads((src / "scene.json").read_text(encoding="utf8"))["shots"]][1:])
    print("Unreal Editor で再生しています。Space = 止める・続ける。カメラを自由に動かすには、Sequencer の上のカメラの印(ビューポートをカメラに固定)を外す")
    return True


def blend(p):
    """.blend だけを保存し直す。機体と動きは、いまの rig.py・parts・bones.json・plan.py・anim.py から組み直す。"""
    f = p.out / f"{p.name}.blend"
    ok, _ = go([(".blend", bl(p.dir / "anim.py", "--save", f))])
    print(f"見る: {f}")
    return p.note("blend", ok, f.name)


def gui(p):
    """.blend を、実際に画面を開いた Blender で触ってみる。開いた人に何が見えるかは、描画だけの検査では分からない。"""
    ok, L = go([("画面で触る検査", [PY, T / "gui.py", p.dir])])
    bad = re.search(r"不合格 (\d+)", L["画面で触る検査"])
    return p.note("gui", ok, f"IK で動かす手順とボーンを直す手順 不合格 {bad[1] if bad else '?'}")


STEPS = [("new", "雛形", "flow.py new"), ("views", "四面図", "flow.py views"), ("trace", "切り抜きと型紙", "flow.py trace"),
    ("fit", "カメラと関節角", "rig.py に対応点を書いて flow.py fit"), ("part", "部品 ↔ 四面図", "parts/*.py を作り込んで flow.py part"),
    ("match", "原画との一致", "flow.py match"), ("check", "形の検査", "flow.py check"), ("bones", "骨格の図", "flow.py bones"),
    ("turn", "4 方向と 360°", "flow.py turn"), ("anim", "動きの検査", "plan.py と anim.py を書いて flow.py anim"),
    ("ue", "Unreal で見る", "flow.py ue"), ("blend", ".blend", "flow.py blend"),
    ("final", "本番の動画", "flow.py ue --final(Unreal が無ければ flow.py anim --final)"),
    ("gui", "画面で触る検査", "flow.py gui")]


def status(p):
    J = p.read()
    print(f"projects/{p.name}")
    J.setdefault("new", dict(ok=True, when="", text=""))
    R = sorted(p.dir.glob("refs/*/views.png"))
    # 四面図は手で置いてもよいので、実物を数える
    J["views"] = dict(ok=bool(R), when="", text=" ".join(q.parent.name for q in R)) if R or "views" in J else None
    M = sorted(p.dir.glob("measure/*.json"))
    J["trace"] = dict(ok=True, when="", text=" ".join(q.stem for q in M) or "使わない") if M or "match" in J else None
    nxt, last = None, max(i for i, (k, *_) in enumerate(STEPS) if J.get(k))
    for i, (k, t, how) in enumerate(STEPS):
        q = J.get(k)
        s = "済" if q and q["ok"] else "要修正" if q else "未" if i > last else "—"  # — = 使わずに先へ進んだ工程
        if s == "済" and k in deps.STEPS and not deps.fresh(k, p.dir): s = "古い"
        print(f"  {s}\t{t}\t{q['when'] + '  ' + q['text'] if q else ''}")
        if s in ("要修正", "未"): nxt = nxt or how
        elif s == "古い": nxt = nxt or f"flow.py all(元のファイルが変わった工程だけ、作り直す)"
    print("次:", nxt or "全部済んでいます")
    return True


def everything(p, tag="next", again=False, jobs=3, size="1920x1080", fresh=False):
    """直したあとの作り直し。元のファイルが前と同じ工程は飛ばす。不合格が出たら、時間のかかる本番の描画まで進まずに止まる。"""
    import ue as U
    from fit import load
    did = []

    def run(k, f):
        if not again and deps.fresh(k, p.dir):
            print(f"── {next(t for q, t, _ in STEPS if q == k)} は済んでいる(元のファイルが前と同じ)")
            return True
        p.begin()
        did.append(k)
        return f()

    def film():
        if not U.engine(False): return anim(p, True, jobs, size)  # Unreal が無い PC では、Blender で描く
        if "ue" not in load(p.dir).LIGHT:  # 新しい機体
            if not (ue(p, ("shots",)) and light(p, "ue")): return False
            p.begin()
        return ue(p, (), True, fresh, size, True)

    def touch():
        print("Blender のウィンドウが 20 秒ほど開きます", flush=True)
        return gui(p)
    ok = (run("fit", lambda: fit(p)) and run("match", lambda: match(p, tag)) and all([run("check", lambda: check(p)), run("bones",
                    lambda: bones(p)), run("turn", lambda: turn(p))]) and run("anim", lambda: anim(p, False, jobs))
        and run("blend", lambda: blend(p))
        and run("final", film) and run("gui", touch))
    if ok and {"match", "turn", "final"} & {*did}: ok = gallery()
    status(p)
    return ok


def gallery(*names):
    """作例の一覧。全部の機体の 4 方向の画を使うので、まだ無い物(取り出したばかりの所や、片付けた後)は先に描く。"""
    P = [Project(n) for n in names or sorted(f.stem for f in H.glob("projects/*/out/*.mp4") if f.stem == f.parents[1].name)]
    new = [(f"4 方向 {p.name}", around(p)) for p in P if not (p.out / "views/back.png").exists()]
    return (not new or go(new, brief=[n for n, _ in new])[0]) and go([("作例の一覧", [PY, T / "gallery.py", "--readme", *names])])[0]


# 全部の機体で動かせる工程と、同時に動かす機体の数
EACH = dict(status=6, fit=3, bones=3, check=2, match=1, turn=1, anim=1, blend=1, ue=1, gui=1, all=1)


def each(step, opts=(), old=False):
    """工程 step を全部の機体で実行し、結果を 1 行ずつ出す。old = 元のファイルが変わった機体だけ。"""
    from concurrent.futures import ThreadPoolExecutor
    if step not in EACH or step == "ue" and not opts:
        sys.exit(f"flow.py {step} は、機体を 1 つずつ指定してください(all で動かせるのは: {' '.join(EACH)}。ue は shots か --final を付けたときだけ)")
    names = sorted(f.parent.name for f in (H / "projects").glob("*/rig.py"))
    if step == "check": tests(again=False)  # 先に 1 度だけ走らせれば、機体ごとの check では省かれる

    def one(n):
        if old and deps.fresh(step, H / "projects" / n):
            print(f"済  {n}(元のファイルが前と同じ)", flush=True)
            return True
        r = subprocess.run([PY, __file__, step, n, *opts], capture_output=True, encoding="utf8", errors="replace")
        L = (r.stdout + r.stderr).splitlines()
        q = Project(n).read().get(step, {})
        more = L if step == "status" else [l for l in L if l.startswith("NG")] or (L[-6:] if r.returncode else [])
        print("\n".join([f"{'NG' if r.returncode else 'OK'}  {n}  {q.get('text', '')}", *("      " + l for l in more)]), flush=True)
        return r.returncode == 0
    with ThreadPoolExecutor(EACH[step]) as E: return all(list(E.map(one, names)))


if __name__ == "__main__":
    # 「-60,20」のような負の座標・角度を、オプションと間違えないように
    sys.argv[1:] = [" " + q if re.match(r"-\d", q) else q for q in sys.argv[1:]]
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("step", choices=["new", "views", "trace", "look", "fit", "part", "hero", "match", "light", "lock", "check",
            "bones", "turn", "anim",
            "blend", "ue", "gui", "all", "status", "pick", "test", "gallery", "env", "leak", "clean"])
    a.add_argument("name", nargs="?")
    a.add_argument("rest", nargs="*")
    a.add_argument("--final", action="store_true", help="本番の動画まで描く")
    a.add_argument("--fresh", action="store_true", help="ue: エディタで手で直したレベルとシーケンスも作り直す(直した物は写しを残す)")
    a.add_argument("--jobs", type=int, default=3, help="同時に走らせる描画の数")
    a.add_argument("--size", default="1920x1080")
    a.add_argument("--api", action="store_true", help="views: LLM を通さず、OpenAI の画像 API を直接呼ぶ(要 OPENAI_API_KEY)")
    a.add_argument("--again", action="store_true", help="all: 済んでいる工程もやり直す")
    a.add_argument("--dry", action="store_true", help="clean: 消さずに大きさだけを出す")
    a.add_argument("--all", action="store_true", help="leak: 過去のコミットの物も調べる")
    a = a.parse_args()
    r = a.rest
    if a.step == "new":
        new(a.name, *r) if len(r) == 1 else sys.exit("python flow.py new <名> <原画のファイル>")
        sys.exit()
    if a.step == "test":
        ok = tests([LEAK])[0]
        if ok and a.name == "all":
            ok = go([("前のコミットと、形・動き・見た目が同じか", [PY, T / "same.py"])])[0]
        if ok and a.name == "all": ok = all([each("check", old=True), each("anim", old=True)])
        sys.exit(not ok)
    if a.step == "env": sys.exit(not go([("この PC にある物", [PY, T / "pc.py"])])[0])
    if a.step == "leak": sys.exit(not go([(LEAK[0], [*LEAK[1], *(["--all"] if a.all else [])])])[0])
    if a.step == "clean":
        sys.exit(not go([("片付け", [PY, T / "clean.py", *(["--dry"] if a.dry else [])])])[0])
    if a.step == "gallery": sys.exit(not gallery(*filter(None, [a.name]), *r))
    if a.name == "all" or a.step == "all" and not a.name:
        sys.exit(not each(a.step, sys.argv[3 if a.name else 2:]))
    p = Project(a.name or sys.exit(f"python flow.py {a.step} <名>"))
    ok = {"views": lambda: views(p, r, a.api), "trace": lambda: trace(p, r), "hero": lambda: hero(p, *(r or ["build"])),
        "look": lambda: look(p, *r[:1]), "fit": lambda: fit(p, r), "part": lambda: part(p, r), "match": lambda: match(p, *r[:1]),
        "light": lambda: light(p, *r), "lock": lambda: lock(p), "check": lambda: check(p), "bones": lambda: bones(p, *r[:1]),
        "turn": lambda: turn(p), "anim": lambda: anim(p, a.final, a.jobs, a.size), "blend": lambda: blend(p),
        "ue": lambda: ue(p, r, a.final, a.fresh, a.size), "gui": lambda: gui(p), "status": lambda: status(p),
        "all": lambda: everything(p, *(r[:1] or ["next"]), a.again, a.jobs, a.size, a.fresh),
        "pick": lambda: go([("採寸", [PY, T / "pick.py", p.dir, *r])])[0]}[a.step]()
    sys.exit(not ok)
