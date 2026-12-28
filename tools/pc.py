"""pc.py — この PC に入っている物(Blender・フォント・ffmpeg など)を探す。場所は PC ごとに違うので、ほかの道具には書かず、ここだけで決める。
  python flow.py env      要る物がそろっているかを一覧にする(足りない物は、入れ方を出す)
Blender の場所を自分で決めるときは環境変数 BLENDER(exe のパス)、Unreal Engine は UE(フォルダ)、codex は CODEX(exe のパス)。"""
import os, pathlib, re, shutil, subprocess, sys
H = pathlib.Path(__file__).resolve().parents[1]
NEED = (5, 3)  # この版の Blender で確かめた
WIN = pathlib.Path(os.environ.get("WINDIR", "C:/Windows"))
HOW = dict(ffmpeg="winget install Gyan.FFmpeg", ffprobe="winget install Gyan.FFmpeg", git="winget install Git.Git",
    ssh="Windows の「設定」→「オプション機能」で OpenSSH クライアントを足す")
dots = lambda v: ".".join(map(str, v))


def tool(name):
    """PATH にあるプログラム。無ければ、入れ方を出して止まる。"""
    return shutil.which(name) or sys.exit(f"{name} が見つかりません。入れ方: {HOW[name]}(入れたあと、端末を開き直してください)")


def version(exe):
    """Blender の版。exe と並んでいる「5.3」のようなフォルダの名前で分かる(起動して聞くより速い)。無ければ起動して聞く。"""
    V = [tuple(map(int, d.name.split("."))) for d in pathlib.Path(exe).parent.glob("*.*") if re.fullmatch(r"\d+\.\d+", d.name)]
    if V: return max(V)
    r = subprocess.run([exe, "--version"], capture_output=True, text=True, encoding="utf8", errors="replace")
    m = re.search(r"Blender (\d+)\.(\d+)", r.stdout)
    return tuple(map(int, m.groups())) if m else (0, 0)


def _steam():
    """Steam で入れた物の置き場。別のドライブに分けて置いてあることもあるので、Steam の一覧を読む。"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            f = pathlib.Path(winreg.QueryValueEx(k, "SteamPath")[0]) / "steamapps/libraryfolders.vdf"
        T = re.findall(r'"path"\s+"([^"]+)"', f.read_text(encoding="utf8", errors="replace"))
        return [pathlib.Path(t.replace(r"\\", "\\")) / "steamapps/common/Blender/blender.exe" for t in T]
    except (ImportError, OSError): return []


def blender(must=True):
    """Blender の exe。環境変数 BLENDER → Steam → 公式のインストーラーの標準の場所 → PATH の順に探し、5.3 を選ぶ(無ければ、それより新しい物)。must=False なら、無いときに止まらず None を返す。"""
    if e := os.environ.get("BLENDER"):
        return shutil.which(e) or sys.exit(f"環境変数 BLENDER の {e} がありません。blender.exe のパスを指定してください")
    L = _steam() + [f for r in ("ProgramFiles", "LOCALAPPDATA") if r in os.environ
        for f in pathlib.Path(os.environ[r]).glob("Blender Foundation/Blender */blender.exe")]
    if w := shutil.which("blender"): L.append(pathlib.Path(w))
    V = {f: version(f) for f in L if f.exists()}
    ok = sorted((f for f in V if V[f] >= NEED), key=V.get)
    if ok: return str(ok[0])
    if must:
        sys.exit(f"Blender {dots(NEED)} が見つかりません"
            f"{'(あったのは ' + '、'.join(dots(v) for v in V.values()) + ')' if V else ''}。"
            "Steam か https://www.blender.org/download/ から入れてください。別の場所に入れてあるなら、環境変数 BLENDER に blender.exe のパスを指定してください")


def face(name):
    """機体に書く文字のフォント(ファイルのパス)。無ければ None。Windows に標準で入っている物を使う。フォントは配布できないので、リポジトリには入れていない。"""
    D = [WIN / "Fonts", pathlib.Path(os.environ.get("LOCALAPPDATA", WIN)) / "Microsoft/Windows/Fonts"]
    return next((str(d / name) for d in D if (d / name).exists()), None)


def font(size, *names):
    """確認用の画像に書く字(PIL)。names = 使いたい字。無い PC では、日本語の出るほかの字に代える(最後は、Blender に付いている物)。"""
    from PIL import ImageFont
    for n in (*names, "meiryo.ttc", "YuGothM.ttc", "msgothic.ttc"):
        if f := face(n): return ImageFont.truetype(f, size)
    b = blender(False)
    f = sorted(pathlib.Path(b).parent.glob("*/datafiles/fonts/*CJK*")) if b else []
    return ImageFont.truetype(str(f[-1]), size) if f else ImageFont.load_default(size)


def codex():
    """Codex の exe(コマンドで入れた物か、VS Code の拡張に付いている物)。無ければ None。"""
    if e := os.environ.get("CODEX"): return e
    x = "codex.exe" if os.name == "nt" else "codex"
    L = pathlib.Path.home().glob(f".vscode/extensions/openai.chatgpt-*/bin/*/{x}")
    return shutil.which("codex") or next(map(str, sorted(L, key=os.path.getmtime, reverse=True)), None)


def report():
    """→ [(要るか, あるか, 名前, 説明)]"""
    import importlib.metadata as M
    R = [(True, sys.version_info >= (3, 12), "Python", f"{dots(sys.version_info[:3])}(3.12 以上。確認したのは 3.12 と 3.13)")]
    lost = []
    for n, v in re.findall(r"^([\w-]+)==(\S+)", (H / "requirements.txt").read_text(encoding="utf8"), re.M):
        try: got = M.version(n)
        except M.PackageNotFoundError: lost.append(n)
        else: R.append((True, True, n, got + ("" if got == v else f"(確認したのは {v})")))
    if lost: R.append((True, False, " ".join(lost), "python -m pip install -r requirements.txt"))
    b = blender(False)
    v = version(b) if b else ()
    R.append((True, bool(b), "Blender", f"{dots(v)}  {b}{'' if v == NEED else f'(確認したのは {dots(NEED)})'}" if b
            else f"{dots(NEED)} を Steam か https://www.blender.org/download/ から入れる。別の場所にあるなら、環境変数 BLENDER に blender.exe のパス"))
    for n in ("ffmpeg", "ffprobe", "git"):
        R.append((True, bool(w := shutil.which(n)), n, w or HOW[n]))
    head = b"version https://git-lfs"
    P = [f for f in H.glob("projects/**/*") if f.suffix in (".png", ".jpg", ".npz", ".blend", ".mp4")
        and open(f, "rb").read(len(head)) == head]
    R.append((True, not P, "画像などの中身", f"{len(P)} 個が、まだ取り出されていない。git lfs install のあと git lfs pull"
            if P else "取り出してある"))
    T = {t for f in H.glob("projects/*/parts/*.py") for t in re.findall(r'"([\w-]+\.ttf)"', f.read_text(encoding="utf8"))}
    no = sorted(t for t in T if not face(t))
    R.append((False, not no, "機体に書く文字", f"{' '.join(no)} が無い。Blender の標準の文字で書く(文字の形だけが変わる)" if no
            else "Windows のフォントがある"))
    import ue
    e = ue.engine(False)
    R.append((False, bool(e), "Unreal Engine", str(e or "無い。見るのと動画を描くのは、Blender でできる(flow.py anim --final)")))
    c = codex() or ("OPENAI_API_KEY" in os.environ and "OpenAI の API キー(--api)")
    return R + [(False, bool(c), "四面図の生成",
            c or "Codex も、環境変数 OPENAI_API_KEY も無い。四面図を自分で refs/<部位>/views.png に置くなら要らない")]


if __name__ == "__main__":
    import say
    R = report()
    for must, ok, n, t in R: print(f"{'OK  ' if ok else 'NG  ' if must else '—   '}{n}: {t}")
    bad = sum(must and not ok for must, ok, *_ in R)
    print(f"足りない物 {bad}" + ("" if bad else "(— の行は、無くても動く)"))
    sys.exit(bad > 0)
