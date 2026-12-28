"""ue.py — Unreal Engine を起動し、開いているエディタへ Python の命令を送る。ふだんは flow.py ue から呼ぶ。
  python tools/ue.py open [--hidden]     このプロジェクト(unreal/)のエディタを開く。開いていれば何もしない。--hidden = 窓を出さない(検査用)
  python tools/ue.py run "<Python>"      開いているエディタで実行し、表示された文字を返す。ファイル名(.py)でもよい
  python tools/ue.py quit                --hidden で開いたエディタを、保存せずに閉じる(窓のあるエディタは閉じない)
  python tools/ue.py fps                 開いているエディタで 1 周再生して、1 コマごとの時間を測る(どれだけ滑らかに見えているか。窓が大きいほど遅い)
  python tools/ue.py grab 出力.png       エディタの窓を画像に写す。窓がほかの物に隠れていても、その窓の中身だけが写る
エンジンは .uproject に書いた版を探す。別の場所の物を使うときは環境変数 UE にフォルダを指定。
通信は、エンジンに付いている remote_execution(この PC の中だけで通じる)を使う。相手は、開いているプロジェクトの場所で見分ける。"""
import json, os, pathlib, socket, subprocess, sys, time
import say
H = pathlib.Path(__file__).resolve().parents[1]
PROJ = H / "unreal" / "Image2Mecha.uproject"


def engine(must=True):
    """エンジンのフォルダ。環境変数 UE → Windows の登録 → 登録されているほかの版と同じ並び、の順に探す。must=False なら、無いときに止まらず None を返す。"""
    if not PROJ.is_file():
        if must: sys.exit("Unreal を使うには git switch Demo で Demo ブランチに切り替えてください。")
        return None
    try: import winreg
    except ImportError:
        return sys.exit("Unreal Engine で見られるのは Windows だけです") if must else None
    v = json.loads(PROJ.read_text(encoding="utf8"))["EngineAssociation"]
    near = [pathlib.Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Epic Games"]
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\EpicGames\Unreal Engine") as k:
            for i in range(winreg.QueryInfoKey(k)[0]):
                with winreg.OpenKey(k, winreg.EnumKey(k, i)) as q:
                    near.insert(0, pathlib.Path(winreg.QueryValueEx(q, "InstalledDirectory")[0]).parent)
    except OSError: pass
    for d in ([pathlib.Path(os.environ["UE"])] if os.environ.get("UE") else []) + [q / f"UE_{v}" for q in near]:
        if (d / "Engine/Binaries/Win64/UnrealEditor.exe").exists(): return d
    if must:
        sys.exit(f"Unreal Engine {v} が見つかりません。入っているフォルダを環境変数 UE に指定してください(例: D:/Program Files/Epic Games/UE_{v})")


class Lost(Exception):
    """エディタとつながらない・途中で落ちた。"""


class Editor:
    """開いているエディタとの通信。with Editor() as e: e.run("print(1)")"""
    def __init__(s, wait=3.0):
        sys.path.insert(0, str(engine() / "Engine/Plugins/Experimental/PythonScriptPlugin/Content/Python"))
        import remote_execution as R
        k = socket.socket()
        k.bind(("127.0.0.1", 0))
        port = k.getsockname()[1]
        k.close()
        c = R.RemoteExecutionConfig()
        c.command_endpoint = ("127.0.0.1", port)
        s.r = R.RemoteExecution(c)
        s.r.start()
        t = time.time()
        me = os.path.normcase(str(PROJ.parent))
        R.set_log_level(50)
        while True:
            for n in s.r.remote_nodes:
                if os.path.normcase(os.path.abspath(n.get("project_root", ""))) == me:
                    try:
                        s.r.open_command_connection(n["node_id"])
                        a, b = s.run("import os, unreal; print(os.getpid()); print('-RenderOffscreen' in unreal.SystemLibrary.get_command_line())").split()
                        s.pid, s.hidden = int(a), b == "True"
                        return
                    except (RuntimeError, OSError, ValueError): pass  # 起動の途中・別の命令の実行中
            if time.time() - t > wait:
                s.r.stop()
                raise Lost("エディタが開いていないか、まだ起動の途中です")
            time.sleep(.1)

    def __enter__(s): return s
    def __exit__(s, *_): s.r.stop()

    def run(s, code):
        """実行して、print した文字を返す。失敗したら、エラーの文を付けて RuntimeError。"""
        try: q = s.r.run_command(code, unattended=True)
        except (OSError, RuntimeError) as e: raise Lost(f"エディタとの通信が切れました({e})")
        out = "\n".join(o["output"].rstrip() for o in q["output"] if o["output"].strip())
        if not q["success"]: raise RuntimeError(f"{out}\n{q['result']}".strip())
        return out

    def load(s, name, folder, look, fresh=False):
        """書き出したフォルダの中身を入れる。look = 終わったら再生する。fresh = 手で直したレベルとシーケンスも作り直す。"""
        return s.run(f"import mecha, importlib; importlib.reload(mecha); mecha.build({name!r}, {str(folder)!r}, {str(cloud())!r}, look={look}, fresh={fresh})")

    def shoot(s, name, out, parts=None, size=(1920, 1080), temporal=8):
        """コマを out/0001.png … に描く(終わるまで待つ)。parts = [(始, 終), …]。省略すると全部。返り値 = 描けたコマの数。"""
        out = pathlib.Path(out)
        out.mkdir(parents=True, exist_ok=True)
        [f.unlink() for f in out.glob("*.png")]
        s.run(f"import mecha; mecha.render({name!r}, {str(out)!r}, {parts!r}, {tuple(size)!r}, temporal={temporal})")
        k = 1
        want = {n for a, b in parts for n in range(a, b + 1)} if parts else None
        while s.run("import mecha; print(mecha.busy())") == "True":
            time.sleep(1)
            if (n := len(list(out.glob("*.png")))) >= k * 100:
                print(f"  {n} コマ", flush=True)
                k = n // 100 + 1
        [f.unlink() for f in out.glob("*.png") if want and int(f.stem) not in want]
        return len(list(out.glob("*.png")))

    def speed(s):
        """いま開いているシーケンスを頭から 1 周再生して、1 コマごとの時間を測る。設定は変えないので、使う人が見ているままの速さになる。返り値 = {項目: [ミリ秒を、小さい順に]}"""
        import csv
        D = PROJ.parent / "Saved/Profiling/CSV"
        Q = lambda c: s.run("import unreal as U; q = U.LevelSequenceEditorBlueprintLibrary; k = q.get_current_level_sequence(); cmd = lambda c: U.SystemLibrary.execute_console_command(None, c); " + c).strip()
        if Q("print(k is None)") == "True":
            raise Lost("シーケンスが開いていません。先に python flow.py ue 名前 で開いてください")
        sec = float(Q("r = k.get_display_rate(); print((k.get_playback_end() - k.get_playback_start()) * r.denominator / r.numerator)"))
        run = Q("print(q.is_playing())") == "True"
        old = set(D.glob("*.csv"))
        Q("q.set_current_time(1); q.play(); cmd('csvprofile start')")
        try: time.sleep(sec)
        finally: Q("cmd('csvprofile stop')" + ("" if run else "; q.pause()"))
        R, t = None, time.time()
        while not R:
            if time.time() - t > 60:
                raise Lost("速さの記録ができません(窓が最小になっていると、描かれないので測れません)")
            time.sleep(.5)
            for f in set(D.glob("*.csv")) - old:
                try:
                    R = list(csv.reader(f.read_text(encoding="utf8", errors="replace").splitlines()))
                    f.unlink()
                except PermissionError: pass  # エディタが、まだ書いている途中
        # はじめの 20 コマは、測り始めの乱れなので除く
        return {k: sorted(float(r[i]) for r in R[21:] if len(r) > i and r[i].replace(".", "", 1).isdigit()) for i, k in enumerate(R[0])
            if k in ("FrameTime", "GPUTime", "GameThreadTime", "RenderThreadTime")}

    def quit(s):
        """窓の無いエディタを、保存せずに閉じる。窓のあるエディタは、使っている人がいるので閉じない。"""
        if s.hidden:
            s.r.stop()
            subprocess.run(["taskkill", "/PID", str(s.pid), "/F"], capture_output=True)
        return s.hidden


def grab(pid, to):
    """プロセス pid のいちばん大きい窓を、画像に写す。画面全体は写さないので、ほかの窓に開いている物は入らない。返り値 = 大きさ。"""
    import ctypes, ctypes.wintypes as w
    from PIL import Image
    u, g = ctypes.windll.user32, ctypes.windll.gdi32
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    W = []
    # 何も書かないと 32 ビットに切られて、窓の番号が大きいときに失敗する
    for f in (u.GetWindowDC, g.CreateCompatibleDC, g.CreateCompatibleBitmap):
        f.restype = ctypes.c_void_p

    @ctypes.WINFUNCTYPE(ctypes.c_bool, w.HWND, w.LPARAM)
    def each(h, _):
        p, r = w.DWORD(), w.RECT()
        u.GetWindowThreadProcessId(h, ctypes.byref(p))
        if p.value == pid and u.IsWindowVisible(h):
            u.GetWindowRect(h, ctypes.byref(r))
            a, b = r.right - r.left, r.bottom - r.top
            W.append((a * b, a, b, h))
        return True
    u.EnumWindows(each, 0)
    if not W or not max(W)[0]: raise Lost("エディタの窓がありません(窓を出さずに開いています)")
    _, a, b, h = max(W)
    P = ctypes.c_void_p
    d = P(u.GetWindowDC(P(h)))
    m = P(g.CreateCompatibleDC(d))
    q = P(g.CreateCompatibleBitmap(d, a, b))
    g.SelectObject(m, q)
    u.PrintWindow(P(h), m, 2)
    head = (40).to_bytes(4, "little") + a.to_bytes(4, "little") + (-b).to_bytes(4, "little", signed=True) + (1).to_bytes(2,
        "little") + (32).to_bytes(2, "little") + bytes(24)
    buf = ctypes.create_string_buffer(a * b * 4)
    g.GetDIBits(m, q, 0, b, buf, head, 0)
    g.DeleteObject(q)
    g.DeleteDC(m)
    u.ReleaseDC(P(h), d)
    pathlib.Path(to).resolve().parent.mkdir(parents=True, exist_ok=True)
    Image.frombuffer("RGB", (a, b), buf, "raw", "BGRX", 0, 1).save(to)
    return a, b


def start(hidden=False, *more):
    """エディタを起動する。返り値 = プロセス。"""
    # この端末を閉じても、エディタは残る
    return subprocess.Popen([str(engine() / "Engine/Binaries/Win64/UnrealEditor.exe"), str(PROJ), "-nosplash",
            *(["-RenderOffscreen", "-unattended", "-nosound"] if hidden else []), *more], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=0x00000008 | 0x00000200)


def editor(hidden=False, wait=600):
    """開いているエディタにつなぐ。無ければ起動して、使えるようになるまで待つ。返り値の mine = ここで起動した。hidden = 窓が無くてもよい(動画を描くだけのとき)。窓が要るのに、窓の無い物が開いていたら、閉じて開き直す。"""
    try:
        e = Editor()
        e.mine = False
        if hidden or not e.hidden: return e
        e.quit()
        time.sleep(2)
    except Lost: pass
    p = start(hidden)
    t = time.time()
    print("Unreal Editor を起動しています(40 秒ほど。初めては、準備に数分かかります)", flush=True)
    while time.time() - t < wait:
        if p.poll() is not None:
            raise Lost(f"Unreal Editor が起動の途中で終わりました(終了コード {p.returncode})。記録: {PROJ.parent / 'Saved/Logs/Image2Mecha.log'}")
        try:
            e = Editor(5)
            e.mine = True
            return e
        except Lost: pass
    raise Lost("Unreal Editor の準備が終わりません")


def cloud(n=128, cell=8):
    """煙の元になる立体の雑音(n³。端どうしがつながる)を、輪切りを並べた 1 枚の絵にして返す。Perlin の雑音を、細かさを倍にしながら 3 つ重ねる。Mecha.ush の MechaSmoke が使う。"""
    import numpy as np
    from PIL import Image
    f = PROJ.parent / "Intermediate/cloud.png"
    if f.exists(): return f
    R = np.random.default_rng(5)
    S = np.zeros((n, n, n), np.float32)
    x = (np.arange(n) + .5) / n
    for k, a in enumerate((1, .62, .62 ** 2)):
        c = cell << k
        g = R.normal(size=(c, c, c, 3))
        g /= np.linalg.norm(g, axis=-1, keepdims=True)
        p = x * c
        i = p.astype(int)
        f_ = (p - i).astype(np.float32)
        w = f_ ** 3 * (f_ * (f_ * 6 - 15) + 10)
        v = 0
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    q = g[np.ix_((i + dz) % c, (i + dy) % c, (i + dx) % c)]
                    v = v + (q[..., 0] * (f_ - dx)[None, None] + q[..., 1] * (f_ - dy)[None, :, None] + q[..., 2] * (f_ - dz)[:, None,
                            None]) * (w if dx else 1 - w)[None, None] * (w if dy else 1 - w)[None, :,
                        None] * (w if dz else 1 - w)[:, None, None]
        S += v * a * 1.4  # 1.4 = Blender の雑音(向きが 12 通りで長さ √2)と、振れ幅をそろえる倍率
    f.parent.mkdir(exist_ok=True)
    Image.fromarray(np.clip((S / 3.2 + .5) * 255 + .5, 0, 255).astype(np.uint8).reshape(8, 16, n, n).transpose(0, 2, 1,
            3).reshape(8 * n, 16 * n)).save(f)
    return f


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["open"]:
        with editor("--hidden" in a) as e: print(f"つながりました(プロセス {e.pid})")
    elif a[:1] == ["run"]:
        try:
            with Editor() as e:
                print(e.run(pathlib.Path(a[1]).read_text(encoding="utf8") if a[1].endswith(".py") else a[1]))
        except (Lost, RuntimeError) as x: sys.exit(str(x))
    elif a[:1] == ["quit"]:
        try: e = Editor()
        except Lost as x: sys.exit(str(x))
        print(f"閉じました(プロセス {e.pid})" if e.quit() else "窓のあるエディタなので、閉じません")
        e.r.stop()
    elif a[:1] in (["fps"], ["grab"]):
        try:
            with Editor() as e:
                if a[0] == "grab":
                    print(a[1], grab(e.pid, a[1]))
                    sys.exit()
                T = e.speed()
                mid = lambda k, p=.5: T[k][int(len(T[k]) * p)]
                print(f"1 周の {len(T['FrameTime'])} コマで、1 コマ {mid('FrameTime'):.1f} ミリ秒 = 毎秒 {1000 / mid('FrameTime'):.0f} コマ(遅いほうの 5% は {mid('FrameTime', .95):.1f} ミリ秒)\n内訳  " + "  ".join(f"{t} {mid(k):.1f}"
                        for k, t in (("GPUTime", "GPU"), ("GameThreadTime", "動きの計算"), ("RenderThreadTime", "描く準備")) if T.get(k)))
        except (Lost, RuntimeError) as x: sys.exit(str(x))
    else: print(__doc__)
