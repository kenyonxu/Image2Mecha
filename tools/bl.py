"""Blender を画面なしで起動してスクリプトを実行する。どの Blender を使うかは tools/pc.py が探す(環境変数 BLENDER で指定もできる)。
  python tools/bl.py <script.py> [引数...]
同時に動くのは 6 個まで(環境変数 BLENDERS で変更)。それ以上は空くまで待つ。GPU のメモリがあふれるのを防ぐため。"""
import contextlib, os, pathlib, subprocess, sys, tempfile, time
import pc, say


@contextlib.contextmanager
def slot(n=int(os.environ.get("BLENDERS", 6))):
    """n 個の席のうち 1 つを取る。プロセスが途中で落ちても、席は自動で空く。"""
    try:
        import msvcrt
        take = lambda f: msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except ImportError:
        import fcntl
        take = lambda f: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    d = pathlib.Path(tempfile.gettempdir()) / "image2mecha_slots"
    d.mkdir(exist_ok=True)
    while True:
        for i in range(n):
            f = open(d / str(i), "w")
            try:
                take(f)
            except OSError:
                f.close()
                continue
            try:
                yield i
            finally:
                f.close()
            return
        time.sleep(.3)


if __name__ == "__main__":
    exe = pc.blender()
    with slot():
        p = subprocess.run([exe, "-b", "--factory-startup", "--python-exit-code", "1", "-P", sys.argv[1], "--", *sys.argv[2:]],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    # 最後のは、終了時に数 KB 返し忘れたという知らせ(画面の領域の種類を変えると出る。結果には関係ない)
    skip = ("Fra:", "Saved:", "Time:", "Blender ", "Blender quit", "Error: Not freed memory blocks")
    drop = ("| Rendering", "| Saved:")  # 描画の記録
    print("\n".join(l for l in p.stdout.splitlines() if l.strip() and not l.startswith(skip) and not any(d in l for d in drop))[-6000:])
    sys.exit(p.returncode)
