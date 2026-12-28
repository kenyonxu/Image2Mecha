"""clean.py — 作り直せる途中の物を消して、場所を空ける。
  python flow.py clean           消す
  python flow.py clean --dry     消さずに、大きさだけを出す
消すのは、Git の管理外(.gitignore で外した物)のうち、次の所にある物だけ。要るときに、それぞれの工程が作り直す(形の控えが無い間は、最初の 1 回だけ遅い)。
残す物: Unreal の形と動き(unreal/Content。レベルを開いてすぐ見られるように)、エディタの設定と自動保存、Blender の控え(.blend1)、.env など。"""
import os, pathlib, re, subprocess, sys
import say
H = pathlib.Path(__file__).resolve().parents[1]
KINDS = {"機体の形の控え": r"projects/[^/]+/out/cache/", "Unreal へ渡したファイル": r"projects/[^/]+/out/scene/",
    "描いた途中の画": r"projects/[^/]+/out/",
    "Python の控え": r"(.*/)?__pycache__/",
    "Unreal の途中の物と記録": r"unreal/(Intermediate|DerivedDataCache|Saved/(Logs|Profiling|ShaderDebugInfo|Crashes|UbaController|UnrealBuildTool|Screenshots))/",
    "比べる途中の物": r"\.same_[^/]*/"}


def main(dry):
    r = subprocess.run(["git", "ls-files", "-z", "-o", "-i", "--exclude-standard"], cwd=H, capture_output=True, check=True)
    D, busy, dirs = {k: [0, 0] for k in KINDS}, [], set()
    for f in filter(None, r.stdout.decode("utf8").split("\0")):
        k = next((k for k, p in KINDS.items() if re.match(p, f)), None)
        if not k or f.endswith((".blend", ".blend1")): continue
        n = (H / f).stat().st_size
        try: dry or (H / f).unlink()
        except OSError:
            busy.append(f)
            continue
        D[k][0] += 1
        D[k][1] += n
        dirs |= {q for q in (H / f).parents if H in q.parents}
    for d in sorted(dirs, key=lambda d: -len(d.parts)):
        if not dry and not any(d.iterdir()): os.rmdir(d)
    for k, (n, b) in D.items(): print(f"{b / 1e6:9.1f} MB  {n:5} 個  {k}")
    print(f"{'消せる' if dry else '消した'} {sum(b for _, b in D.values()) / 1e9:.2f} GB")
    if busy:
        print(f"使っている途中で消せない物 {len(busy)} 個(Unreal か Blender を閉じてからもう一度): {busy[0]}")


if __name__ == "__main__": main("--dry" in sys.argv)
