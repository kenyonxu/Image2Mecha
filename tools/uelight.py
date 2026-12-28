"""uelight.py — Unreal で、環境光を何倍にすると原画の明るさに近いかを求める。動き(plan.py・anim.py)まで書いて flow.py ue を 1 度通したあとに使う。
  python tools/uelight.py projects/<名前>          → 環境光の倍率を解いて、rig.py の LIGHT の ue に書く。見比べる絵は out/uelight.jpg(左 = 原画, 右 = Unreal)
Blender の描画では、環境光は物の陰でもさえぎられない。Unreal では、機体が空をさえぎる分だけ陰が暗くなるので、その分だけ環境光を強くする。
最後のコマ(原画と同じカメラと姿勢)を、太陽だけ・空だけで 1 枚ずつ描く。光は足し算なので、倍率を変えた絵は計算で作れる。機体の明るさを暗い順に並べた形が、原画といちばん近くなる倍率を選ぶ。"""
import json, pathlib, sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, uniform_filter
H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H))
import ue
from match import mask_art
from put import put
LUM = np.array((.2126, .7152, .0722))
lin = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
srgb = lambda a: np.clip(np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055), 0, 1)
N = 1080


def art(proj, wide=1.06):
    """原画と機体の範囲を、最後のコマの切り取り方(film.home。原画より 1.06 倍広い)に合わせる。"""
    k = round(N / wide)
    at = ((N - k) // 2,) * 2
    a, f = Image.open(proj / "refs/original.png").convert("RGB"), proj / "refs/mask.png"
    m = Image.open(f).convert("L") if f.exists() else Image.fromarray(mask_art(a))
    A = Image.new("RGB", (N, N), a.getpixel((3, 3)))
    A.paste(a.resize((k, k), Image.LANCZOS), at)
    M = Image.new("L", (N, N))
    M.paste(m.resize((k, k)), at)
    return np.asarray(A) / 255, np.asarray(M) > 127


def solve(sun, sky, want, P, K=np.arange(.6, 3.01, .05)):
    """空の光の倍率を求める。sun, sky = 太陽だけ・空だけのときの、機体の画素ごとの明るさ(光の量)。want = 原画の、暗い順の並びの P の位置での明るさ(画面の値 0〜1)。返り値 = 倍率, 試した倍率, それぞれの差(0〜255)"""
    d = np.array([np.abs(srgb(np.quantile(sun + k * sky, P)) - want).mean() * 255 for k in K])
    return K[int(d.argmin())], K, d


def main(proj):
    proj = pathlib.Path(proj).resolve()
    n = proj.name
    end = json.loads((proj / "out/scene/scene.json").read_text(encoding="utf8"))["end"]
    I = {}
    with ue.editor(hidden=True) as e:
        for k, s in (("sun", (1, 0)), ("sky", (0, 1))):
            o = proj / "out/uelight" / k
            e.run(f"import mecha, importlib; importlib.reload(mecha); mecha.lamps({n!r}, *{s})")
            e.shoot(n, o, [(end, end)], temporal=2)
            a = Image.open(o / f"{end:04}.png").convert("RGB")
            I[k] = lin(np.asarray(a.crop(((a.width - N) // 2, 0, (a.width + N) // 2, N))) / 255)
        e.run(f"import mecha; mecha.lamps({n!r})")
        e.quit() if e.mine else None
    A, m = art(proj)
    m = binary_erosion(m & (np.abs(I["sky"] - np.median(I["sky"][:40], (0, 1))).max(-1) > .06), iterations=6)
    P = np.linspace(.02, .98, 49)
    blur = lambda a: uniform_filter(a @ LUM, 5)[m]
    want = srgb(np.quantile(blur(lin(A)), P))
    k, K, d = solve(blur(I["sun"]), blur(I["sky"]), want, P)
    print(put(proj / "rig.py", "LIGHT.ue", float(f"{k:.2g}")))
    print(f"明るさの分布の、原画との差(0〜255): {min(d):.1f}(ue=1 なら {np.interp(1, K, d):.1f}、既定の 1.5 なら {np.interp(1.5, K, d):.1f})。比べた画素 {int(m.sum())}")
    f = proj / "out/uelight.jpg"
    Image.fromarray((np.hstack([A, srgb(I["sun"] + k * I["sky"])]) * 255).astype(np.uint8)).save(f, quality=92)
    print(f"見る: {f}(右の背景が白く飛ぶのは、2 枚を足した計算の絵だから。機体だけを見る)")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else print(__doc__)
