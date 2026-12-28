"""比較シート。 python tools/sheet.py out.jpg [--cols 2] [--h 640] [--band 0] [--box x0,y0,x1,y1] 画像=ラベル 画像@R=ラベル 動画.mp4#97,196=ラベル ...
  @R は画像の右半分だけを使う。動画は、# の後ろに書いた番号のコマを取り出す(最初のコマが 1)。--box は、どの画像も同じ所(px)を切り抜く。--band は、ラベルを画像に重ねず、上に付けた帯(高さ px)に書く
  例: 2 つの動画の同じコマを、上下に並べる   python tools/sheet.py x.jpg --cols 3 a.mp4#97,196,236=前 b.mp4#97,196,236=後"""
import argparse, subprocess
import pc
from PIL import Image, ImageDraw


def movie(v, F):
    """動画 v から、番号 F のコマを取り出す(最初のコマが 1)。返り値 = 画像の並び(F の順)。"""
    w, h = map(int, subprocess.run([pc.tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=width,height", "-of",
                "csv=p=0:s=x", v], capture_output=True, text=True, check=True).stdout.strip().split("x"))
    G = sorted(set(F))
    b = subprocess.run([pc.tool("ffmpeg"), "-v", "error", "-i", v, "-vf", "select=" + "+".join(f"eq(n\\,{f - 1})" for f in G), "-fps_mode",
            "passthrough", "-frames:v", str(len(G)), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    n = w * h * 3
    if len(b) != n * len(G):
        raise SystemExit(f"{v} に、{F} のうち無いコマがあります({len(b) // n} / {len(G)} コマを取り出せた)")
    return [Image.frombytes("RGB", (w, h), b[n * G.index(f):n * (G.index(f) + 1)]) for f in F]


def pick(it):
    """引数 1 つ → [(画像, ラベル), …]"""
    p, _, lab = it.partition("=")
    v, _, F = p.partition("#")
    if F:
        F = [int(f) for f in F.split(",")]
        return [(im, f"{lab} {f}".strip()) for im, f in zip(movie(v, F), F)]
    half = p.endswith("@R")
    im = Image.open(p.removesuffix("@R")).convert("RGBA")
    return [(im.crop((im.width // 2 + 4, 0, im.width, im.height)) if half else im, lab or p.removesuffix("@R"))]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("items", nargs="+")
    a.add_argument("--cols", type=int, default=2)
    a.add_argument("--h", type=int, default=640)
    a.add_argument("--band", type=int, default=0)
    a.add_argument("--box")
    a = a.parse_args()
    F = pc.font(22)
    T = []
    for im, lab in (q for it in a.items for q in pick(it)):
        im = im.convert("RGBA")
        im = im.crop(tuple(map(int, a.box.split(",")))) if a.box else im
        bg = Image.new("RGBA", im.size, (243, 236, 230, 255))
        bg.alpha_composite(im)
        im = bg.convert("RGB")
        im = im.resize((round(im.width * a.h / im.height), a.h))
        if a.band:
            b = Image.new("RGB", (im.width, im.height + a.band), "white")
            b.paste(im, (0, a.band))
            im = b
        ImageDraw.Draw(im).text((10, 6), lab, (200, 30, 30), F)
        T.append(im)
    rows = [T[i:i + a.cols] for i in range(0, len(T), a.cols)]
    S = Image.new("RGB", (max(sum(i.width for i in r) for r in rows), (a.h + a.band) * len(rows)), "white")
    for y, r in enumerate(rows):
        x = 0
        for i in r:
            S.paste(i, (x, y * (a.h + a.band)))
            x += i.width
    S.save(a.out, quality=90)
    print(a.out, S.size)
