"""原画と作品の同じ場所を、原画の px の目盛り付きで左右に並べる。直す場所の px を読み取るため。
  python tools/ab.py projects/<名> <match の版> x0,y0,x1,y1[;x0,y0,x1,y1 …] [出力の頭] [--k 倍率] [--st 目盛り]"""
import argparse, pathlib, sys
import pc
from ver import need, ver
from PIL import Image, ImageDraw
A = argparse.ArgumentParser()
[A.add_argument(a) for a in ("proj", "ver", "boxes")]
A.add_argument("out", nargs="?")
A.add_argument("--k", type=float)
A.add_argument("--st", type=int)
a = A.parse_args()
P = pathlib.Path(a.proj).resolve()
sys.path[:0] = [str(P), str(P / "parts")]
import rig
F = pc.font(14, "arial.ttf")
O = P / "out" / ver(a.ver)
src, W = rig.IMAGE
def fit(p):
    im = Image.open(p).convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, (214, 206, 202, 255)), im).convert("RGB")
    return im if im.width == W else im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
ims = [fit(src), fit(need(O / "match.png", f"match {P.name} {O.name}"))]
for n, b in enumerate(a.boxes.split(";")):
    x0, y0, x1, y1 = map(int, b.split(","))
    k = a.k or min(960 / (x1 - x0), 1100 / (y1 - y0))
    st = a.st or (10 if k > 2.4 else 20)
    w, h = round((x1 - x0) * k), round((y1 - y0) * k)
    S = Image.new("RGB", (w * 2 + 8, h), "white")
    for i, im in enumerate(ims):
        c = im.crop((x0, y0, x1, y1)).resize((w, h), Image.LANCZOS)
        d = ImageDraw.Draw(c, "RGBA")
        for r, lo, hi, L in ((0, x0, x1, h), (1, y0, y1, w)):
            for v in range(-(-lo // st) * st, hi, st):
                q = (v - lo) * k
                big = v % (st * 5) == 0
                d.line((q, 0, q, L) if r == 0 else (0, q, L, q), fill=(255, 40, 40, 130 if big else 40) if r == 0
                    else (60, 90, 255, 130 if big else 40))
                if big or (k * st > 34 and v % (st * 2) == 0):
                    d.text((q + 2, 1) if r == 0 else (2, q), str(v), fill=(200, 0, 0) if r == 0 else (0, 0, 210), font=F, stroke_width=2,
                        stroke_fill="white")
        S.paste(c, (i * (w + 8), 0))
    o = f"{a.out or O / 'ab'}_{n}.jpg"
    S.save(o, quality=90)
    print(o, S.size)
