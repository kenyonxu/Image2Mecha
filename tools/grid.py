"""画像の一部を拡大し、元画像の座標目盛りを重ねる。対応点を読み取るため。
  python tools/grid.py 入力.png 出力.png x0,y0,x1,y1 [倍率=長辺 1500px になる値] [目盛り]"""
import sys
import pc
from PIL import Image, ImageDraw
src, out, box = sys.argv[1:4]
x0, y0, x1, y1 = map(int, box.split(","))
k = float(sys.argv[4]) if len(sys.argv) > 4 else 1500 / max(x1 - x0, y1 - y0)
st = int(sys.argv[5]) if len(sys.argv) > 5 else 10 if k > 2.4 else 20
im = Image.open(src).convert("RGB").crop((x0, y0, x1, y1)).resize((round((x1 - x0) * k), round((y1 - y0) * k)), Image.LANCZOS)
d = ImageDraw.Draw(im, "RGBA")
F = pc.font(15, "arial.ttf")
big = st * 5
lab = big if k < 3 else st * 2
for v in range((x0 // st + 1) * st, x1, st):
    X = (v - x0) * k
    d.line((X, 0, X, im.height), fill=(255, 40, 40, 120 if v % big == 0 else 36))
    if v % lab == 0:
        d.text((X + 2, 2), str(v), fill=(200, 0, 0, 255), font=F, stroke_width=2, stroke_fill=(255, 255, 255, 255))
for v in range((y0 // st + 1) * st, y1, st):
    Y = (v - y0) * k
    d.line((0, Y, im.width, Y), fill=(40, 60, 255, 120 if v % big == 0 else 36))
    if v % lab == 0:
        d.text((2, Y + 1), str(v), fill=(0, 0, 210, 255), font=F, stroke_width=2, stroke_fill=(255, 255, 255, 255))
im.save(out, quality=93)
print(out, im.size)
