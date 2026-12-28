"""型紙の板の中心・色・輪郭を px で表示する(部品のコードに書く数字を読むため)。
  python tools/plates.py projects/<名前> <図> <視点> 12 15 18      番号で
  python tools/plates.py projects/<名前> <図> <視点> 300,40,420,130 範囲(x0,y0,x1,y1)の中の、30px² 以上の板を全部(輪郭は省く)"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from pattern import Pattern, neat
V = getattr(Pattern(pathlib.Path(sys.argv[1]).resolve() / "parts" / "x.py", sys.argv[2]), sys.argv[3])
for t in sys.argv[4:]:
    if "," in t:
        for p in sorted(V.within(*map(float, t.split(",")), lo=30), key=lambda p: -p.area):
            print(f"{p.id:4} 中心 ({p.c[0]:.0f},{p.c[1]:.0f})  広さ {p.area:.0f}  範囲 {[round(float(v)) for v in p.box()]}  色 {tuple(p.rgb)}")
    else:
        p = V[int(t)]
        print(f"{p.id:4} 中心 ({p.c[0]:.0f},{p.c[1]:.0f})  広さ {p.area:.0f}  色 {tuple(p.rgb)}  輪郭",
            [tuple(int(round(v)) for v in a) for a in neat(p.poly, 1.7, V.dirs)])
