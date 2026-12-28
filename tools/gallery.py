"""できた機体を 1 枚に並べる。1 行 = 原画 | 同じカメラで描いた作品 | 正面 | 左側面 | 背面。数字は、いちばん新しい match の記録から読む。
  python tools/gallery.py [出力=projects/gallery.jpg] [--h 1 行の高さ] [--readme] [機体 ...]      機体を省くと、.mp4 まで出来ている物を全部。--readme で README.ja.md の表も更新"""
import argparse, json, pathlib, re
import pc
from ver import need, versions
from PIL import Image, ImageDraw
H = pathlib.Path(__file__).resolve().parents[1]
A = argparse.ArgumentParser()
A.add_argument("names", nargs="*")
A.add_argument("--out", default=str(H / "projects/gallery.jpg"))
A.add_argument("--h", type=int, default=440)
A.add_argument("--readme", action="store_true", help="README.ja.md の作例の表も書き直す")
a = A.parse_args()
BG = (243, 236, 230)
F = lambda s: pc.font(s, "meiryob.ttc", "YuGothB.ttc")


def flat(p):
    """透明な背景を、紙の色に置く。"""
    im = Image.open(p).convert("RGBA")
    b = Image.new("RGBA", im.size, (*BG, 255))
    b.alpha_composite(im)
    return b.convert("RGB")


def row(d):
    V = versions(d / "out")[-1]
    m = json.load(open(V / "match.json", encoding="utf8"))
    s = a.h
    P = Image.open(V / "pair.jpg")  # 左が原画、右が同じカメラで描いた作品
    ims = [Image.open(d / "refs/original.png").convert("RGB"),
        P.crop((P.width - P.height, 0, P.width, P.height))] + [flat(need(d / "out/views" / f"{v}.png", f"turn {d.name}"))
        for v in ("front", "side", "back")]
    w = [s, s] + [round(s * .92)] * 3
    r = Image.new("RGB", (sum(w) + 6 * 4, s), "white")
    x = 0
    for im, k in zip(ims, w):
        n = max(im.size)
        q = Image.new("RGB", (n, n), BG if im is not ims[0] else im.getpixel((3, 3)))
        q.paste(im, ((n - im.width) // 2, (n - im.height) // 2))
        q = q.resize((s, s), Image.LANCZOS).crop(((s - k) // 2, 0, (s + k) // 2, s))
        r.paste(q, (x, 0))
        x += k + 6
    t = ImageDraw.Draw(r)
    f = F(round(s * .040))
    t.text((10, s - round(s * .075)), f"{d.name}   重なり {m['iou']:.3f}   輪郭のずれ 平均 {m['mean_px']:.1f}px", font=f, fill=(40, 38, 40),
        stroke_width=3, stroke_fill="white")
    return r


D = [H / "projects" / n for n in a.names] or sorted(p.parents[1] for p in H.glob("projects/*/out/*.mp4") if p.stem == p.parents[1].name)
R = [row(d) for d in D]
f = F(20)
top = 34
S = Image.new("RGB", (R[0].width, top + sum(r.height + 6 for r in R)), "white")
t = ImageDraw.Draw(S)
x = 0
for n, k in zip(("原画", "作品(同じカメラ)", "正面", "左側面", "背面"), (a.h, a.h) + (round(a.h * .92),) * 3):
    t.text((x + 8, 3), n, font=f, fill=(40, 38, 40))
    x += k + 6
y = top
for r in R:
    S.paste(r, (0, y))
    y += r.height + 6
S.save(a.out, quality=90)
print(a.out, S.size, " ".join(d.name for d in D))


def readme():
    """README.ja.md の作例の表(<!-- 作例 --> と <!-- /作例 --> の間)を、測った記録から書き直す。"""
    f = H / "README.ja.md"
    t = f.read_text(encoding="utf8")
    L = ["| 作例 | 原画との重なり(IoU) | 輪郭のずれ(平均) | 長さ | 動画 | Blender ファイル |", "|---|---|---|---|---|---|"]
    for d in D:
        m = json.load(open(versions(d / "out")[-1] / "match.json", encoding="utf8"))
        s = json.load(open(d / "out/status.json", encoding="utf8")).get("final", {}).get("text", "")
        n = re.search(r"([\d.]+) 秒", s)
        o = f"projects/{d.name}/out/{d.name}"
        L.append(f"| {d.name} | {m['iou']:.3f} | {m['mean_px']:.1f}px | {n[1] + '秒' if n else ''} | [{d.name}.mp4]({o}.mp4) | [{d.name}.blend]({o}.blend) |")
    n = re.sub(r"(<!-- 作例 -->\n).*?(<!-- /作例 -->)", lambda q: q[1] + "\n".join(L) + "\n" + q[2], t, flags=re.S)
    f.write_text(n, encoding="utf8", newline="\n")
    print("\n".join(L), "" if n != t else "(変化なし)", sep="\n")


if a.readme: readme()
