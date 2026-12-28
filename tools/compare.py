"""四面図と部品の一致を数値で確かめる。 python tools/compare.py projects/unit24/parts/torso.py [出力フォルダ]
左=四面図 中=作った部品 右=輪郭の重ね合わせ(灰=一致 赤=足りない 青=はみ出し)。
IoU=シルエットの重なり、ずれ=輪郭線どうしの距離(px と mm)。"""
import json, pathlib, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
import pc, say
H = pathlib.Path(__file__).parent


def outside(lab):
    """番号を付けた領域 lab のうち、画の縁に触れている領域の番号。"""
    e = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    return e[e > 0]


def lay(o, a, b, g):
    """手本の輪郭 a と作品の輪郭 b の重なりを、画 o に塗る。灰(作品の濃淡 g)=一致, 赤=足りない, 青=はみ出し。"""
    o[a & b] = (g[a & b, None] * .4 + 140).astype(np.uint8)
    o[a & ~b] = (235, 60, 50)
    o[b & ~a] = (50, 90, 235)
    return o


def mask_ref(im):
    """白背景の図から輪郭を取り出す。縁につながる明るい無彩色を背景とみなす。"""
    a = np.asarray(im.convert("RGB")).astype(float)
    bg = (a.min(2) > 236) & (np.ptp(a, axis=2) < 12)
    lab, n = ni.label(bg)
    m = ~np.isin(lab, outside(lab))
    m = ni.binary_opening(m, iterations=1)
    lab, n = ni.label(m)
    if n > 1:
        s = ni.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(s > .02 * s.max()))
    return ni.binary_fill_holes(m) if m.any() else m


def edge_err(a, b):
    ea, eb = a & ~ni.binary_erosion(a), b & ~ni.binary_erosion(b)
    da, db = ni.distance_transform_edt(~ea), ni.distance_transform_edt(~eb)
    d = np.r_[db[ea], da[eb]]
    return d.mean(), np.percentile(d, 95)


def main(part, out=None, scale=1.0, samples=16):
    part = pathlib.Path(part).resolve()
    proj = part.parent.parent
    out = pathlib.Path(out) if out else proj / "out" / "parts" / part.stem
    out.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "ortho.py"), str(part), str(out), str(scale), str(samples)],
        capture_output=True, text=True, encoding="utf8", errors="replace")
    log = r.stdout + r.stderr
    if r.returncode or "Traceback" in log:
        sys.exit("\n".join(l for l in log.splitlines() if "eprec" not in l)[-3000:])
    print("\n".join(l for l in log.splitlines() if l.startswith(("BBOX", "MISS"))))
    J = json.load(open(out / "views.json", encoding="utf8"))
    ref = Image.open(proj / "refs" / J["ref"] / "views.png").convert("RGB")
    rows, res = [], {}
    f = pc.font(20)
    for v, (px, k, box) in J["views"].items():
        a = ref.crop(box)
        b = Image.open(out / f"{v}.png").convert("RGBA")
        a = a.resize(b.size, Image.LANCZOS)
        ma = mask_ref(a)
        mb = np.asarray(b)[..., 3] > 127
        iou = (ma & mb).sum() / max(1, (ma | mb).sum())
        m, p95 = edge_err(ma, mb)
        mm = (k if np.isscalar(k) else k[0]) * 1000 / scale
        res[v] = dict(iou=round(float(iou), 4), mean_px=round(float(m), 2), p95_px=round(float(p95), 2), mean_mm=round(float(m * mm), 1))
        print(f"{v:6} IoU {iou:.3f}  輪郭のずれ 平均 {m:.1f}px ({m * mm:.0f}mm)  95% {p95:.1f}px")
        w = Image.new("RGBA", b.size, "white")
        w.alpha_composite(b)
        o = lay(np.full((*ma.shape, 3), 255, np.uint8), ma, mb, np.asarray(w.convert("L")))
        row = Image.new("RGB", (b.width * 3 + 20, b.height), "white")
        for i, q in enumerate((a, w.convert("RGB"), Image.fromarray(o))):
            row.paste(q, (i * (b.width + 10), 0))
        ImageDraw.Draw(row).text((8, 6), f"{v}  IoU {iou:.3f}  ずれ {m:.1f}px", fill="black", font=f)
        rows.append(row)
        row.save(out / f"cmp_{v}.jpg", quality=92)
    json.dump(res, open(out / "compare.json", "w"), indent=1)
    S = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        S.paste(r, (0, y))
        y += r.height
    S.save(out / "compare.jpg", quality=92)
    print(out / "compare.jpg", S.size)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:3])
