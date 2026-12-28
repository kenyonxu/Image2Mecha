"""全身を原画と同じカメラで描き、原画と重ねて差を測る。
  python tools/match.py projects/<名前> [--tag v02] [--samples 16] [--no-render]
  python tools/match.py projects/<名前> --photo side [--tag v02]     採寸に使った写真(tools/photos.py)と重ねる。出力は out/<tag>_side/。姿勢は rig.PHOTO、切り抜きの手直しは、写真ごとに rig.PHOTO_DROP(機体でない所)と rig.PHOTO_KEEP(機体の所)に px の多角形で書ける
出力(out/<tag>/): match.png  overlay.jpg(灰=一致 赤=足りない 青=はみ出し)  pair.jpg(原画|作品)  zoom_<部位>.jpg(rig.py の ZOOM)  match.json"""
import argparse, json, pathlib, subprocess, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
H = pathlib.Path(__file__).parent
sys.path.insert(0, str(H))
import say
from compare import edge_err, lay, outside
from fit import load
from ver import ver


def mask_art(im, edge=4.5, dark=70):
    """原画の機体を切り抜く。背景と影は濃淡がなめらか、機体の外周は急に変わる。縁から「なめらかで真っ黒でない」画素をたどれる範囲が背景。refs/mask.png があればそちらを使う。"""
    g = np.asarray(im.convert("RGB")).astype(float)
    grad = np.max([ni.gaussian_gradient_magnitude(g[..., i], 1.0) for i in range(3)], 0)
    L = g.mean(2)
    ok = (grad < edge) & (L > dark)
    lab, n = ni.label(ok)
    bg = np.isin(lab, outside(lab))
    bg |= ni.binary_dilation(bg, iterations=3) & (L > np.where(bg, L, 0).max() - 45)  # 境界の幅だけ背景を戻す
    # 囲まれた背景(脚の間・腕の間)も、背景と同じ明るさでなめらかなら背景
    med = np.median(g[bg & (L > 215)], 0)
    near = (np.abs(g - med).max(2) < 9) & (grad < edge)
    lab, n = ni.label(near)
    s = ni.sum(near, lab, range(1, n + 1))
    bg |= np.isin(lab, 1 + np.flatnonzero(s > 600))
    m = ni.binary_opening(~bg, iterations=2)
    lab, n = ni.label(m)
    s = ni.sum(m, lab, range(1, n + 1))
    return lab == 1 + np.argmax(s)


def mask_blue(im):
    """青い背景の写真の、機体のおおまかな範囲(mask_sky の下書き)。背景も床も、機体の塗装より青に寄っている。黒い部品は、青みの薄い暗い所。"""
    g = np.stack([ni.gaussian_filter(q, .8) for q in np.asarray(im.convert("RGB")).astype(float).transpose(2, 0, 1)], -1)
    blue = g[..., 2] - g[..., 0]
    pad = (np.abs(g - g[2, 2]).max(2) < 3) | (np.abs(g - g[-3, -3]).max(2) < 3)  # 正方形にするときに足した余白
    pad = ni.binary_dilation(ni.binary_opening(pad, iterations=3), iterations=6)
    m = (blue < 4) | (g.max(2) < 105) & (blue < 34)
    y, x = np.mgrid[0:g.shape[0], 0:g.shape[1]] / g.shape[0] - .5
    A = np.stack([x ** i * y ** j for i in range(6) for j in range(6 - i)], -1)
    for _ in range(4):  # 背景の青みを、なめらかな曲面で推定する。機体は、そこより青みが薄い
        k = ~ni.binary_dilation(m, iterations=8) & ~pad
        k[::3], k[:, ::3] = False, False
        d = blue - A @ np.linalg.lstsq(A[k], blue[k], rcond=None)[0]
        m = (d < -np.where(g.max(2) < 105, 14, 9)) & ~pad
    # 日なたの青みで薄れた所へ広げる
    m = ni.binary_propagation(ni.binary_opening(m, iterations=1), mask=(d < -np.where(g.max(2) < 105, 12, 7.5)) & ~pad)
    m = ni.binary_opening(ni.binary_closing(m, iterations=2), iterations=2)
    lab, n = ni.label(m)
    k = ni.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, 1 + np.flatnonzero(k > .025 * k.max()))
    lab, n = ni.label(~m)
    return m | np.isin(lab, 1 + np.flatnonzero(ni.sum(~m, lab, range(1, n + 1)) < 900))


def mask_sky(im, drop=(), keep=(), r=36):
    """青い背景の写真から機体を切り抜く。mask_blue の輪郭から r px までの帯を、OpenCV の GrabCut(色の分布と、色の境い目)で決め直す。床の影の漏れと、日なたの塗装の欠けが直る。drop・keep は手直し(機体でない所・機体の所の、px の多角形)。"""
    m = mask_blue(im).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    t = np.where(m, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    t[cv2.erode(m, k) > 0], t[cv2.dilate(m, k) == 0] = cv2.GC_FGD, cv2.GC_BGD
    for P, v in ((drop, cv2.GC_BGD), (keep, cv2.GC_FGD)):
        for p in P: cv2.fillPoly(t, [np.round(p).astype(np.int32)], v)
    cv2.setRNGSeed(1)
    cv2.grabCut(cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR), t, None, np.zeros((1, 65)), np.zeros((1, 65)), 6,
        cv2.GC_INIT_WITH_MASK)
    m = (t & 1).astype(np.uint8)
    n, lab, s, _ = cv2.connectedComponentsWithStats(m)
    return np.isin(lab, 1 + np.flatnonzero(s[1:, cv2.CC_STAT_AREA] > 1500))


def photo_mask(proj, rig, photo):
    """採寸に使った写真の、機体の範囲。切り抜いた画 refs/photos/<写真>_mask.png があれば、それを使う。"""
    d = pathlib.Path(proj) / "refs" / "photos"
    if (d / f"{photo}_mask.png").exists():
        return np.asarray(Image.open(d / f"{photo}_mask.png").convert("L")) > 127
    return mask_sky(Image.open(d / f"{photo}.png").convert("RGB"), *(getattr(rig, n, {}).get(photo, ()) for n in ("PHOTO_DROP",
                "PHOTO_KEEP")))


def pair(a, b, box=None, k=1.0):
    if box:
        a, b = a.crop(box), b.crop(box)
    w, h = round(a.width * k), round(a.height * k)
    o = Image.new("RGB", (w * 2 + 8, h), "white")
    o.paste(a.resize((w, h), Image.LANCZOS), (0, 0))
    o.paste(b.resize((w, h), Image.LANCZOS), (w + 8, 0))
    return o


def colors(art, mine, out):
    """同じ画素で、材質ごとに原画と作品の色を比べる。姿勢が合っているほど正確。明るさの中央値と、暗い側・明るい側(10%, 90%)。"""
    f = out / "match_id.png"
    if not f.exists():
        return {}
    ids = np.round(np.asarray(Image.open(f).convert("RGBA")).astype(float)[..., 0] / 6).astype(int)
    al = np.asarray(Image.open(f).convert("RGBA"))[..., 3] > 127
    A, B = np.asarray(art).astype(float), np.asarray(mine).astype(float)
    res = {}
    for i, n in enumerate(json.load(open(out / "match_id.json"))):
        m = ni.binary_erosion(al & (ids == i + 1), iterations=4)
        if m.sum() > 400:
            q = lambda X: [np.percentile(X[m].mean(1), p) for p in (10, 50, 90)]
            a, b = np.median(A[m], 0), np.median(B[m], 0)
            res[n] = dict(art=a.round().tolist(), mine=b.round().tolist(), n=int(m.sum()))
            print(f"  色 {n:8} 原画 {a.astype(int)} 明暗 {np.round(q(A)).astype(int)}  作品 {b.astype(int)} 明暗 {np.round(q(B)).astype(int)}  {m.sum()}px")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("proj")
    p.add_argument("--tag", default="work")
    p.add_argument("--samples", default="16")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--photo")
    a = p.parse_args()
    proj = pathlib.Path(a.proj).resolve()
    rig = load(proj)
    out = proj / "out" / (ver(a.tag) + (f"_{a.photo}" if a.photo else ""))
    out.mkdir(parents=True, exist_ok=True)
    size, src, fit = rig.IMAGE[1], rig.IMAGE[0], proj / "fit.json"
    if a.photo:
        from photos import Photos
        V = Photos(proj, posed=True)
        size, src, fit = V.size, proj / "refs" / "photos" / f"{a.photo}.png", out / "camera.json"
        json.dump(dict(camera=V.cam[a.photo], size=size), open(fit, "w"))
    if not a.no_render:
        r = subprocess.run([sys.executable, str(H / "bl.py"), str(H / "render.py"), str(proj / "build.py"), str(out), "--views", "",
                "--fit", str(fit), "--size", str(size), "--samples", a.samples, *(["--pose", "photo"] if a.photo else [])],
            capture_output=True, text=True,
            encoding="utf8", errors="replace")
        log = r.stdout + r.stderr
        if r.returncode or "Traceback" in log:
            sys.exit("\n".join(l for l in log.splitlines() if "eprec" not in l)[-3500:])
        print("\n".join(l for l in log.splitlines() if l.startswith(("BBOX", "MISS", "TIME"))))
    art = Image.open(src).convert("RGB")
    b = Image.open(out / "match.png").convert("RGBA")
    bg = Image.new("RGBA", b.size, (243, 236, 230, 255))
    bg.alpha_composite(b)
    mine = bg.convert("RGB")
    mk = proj / "refs" / "mask.png"  # 切り抜いた画があれば、それを使う
    if a.photo: ma = photo_mask(proj, rig, a.photo)
    else: ma = np.asarray(Image.open(mk).convert("L")) > 127 if mk.exists() else mask_art(art)
    Image.fromarray((ma * 255).astype(np.uint8)).save(out / "mask_art.png")
    mb = np.asarray(b)[..., 3] > 127
    if getattr(rig, "SHADOW", None) and not a.photo:  # 床の影は輪郭の比較から外す(rig.py に px の多角形で書く)
        q = Image.new("L", art.size, 0)
        [ImageDraw.Draw(q).polygon(s, fill=255) for s in rig.SHADOW]
        q = np.asarray(q) > 0
        ma, mb = ma & ~q, mb & ~q
    iou = (ma & mb).sum() / (ma | mb).sum()
    m, p95 = edge_err(ma, mb)
    mm = 1000 / json.load(open(fit, encoding="utf8"))["camera"][3]
    print(f"原画との重なり IoU {iou:.3f}  輪郭のずれ 平均 {m:.1f}px ({m * mm:.0f}mm)  95% {p95:.0f}px")
    json.dump(dict(iou=float(iou), mean_px=float(m), p95_px=float(p95), mean_mm=float(m * mm), colors=colors(art, mine, out)),
        open(out / "match.json", "w", newline="\n"), indent=1)
    Image.fromarray(lay(np.array(mine), ma, mb, np.asarray(mine.convert("L")))).save(out / "overlay.jpg", quality=92)
    pair(art, mine).save(out / "pair.jpg", quality=92)
    for n, box in ({} if a.photo else getattr(rig, "ZOOM", {})).items():
        pair(art, mine, box, min(3, 760 / max(box[2] - box[0], box[3] - box[1]))).save(out / f"zoom_{n}.jpg", quality=93)
    print(out)
