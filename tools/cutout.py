"""原画から機体だけを切り抜いた refs/mask.png を作る(白=機体)。match.py が、原画との重なりを測る土台に使う。
  python tools/cutout.py projects/<名前>        → refs/mask.png と 確認図 out/mask.jpg(緑=背景とみなした所)
考え方: 背景は、縁の色からなめらかに続く 1 枚の紙。床の影は、色味が背景のまま暗くなるだけ。機体は、色味が違うか、背景より明るいか、細かい模様がある。
自動で取りきれない所は rig.py に書く: KEEP=[多角形] は機体に、DROP=[多角形] は背景にする(px)。"""
import pathlib, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
from compare import outside


def paper(g, m=26):
    """縁の画素から、背景の色を 2 次の曲面で推定する。"""
    h, w = g.shape[:2]
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    A = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
    e = np.zeros((h, w), bool)
    e[:m] = e[-m:] = e[:, :m] = e[:, -m:] = True
    ok = e.copy()
    for _ in range(4):  # 縁に機体や影がかかっていても、外れ値として落とす
        c = np.linalg.lstsq(A[ok], g[ok], rcond=None)[0]
        d = np.abs(A @ c - g).max(-1)
        ok = e & (d < max(4, np.percentile(d[ok], 85)))
    return A @ c


def cutout(im, chroma=.030, dark=.34, area=140):
    g = np.asarray(im.convert("RGB")).astype(float)
    q = np.stack([ni.gaussian_filter(g[..., i], .8) for i in range(3)], -1)
    r = q / np.maximum(paper(g), 1)
    s = r.mean(-1)
    dev = np.abs(r - s[..., None]).max(-1) / np.maximum(s, .05)
    fine = np.max([ni.gaussian_gradient_magnitude(g[..., i], 1.0) for i in range(3)], 0)  # 模様・縁の強さ
    flat = (s < 1.075) & (s > dark) & (dev < chroma) & (fine < 4.5)
    lab, n = ni.label(flat)
    k = range(1, n + 1)
    like = ni.mean((np.abs(s - 1.005) < .025) & (dev < .012), lab, k)
    size = ni.sum(flat, lab, k)
    # 縁からつながる所(影も含む)と、囲まれていても半分以上が背景と同じ明るさ・色の所
    bg = np.isin(lab, np.r_[outside(lab), 1 + np.flatnonzero((size > area) & (like > .5))])
    for _ in range(3):  # 縁のぼけの幅だけ背景を戻す。影の縁の細い筋もここで消える
        bg |= ni.binary_dilation(bg, iterations=2) & (s > .50) & (s < 1.075) & (dev < .035) & (fine < 30) & (fine > 0)
    m = ~bg
    solid = ni.binary_opening(m, iterations=2)
    thin = m & ~ni.binary_dilation(solid, iterations=3)
    m &= ~(thin & (s > .45))
    lab, n = ni.label(ni.binary_opening(m, iterations=1))
    size = ni.sum(lab > 0, lab, range(1, n + 1))
    m = np.isin(lab, 1 + np.flatnonzero(size > .004 * size.max()))
    hole, n = ni.label(~m)
    size = ni.sum(~m, hole, range(1, n + 1))
    return m | np.isin(hole, 1 + np.flatnonzero(size < area))


def main(proj):
    from fit import load
    proj = pathlib.Path(proj).resolve()
    rig = load(proj)
    im = Image.open(proj / "refs/original.png").convert("RGB")
    m = Image.fromarray((cutout(im) * 255).astype(np.uint8))
    d = ImageDraw.Draw(m)
    for name, v in (("DROP", 0), ("KEEP", 255)):
        for p in getattr(rig, name, []):
            d.polygon([tuple(q) for q in p], fill=v)
    m.save(proj / "refs/mask.png")
    a = np.asarray(im).copy()
    b = np.asarray(m) < 128
    a[b] = (a[b] * .3 + np.array((40, 160, 60)) * .7).astype(np.uint8)
    (proj / "out").mkdir(exist_ok=True)
    Image.fromarray(a).save(proj / "out/mask.jpg", quality=92)
    print(proj / "out/mask.jpg", f"機体 {100 - b.mean() * 100:.1f}%")


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    main(sys.argv[1])
