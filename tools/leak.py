"""leak.py — リポジトリに、この PC だけのパスや秘密(鍵・トークン・パスワード・メールアドレス)が入っていないかを調べる。
  python flow.py leak            いま入っているファイルと、これから入るファイル(flow.py test でも走る)
  python flow.py leak --all      過去のコミットの物も全部(Git LFS の古い版も)

.blend と .npz は圧縮されていて、そのまま探しても中は見えないので、展開してから探す。.blend を展開するのに Blender の Python を使うため、bl.py で動かす。
秘密らしい物を見つけても、値は出さない(先頭の 4 文字だけ)。"""
import io, pathlib, re, subprocess, sys, zipfile
H = pathlib.Path(__file__).resolve().parents[1]
# どの PC にもある場所と、例文の「...」は、この PC のパスには数えない
OPEN = re.compile(r".:[\\/]+(Program\b|ProgramData|Windows\b|\.\.\.)", re.I)
_dirs = lambda c, n: rb"(?<![A-Za-z0-9])[A-Za-z]:(?:[\\/]{1,2}" + c + rb"{2,}){%d,}" % n
TEXT, BINARY = _dirs(rb"[^\s\\/\"'<>|*?:`,;()\[\]{}]", 1), _dirs(rb"[\w .()+-]", 2)
WIDE = rb"[A-Za-z]\0:\0[\\/]\0(?:[\x20-\x7e]\0){6,}"  # UTF-16 で書かれたパス(Unreal の資産)
# 決まった書き出し → その形。書き出しの文字を先に探すので、数百 MB でも数秒で済む
KEYS = {rb"-----BEGIN ": rb"[A-Z ]*PRIVATE KEY", rb"sk-": rb"[\w-]{24,}", rb"github_pat_": rb"\w{30,}", rb"AKIA": rb"[0-9A-Z]{16}\b",
    rb"AIza": rb"[\w-]{35}", rb"hf_": rb"[A-Za-z0-9]{30,}", rb"eyJ": rb"[\w-]{15,}\.eyJ[\w-]{15,}",
    **{b"gh%c_" % c: rb"[A-Za-z0-9]{30,}" for c in b"pousr"},
    **{b"xox%c-" % c: rb"[\w-]{10,}" for c in b"abprs"}, **{k + b"_live_": rb"\w{16,}" for k in (b"sk", b"rk", b"whsec")}}
WORDS = [rb"(?i)\b(?:password|passwd|secret|token|api_?key)\b[\"']?\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']", rb"\w+://[^\s/:@\"']+:[^\s/@\"'{]+@",
    rb"\bid_(?:rsa|ed25519|ecdsa)\w*"]
LOCAL = [rb"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|jp|dev|io|local)\b",
    rb"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    rb"(?<![\w.])/(?:home|Users)/[A-Za-z][\w.-]+"]


def find(b, head, form, back=0):
    """b の中の head を順に探し、その back 文字前から form に合う物を返す。"""
    form, i = re.compile(form), b.find(head)
    while i >= 0:
        if i >= back and (m := form.match(b, i - back)): yield m[0]
        i = b.find(head, i + 1)


def git(*a, **k):
    return subprocess.run(["git", *a], cwd=H, capture_output=True, check=True, **k).stdout


def opened(b):
    """圧縮を解いた中身。"""
    if b[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(b), read_across_frames=True).read()
    if b[:4] == b"PK\3\4":
        with zipfile.ZipFile(io.BytesIO(b)) as z: return b"\n".join(z.read(n) for n in z.namelist())
    return b


def look(b):
    """中身 b から見つけた物 → {(種類, 見せる文字)}。文字の並びが偶然パスに見えることがあるので、文章でないファイルでは条件をきびしくする。"""
    b = opened(b)
    text = b"\0" not in b
    P = {p.decode("utf8", "replace") for h in (b":\\", b":/") for p in find(b, h, TEXT if text else BINARY, 1)}
    if not text:
        P |= {p.decode("utf-16le") for h in (b":\0\\\0", b":\0/\0") for p in find(b, h, WIDE, 2)}
    out = {("この PC のパス", p) for p in P if not OPEN.match(p) and (text or re.search("[a-z]{4}", p))}
    out |= {("秘密", h[:4].decode() + "…(伏せた)") for h, k in KEYS.items() for _ in find(b, h, rb"(?<![\w-])" + re.escape(h) + k)}
    if text:
        out |= {("秘密", m[:4].decode("utf8", "replace") + "…(伏せた)") for k in WORDS for m in re.findall(k, b)}
    if text: out |= {("個人や社内の宛先", m.decode()) for k in LOCAL for m in re.findall(k, b)}
    return out


def now():
    """いま入っているファイルと、これから入るファイル。"""
    for n in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode("utf8").split("\0"):
        if n and (H / n).is_file(): yield n, (H / n).read_bytes()


def past():
    """過去のコミットの物全部。LFS の中身は .git/lfs から読む。"""
    N = {}
    for l in git("rev-list", "--objects", "--all").decode("utf8", "replace").splitlines():
        N.setdefault(*(l.split(" ", 1) + ["コミットの文"])[:2])
    B, i, lost = git("cat-file", "--batch", input="\n".join(N).encode()), 0, 0
    lfs = pathlib.Path(git("rev-parse", "--git-common-dir").decode().strip())
    while i < len(B):
        j = B.index(b"\n", i)
        h, kind, n = B[i:j].decode().split()
        b, i = B[j + 1:j + 1 + int(n)], j + 2 + int(n)
        if kind == "tree": continue
        if m := re.match(rb"version https://git-lfs.*?sha256:((\w\w)(\w\w)\w+)", b, re.S):
            f = H / lfs / "lfs/objects" / m[2].decode() / m[3].decode() / m[1].decode()
            if not f.exists():
                lost += 1
                continue
            b = f.read_bytes()
        if kind == "commit": b = re.sub(rb"(?m)^(author|committer|Co-Authored-By:) .*$", b"", b)  # 作った人の名前は、わざと残す物
        yield N[h], b
    if lost: print(f"手元に無い古い版が {lost} 個あり、調べていない(git lfs fetch --all で取れる)")


if __name__ == "__main__":
    if not (H / ".git").exists():
        print("Git で取り出したフォルダではないので、調べない\n不合格 0")
        sys.exit()
    old = "--all" in sys.argv
    D, n = {}, 0
    for f, b in past() if old else now():
        n += 1
        for k in look(b): D.setdefault(k, set()).add(f)
    for (k, t), F in sorted(D.items()):
        print(f"NG  {k}: {t[:100]}  …  {' '.join(sorted(F)[:3])}{f' ほか {len(F) - 3} 個' if len(F) > 3 else ''}")
    print(f"{'過去の物も含めて ' if old else ''}{n} 個を調べた\n不合格 {len(D)}")
    sys.exit(bool(D))
