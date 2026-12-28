"""out/ の中の物の呼び方。段階の版の名前(out/v01, v02, …)は、フォルダを名前で並べたときに番号の順になるよう、2 桁にそろえる。"""
import re, sys


def ver(name):
    """v3, 3, v03 → v03。番号でない名前(work など)はそのまま。"""
    m = re.fullmatch(r"v?(\d+)", str(name))
    return f"v{int(m[1]):02d}" if m else name


def versions(out, file="match.json"):
    """file がある版のフォルダを、番号の順に返す(最後が最新)。更新時刻は使わない。取り出し直した複製では、時刻が版の順にならない。"""
    return sorted(q.parent for q in out.glob(f"v[0-9][0-9]/{file}"))


def need(f, how):
    """途中の画像 f の場所を返す。無ければ、作り方を出して止まる(リポジトリには見るための完成品しか入れていないので、取り出した直後は、途中の画像が無い)。"""
    if not f.exists(): sys.exit(f"{f} がありません。先に python flow.py {how}")
    return f
