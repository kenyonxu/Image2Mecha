"""tidy.py — Python のコードを読みやすくそろえる。1 行に詰めた文を分け、長い行を括弧の中のコンマで折る。寸法の表は、1 行にいくつも並べたまま残す。

  python tools/tidy.py [ファイルやフォルダ ...]      省くと、リポジトリの .py を全部
  python tools/tidy.py --check                       直さずに、そろっていないファイルを出す(1 つでもあれば終了コード 1)

動きは変えない。直す前と後で、構文木とコメントが同じことを確かめてから書き込む。
"""
import argparse
import ast
import io
import pathlib
import re
import subprocess
import sys
import tokenize as tk
import unicodedata

import say

WIDTH = 140  # 1 行の幅(全角は 2)
SHORT = 100  # 「if x: return」のような短い 1 文は、この幅までなら 1 行のまま
HEADS = {"if", "elif", "else", "for", "while", "with", "try", "except", "finally", "def", "class", "async"}
TAILS = {"elif", "else", "except", "finally"}  # 前のかたまりの続き
SKIP = {tk.NL, tk.NEWLINE, tk.INDENT, tk.DEDENT, tk.COMMENT, tk.ENDMARKER}


def wide(s):
    return sum(2 if unicodedata.east_asian_width(c) in "FWA" else 1 for c in s)


class Line:
    """論理行 1 つ(改行をまたぐ括弧も 1 つに数える)。"""

    def __init__(self, text, toks, at):
        self.text, self.at = text, at
        self.toks = []  # (種類, 文字, 始, 終, 括弧の深さ)。f 文字列の中は入れない
        depth = inside = 0
        for t in toks:
            if t.type == tk.FSTRING_START:
                if not inside:
                    start = t
                inside += 1
                continue
            if t.type == tk.FSTRING_END:
                inside -= 1
                if not inside:
                    self.toks.append((tk.STRING, "f", at(start.start), at(t.end), depth))
                continue
            if inside:
                continue
            if t.string in (")", "]", "}") and t.type == tk.OP:
                depth -= 1
            self.toks.append((t.type, t.string, at(t.start), at(t.end), depth))
            if t.string in ("(", "[", "{") and t.type == tk.OP:
                depth += 1

    def split(self):
        """[(字下げの段, 文の始, 文の終)] と、後ろのコメント。"""
        T = [t for t in self.toks if t[0] not in SKIP]
        note = [t for t in self.toks if t[0] == tk.COMMENT and t[4] == 0]
        out, first, level, waiting = [], 0, 0, 0
        head = T[0][1] in HEADS
        for i, (_, s, _, _, depth) in enumerate(T):
            if depth:
                continue
            if s == "lambda":
                waiting += 1
            elif s == ":" and waiting:
                waiting -= 1
            elif s == ":" and head:
                out.append((0, T[first][2], T[i][3]))
                first, level, head = i + 1, 1, False
            elif s == ";":
                out.append((level, T[first][2], T[i - 1][3]))
                first = i + 1
        if first < len(T):
            out.append((level, T[first][2], T[-1][3]))
        return out, " ".join(t[1] for t in note)

    def fold(self, a, b, pad, shift):
        """文 [a, b) を、幅に収まるように折る。もとからある改行は残す。"""
        keep = {t[2] for t in self.toks if t[0] in (tk.NL, tk.NEWLINE)}
        rows, start = [], a
        for k in sorted(k for k in keep if a < k < b):
            rows.append((start, k))
            start = k + 1
        rows.append((start, b))
        cuts = {}
        prev = None
        loops = set()  # for と in の間(x, y, z を並べる所)では折らない
        for t in self.toks:
            if t[1] == "in":
                loops.discard(t[4])
            if prev and t[4] and a < t[2] < b and t[0] not in SKIP:
                if prev[1] == "," and not loops:
                    cuts[t[2]] = t[4]
                elif t[1] in ("for", "if", "else", "and", "or") and t[0] == tk.NAME:
                    cuts[t[2]] = t[4] + 0.5
            if t[1] == "for" and t[0] == tk.NAME:
                loops.add(t[4])
            prev = t
        out = []
        for n, (x, y) in enumerate(rows):
            s = self.text[x:y].rstrip()
            if not s.strip():
                continue
            if n:
                lead = len(s) - len(s.lstrip())
                x += lead
                front = " " * max(0, lead + shift)
            else:
                front = pad
            while True:
                rest = self.text[x:y].rstrip()
                if wide(front + rest.split("\n")[-1]) <= WIDTH:
                    break
                C = [(c, d) for c, d in cuts.items() if x < c < x + len(rest)]
                fit = [q for q in C if wide(front + self.text[x : q[0]].rstrip()) <= WIDTH]
                full = [q for q in fit if wide(self.text[x : q[0]]) > WIDTH * 0.35] or fit
                if not C:
                    break
                if full:
                    low = min(d for _, d in full)
                    level = [q for q in full if q[1] == low]
                    cut, d = max([q for q in level if x + len(rest) - q[0] > 16] or level)  # 最後の数文字だけの行を残さない
                else:
                    cut, d = min(C)
                out.append(front + self.text[x:cut].rstrip())
                x, front = cut, pad + " " * 4 * min(3, max(1, int(d)))
            out.append(front + rest)
        return out


def tidy(src):
    starts = [0]
    for l in src.split("\n"):
        starts.append(starts[-1] + len(l) + 1)
    at = lambda p: starts[p[0] - 1] + p[1]
    out, group = [], []
    for t in tk.generate_tokens(io.StringIO(src).readline):
        if t.type in (tk.INDENT, tk.DEDENT, tk.ENDMARKER):
            continue
        if group is None:  # コメントだけの行の改行
            group = []
            continue
        if not group and t.type == tk.NL:
            out.append("")
            continue
        if not group and t.type == tk.COMMENT:
            out.append(src[starts[t.start[0] - 1] : at(t.end)])
            group = None
            continue
        group.append(t)
        if t.type != tk.NEWLINE:
            continue
        out += write(Line(src, group, at), " " * group[0].start[1])
        group = []
    return "\n".join(out).rstrip("\n") + "\n"


def write(line, pad):
    S, note = line.split()
    a, b = S[0][1], S[-1][2]
    whole = line.text[a:b]
    head = line.toks[0][1]
    body = [q for q in S if q[0]]
    one = len(S) == 1 or (len(S) == 2 and len(body) == 1 and "\n" not in whole and wide(pad + whole) <= SHORT)
    if one:
        rows = line.fold(a, b, pad, 0)
    else:
        parts = [line.fold(x, y, pad + " " * 4 * lv, 4 * lv) for lv, x, y in S]
        rows = sum(parts, [])
    if not note:
        return rows
    if len(rows) == 1 and wide(rows[0]) + wide(note) + 2 <= WIDTH or one and "\n" in whole:
        return rows[:-1] + [f"{rows[-1]}  {note}"]
    if head in TAILS:
        return [f"{rows[0]}  {note}"] + rows[1:] if not one else rows[:-1] + [f"{rows[-1]}  {note}"]
    if one or body:
        return [pad + note] + rows
    # 文を分けた行の注記は、「b = 棒の上の面」のように名前で始まればその文に、ほかは最後の文に付ける
    name = re.match(r"# (\w+)(?:, \w+)* = ", note)
    at = next((i for i, q in enumerate(parts) if name and re.match(rf"\s*(?:\w+, )*{name[1]}\b[^=(]*=", q[0])), len(parts) - 1)
    last = parts[at]
    if len(last) == 1 and wide(last[0]) + wide(note) + 2 <= WIDTH:
        parts[at] = [f"{last[0]}  {note}"]
    else:
        parts[at] = [pad + note] + last
    return sum(parts, [])


def same(a, b):
    """構文木と、コメントの集まりが同じか。"""
    notes = lambda s: sorted(t.string for t in tk.generate_tokens(io.StringIO(s).readline) if t.type == tk.COMMENT)
    return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b)) and notes(a) == notes(b)


if __name__ == "__main__":
    A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A.add_argument("paths", nargs="*")
    A.add_argument("--check", action="store_true")
    v = A.parse_args()
    H = pathlib.Path(__file__).resolve().parents[1]
    if v.paths:
        F = [f for p in map(pathlib.Path, v.paths) for f in (sorted(p.rglob("*.py")) if p.is_dir() else [p])]
    else:
        ask = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"]
        r = subprocess.run(ask, cwd=H, capture_output=True, text=True, encoding="utf8", check=True)
        F = [H / f for f in r.stdout.splitlines() if (H / f).exists()]
    n = 0
    for f in F:
        old = f.read_text(encoding="utf8")
        new = tidy(old)
        if new == old:
            continue
        if not same(old, new):
            sys.exit(f"{f}: 整えると中身が変わるので、止めました(tidy.py の不具合)")
        n += 1
        print(("そろっていない: " if v.check else "整えた: ") + str(f))
        if not v.check:
            f.write_text(new, encoding="utf8", newline="\n")
    print(f"{len(F)} 本のうち {n} 本")
    sys.exit(v.check and n > 0)
