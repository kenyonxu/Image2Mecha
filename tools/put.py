"""put.py — 道具が解いた値を、rig.py などの元の場所へ書き込む。値の所だけを置き換え、ほかの字・注釈・並びは変えない。
  from put import put;  put(proj / "rig.py", "LIGHT.ue", 1.4)     → "LIGHT.ue 1.5 → 1.4"
場所 = いちばん外で決めている名前と、その dict の中の名前を . でつないだ物(名前に . が入るときは、組で ("PART", "prow.y"))。dict に無い名前は、最後に足す。計算式で書いてある値は、書き換えずに止まる(手で決めた物なので)。"""
import ast, pathlib


class Hand(ValueError):
    """手で書く必要のある所。"""


def _text(v):
    if isinstance(v, dict):
        return "dict(" + ", ".join(f"{k}={_text(q)}" for k, q in v.items()) + ")"
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(map(_text, v)) + ("," if len(v) == 1 else "") + ")"
    return f"{float(v):.10g}" if not isinstance(v, (str, bool, int)) else repr(v)


def _plain(n):
    """数・文字・その組だけでできた式か。"""
    return not any(isinstance(q, (ast.BinOp, ast.IfExp, ast.Subscript, ast.Attribute, ast.comprehension, ast.Lambda))
        or isinstance(q, ast.Name)
        and q.id != "dict" for q in ast.walk(n))


def put(file, path, value):
    file = pathlib.Path(file)
    b = file.read_bytes().replace(b"\r\n", b"\n")
    name, *inner = path.split(".") if isinstance(path, str) else path
    path = ".".join([name, *inner])
    A = [n for n in ast.parse(b).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    line = f"{file.name} の {path} = {_text(value)}"
    if len(A) != 1: raise Hand(f"{line} は手で書いてください({name} を決めている行が {len(A)} つ)")
    L = b.split(b"\n")
    at = lambda r, c: sum(len(q) + 1 for q in L[:r - 1]) + c
    n, new, old = A[0].value, _text(value), None
    for i, k in enumerate(inner):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "dict" and not n.args:
            D, form = {q.arg: q.value for q in n.keywords}, "{}={}"
        elif isinstance(n, ast.Dict):
            D, form = {getattr(q, "value", None): v for q, v in zip(n.keys, n.values)}, '"{}": {}'
        else:
            raise Hand(f"{line} は手で書いてください({'.'.join([name, *inner[:i]])} が dict ではない)")
        if k in D: n = D[k]
        elif i < len(inner) - 1: raise Hand(f"{line} は手で書いてください({k} が無い)")
        else:  # 最後に足す
            e = at(n.end_lineno, n.end_col_offset) - 1
            new, old, span = (", " if D else "") + form.format(k, new), "(なし)", (e, e)
    if old is None:
        if not _plain(n):
            raise Hand(f"{line} は手で書いてください(いまは式: {ast.unparse(n)[:60]})")
        span = at(n.lineno, n.col_offset), at(n.end_lineno, n.end_col_offset)
        old = b[slice(*span)].decode()
        if ast.dump(ast.parse(old, mode="eval")) == ast.dump(ast.parse(new, mode="eval")):
            return f"{file.name} の {path}  {old}(同じ)"
    out = b[:span[0]] + new.encode() + b[span[1]:]
    ast.parse(out)
    file.write_bytes(out)
    return f"{file.name} の {path}  {old} → {_text(value)}"
