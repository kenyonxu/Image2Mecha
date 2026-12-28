"""say.py — 画面に出す文字の扱いをそろえる。ほかの道具を呼ぶ道具と、記号を出す道具が、import するだけで効く。
日本語版 Windows の Python は、出力をほかのプログラムへ渡すときに cp932 で書く。道具が道具を呼んで出力を受け取る所は UTF-8 で読むので、そのままだと文字化けし、cp932 に無い字(² や — など)では止まる。
そこで、これから呼ぶ道具には UTF-8 で書かせ、自分は端末の文字コードのまま、出せない字だけを ? に替える。
呼んだ道具の出力は、受け取ってから自分で print する(受け取らずに端末へ流すと、UTF-8 のまま出て化ける)。"""
import os, sys
os.environ["PYTHONUTF8"] = "1"
os.environ.pop("PYTHONIOENCODING", None)  # 後ろの方は、あると PYTHONUTF8 より強い
for f in (sys.stdout, sys.stderr):
    if hasattr(f, "reconfigure"): f.reconfigure(errors="replace")  # 出力の口が無い・差し替えられているとき(Unreal の中など)は、何もしない
