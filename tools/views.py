"""原画から四面図(2x2: 正面・側面・背面・真上)を、画像生成のモデルに描いてもらう。原画は OpenAI に送信される。
  python tools/views.py --image refs/original.png --part "左前脚だけ" --out refs/leg/views.png [--note "補足"]
        Codex のログインと利用枠を使う。Codex には画像生成だけを直接呼ぶ口が無いので、あいだに LLM が 1 回入る。頼む文は決まっているので、考える量は最小にしている
  python tools/views.py … --api
        OpenAI の画像 API を直接呼ぶ(LLM は通さない)。環境変数 OPENAI_API_KEY が要り、Codex の利用枠とは別に API の料金がかかる"""
import argparse, base64, json, os, pathlib, shutil, subprocess, sys, tempfile, urllib.error, urllib.request
import pc, say
MODEL, SIZE = "gpt-image-2.6-sunburst", "1536x1536"  # API で使うモデル(細部に強いほう)と、絵の大きさ px


def ask(part, note=""):
    return f"""添付画像の機体について、対象: {part}。
2x2 に並べた設計用の四面図を1枚描く。左上=正面、右上=機体の左側面(機首が左向き)、左下=背面、右下=真上(機首が下向き)。
4つとも同じ縮尺、完全な平行投影、対象全体が枠内、対象以外の部品は描かない、真っ白な背景、影なし、文字なし。
形・色分け・パネルライン・ボルト・部品の数は添付画像に忠実にし、隠れて見えない部分だけ自然に補う。{note}"""


def api(image, prompt, out):
    """画像 API を 1 回呼ぶ。store=False = OpenAI の側に、続きの編集のための写しを残さない。"""
    key = os.environ.get("OPENAI_API_KEY") or sys.exit("環境変数 OPENAI_API_KEY がありません。--api を外すと、Codex のログインで描きます")
    f = pathlib.Path(image)
    kind = {".jpg": "jpeg", ".jpeg": "jpeg", ".webp": "webp"}.get(f.suffix.lower(), "png")
    q = dict(model=MODEL, prompt=prompt, size=SIZE, quality="high", output_format="png", store=False,
        images=[dict(image_url=f"data:image/{kind};base64,{base64.b64encode(f.read_bytes()).decode()}")])
    r = urllib.request.Request(os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/images/edits",
        json.dumps(q).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(r, timeout=600) as a: J = json.load(a)
    except urllib.error.HTTPError as e:
        sys.exit(f"画像が生成されませんでした({e.code})\n{e.read().decode('utf8', 'replace')[:1500]}")
    except urllib.error.URLError as e: sys.exit(f"OpenAI につながりません: {e.reason}")
    out.write_bytes(base64.b64decode(J["data"][0]["b64_json"]))


def codex(image, prompt, out):
    """Codex に、画像生成の道具を 1 回だけ使わせる。"""
    home = pathlib.Path(os.environ.get("CODEX_HOME", pathlib.Path.home() / ".codex"))
    exe = pc.codex() or sys.exit("codex が見つかりません。環境変数 CODEX に exe を指定してください")
    prompt = "組み込みの画像生成ツール(image_gen)を1回だけ使い、添付画像を参照画像として次を生成して。ファイル操作やコマンド実行は不要。生成したら終了。\n\n" + prompt
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([exe, "exec", "--json", "--effort", "low", "--skip-git-repo-check", "-s", "read-only", "-C", d, "-i",
                str(pathlib.Path(image).resolve()), "-"], input=prompt, capture_output=True, encoding="utf8", errors="replace", timeout=900)
    tid, said = "none", []
    for l in p.stdout.splitlines():
        try: e = json.loads(l)
        except ValueError: continue
        tid = e.get("thread_id", tid)
        if e.get("type") in ("error", "turn.failed") or e.get("item", {}).get("type") == "agent_message":
            said.append(json.dumps(e, ensure_ascii=False)[:600])
        if u := e.get("usage"):
            print(f"LLM が使った量(トークン) 入力 {u.get('input_tokens', 0)}(うち使い回し {u.get('cached_input_tokens', 0)}) 出力 {u.get('output_tokens', 0)}")
    img = sorted((home / "generated_images" / tid).glob("*.png"), key=os.path.getmtime)
    if not img: sys.exit("画像が生成されませんでした\n" + "\n".join(said) + p.stderr[-1500:])
    shutil.copy(img[-1], out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--image", required=True)
    a.add_argument("--part", default="機体全体")
    a.add_argument("--out", required=True)
    a.add_argument("--note", default="")
    a.add_argument("--prompt", help="四面図以外を頼むとき全文を指定")
    a.add_argument("--api", action="store_true", help="LLM を通さず、OpenAI の画像 API を直接呼ぶ(要 OPENAI_API_KEY)")
    a = a.parse_args()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (api if a.api else codex)(a.image, a.prompt or ask(a.part, a.note), out)
    print(out)
