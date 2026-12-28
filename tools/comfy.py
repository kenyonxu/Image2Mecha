"""ComfyUI を使う補助ツール(標準ライブラリのみ)。

  python tools/comfy.py image   --prompt "..." --out refs/original.png [--seed 1] [--size 1280x1024]
  python tools/comfy.py rough3d --image refs/original.png --out refs/rough.glb [--model pixal3d|trellis2]

どこの ComfyUI を使うかは、環境変数 COMFY で決める(サーバーの名前や鍵は、ここには書かない)。
  COMFY=http://127.0.0.1:8188   その URL へ直接つなぐ(省いたときは、これ)
  COMFY=名前                    SSH でつなぐサーバー。~/.ssh/config に書いた名前(利用者名と鍵もそこに書く)。トンネルは自動で開閉する
"""
import argparse, contextlib, json, os, pathlib, random, socket, subprocess, sys, time, urllib.parse, urllib.request, uuid
import pc

SSH = ["-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10", "-o",
    "BatchMode=yes"]


@contextlib.contextmanager
def comfy():
    to = os.environ.get("COMFY", "http://127.0.0.1:8188")
    if "://" in to:
        try: urllib.request.urlopen(to.rstrip("/") + "/queue", timeout=5).read()
        except OSError as e:
            sys.exit(f"ComfyUI({to})につながりません: {e}\n環境変数 COMFY に、URL か、SSH でつなぐサーバーの名前を指定してください")
        yield to.rstrip("/")
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([pc.tool("ssh"), *SSH, "-N", "-L", f"127.0.0.1:{port}:127.0.0.1:8188", to])
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            if p.poll() is not None:
                sys.exit("SSHトンネルを開けませんでした")
            try:
                urllib.request.urlopen(base + "/queue", timeout=3).read()
                break
            except OSError:
                time.sleep(0.25)
        else:
            sys.exit("ComfyUI が応答しません")
        yield base
    finally:
        p.terminate()


def post(base, path, obj):
    r = urllib.request.Request(base + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(r, timeout=60).read()
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: {e.code} {e.read().decode(errors='replace')[:3000]}")


def upload(base, path):
    path = pathlib.Path(path)
    b = uuid.uuid4().hex
    name = f"i2m_{uuid.uuid4().hex[:8]}{path.suffix.lower()}"
    body = (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(base + "/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.load(urllib.request.urlopen(r, timeout=120))["name"]


def run(base, graph, out, timeout=1800):
    pid = json.loads(post(base, "/prompt", {"prompt": graph}))["prompt_id"]
    t = time.time()
    while time.time() - t < timeout:
        h = json.load(urllib.request.urlopen(f"{base}/history/{pid}", timeout=30)).get(pid)
        if h:
            break
        time.sleep(1)
    else:
        sys.exit("時間切れ。ジョブ " + pid + " はサーバーに残っている可能性があります")
    if h["status"]["status_str"] != "success":
        sys.exit(json.dumps(h["status"]["messages"][-1], ensure_ascii=False)[:3000])
    files = [f for o in h["outputs"].values() for v in o.values() if isinstance(v, list) for f in v
             if isinstance(f, dict) and f.get("type") == "output"]
    if not files:
        sys.exit("出力がありません: " + json.dumps(h["outputs"])[:1000])
    q = urllib.parse.urlencode({k: files[0].get(k, "") for k in ("filename", "subfolder", "type")})
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(urllib.request.urlopen(f"{base}/view?{q}", timeout=300).read())
    print(f"{out} ({out.stat().st_size/1e6:.1f} MB, {time.time()-t:.0f}s)")
    # 他サービスと共有のメモリを返す。別のジョブが待っていれば触らない。
    s = json.load(urllib.request.urlopen(base + "/queue", timeout=30))
    if not s["queue_running"] and not s["queue_pending"]:
        post(base, "/free", {"unload_models": True, "free_memory": True})


def n(cls, **inputs):
    return {"class_type": cls, "inputs": inputs}


def image_graph(prompt, seed, w, h):
    return {
        "u": n("UNETLoader", unet_name="z_image_turbo_bf16.safetensors", weight_dtype="default"),
        "c": n("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="lumina2", device="default"),
        "v": n("VAELoader", vae_name="ae.safetensors"),
        "m": n("ModelSamplingAuraFlow", model=["u", 0], shift=3.0),
        "p": n("CLIPTextEncode", clip=["c", 0], text=prompt),
        "q": n("CLIPTextEncode", clip=["c", 0], text="low quality, blurry, cropped"),
        "l": n("EmptySD3LatentImage", width=w, height=h, batch_size=1),
        "k": n("KSampler", model=["m", 0], positive=["p", 0], negative=["q", 0], latent_image=["l", 0], seed=seed,
               steps=8, cfg=1.0, sampler_name="res_multistep", scheduler="simple", denoise=1.0),
        "d": n("VAEDecode", samples=["k", 0], vae=["v", 0]),
        "s": n("SaveImage", images=["d", 0], filename_prefix="image2mecha/image")}


def rough_graph(image, model, seed, faces, res):
    """導入済みワークフロー 3d_pixal3d_trellis2_image_to_model の軽量版(高解像度の焼き込みを省き頂点色で出力)。"""
    def ks(m, src, lat, steps, cfg, sched, sd):
        return n("KSampler", model=m, positive=[src, 0], negative=[src, 1], latent_image=lat, seed=sd, steps=steps,
                 cfg=cfg, sampler_name="euler", scheduler=sched, denoise=1.0)
    g = {
        "img": n("LoadImage", image=image),
        "bgm": n("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors"),
        "msk": n("RemoveBackground", bg_removal_model=["bgm", 0], image=["img", 0]),
        "crop": n("ImageCropToMask", images=["img", 0], masks=["msk", 0], width=1024, height=1024, pad_factor=1.1,
                  grow_mask=0, background="#000000"),
        "clip": n("CLIPVisionLoader", clip_name="dino_v3_L_naf_fp32.safetensors"),
        "unet": n("UNETLoader", unet_name=f"{'pixal3d' if model == 'pixal3d' else 'trellis_2'}_int8_convrot.safetensors",
                  weight_dtype="default"),
        "svae": n("VAELoader", vae_name="trellis_2_shape_vae_bf16.safetensors"),
        "tvae": n("VAELoader", vae_name="trellis_2_texture_vae_bf16.safetensors"),
        "o1": n("CFGOverride", model=["unet", 0], cfg=1.0, start_percent=0.667, end_percent=1.0),
        "r1": n("RescaleCFG", model=["o1", 0], multiplier=0.7),
        "ms": n("ModelSamplingSD3", model=["r1", 0], shift=5.0),
        "o2": n("CFGOverride", model=["unet", 0], cfg=1.0, start_percent=0.769, end_percent=1.0),
        "r2": n("RescaleCFG", model=["o2", 0], multiplier=0.5),
        "e": n("EmptyTrellis2LatentStructure", batch_size=1),
        "k1": ks(["ms", 0], "cond", ["e", 0], 12, 7.5, "normal", seed),
        "vox": n("VaeDecodeStructureTrellis2", samples=["k1", 0], vae=["svae", 0], resolution="32"),
        "ss": n("Trellis2ShapeStage", positive=["cond", 0], negative=["cond", 1], voxel=["vox", 0]),
        "k2": ks(["r2", 0], "ss", ["ss", 2], 20, 7.5, "normal", seed),
        "up": n("Trellis2UpsampleStage", positive=["ss", 0], negative=["ss", 1], shape_latent=["k2", 0],
                vae=["svae", 0], target_resolution=res),
        "k3": ks(["r2", 0], "up", ["up", 2], 12, 7.5, "simple", seed),
        "shape": n("VaeDecodeShapeTrellis", samples=["k3", 0], vae=["svae", 0]),
        "ts": n("Trellis2TextureStage", positive=["up", 0], negative=["up", 1], shape_latent=["k3", 0]),
        "k4": ks(["unet", 0], "ts", ["ts", 2], 12, 1.0, "normal", seed),
        "col": n("VaeDecodeTextureTrellis", samples=["k4", 0], vae=["tvae", 0], shape_subdivides=["shape", 1]),
        "dec": n("DecimateMesh", mesh=["shape", 0], target_face_count=faces, placement_mode="midpoint"),
        "nrm": n("MeshSmoothNormals", mesh=["dec", 0], crease_angle=180.0),
        "pnt": n("PaintMesh", mesh=["nrm", 0], voxel_colors=["col", 0]),
        "save": n("SaveGLB", mesh=["pnt", 0], filename_prefix="image2mecha/rough")}
    if model == "pixal3d":
        g["mgm"] = n("LoadMoGeModel", model_name="moge_2_vitl_normal_fp16.safetensors")
        g["mg"] = n("MoGeInference", moge_model=["mgm", 0], image=["crop", 0], resolution_level=9, fov_x_degrees=0.0,
                    batch_size=4, force_projection=True, apply_mask=True, refine_steps=3)
        g["fov"] = n("MoGeGeometryToFOV", moge_geometry=["mg", 0], axis="horizontal", unit="degrees")
        g["cond"] = n("Pixal3DConditioning", clip_vision_model=["clip", 0], image=["crop", 0], camera_angle_x=["fov", 0])
    else:
        g["cond"] = n("Trellis2Conditioning", clip_vision_model=["clip", 0], image=["crop", 0])
    return g


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    sp = a.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("image")
    i.add_argument("--prompt", required=True)
    i.add_argument("--size", default="1280x1024")
    r = sp.add_parser("rough3d")
    r.add_argument("--image", required=True)
    r.add_argument("--model", choices=["pixal3d", "trellis2"], default="pixal3d")
    r.add_argument("--faces", type=int, default=400000)
    r.add_argument("--res", type=int, default=1024)
    for q in (i, r):
        q.add_argument("--out", required=True)
        q.add_argument("--seed", type=int, default=random.randrange(2**31))
    a = a.parse_args()
    print("seed", a.seed, flush=True)
    with comfy() as base:
        if a.cmd == "image":
            w, h = map(int, a.size.split("x"))
            g = image_graph(a.prompt, a.seed, w, h)
        else:
            g = rough_graph(upload(base, a.image), a.model, a.seed, a.faces, a.res)
        run(base, g, a.out)
