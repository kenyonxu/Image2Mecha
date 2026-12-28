"""部品 1 つを、四面図とまったく同じ縮尺・位置の平行投影で描く(Blender 側)。compare.py から呼ばれる。
部品スクリプトは make(P) と VIEWS を持つ。VIEWS = {視点: (四面図の中で部品の原点が写る px, m/px, 切り出す四角 x0,y0,x1,y1)}"""
import json, pathlib, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import assemble, studio
from angle import AX
from forge import Part


def load(src):
    """部品スクリプトを単体で組む。"""
    import importlib.util
    src = pathlib.Path(src).resolve()
    sys.path[:0] = [str(src.parent), str(src.parent.parent)]
    sp = importlib.util.spec_from_file_location(src.stem, src)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    assemble.reset()
    e = bpy.data.objects.new(src.stem, None)
    bpy.context.scene.collection.objects.link(e)
    P = Part(e, assemble.materials())
    m.make(P)
    o = P.build()
    return m, o


if __name__ == "__main__":
    src, out, scale, samples = sys.argv[sys.argv.index("--") + 1:]
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m, o = load(src)
    sc = bpy.context.scene
    cam = studio.setup(sc, samples=int(samples), bg=(1, 1, 1))
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    cam.data.type = "ORTHO"
    cam.data.clip_start = .01
    key = bpy.data.objects["key"]
    X = np.array([v.co for v in o.data.vertices])
    print("BBOX", X.min(0).round(3).tolist(), X.max(0).round(3).tolist(), "頂点", len(X), "面", len(o.data.polygons))
    json.dump(dict(ref=getattr(m, "REF", pathlib.Path(src).stem), views=m.VIEWS), open(out / "views.json", "w", encoding="utf8"))
    for v, (px, k, (x0, y0, x1, y1)) in m.VIEWS.items():
        r, u = (Vector(a) for a in AX[v])
        z = r.cross(u)
        w, h = x1 - x0, y1 - y0
        kx, kz = (k, k) if np.isscalar(k) else k
        cam.matrix_world = Matrix.Translation(r * ((x0 + x1) / 2 - px[0]) * kx + u * (px[1] - (y0 + y1) / 2) * kz + z * 20) @ Matrix((r, u,
                z)).transposed().to_4x4()
        sc.render.resolution_x, sc.render.resolution_y = round(w * float(scale)), round(h * float(scale))
        sc.render.pixel_aspect_x, sc.render.pixel_aspect_y = 1, kz / kx
        key.rotation_euler = (r * -.55 + u * .85 + z * 1.0).to_track_quat("Z", "Y").to_euler()  # 光は常に画面の左上手前から
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.ortho_scale = w * kx
        sc.render.filepath = str(out / f"{v}.png")
        bpy.ops.render.render(write_still=True)
