"""fit.py が解いたカメラ(方位, 仰角, ロール, px/m, 横, 縦, 1/距離)を Blender のカメラに写す。"""
import numpy as np
from mathutils import Matrix
from angle import axes, eye


def place(cam, q, size):
    """q の注視点は (0,0,2)。1/距離 が 0 に近ければ平行投影。"""
    far = q[6] < .004
    D = 60 if far else 1 / q[6]
    m = np.eye(4)
    m[:3, :3] = axes(q).T
    m[:3, 3] = eye(q, D)
    cam.matrix_world = Matrix(m.tolist())
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.clip_start = max(.1, D - 15)
    cam.data.clip_end = D + 40  # 被写体の前後だけにする。望遠で手前を 0.1m のままにすると、奥行きの分解能が数 mm まで落ちて薄い印が欠ける
    if far:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = size / q[3]
    else:
        cam.data.type = "PERSP"
        cam.data.lens = q[3] * D / size * cam.data.sensor_width
