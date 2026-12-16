"""合成例を同じ画角と光で描く。自分の制作データには不要。"""
import sys
from pathlib import Path

import bpy

scene = bpy.context.scene
for frame, path in zip((1, 3, 5), sys.argv[sys.argv.index("--") + 1:], strict=True):
    if Path(path).exists():
        raise ValueError("試写には未使用の保存先を指定してください")
    scene.frame_set(frame)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(Path(path).resolve())
    bpy.ops.render.render(write_still=True)
