"""例の処理。設定を読み、入力には無い新しい連番の PNG を作る。GPU も外部のライブラリも使わない。"""

import json
import os
import struct
import sys
import zlib
from pathlib import Path


def png(width, height, rows):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    raw = b"".join(b"\0" + row for row in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


look = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
(out / "frames").mkdir()
width, height, total = look["width"], look["height"], look["frames"]
for i in range(total):
    rows = []
    for y in range(height):
        mix = ((y / (height - 1)) + i / total) % 1
        rows.append(bytes(round(a + (b - a) * mix) for a, b in zip(look["from"], look["to"], strict=True)) * width)
    (out / "frames" / f"{i:04d}.png").write_bytes(png(width, height, rows))
    # この 1 行で、手元に進み具合が表示される
    Path(os.environ["JOB_PROGRESS"]).write_text(json.dumps({"done": i + 1, "total": total}), encoding="utf-8")
    print(f"frame {i + 1}/{total}", flush=True)
(out / "report.json").write_text(json.dumps({"frames": total, "size": [width, height]}), encoding="utf-8")
