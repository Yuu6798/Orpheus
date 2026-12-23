"""`mv handoff run` の代役アダプタ（テストと手元の確認用）。ネットワークに出ない。標準ライブラリだけで動く。

依頼の束（request.json と入力 PNG）を読み、仕事の種類（edit / layers / cutout / depth / normal / upscale / generate）に応じた
合成の PNG 画像を書き出し、image-job-result/0.1 の JSON を書く。

    python scripts/image_standin.py --request REQ --output OUT --outputs-dir DIR
                                    [--fill 220,40,40] [--leak] [--resize WxH] [--block REASON]

設定（--adapter に渡す JSON）の例:
    {"tool": "image-standin", "version": "0.1", "sends_data": false,
     "argv": ["/abs/python", "/abs/Orpheus/scripts/image_standin.py",
              "--request", "{request}", "--output", "{output}", "--outputs-dir", "{outputs_dir}"]}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
import zlib
from pathlib import Path

RESULT_SCHEMA = "image-job-result/0.1"
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png(path: Path) -> tuple[int, int, str, bytearray]:
    """8-bit 非インターレース PNG（L / RGB / RGBA）を標準ライブラリだけで読む。"""
    data = path.read_bytes()
    if data[:8] != PNG_SIG:
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or interlace != 0:
        raise ValueError(f"Unsupported PNG (bit_depth={bit_depth}, interlace={interlace}): {path}")
    channels_map = {0: (1, "L"), 2: (3, "RGB"), 6: (4, "RGBA")}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color_type={color_type}: {path}")
    bpp, mode = channels_map[color_type]
    raw = zlib.decompress(bytes(idat))
    stride = width * bpp
    out = bytearray(height * stride)
    prev = bytearray(stride)
    src = 0
    for y in range(height):
        ftype = raw[src]
        src += 1
        row = bytearray(raw[src:src + stride])
        src += stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(left, up, up_left)) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unsupported PNG filter type {ftype}")
        out[y * stride:(y + 1) * stride] = row
        prev = row
    return width, height, mode, out


def write_png(path: Path, width: int, height: int, mode: str, pixels: bytes | bytearray) -> None:
    """8-bit PNG（L / RGB / RGBA）を標準ライブラリだけで書く。"""
    color_types = {"L": (1, 0), "RGB": (3, 2), "RGBA": (4, 6)}
    bpp, color_type = color_types[mode]
    stride = width * bpp
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # Filter: None
        raw.extend(pixels[y * stride:(y + 1) * stride])

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    compressed = zlib.compress(bytes(raw), level=6)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b""))


def to_rgb(width: int, height: int, mode: str, pixels: bytearray) -> bytearray:
    if mode == "RGB":
        return bytearray(pixels)
    out = bytearray(width * height * 3)
    if mode == "RGBA":
        for i in range(width * height):
            out[i * 3:i * 3 + 3] = pixels[i * 4:i * 4 + 3]
    elif mode == "L":
        for i, v in enumerate(pixels):
            out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = v
    return out


def resize_nearest(width: int, height: int, mode: str, pixels: bytearray, new_w: int, new_h: int) -> bytearray:
    bpp = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
    out = bytearray(new_w * new_h * bpp)
    for ny in range(new_h):
        sy = min(height - 1, int(ny * height / new_h))
        for nx in range(new_w):
            sx = min(width - 1, int(nx * width / new_w))
            src_off = (sy * width + sx) * bpp
            dst_off = (ny * new_w + nx) * bpp
            out[dst_off:dst_off + bpp] = pixels[src_off:src_off + bpp]
    return out


def pixel_hash(width: int, height: int, mode: str, pixels: bytes | bytearray) -> str:
    if mode == "L":
        rgb = to_rgb(width, height, mode, bytearray(pixels))
        header = f"RGB:{width}x{height}:".encode("ascii")
        return hashlib.sha256(header + bytes(rgb)).hexdigest()
    header = f"{mode}:{width}x{height}:".encode("ascii")
    return hashlib.sha256(header + bytes(pixels)).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_rgb(text: str) -> tuple[int, int, int]:
    parts = [int(v.strip()) for v in text.split(",")]
    if len(parts) != 3 or not all(0 <= v <= 255 for v in parts):
        raise ValueError(f"--fill must be R,G,B (0..255): {text!r}")
    return parts[0], parts[1], parts[2]


def _parse_size(text: str) -> tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"--resize must be WxH: {text!r}")
    w, h = int(parts[0]), int(parts[1])
    if w < 1 or h < 1:
        raise ValueError(f"--resize dimensions must be positive: {text!r}")
    return w, h


def _record_output(packet_dir: Path, out_path: Path, width: int, height: int, mode: str, pixels: bytes | bytearray, role: str) -> dict:
    write_png(out_path, width, height, mode, pixels)
    rel = out_path.resolve().relative_to(packet_dir.resolve()).as_posix()
    return {
        "file": rel,
        "role": role,
        "sha256": file_hash(out_path),
        "pixel_sha256": pixel_hash(width, height, mode, pixels),
        "size": [width, height],
        "format": "PNG",
        "mode": mode,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--outputs-dir", type=Path)
    parser.add_argument("--fill", default="220,40,40", help="RGB color used inside mask for edit (default: 220,40,40)")
    parser.add_argument("--invert", action="store_true", help="invert RGB pixels inside mask instead of filling")
    parser.add_argument("--leak", action="store_true", help="intentionally alter pixels outside mask (test failure case)")
    parser.add_argument("--resize", help="intentionally resize output to WxH (test size mismatch)")
    parser.add_argument("--block", help="simulate a blocked response with this reason")
    args = parser.parse_args(argv)

    started = time.monotonic()
    raw = args.request.read_bytes()
    req_sha = hashlib.sha256(raw).hexdigest()
    request = json.loads(raw.decode("utf-8"))
    packet_dir = args.request.parent.resolve()
    out_dir = (args.outputs_dir or (packet_dir / "outputs")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tool = {"name": "image-standin", "version": "0.1", "model": "standin"}
    if args.block:
        result = {
            "schema_version": RESULT_SCHEMA,
            "request_sha256": req_sha,
            "status": "blocked",
            "reason": args.block,
            "tool": tool,
            "outputs": [],
            "usage": None,
            "elapsed_s": round(time.monotonic() - started, 4),
            "interaction_id": None,
            "text": None,
        }
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 1

    kind = request["kind"]
    inputs = request.get("inputs") or []
    base_item = next((i for i in inputs if i["role"] == "base"), None)
    mask_item = next((i for i in inputs if i["role"] == "mask"), None)
    outputs = []

    if kind in ("layers", "cutout") and base_item is None:
        print(f"{kind} requires a base input", file=sys.stderr)
        return 2

    if kind == "edit":
        if base_item is None or mask_item is None:
            print("edit requires base and mask inputs", file=sys.stderr)
            return 2
        bw, bh, bmode, bpix = read_png(packet_dir / base_item["file"])
        mw, mh, mmode, mpix = read_png(packet_dir / mask_item["file"])
        if (bw, bh) != (mw, mh):
            print(f"base size {(bw, bh)} != mask size {(mw, mh)}", file=sys.stderr)
            return 2
        rgb = to_rgb(bw, bh, bmode, bpix)
        m_bpp = {"L": 1, "RGB": 3, "RGBA": 4}[mmode]
        fill_r, fill_g, fill_b = _parse_rgb(args.fill)
        for idx in range(bw * bh):
            mval = mpix[idx * m_bpp]
            if mval > 127:
                off = idx * 3
                if args.invert:
                    rgb[off] = 255 - rgb[off]
                    rgb[off + 1] = 255 - rgb[off + 1]
                    rgb[off + 2] = 255 - rgb[off + 2]
                else:
                    rgb[off], rgb[off + 1], rgb[off + 2] = fill_r, fill_g, fill_b
        if args.leak:
            # 左上 4x4 を意図的に汚す（範囲外変化のテスト用）
            for y in range(min(4, bh)):
                for x in range(min(4, bw)):
                    off = (y * bw + x) * 3
                    rgb[off], rgb[off + 1], rgb[off + 2] = 0, 255, 0
        out_w, out_h = bw, bh
        if args.resize:
            out_w, out_h = _parse_size(args.resize)
            rgb = resize_nearest(bw, bh, "RGB", rgb, out_w, out_h)
        outputs.append(_record_output(packet_dir, out_dir / "out_00.png", out_w, out_h, "RGB", rgb, "output"))

    elif kind == "layers":
        assert base_item is not None  # 上で確かめている
        bw, bh, bmode, bpix = read_png(packet_dir / base_item["file"])
        bg = to_rgb(bw, bh, bmode, bpix)
        fg = bytearray(bw * bh * 4)
        for y in range(bh // 4, (bh * 3) // 4):
            for x in range(bw // 4, (bw * 3) // 4):
                off4 = (y * bw + x) * 4
                off3 = (y * bw + x) * 3
                fg[off4:off4 + 3] = bg[off3:off3 + 3]
                fg[off4 + 3] = 255
        outputs.append(_record_output(packet_dir, out_dir / "layer_00.png", bw, bh, "RGB", bg, "background"))
        outputs.append(_record_output(packet_dir, out_dir / "layer_01.png", bw, bh, "RGBA", fg, "layer"))

    elif kind == "cutout":
        assert base_item is not None  # 上で確かめている
        bw, bh, bmode, bpix = read_png(packet_dir / base_item["file"])
        rgb = to_rgb(bw, bh, bmode, bpix)
        rgba = bytearray(bw * bh * 4)
        for y in range(bh):
            for x in range(bw):
                inside = (bw // 4 <= x < (bw * 3) // 4) and (bh // 4 <= y < (bh * 3) // 4)
                off3 = (y * bw + x) * 3
                off4 = (y * bw + x) * 4
                rgba[off4:off4 + 3] = rgb[off3:off3 + 3]
                rgba[off4 + 3] = 255 if inside else 0
        outputs.append(_record_output(packet_dir, out_dir / "out_00.png", bw, bh, "RGBA", rgba, "cutout"))

    else:
        # depth / normal / upscale / generate
        if base_item is not None:
            bw, bh, bmode, bpix = read_png(packet_dir / base_item["file"])
            rgb = to_rgb(bw, bh, bmode, bpix)
            out_w, out_h = (bw * 2, bh * 2) if kind == "upscale" else (bw, bh)
            if (out_w, out_h) != (bw, bh):
                rgb = resize_nearest(bw, bh, "RGB", rgb, out_w, out_h)
        else:
            out_w, out_h = 64, 64
            rgb = bytearray([120, 160, 200] * (out_w * out_h))
        if args.resize:
            out_w, out_h = _parse_size(args.resize)
            rgb = resize_nearest(bw if base_item else 64, bh if base_item else 64, "RGB", rgb, out_w, out_h)
        outputs.append(_record_output(packet_dir, out_dir / "out_00.png", out_w, out_h, "RGB", rgb, kind))

    result = {
        "schema_version": RESULT_SCHEMA,
        "request_sha256": req_sha,
        "status": "ok",
        "reason": None,
        "tool": tool,
        "outputs": outputs,
        "usage": None,
        "elapsed_s": round(time.monotonic() - started, 4),
        "interaction_id": None,
        "text": None,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
