"""素材（基準画像・深度・マスク）の読み込みと前処理。描画サイズごとに 1 回だけ行う。

- 基準画像: 出力の縦横比に cover で中央合わせし（余る側を切る）、描画サイズへ縮尺して線形 float32 に。
  camera.frame: source（fx-shot/0.3）なら切らずに元画像の全体を板にする（Assets.plate_size。出力より大きい元画像は、zoom 1 の
  視野が出力と同じ画素になるまで縮める。camera.plate: full なら縮めず元画像の画素のまま）。マスクと深度も同じ大きさにそろえる。
  切った割合は warnings に残す（黙って切らない）。切り出し範囲は Assets.box（元画像の正規化座標）。
  spec の座標（light.position・radius・emitter.size・camera.center）は**元画像**の正規化座標で、
  to_screen() / width_scale() が box を使って出力画素へ写す（出力の縦横比が変わっても対象に付いてくる）。
- マスク: 輝度（RGBA で alpha が一定でなければ alpha）を 0..1 にし、feather_px でぼかす
  （σ = feather_px/2、出力幅 1920 換算）。基準画像と同じ縦横比（誤差 1% 以内）であること。
- 深度: 8/16bit/float/RGB を 2〜98 パーセンタイルで 0..1 に正規化（外れ値で潰れない）。
  結果は 1 = 手前、0 = 奥（near: white|black で向きを揃える）。ほぼ一定の深度は情報が無いので
  使わない（Assets.depth = None。深度視差も light の depth ゲートも無効になり、警告を残す）。
  fx-shot/0.2 の下ごしらえ（normalize: none・regions・dilate_px・blur_px）があれば、切り出しの前に
  resolution の画素で 正規化 → 向き → regions → 太らせ → ぼかし の順に掛ける（prepare_depth。実制作の 2.5D と同じ順・同じ演算）。
  下ごしらえが無ければ 0.1 と同じ経路（切り出して縮尺 → 正規化）で、値もビット単位で同じ。
"""
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..io import PipelineError, sha256
from . import spec as fxspec
from .color import to_linear

CROP_WARN_FRACTION = 0.005


@dataclass
class Assets:
    size: tuple                      # (W, H) 描画サイズ
    plate_u8: np.ndarray             # uint8 (H, W, 3) sRGB（inpaint 用に保持）
    plate: np.ndarray                # float32 (H, W, 3) 線形
    masks: dict                      # id -> float32 (H, W) 0..1（ぼかし済み）
    depth: np.ndarray | None         # float32 (H, W) 0..1（1 = 手前）
    warnings: list = field(default_factory=list)
    box: tuple = (0.0, 0.0, 1.0, 1.0)   # cover の切り出し (x0, y0, x1, y1)。元画像の正規化座標
    plate_size: tuple | None = None     # camera.frame: source の板の大きさ（元画像の全体）。cover なら None（板は描画サイズ）
    background: np.ndarray | None = None  # float32 (H, W, 3) 線形（assets.background 外部背景板。未指定なら None）
    plane_images: dict = field(default_factory=dict)  # plane_id -> (premult_rgb float32 (H,W,3), alpha float32 (H,W))
    normal: np.ndarray | None = None      # float32 (H, W, 3) 単位法線（assets.normal カメラ空間 +X右/+Y上/+Z手前。未指定なら None）


def _open(path, role, icc=None, warnings=None):
    """画像を開く。icc は色の画像の assets.icc（ignore なら sRGB でない埋め込みプロファイルを warnings に書くだけ、convert なら sRGB へ変換する）。"""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"素材が見つかりません ({role}): {path.name}。spec のあるディレクトリからの相対パスを確認してください")
    try:
        image = Image.open(path)
        image.load()
        return image if icc is None else _managed(image, icc, role, warnings)
    except Exception as error:  # Pillow は形式ごとに別の例外を投げる
        raise PipelineError(f"素材を画像として読めません ({role}: {path.name}): {error}") from error


def _managed(image, icc, role, warnings):
    data = image.info.get("icc_profile")
    if not data:
        return image
    from PIL import ImageCms
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(data))
        name = (ImageCms.getProfileDescription(source) or "").strip() or "名前なし"
    except (ImageCms.PyCMSError, OSError) as error:
        if icc == "convert":
            raise PipelineError(f"{role} の ICC プロファイルを読めません: {error}") from error
        warnings.append(f"{role} の ICC プロファイルを読めません。画素の値をそのまま sRGB とみなします: {error}")
        return image
    if "srgb" in name.lower().replace(" ", ""):
        return image
    if icc == "ignore":
        warnings.append(f"{role} は sRGB でない ICC プロファイル（{name}）を持ちますが、画素の値をそのまま sRGB とみなします"
                        "（色を合わせるなら assets.icc を convert に。fx-shot/0.7）")
        return image
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    color = image if image.mode in ("RGB", "CMYK", "LAB", "L") else image.convert("RGB")
    try:
        converted = ImageCms.profileToProfile(color, source, ImageCms.createProfile("sRGB"), renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                              outputMode="RGB", flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
    except (ImageCms.PyCMSError, ValueError) as error:
        raise PipelineError(f"{role} を ICC プロファイル（{name}）から sRGB へ変換できません: {error}") from error
    if converted is None:
        raise PipelineError(f"{role} を ICC プロファイル（{name}）から sRGB へ変換できません")
    if alpha is not None:
        converted.putalpha(alpha)
    warnings.append(f"{role} を ICC プロファイル（{name}）から sRGB へ変換しました")
    return converted


def cover_box(src_w, src_h, out_w, out_h):
    """cover で中央合わせする切り出し (x0, y0, x1, y1) を元画像の正規化座標 0..1 で返す。"""
    target = out_w / out_h
    if src_w / src_h > target:  # 横が余る
        keep = (src_h * target) / src_w
        return ((1 - keep) / 2, 0.0, (1 + keep) / 2, 1.0)
    keep = (src_w / target) / src_h
    return (0.0, (1 - keep) / 2, 1.0, (1 + keep) / 2)


def _pixel_box(box, size):
    """box を基準画像の画素格子に丸める（実際に切り出す範囲と一致させ、座標変換の誤差を 1 画素未満にする）。"""
    width, height = size
    return (round(box[0] * width) / width, round(box[1] * height) / height,
            round(box[2] * width) / width, round(box[3] * height) / height)


def plate_geometry(cam, source_size, size):
    """カメラ設定・元素材の寸法・出力寸法から (box, plate_size, cover) を決める。

    load_assets・VideoShot・gate.faces が同じ計算を共有する。
    camera.frame == "source" のとき box は全面 (0, 0, 1, 1)、cover は zoom 1 の拡大率、
    plate_size は cover >= 1 または camera.plate == "full" なら元素材そのまま、それ以外は cover 倍の整数寸法。
    camera.frame == "cover" のとき box は画素格子に丸めた cover 切り出し、plate_size と cover は None。
    """
    src_w, src_h = int(source_size[0]), int(source_size[1])
    out_w, out_h = int(size[0]), int(size[1])
    if cam["frame"] == "source":
        box = (0.0, 0.0, 1.0, 1.0)
        cover = max(out_w / src_w, out_h / src_h)
        full = cam.get("plate") == "full"
        plate_size = (src_w, src_h) if cover >= 1 or full else (
            max(1, int(round(src_w * cover))), max(1, int(round(src_h * cover)))
        )
        return box, plate_size, cover
    return _pixel_box(cover_box(src_w, src_h, out_w, out_h), (src_w, src_h)), None, None


def to_screen(box, u, v):
    """元画像の正規化座標 (u, v) → cover で切った後の画面の正規化座標（0..1 が画面の端）。"""
    return (u - box[0]) / (box[2] - box[0]), (v - box[1]) / (box[3] - box[1])


def width_scale(box):
    """元画像の幅 1.0 が、画面の幅の何倍か（= 1 / 切り出し幅）。半径・size など元画像の幅基準の長さに掛ける。"""
    return 1.0 / (box[2] - box[0])


def _crop_resize(arr, box, size):
    height, width = arr.shape[:2]
    x0, x1 = int(round(box[0] * width)), int(round(box[2] * width))
    y0, y1 = int(round(box[1] * height)), int(round(box[3] * height))
    arr = arr[y0:y1, x0:x1]
    out_w, out_h = size
    if arr.shape[1] == out_w and arr.shape[0] == out_h:
        return np.ascontiguousarray(arr)
    shrinking = arr.shape[1] > out_w or arr.shape[0] > out_h
    return cv2.resize(arr, (out_w, out_h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)


def _gray01(image):
    """マスク画像 → float32 0..1。RGBA は alpha が一定でなければ alpha、それ以外は輝度。"""
    if image.mode in ("RGBA", "LA", "PA"):
        alpha = np.asarray(image.convert("RGBA"))[..., 3]
        if alpha.min() != alpha.max():
            return alpha.astype(np.float32) / 255.0
    if image.mode.startswith("I"):
        return np.clip(np.asarray(image, dtype=np.float32) / 65535.0, 0.0, 1.0)
    if image.mode == "F":
        return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    return np.asarray(image.convert("L")).astype(np.float32) / 255.0


def _raw_values(image):
    """深度画像 → float32（値域はそのまま。正規化は呼び出し側）。"""
    if image.mode.startswith("I") or image.mode == "F":
        return np.asarray(image, dtype=np.float32)
    return np.asarray(image.convert("L")).astype(np.float32)


def _check_aspect(role, image, base_size):
    bw, bh = base_size
    w, h = image.size
    if abs(w * bh - bw * h) > 0.01 * bw * h:
        raise PipelineError(f"{role} の縦横比が基準画像と違います（{w}x{h} と {bw}x{bh}）。同じ縦横比で作り直してください")


def normalize_depth(values, near):
    """深度を 2〜98 パーセンタイルで 0..1 にし、1 = 手前に揃える。平坦なら (0.5 一定, False) を返す。"""
    lo, hi = np.percentile(values, [2, 98])
    if hi - lo < 1e-6:
        return np.full(values.shape, 0.5, dtype=np.float32), False
    out = np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return (out if near == "white" else 1.0 - out).astype(np.float32), True


def _plain_depth(depth):
    """下ごしらえの無い深度か（0.1 と同じ経路で読む）。"""
    return depth["normalize"] == "percentile" and not depth["regions"] and depth["dilate_px"] == 0 and depth["blur_px"] == 0


def _full_scale(image, values):
    """normalize: none で割る値。16 bit（I モード）は 65535、8 bit は 255、float はそのまま（1）。"""
    if image.mode == "F":
        return 1.0
    if image.mode.startswith("I"):
        if float(values.max()) > 65535:
            raise PipelineError("深度画像の値が 16 bit（65535）を超えています。normalize: none は 8 / 16 bit か 0..1 の float の画像で使ってください")
        return 65535.0
    return 255.0


def _int_points(points):
    """多角形の頂点を cv2.fillConvexPoly の整数座標にする（実制作と同じ int32 への切り捨て）。"""
    return points.astype(np.int32)


def region_quad(region, size):
    """regions の 1 つ（正規化済み）の四隅を、size = (w, h) の画素の float32 にする。"""
    width, height = size
    if "box" in region:
        x0, y0, x1, y1 = region["box"]
        points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    else:
        points = region["quad"]
    return np.array([[x * width, y * height] for x, y in points], dtype=np.float32)


def apply_region(values, quad, mode="plane", value=None, inner=0.92, grow=1.03, blur_px=4.0):
    """quad（画素の四隅）の中の深度を、最小二乗の平面（mode plane）か value に置きかえる。縁は blur_px の σ でなじませる。

    plane: 重心へ inner 倍に縮めた四角形の中の深度に z = a·x + b·y + c を当て、grow 倍に広げた四角形へ書く（実制作の flatten_quad と同じ演算）。
    """
    height, width = values.shape
    center = quad.mean(axis=0)
    if mode == "plane":
        inside = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(inside, _int_points(center + (quad - center) * inner), 1)
        ys, xs = np.nonzero(inside)
        if len(xs) < 3:
            raise PipelineError(f"assets.depth.regions: 平面を当てる画素が {len(xs)} 個しかありません（四隅が画像の外か、小さすぎます）")
        design = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64)
        coef, *_ = np.linalg.lstsq(design, values[ys, xs].astype(np.float64), rcond=None)
        yy, xx = np.mgrid[0:height, 0:width]
        target = (coef[0] * xx + coef[1] * yy + coef[2]).astype(np.float32)
    else:
        if value is None:
            raise PipelineError("assets.depth.regions: 深度を一定にするには value を指定してください")
        target = float(value)
    weight = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(weight, _int_points(center + (quad - center) * grow), 255)
    weight = weight.astype(np.float32) / 255.0
    if blur_px > 0:
        weight = cv2.GaussianBlur(weight, (0, 0), blur_px)
    return values * (1 - weight) + target * weight


def prepare_depth(image, depth, base_size, box):
    """0.2 の下ごしらえをした深度（resolution の画素のまま、切り出す前）と、情報があるか。

    順番: 割る（normalize: none）→ 基準画像の大きさへ（resolution: base）→ 伸ばす（normalize: percentile。
    統計は cover で切る範囲の中で取る）→ 向き（near）→ regions → 太らせ（dilate_px）→ ぼかし（blur_px）。
    情報があるかは、下ごしらえの後の cover で切る範囲で見る（一定の深度に regions の value で書いた差を捨てない）。
    percentile は、元の深度に幅が無いと伸ばせないので、そこで情報なしにする。
    """
    values = _raw_values(image)
    if depth["normalize"] == "none":
        values = values / _full_scale(image, values)
    if depth["resolution"] == "base" and (values.shape[1], values.shape[0]) != tuple(base_size):
        values = cv2.resize(values, tuple(base_size), interpolation=cv2.INTER_LINEAR)
    height, width = values.shape
    rows = slice(int(round(box[1] * height)), int(round(box[3] * height)))
    cols = slice(int(round(box[0] * width)), int(round(box[2] * width)))
    if depth["normalize"] == "percentile":
        lo, hi = np.percentile(values[rows, cols], [2, 98])
        if hi - lo < 1e-6:
            return None, False
        values = np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    elif float(values.min()) < 0.0 or float(values.max()) > 1.0:
        raise PipelineError(f"深度画像の値が 0..1 の外にあります（{float(values.min()):.3g}〜{float(values.max()):.3g}）。"
                            f"normalize: none は 0..1 の float か 8 / 16 bit の画像で使い、それ以外は percentile にしてください")
    if depth["near"] == "black":
        values = (1.0 - values).astype(np.float32)
    for region in depth["regions"]:
        values = apply_region(values, region_quad(region, (width, height)), region["mode"], region["value"],
                              region["inner"], region["grow"], region["blur_px"])
    if depth["dilate_px"]:
        values = cv2.dilate(values, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (depth["dilate_px"], depth["dilate_px"])))
    if depth["blur_px"] > 0:
        values = cv2.GaussianBlur(values, (0, 0), depth["blur_px"])
    values = np.ascontiguousarray(values, dtype=np.float32)
    seen = values[rows, cols]
    if float(seen.max()) - float(seen.min()) < 1e-6:
        return None, False
    return values, True


def resolve_pivot(pivot, assets):
    """camera.pivot（正規化済み）を数にして (値, 出どころ) を返す。出どころは spec / mask:<id> / box。

    マスクと箱は、描画サイズの深度（下ごしらえ・切り出しの後）の中央値。マスクは 0.5 より大きい画素、箱は元画像の正規化座標。
    深度が無ければ深度視差は無効なので既定の 0.5 を返す（spec の警告が残る）。
    """
    if not isinstance(pivot, dict):
        return float(pivot), "spec"
    if assets.depth is None:
        return 0.5, "spec"
    if "mask" in pivot:
        inside = assets.masks[pivot["mask"]] > 0.5
        if not inside.any():
            raise PipelineError(f"camera.pivot の mask {pivot['mask']!r} が画面の中でほぼ空です（0.5 を超える画素がありません）")
        return float(np.median(assets.depth[inside])), f"mask:{pivot['mask']}"
    height, width = assets.depth.shape
    u0, v0 = to_screen(assets.box, pivot["box"][0], pivot["box"][1])
    u1, v1 = to_screen(assets.box, pivot["box"][2], pivot["box"][3])
    x0, x1 = max(0, int(round(u0 * width))), min(width, int(round(u1 * width)))
    y0, y1 = max(0, int(round(v0 * height))), min(height, int(round(v1 * height)))
    if x1 <= x0 or y1 <= y0:
        raise PipelineError(f"camera.pivot の box {pivot['box']} が画面（cover で切った範囲）の外です")
    return float(np.median(assets.depth[y0:y1, x0:x1])), "box"


def _render_asset_refs(data):
    """描画と manifest に使う素材。plane が無いときは外部背景板を、normal_strength > 0 の光が無いときは法線マップを読み込まない。"""
    refs = fxspec.asset_refs(data)
    if not (data["layers"] and data["layers"]["planes"]):
        refs.pop("background", None)
    if not any(lt.get("normal_strength", 0.0) > 0.0 for lt in data["lights"]):
        refs.pop("normal", None)
    return refs


def load_assets(spec, size, moving=None):
    """spec と描画サイズ (W, H) から Assets を作る。moving は時刻で変わる素材（moving.Moving。あれば 0 秒の値を入れて返す）。"""
    width, height = size
    kpx = width / 1920.0
    data = spec.data
    warnings = []
    icc = data["assets"].get("icc", "ignore")
    base_image = _open(spec.resolve(data["assets"]["base"]), "base", icc, warnings) if moving is None or moving.base is None \
        else Image.fromarray(moving.base.at(0.0))
    base_size = base_image.size
    box, plate_size, cover = plate_geometry(data["camera"], base_size, size)
    if data["camera"]["frame"] == "source":
        # 元画像の全体が板。出力より大きい元画像は、zoom 1 の視野が出力と同じ画素になるまで縮める（縮める warp で荒れないように）。
        # camera.plate: full なら縮めない（寄っても元画像の画素から引く。縮める写しは render が面積平均で縮めてから写す）
        kpx = kpx / max(width / plate_size[0], height / plate_size[1])        # 出力幅 1920 換算 px → 板の画素
        if cover > 1:
            warnings.append(f"基準画像 {base_size[0]}x{base_size[1]} は、zoom 1 の視野（出力 {width}x{height} の縦横比）でも"
                            f"出力より小さく、{cover:.2f} 倍に拡大されます")
    else:
        cut = 1.0 - (box[2] - box[0]) * (box[3] - box[1])
        if cut > CROP_WARN_FRACTION:
            axis = "左右" if box[0] > 0 else "上下"
            warnings.append(f"基準画像 {base_size[0]}x{base_size[1]} は出力 {width}x{height} と縦横比が違うため、"
                            f"cover で中央に合わせて{axis}を計 {cut * 100:.1f}% 切りました")
        if base_size[0] < width or base_size[1] < height:
            warnings.append(f"基準画像 {base_size[0]}x{base_size[1]} は描画サイズ {width}x{height} より小さく、拡大されます")
    target = plate_size or size
    rgb = np.asarray(base_image.convert("RGB"))
    plate_u8 = _crop_resize(rgb, box, target)
    background = None
    render_refs = _render_asset_refs(data)
    bg_rel = render_refs.get("background")
    if bg_rel:
        bg_image = _open(spec.resolve(bg_rel), "background", icc, warnings)
        _check_aspect("background", bg_image, base_size)
        background = to_linear(_crop_resize(np.asarray(bg_image.convert("RGB")), box, target))
    normal = None
    normal_rel = render_refs.get("normal")
    if normal_rel:
        n_image = _open(spec.resolve(normal_rel), "normal")
        _check_aspect("normal", n_image, base_size)
        n_rgb = np.asarray(n_image.convert("RGB"), dtype=np.float32)
        n_vec = _crop_resize(n_rgb / np.float32(127.5) - np.float32(1.0), box, target)
        n_len = np.linalg.norm(n_vec, axis=2, keepdims=True)
        # 各成分の 8bit 量子化誤差 (1/255) 内のベクトルは向きが決まらない。
        valid_direction = n_len > np.sqrt(3.0) / 255.0 + 1e-6
        safe_len = np.where(valid_direction, n_len, np.float32(1.0))
        normal = np.ascontiguousarray(
            np.where(valid_direction, n_vec / safe_len, np.array([0.0, 0.0, 1.0], dtype=np.float32)),
            dtype=np.float32,
        )
    masks = {}
    for mask_id, mask in data["assets"]["masks"].items():
        if "path" not in mask:                # 動くマスク（下の assets_at が入れる）
            continue
        image = _open(spec.resolve(mask["path"]), f"mask:{mask_id}")
        _check_aspect(f"mask:{mask_id}", image, base_size)
        if "channel" in mask or "invert" in mask:
            from . import mattes
            masks[mask_id] = mattes.shaped(_crop_resize(mattes.channel_of(image, mask.get("channel", "auto")), box, target), mask, kpx)
            continue
        values = np.clip(_crop_resize(_gray01(image), box, target), 0.0, 1.0)
        sigma = mask["feather_px"] * kpx / 2.0
        if sigma >= 0.3:
            values = cv2.GaussianBlur(values, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        masks[mask_id] = np.ascontiguousarray(values, dtype=np.float32)
    depth = None
    depth_spec = data["assets"]["depth"]
    if depth_spec and "path" in depth_spec:
        image = _open(spec.resolve(depth_spec["path"]), "depth")
        _check_aspect("depth", image, base_size)
        if _plain_depth(depth_spec):
            values = _crop_resize(_raw_values(image), box, target)
            depth, informative = normalize_depth(values, depth_spec["near"])
        else:
            values, informative = prepare_depth(image, depth_spec, base_size, box)
            # 描画より小さい深度は 3 次補間で拡大するので、段差で 0..1 を行き過ぎる。0.1 の経路（normalize_depth）と同じく切る
            depth = np.ascontiguousarray(np.clip(_crop_resize(values, box, target), 0.0, 1.0), dtype=np.float32) if informative else None
        if not informative:
            depth = None  # 警告と描画を一致させる: 深度視差も light の depth ゲートも無効にする
            warnings.append("深度画像がほぼ一定のため、深度は使いません（深度視差と light の depth 指定も無効）")
    plane_images = {}
    if data.get("layers"):
        for plane in data["layers"]["planes"]:
            if plane.get("image"):
                pimg = _open(spec.resolve(plane["image"]), f"plane:{plane['id']}", icc, warnings)
                _check_aspect(f"plane:{plane['id']}", pimg, base_size)
                if not pimg.has_transparency_data:
                    raise PipelineError(f"plane:{plane['id']} の画像にはアルファが必要です: {plane['image']}")
                rgba = np.asarray(pimg.convert("RGBA"))
                alpha_f = rgba[..., 3].astype(np.float32) / 255.0
                # 線形光の乗算済みアルファで切り出し・縮小し、透過境界の暗フリンジを防ぐ
                premult = np.empty(rgba.shape[:2] + (4,), dtype=np.float32)
                premult[..., :3] = to_linear(rgba[..., :3]) * alpha_f[..., None]
                premult[..., 3] = alpha_f
                resized = _crop_resize(premult, box, target)
                out_alpha = np.ascontiguousarray(np.clip(resized[..., 3], 0.0, 1.0), dtype=np.float32)
                # 3 次補間で行き過ぎた RGB を乗算済みの範囲に戻す。alpha が 0 の画素には色を残さない。
                out_rgb = np.ascontiguousarray(np.clip(resized[..., :3], 0.0, out_alpha[..., None]), dtype=np.float32)
                plane_images[plane["id"]] = (out_rgb, out_alpha)
    assets = Assets(size=size, plate_u8=plate_u8, plate=to_linear(plate_u8), masks=masks, depth=depth, warnings=warnings,
                    box=box, plate_size=plate_size, background=background, normal=normal, plane_images=plane_images)
    if moving is None:
        return assets
    from .moving import assets_at
    moving.check(base_size)
    return assets_at(moving, assets, 0.0)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _video_roles(assets):
    """spec が動画と書いた素材の役割（拡張子では決めない）。"""
    items = [("depth", assets["depth"]), *((f"mask:{name}", mask) for name, mask in assets["masks"].items())]
    return {*(["base"] if assets.get("video") else []), *(role for role, item in items if item and "video" in item)}


def describe(spec):
    """manifest 用: 描画素材の {役割: {path, sha256, width, height}}（音声は寸法なし）。存在しなければ PipelineError。"""
    out, videos = {}, _video_roles(spec.data["assets"])
    for role, rel in _render_asset_refs(spec.data).items():
        path = spec.resolve(rel)
        if path.is_dir() and role.split(":")[0] in ("mask", "depth"):          # 動くマスク・深度の連番
            files = sorted(p for p in path.iterdir() if p.is_file())
            out[role] = {"path": rel, "frames": len(files), "sha256": sha256_text("\n".join(f"{p.name} {sha256(p)}" for p in files))}
            continue
        if not path.is_file():
            raise PipelineError(f"素材が見つかりません ({role}): {rel}")
        entry = {"path": rel, "sha256": sha256(path)}
        if role not in videos and role.split(":")[0] not in ("audio", "features", "lut"):       # 動画の寸法は、描くときに読む
            try:
                with Image.open(path) as image:
                    entry["width"], entry["height"] = image.size
            except OSError as error:
                raise PipelineError(f"素材を画像として読めません ({role}: {path.name}): {error}") from error
        out[role] = entry
    return out
