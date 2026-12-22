"""`mv fx quick` の構成: 画像の大きさと点（寄り・線・山場）から、カメラのキーと段（layout）を決める。

ファイルは読み書きしない（書き出しと実行は quick.py）。構成の考え方と、試す形の順は quick.py の説明と下の定数を参照。
"""
import math
from pathlib import Path
from typing import TypedDict

from ..io import PipelineError
from .timeline import frame_count

MAX_MAGNIFICATION = 1.5         # 寄りで元画像の 1 画素を画面の何画素まで引き伸ばすか
DEFAULT_ZOOM = 2.2              # 寄りの zoom の既定（1 = 全景）。上の上限で止める
MOVE_SHARE = 0.82               # 線に沿って動く間の zoom（寄りから全景へ戻す割合の残り。1 なら寄りのまま）
PUSH_FROM, PUSH_S = 0.78, 3.0   # 寄りの押し込み: PUSH_S 秒あたり zoom をこの割合から寄りの zoom へ（寄りが長ければ頭を引く。押し込みが
                                # 遅いと、平らな絵で `mv inspect` の「止まったコマ」に出る）
FULL_IN_FADE = 0.4              # 全景に着く秒を、終わりから暗転の長さのこの割合だけ前に置く（暗転の途中）
FOCUS_RADIUS = 0.075            # 寄りの点のまわり（顔ほど）の既定の半径（元画像の短い辺に対する割合。--focus-radius）
EDGE_LIMIT_S = 0.4              # 寄りの点のまわりが画面の端で切れたまま続いてよい長さ（秒。超えたら warnings と plan.md に書く）
CUT_SHARE = 0.1                 # 「端で切れている」は、まわりの箱の見える面積がこの割合より多く、横か縦でこの割合より多く外にあるとき
RECOIL_S = 1.0                  # 山場の後の引きの頭: この秒で RECOIL_SHARES のどれかの割合だけ一気に引く（反動）
RECOIL_SHARES = (0.7, 0.8, 0.9)  # 頭で引く割合（zoom は対数で。残りはゆっくり全景へ）。最初が既定
TAIL_KEYS = 4                   # 引きのゆっくりの所を、画像の端に沿わせるときに分ける数
PULL_OK = 0.25                  # 引きの形は、寄りの点のまわりが端で切れるのがこの秒までなら前の形（既定の形）のまま
# カメラは camera.curve: smooth（キーを通って速さが続く曲線）。止まらず、向きも急には返さない:
DRIFT_SPEED = 0.02              # 寄りの間、中心を次の行き先の向きへ流す速さ（画面の対角線の割合/秒。寄りきった所で zoom が止まっても
                                # 動き続けるように。遅いと `mv inspect` の「止まったコマ」に出る）
OPEN_ZOOM = 0.5                 # 頭の zoom の下限: 1 + この割合 ×（寄りの zoom − 1）（寄りが弱い絵でも全景から始めない）
CLOSE_LEAD = 0.985              # 寄りの段の終わりの zoom（寄りの zoom に対する割合）。zoom の山は少し後（PEAK_LAG）に置き、
PEAK_LAG = 0.8                  # 中心が向きを変える所と zoom の山を重ねない（重なるとそこでカメラが止まる）
KEY_MARGIN = 0.012              # 寄りの段の終わりのキーを、視野が画像の端に付く所からこの分（元画像の幅・高さの割合）内側に置く
MOVE_DROP = 0.97                # 線に沿って動く間の zoom の上限（寄りの zoom に対する割合。寄りから少しずつ引き続けて、止まらない）
SETTLE_S, SETTLE_SHARE = 0.4, 0.03   # 山場（か線の終わり）に着いた後も着いた向きへ、この秒で視野の対角線のこの割合だけ流してから引く
SETTLE_ZOOM = 0.97              # その間の zoom の割合（引き続ける）
SHARP_TURN = 100.0              # この角度（度）より鋭く折れ、
SHORT_LEG = 0.25                # 前後の区間の短い方が道のり全体のこの割合より短い点は、カメラの道から落とす
PHASE_NAMES = {"close": "寄り", "move": "移動", "hit": "山場", "pull": "引き"}
# 既定の形で端で切れる時間が長いときに順に試す形（線の間の zoom の割合, 線と山場の画面の取り方, 移る速さ）。最初が既定。
# 絵の変わり方の小さい順: 線の間の zoom → 移る速さ（0.7 は山場の秒を変えずに移る段を 0.7 倍に縮める。寄りが長くなる）→
# 画面の取り方（顔を全部入れる・離して外す。線の点を画面に残したまま中心を寄せるので、線の端を通らないこともある）
LAYOUT_TRIES = tuple((share, framing, pace) for framing in ("near", "include", "exclude") for pace in (1.0, 0.7)
                     for share in (MOVE_SHARE, 1.0, 0.5))
FRAMING_NAMES = {"near": "近い方（入れるか外す）", "include": "顔を全部入れる形", "exclude": "顔を離して外す形"}
EDGE_HINTS = {
    "close": "--focus を絵の内側へ寄せるか、--zoom を下げてください。",
    "move": "--impact（か --path の終わり）を寄りの点から離して顔を早く外すか、近づけて顔を画面に残してください（--impact-at を早めると速く動きます）。",
    "hit": "--impact を動かして、山場の画面に顔が全部入るか全部外れるようにしてください。",
    "pull": "--impact（か --path の終わり）を寄りの点に近づけるか、--zoom を下げてください。",
}
DEFAULT_SECONDS, DEFAULT_FPS = 12.0, 24
OPEN_S = 0.5                    # 頭の黒から上げる秒
SAME_POINT = 0.015              # この距離（元画像の長い辺に対する割合）より近い点は 1 つにまとめる


# ---- 引数 -------------------------------------------------------------------------------------

CLEAR = "none"                  # 点の引数に書くと、前の呼び出しから引き継いだ点を外す


def parse_point(text, option):
    """"x,y"（元画像の正規化座標 0..1）→ (x, y)。"none" なら CLEAR（引き継いだ点を外す）。"""
    if text is None:
        return None
    if str(text).strip().lower() == CLEAR:
        return CLEAR
    try:
        x, y = (float(v) for v in str(text).split(","))
    except ValueError:
        raise PipelineError(f"{option} は x,y（元画像の正規化座標 0..1。例 0.48,0.30）で書いてください: {text!r}") from None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise PipelineError(f"{option} の x,y は 0..1 にしてください（元画像の幅と高さに対する割合）: {text!r}")
    return (x, y)


def parse_path(text):
    """"x0,y0:x1,y1" → ((x0, y0), (x1, y1))。"none" なら CLEAR。"""
    if text is None:
        return None
    if str(text).strip().lower() == CLEAR:
        return CLEAR
    parts = str(text).split(":")
    if len(parts) != 2:
        raise PipelineError(f"--path は x0,y0:x1,y1（始まりと終わりの点）で書いてください: {text!r}")
    return parse_point(parts[0], "--path"), parse_point(parts[1], "--path")


def parse_size(text):
    """"WxH" → (W, H)。fx の出力は偶数の寸法。"""
    if text is None:
        return None
    try:
        width, height = (int(v) for v in str(text).lower().split("x"))
    except ValueError:
        raise PipelineError(f"--size は 幅x高さ（例 1080x1920）で書いてください: {text!r}") from None
    if width < 64 or height < 64 or width % 2 or height % 2:
        raise PipelineError(f"--size の幅と高さは 64 以上の偶数にしてください: {text!r}")
    return (width, height)


def default_size(image_size):
    """縦の絵なら 1080x1920、横（と正方形）の絵なら 1920x1080。"""
    return (1080, 1920) if image_size[1] > image_size[0] else (1920, 1080)


# ---- 構成 -------------------------------------------------------------------------------------

def fmt(point):
    return f"{point[0]:.2f},{point[1]:.2f}"


def _floor4(value):
    """小数 4 桁で切り捨てる（1.9 のような値は 1.9 のまま）。"""
    return math.floor(value * 1e4 + 1e-6) / 1e4


def _distance(a, b, image_size):
    """元画像の画素での距離。"""
    return math.hypot((a[0] - b[0]) * image_size[0], (a[1] - b[1]) * image_size[1])


def _half_view(zoom, cover, size, image_size):
    """zoom の視野の半分の幅と高さ（元画像の正規化座標。frame: source・plate: full）。"""
    scale = cover * zoom
    return size[0] / (2.0 * scale * image_size[0]), size[1] / (2.0 * scale * image_size[1])


def _clamp_center(center, zoom, cover, size, image_size, margin=1e-4):
    """視野（frame: source・plate: full の zoom の視野）が画像の中に収まるように center を寄せる（camera.clamp と同じ式）。
    margin だけ内側に止めるので、キーを小数 4 桁に丸めても外へ出ない。"""
    half_w, half_h = _half_view(zoom, cover, size, image_size)
    clamp = lambda v, half: 0.5 if half >= 0.5 - margin else min(max(v, half + margin), 1.0 - half - margin)  # noqa: E731
    return (clamp(center[0], half_w), clamp(center[1], half_h))


def _movable(zoom, cover, size, image_size, margin=1e-4):
    """zoom でカメラの中心が動ける範囲 (x0, y0, x1, y1)（視野が画像に収まる範囲。幅 0 の向きもある）。"""
    half_w, half_h = _half_view(zoom, cover, size, image_size)
    x0, x1 = (0.5, 0.5) if half_w >= 0.5 - margin else (half_w + margin, 1.0 - half_w - margin)
    y0, y1 = (0.5, 0.5) if half_h >= 0.5 - margin else (half_h + margin, 1.0 - half_h - margin)
    return x0, y0, x1, y1


def _clip(p0, p1, box):
    """線分 p0→p1 のうち box (x0, y0, x1, y1) の中の部分（Liang–Barsky）。中を通らなければ None。"""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, p0[0] - box[0]), (dx, box[2] - p0[0]), (-dy, p0[1] - box[1]), (dy, box[3] - p0[1])):
        if abs(p) < 1e-12:
            if q < -1e-12:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1 + 1e-12:
            return None
    return (p0[0] + dx * t0, p0[1] + dy * t0), (p0[0] + dx * t1, p0[1] + dy * t1)


def _turn(a, b, c, image_size):
    """点 b での曲がりの角度（度。0 = まっすぐ、180 = 折り返し）。元画像の画素で測る。"""
    u = ((b[0] - a[0]) * image_size[0], (b[1] - a[1]) * image_size[1])
    v = ((c[0] - b[0]) * image_size[0], (c[1] - b[1]) * image_size[1])
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))))


def focus_box(center, radius, image_size, inset=0.002):
    """寄りの点のまわりの箱 [x0, y0, x1, y1]（元画像の正規化座標。半径は短い辺に対する割合）。画像の外は切り、さらに inset だけ
    内側で切る（カメラは画像の外を写さないので、画像の端にかかる顔は、視野が画像の端まで来ていれば全部見えている）。"""
    r = radius * min(image_size)
    rx, ry = r / image_size[0], r / image_size[1]
    return [max(inset, center[0] - rx), max(inset, center[1] - ry), min(1.0 - inset, center[0] + rx), min(1.0 - inset, center[1] + ry)]


def _view_of(center, zoom, cover, size, image_size):
    half = _half_view(zoom, cover, size, image_size)
    return (center[0] - half[0], center[1] - half[1], center[0] + half[0], center[1] + half[1])


def _contains(view, box, margin=0.0):
    return box[0] >= view[0] + margin and box[2] <= view[2] - margin and box[1] >= view[1] + margin and box[3] <= view[3] - margin


def _apart(view, box):
    return box[2] <= view[0] or box[0] >= view[2] or box[3] <= view[1] or box[1] >= view[3]


def _frame_face(center, zoom, face, target, cover, size, image_size, mode="near", margin=0.01, keep=0.12, away=0.15):
    """線の点や山場の点の画面で寄りの点のまわり（face）が端で切れるなら、その点（target）を画面に残したまま、face が全部入るか
    全部外れる center へ寄せる。mode: near（入れるか外すかの近い方）・include（入れる）・exclude（視野の away の割合だけ離して
    外す）。margin だけ離して収まらなければ、face の大きさの CUT_SHARE / 2 まではみ出す・重なるのを許して探す。できなければ
    center のまま。"""
    half = _half_view(zoom, cover, size, image_size)
    view = _view_of(center, zoom, cover, size, image_size)
    if mode == "near" and not _cut(view, face):
        return center
    box = _movable(zoom, cover, size, image_size)

    def allowed(axis):
        """点を今の余白（keep まで）で画面に残し、画像の中に収まる center の範囲。"""
        h = half[axis]
        room = max(0.0, min(keep * 2 * h, target[axis] - (center[axis] - h), (center[axis] + h) - target[axis]))
        return max(box[axis], target[axis] - h + room), min(box[axis + 2], target[axis] + h - room)

    ranges = [allowed(0), allowed(1)]
    for loose in (False, True):
        pad = [-0.5 * CUT_SHARE * (face[axis + 2] - face[axis]) if loose else margin for axis in (0, 1)]
        options = []
        if mode in ("near", "include"):
            contain = [(max(lo, face[axis + 2] + pad[axis] - half[axis]), min(hi, face[axis] - pad[axis] + half[axis]))
                       for axis, (lo, hi) in enumerate(ranges)]
            if all(lo <= hi + 1e-9 for lo, hi in contain):
                options.append(tuple(min(max(center[axis], lo), hi) for axis, (lo, hi) in enumerate(contain)))
        if mode in ("near", "exclude"):
            gap = 0.0 if mode == "near" else away
            for axis in (0, 1):
                lo, hi = ranges[axis]
                extra = pad[axis] + gap * 2 * half[axis]
                for side_lo, side_hi in ((max(lo, face[axis + 2] + extra + half[axis]), hi),
                                         (lo, min(hi, face[axis] - extra - half[axis]))):
                    if side_lo <= side_hi + 1e-9:
                        moved = list(center)
                        moved[axis] = min(max(center[axis], side_lo), side_hi)
                        other = 1 - axis
                        moved[other] = min(max(center[other], ranges[other][0]), ranges[other][1])
                        options.append(tuple(moved))
        if options:
            return min(options, key=lambda c: _distance(c, center, image_size))
    return center


def visible_share(view, box):
    """box（x0, y0, x1, y1）が view の中にある割合（横, 縦）。面積の割合は 2 つの積。"""
    width = max(0.0, min(view[2], box[2]) - max(view[0], box[0])) / max(1e-12, box[2] - box[0])
    height = max(0.0, min(view[3], box[3]) - max(view[1], box[1])) / max(1e-12, box[3] - box[1])
    return width, height


def _cut(view, box):
    """box が view の端で切れている（見える面積が CUT_SHARE より多く、横か縦で CUT_SHARE より多く外にある）か。
    わずかに切れた・わずかに見えるだけのものは数えない（まわりの箱は顔より少し大きく取る）。"""
    width, height = visible_share(view, box)
    return width * height > CUT_SHARE and min(width, height) < 1.0 - CUT_SHARE


def _curve(waypoints, scale):
    """waypoints [(秒, zoom, 中心), ...] を通る、camera.curve: smooth と同じ曲線（zoom は対数。scale は元画像の大きさ）。"""
    from .timeline import SmoothCurve
    return SmoothCurve([w[0] for w in waypoints], [[math.log(w[1]), w[2][0], w[2][1]] for w in waypoints], path=(1, 2), scale=scale)


def _curve_cut(waypoints, t0, t1, face, cover, size, image_size, fps):
    """waypoints の曲線で t0〜t1 を動くとき、寄りの点のまわりが端で切れたコマが続く、いちばん長い秒（中心は camera と同じく
    視野が画像に収まる所へ寄せる）。"""
    curve = _curve(waypoints, image_size)
    run = best = 0
    for i in range(int(math.floor(t0 * fps)), int(math.ceil(t1 * fps)) + 1):
        u, cx, cy = curve(i / fps)
        zoom = math.exp(u)
        center = _clamp_center((cx, cy), zoom, cover, size, image_size, margin=0.0)
        run = run + 1 if _cut(_view_of(center, zoom, cover, size, image_size), face) else 0
        best = max(best, run)
    return best / fps


def _pull_plan(before, target, end_t, hit, face, cover, size, image_size, fps):
    """引きの段のキー（before の最後のキーから、寄りの点 target の側の全景へ end_t 秒に着く）[(秒, zoom, 中心), ...] と頭で引いた割合。

    山場の後（hit）: 頭の RECOIL_S 秒で一気に引き（反動）、残りはゆっくり全景へ。頭で引く割合（zoom は対数で RECOIL_SHARES）と
    頭の終わりの中心（同じ割合か、寄りの点の側）を試す。山場の無い引き: まず全景へそのまま（静かな型）、次に山場の後と同じ形を
    倍の秒で。前から順に試し、寄りの点のまわりが端で切れるのが PULL_OK 秒までの最初の形（無ければいちばん短い形）を選ぶ。
    顔が画面に入ってくる所を速い所に置くため。
    寄りの点が画像の端の近くで、全景の中心が画像の端に寄せてある（clamp した）ときは、ゆっくりの所に TAIL_KEYS − 1 個のキーを
    足して、どの zoom でも視野を画像の端に付けたまま引く形も試す（キーの間を結ぶと、視野が端から離れて顔の端が切れるため）。"""
    t0, rest_zoom, rest_center = before[-1]
    total = end_t - t0
    final = _clamp_center(target, 1.0, cover, size, image_size)
    lerp = lambda a, b, u: (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)  # noqa: E731
    recoil = min(RECOIL_S if hit else 2.0 * RECOIL_S, 0.4 * total)     # 山場の無い引きは頭もゆっくり

    def tails(mid_t, mid_zoom, mid):
        """mid から全景へ 1 本と、（違えば）キーを足して画像の端に沿わせる形。"""
        plain = [(end_t, 1.0, final)]
        steps = []
        for k in range(1, TAIL_KEYS):
            u = k / TAIL_KEYS
            zoom = _floor4(mid_zoom ** (1.0 - u))
            steps.append((mid_t + (end_t - mid_t) * u, zoom, _clamp_center(lerp(mid, target, u), zoom, cover, size, image_size)))
        if all(_distance(c, lerp(mid, final, k / TAIL_KEYS), image_size) < 1.0 for k, (_, _, c) in enumerate(steps, 1)):
            return [plain]
        return [plain, steps + plain]

    candidates = []
    if not hit:
        gentle = [(end_t, 1.0, final)]
        if _distance(rest_center, final, image_size) < SAME_POINT * max(image_size) and rest_zoom > 1.0:
            # 全景の中心が寄りの点と同じ所: 途中で中心を流してから全景へ（寄りきった所で止まらないように）
            mid_t, mid_zoom = t0 + 0.5 * total, _floor4(math.sqrt(rest_zoom))
            push = (before[-1][2][0] - before[0][2][0], before[-1][2][1] - before[0][2][1])
            mid = _clamp_center((rest_center[0] + push[0], rest_center[1] + push[1]), mid_zoom, cover, size, image_size)
            gentle = [(mid_t, mid_zoom, mid)] + gentle
        candidates.append((gentle, None))
    for share in RECOIL_SHARES:
        for pan in (share, 0.5 * (share + 1.0), 1.0):
            mid_zoom = _floor4(rest_zoom ** (1.0 - share))
            mid = _clamp_center(lerp(rest_center, target, pan), mid_zoom, cover, size, image_size)
            candidates += [([(t0 + recoil, mid_zoom, mid)] + tail, share) for tail in tails(t0 + recoil, mid_zoom, mid)]
    best = None
    for keys, share in candidates:            # 前の形を選ぶ（端で切れるのが PULL_OK 秒までなら、それより短い形を探さない）
        cut = _curve_cut(list(before) + keys, t0, end_t, face, cover, size, image_size, fps)
        if best is None or cut < best[0] - 1e-9:
            best = (cut, keys, share)
        if cut <= PULL_OK:
            break
    if best is None:
        raise PipelineError("カメラを引く経路がありません。--seconds を確認してください")
    return best[1], best[2]


class _CameraKey(TypedDict):
    t: float
    zoom: float
    center: list[float]


def compose(image_size, size, seconds=DEFAULT_SECONDS, focus=None, path=None, impact=None, zoom=None, impact_at=None,
            focus_radius=FOCUS_RADIUS, fps=DEFAULT_FPS):
    """点と長さから、カメラのキー・各段の秒・hooks の定数・注意を決める（描かない）。

    既定の形で、寄りの点のまわり（顔ほどの半径）が画面の端で切れたまま EDGE_LIMIT_S 秒より長く続く段があれば、LAYOUT_TRIES の
    順（線の間の zoom・移る速さ・線と山場の画面の取り方）に変えた形を試し、収まる最初の形（無ければいちばん短い形）を使う。
    それでも長い段は warnings に直し方を書く。"""
    if not 4.0 <= seconds <= 120.0:
        raise PipelineError(f"--seconds は 4〜120 にしてください: {seconds:g}")
    if impact_at is not None and impact is None:
        raise PipelineError("--impact-at は山場の点 --impact と一緒に書いてください")
    if not 0.0 < focus_radius <= 0.5:
        raise PipelineError(f"--focus-radius は 0 より大きく 0.5 以下にしてください（元画像の短い辺に対する割合）: {focus_radius:g}")
    warnings = []
    cover = max(size[0] / image_size[0], size[1] / image_size[1])      # zoom 1 で元画像の 1 画素が画面の何画素か
    cap = MAX_MAGNIFICATION / cover
    if cap < 1.0:
        warnings.append(f"元画像 {image_size[0]}x{image_size[1]} は {size[0]}x{size[1]} の全景（zoom 1）でも元画像の画素を"
                        f" {cover:.2f} 倍に引き伸ばします（目安は {MAX_MAGNIFICATION:g} 倍まで）。寄りは付けません。"
                        f"--size を小さくするか、大きい画像を使ってください")
        cap = 1.0
    requested = DEFAULT_ZOOM if zoom is None else float(zoom)
    if requested < 1.0:
        raise PipelineError(f"--zoom は 1 以上にしてください（1 = 全景）: {requested:g}")
    if zoom is not None and requested > cap + 1e-9:
        warnings.append(f"--zoom {requested:g} は元画像の画素を {requested * cover:.2f} 倍に引き伸ばすため、"
                        f"{MAX_MAGNIFICATION:g} 倍になる zoom {cap:.2f} に止めました")
    close = _floor4(max(1.0, min(requested, cap)))         # 小数 4 桁で切り捨て（丸めて上限を超えない）
    portrait = image_size[1] > image_size[0]
    default_focus = focus is None and path is None and impact is None
    start = focus or (path[0] if path else None) or impact or ((0.5, 0.36) if portrait else (0.5, 0.45))
    T = float(seconds)
    fade_s = round(min(1.2, max(0.5, 0.08 * T)), 2)
    # 全景に着く秒。暗転の途中に置き、カメラを最後まで止めない（止まった所は `mv inspect` の「止まったコマ」に出る。暗転の明るさの
    # 変化が、引きの終わりのゆっくりした所のコマの差を補う）
    full_t = T - FULL_IN_FADE * fade_s
    base = {"cover": cover, "cap": cap, "close": close, "start": start, "default_focus": default_focus, "fade_s": fade_s,
            "seconds": T, "impact": impact, "line": path, "focus_box": focus_box(start, focus_radius, image_size),
            "focus_radius": focus_radius, "magnification": round(cover * close, 3)}
    tried = []
    for share, framing, pace in LAYOUT_TRIES:
        tried.append(_layout(base, image_size, size, share, framing, path, impact, impact_at, full_t, fps, pace))
        if max(tried[-1]["edge"].values()) <= EDGE_LIMIT_S:
            break
    layout = min(tried, key=lambda item: (max(item["edge"].values()) > EDGE_LIMIT_S, max(item["edge"].values()), tried.index(item)))
    if layout is not tried[0]:
        changes = []
        if layout["share"] != MOVE_SHARE:
            changes.append(f"線の間の zoom を {layout['moving']:.2f} に")
        if layout["pace"] < 1.0:
            changes.append(f"移る段を {layout['pace']:g} 倍に縮めて速く動かす形に")
        if layout["framing"] != "near":
            changes.append(f"線と山場の画面を{FRAMING_NAMES[layout['framing']]}に")
        layout["adjusted"] = f"寄りの点のまわりが端で切れる時間を短くするため、{'、'.join(changes)}しました"
    layout["warnings"] = warnings + layout["warnings"]
    for phase, seconds_cut in layout["edge"].items():
        if seconds_cut > EDGE_LIMIT_S:
            layout["warnings"].append(f"寄りの点のまわり（半径 {focus_radius:g}。顔ほどの大きさ）が、{PHASE_NAMES[phase]}の段で "
                                      f"{seconds_cut:.2f} 秒、画面の端で切れたまま続きます（目安 {EDGE_LIMIT_S:g} 秒まで）。{EDGE_HINTS[phase]}")
    return layout


def _layout(base, image_size, size, share, framing, path, impact, impact_at, full_t, fps, pace=1.0):
    """1 つの形（線の間の zoom の割合 share・線と山場の画面の取り方 framing・移る段の速さ pace）のカメラのキーと段の秒・端で
    切れる時間。キーは camera.curve: smooth でつなぐ（キーを通って速さが続く曲線）。"""
    cover, close, start, T = base["cover"], base["close"], base["start"], base["seconds"]
    moving = _floor4(min(1.0 + share * (close - 1.0), max(1.0, close * MOVE_DROP)))
    near = SAME_POINT * max(image_size)
    warnings = []
    line = list(path) if path else []
    if line:
        # 線のうち、カメラが届く所（その zoom で視野が画像に収まる中心の範囲）だけを追う。届かない端は届く所へ移し、注意に書く
        clipped = _clip(line[0], line[1], _movable(moving, cover, size, image_size))
        moved = clipped if clipped is not None else (_clamp_center(line[0], moving, cover, size, image_size),
                                                      _clamp_center(line[1], moving, cover, size, image_size))
        for name, before, after in (("始まり", line[0], moved[0]), ("終わり", line[1], moved[1])):
            if _distance(before, after, image_size) > near:
                warnings.append(f"--path の{name} {fmt(before)} は、この寄り（zoom {moving:.2f}）ではカメラの中心が届かないので、"
                                f"線の上の届く所 {fmt(after)} へ移しました（線の見える所だけを追います）")
        line = list(moved)
    route = [start] + line + ([impact] if impact else [])
    given = [route[0]]
    for point in route[1:]:                 # 同じ点を 2 度書いた所は 1 つに
        if _distance(given[-1], point, image_size) > near:
            given.append(point)
    # カメラの中心は、そのキーの zoom の視野が画像に収まる所へ寄せてから並べる（時間の割り振りも寄せた後の道のりで数える）。
    # 線の点と山場の点では、寄りの点のまわり（face）が画面の端で切れたままにならないように、点を画面に残したまま face が全部入るか
    # 全部外れる所へ寄せる（framing。線が顔の際を通っても、顔を半分切ったまま動き続けない）。寄せると重なる点は 1 つにする
    face = base["focus_box"]
    points, targets = [_clamp_center(given[0], close, cover, size, image_size)], [given[0]]
    for point in given[1:]:
        center = _frame_face(_clamp_center(point, moving, cover, size, image_size), moving, face, point, cover, size, image_size,
                             framing)
        if _distance(points[-1], center, image_size) > near:
            points.append(center)
            targets.append(point)
        elif len(points) > 1:
            points[-1], targets[-1] = center, point      # 後の点（山場）の画面を残す
    # 短い区間で鋭く折れる点は落とす（寄せた端で、0.3 秒ほどの急な折り返しができないように）
    while len(points) >= 3:
        total = sum(_distance(a, b, image_size) for a, b in zip(points, points[1:]))
        sharp = [i for i in range(1, len(points) - 1) if _turn(points[i - 1], points[i], points[i + 1], image_size) > SHARP_TURN
                 and min(_distance(points[i - 1], points[i], image_size), _distance(points[i], points[i + 1], image_size)) < SHORT_LEG * total]
        if not sharp:
            break
        del points[sharp[0]], targets[sharp[0]]
    has_route = len(points) >= 2
    # 線に沿う間の zoom は、寄りから moving へ道のりに比べて少しずつ引く（どの点でも zoom が動いていて、カメラが止まらない）。
    # 点ごとにその zoom で、もう一度画像に収めて顔の切れを避ける
    zooms = [close]
    if has_route:
        lengths = [_distance(a, b, image_size) for a, b in zip(points, points[1:])]
        done = 0.0
        for i, length in enumerate(lengths, 1):
            done += length
            zooms.append(_floor4(math.exp(math.log(close) + (done / sum(lengths)) * (math.log(moving) - math.log(close)))))
            points[i] = _frame_face(_clamp_center(targets[i], zooms[i], cover, size, image_size), zooms[i], face, targets[i], cover,
                                    size, image_size, framing)
    # 段の長さは全体の割合（寄り 25%・線 15%。山場へ移るだけなら 10%）。長い動画では寄りと線を頭打ちにし、残りを引きに回す
    # （移る段が長いと、顔が端で切れたまま遅く動く）
    close_end = min((0.25 if has_route else 0.30) * T, 4.0 if has_route else 5.0)
    route_s = min((0.15 if path else 0.10) * T, 2.2 if path else 1.5) if has_route else 0.0
    hit_t = None
    if impact is not None:
        hit_t = close_end + route_s
        if impact_at is not None:
            earliest, latest = OPEN_S + 0.7, full_t - SETTLE_S - 1.5
            if not earliest <= impact_at <= latest:
                raise PipelineError(f"--impact-at は {earliest:.2f}〜{latest:.2f} 秒にしてください（寄り・引き・暗転の分を残す）: {impact_at:g}")
            if has_route and impact_at < hit_t:     # 早めるときは寄りと移る段を同じ割合で縮める（速く動く）
                share_t = impact_at / hit_t
                close_end, route_s = close_end * share_t, route_s * share_t
            else:                                   # 遅らせるときは寄りを延ばす（移る速さは変えない）
                close_end = impact_at - route_s
            hit_t = float(impact_at)
    route_end = close_end + route_s
    if pace != 1.0 and has_route:           # 山場の秒（線の終わり）を変えずに、移る段を縮める
        route_s *= pace
        close_end = route_end - route_s

    def clamp(center, zoom):
        return _clamp_center(center, zoom, cover, size, image_size)

    def toward(a, b, length_px):
        """a から b の向き（元画像の画素で数える）へ length_px 画素の、正規化座標のずれ。向きが無ければ 0。"""
        dx, dy = (b[0] - a[0]) * image_size[0], (b[1] - a[1]) * image_size[1]
        norm = math.hypot(dx, dy)
        return (0.0, 0.0) if norm < 1e-9 else (dx / norm * length_px / image_size[0], dy / norm * length_px / image_size[1])

    # 頭: 少し引いた所から寄りの点へ押し込みながら、中心を流す（DRIFT_SPEED）。流す向きは次の行き先の反対側から（寄りの点を
    # 通り過ぎて次へ続く）。画像の端で寄せられて流せなければ、次の行き先の側から寄りの点へ流す。zoom の山は寄りの段の終わりの
    # 少し後（線へ移る・引くのが始まってから）に置く: 中心が向きを変える所で zoom も止まると、カメラがそこで止まる
    diag = math.hypot(*size)
    peak = hit_t is None or has_route                     # 山場が寄りの段の終わりに来るとき（山場だけ）は山を後へずらさない
    lead_zoom = _floor4(max(1.0, close * CLOSE_LEAD)) if peak and close > 1.0 else close
    # 寄りの点が画像の端の近く（視野が画像の端に付く所）でも、寄りの段の終わりのキーは端から KEY_MARGIN だけ内側に置く（端に付いた
    # キーへ寄ると、カメラの clamp が中心を端に沿わせ、キーの所で速さが折れる）
    focus_at = _clamp_center(start, lead_zoom, cover, size, image_size, margin=KEY_MARGIN)
    route_times = []
    if has_route:
        lengths = [_distance(a, b, image_size) for a, b in zip(points, points[1:])]
        route_times = [close_end + route_s * sum(lengths[:i + 1]) / sum(lengths) for i in range(len(lengths))]
        route_times[-1] = route_end
    next_t, next_center = (route_times[0], points[1]) if has_route else (full_t, clamp(start, 1.0))
    if _distance(focus_at, next_center, image_size) < near:
        next_center = (focus_at[0] + 0.1, focus_at[1])
    open_zoom = _floor4(max(1.0 + OPEN_ZOOM * (close - 1.0), close * PUSH_FROM ** (close_end / PUSH_S), 1.0))
    drift = toward(focus_at, next_center, DRIFT_SPEED * diag * min(close_end, 4.0) / (cover * close))

    def opening(sign):
        """頭の中心（寄りの点から sign の向きに流した所）。頭の画面に寄りの点のまわりが全部入るところまで流す量を減らす。"""
        for share in (1.0, 0.75, 0.5, 0.25, 0.0):
            center = _clamp_center((focus_at[0] + sign * share * drift[0], focus_at[1] + sign * share * drift[1]), open_zoom, cover,
                                   size, image_size, margin=KEY_MARGIN)
            if not _cut(_view_of(center, open_zoom, cover, size, image_size), face) or share == 0.0:
                return center

    behind, ahead = opening(-1.0), opening(1.0)
    wanted = math.hypot(drift[0] * image_size[0], drift[1] * image_size[1])
    got = lambda c: math.hypot((c[0] - focus_at[0]) * image_size[0], (c[1] - focus_at[1]) * image_size[1])  # noqa: E731
    first = behind if got(behind) >= 0.7 * wanted or got(behind) >= got(ahead) else ahead
    if peak and lead_zoom < close:
        # 寄りの点を通る所（zoom はまだ少し上がる）の後、寄りの段の終わりで zoom の山。中心は次の行き先の向きへ流れ続ける
        lag = min(PEAK_LAG, 0.3 * close_end)
        step = (next_center[0] - focus_at[0], next_center[1] - focus_at[1])
        frac = min(0.06, 0.5 * lag / max(next_t - close_end + lag, 1e-6))
        waypoints = [(0.0, open_zoom, first), (close_end - lag, lead_zoom, focus_at),
                     (close_end, close, _clamp_center((focus_at[0] + step[0] * frac, focus_at[1] + step[1] * frac), close, cover, size,
                                                      image_size, margin=KEY_MARGIN))]
    else:
        waypoints = [(0.0, open_zoom, first), (close_end, lead_zoom, focus_at)]
    for t, point, zoom in zip(route_times, points[1:], zooms[1:]):
        waypoints.append((t, zoom, clamp(point, zoom)))
    recoil_span, hit_view, pull_start = None, None, route_end
    if hit_t is not None:
        hit_view = _view_of(waypoints[-1][2], waypoints[-1][1], cover, size, image_size)
    if hit_t is not None or has_route:
        # 山場（か線の終わり）に着いた後も、着いた向きへ少しだけ流しながら引き始めてから向きを返す（揺れの間。着いた所で止まらない。
        # 向きを返す所では zoom が引き続けている）
        arrive_zoom, arrive, came_from = waypoints[-1][1], waypoints[-1][2], waypoints[-2][2]
        settle_zoom = max(1.0, _floor4(arrive_zoom * SETTLE_ZOOM))   # 寄れない絵（zoom 1）でも schema の下限 1 を守る
        view_diag = math.hypot(size[0] / (cover * arrive_zoom), size[1] / (cover * arrive_zoom))
        nudge = toward(came_from, arrive, SETTLE_SHARE * view_diag)
        pull_start = route_end + SETTLE_S
        waypoints.append((pull_start, settle_zoom, clamp((arrive[0] + nudge[0], arrive[1] + nudge[1]), settle_zoom)))
    # 引き: 山場の後は頭の RECOIL_S 秒で一気に引き（反動）、あとはゆっくり全景へ。顔が画面に入ってくる所が速い所に来るように、頭の
    # 終わりの所を選ぶ（_pull_plan）。全景は寄りの点の側に寄せる（寄りの点を画面に残す）
    pull, recoil_share = _pull_plan(waypoints, start, full_t, hit_t is not None, face, cover, size, image_size, fps)
    if hit_t is not None and len(pull) > 1:
        recoil_span = [round(pull_start, 3), round(pull[0][0], 3)]
    waypoints += pull
    keys: list[_CameraKey] = []
    for t, zoom, center in waypoints:
        zoom = max(1.0, _floor4(zoom))        # 丸めた zoom で視野を数えてから center を寄せる（schema の下限 1 を守る）
        cx, cy = clamp(center, zoom)
        keys.append({"t": round(t, 4), "zoom": zoom, "center": [round(cx, 4), round(cy, 4)]})
    times = [k["t"] for k in keys]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise PipelineError(f"mv fx quick: カメラのキーの秒が昇順になりません（--seconds を長くしてください）: {times}")
    phases = {"close": [0.0, round(close_end, 3)], "move": [round(close_end, 3), round(route_end, 3)] if has_route else None,
              "impact": round(hit_t, 3) if hit_t is not None else None, "pull": [round(pull_start, 3), round(full_t, 3)],
              "fade": [round(T - base["fade_s"], 3), round(T, 3)]}
    layout = {**base, "keys": keys, "phases": phases, "warnings": warnings, "moving": moving, "points": points, "framing": framing,
              "share": share, "pace": pace, "recoil_share": recoil_share, "recoil": recoil_span,
              "hit_view": [round(v, 4) for v in hit_view] if hit_view else None}
    layout["edge"] = edge_times(layout, image_size, size, fps)
    return layout


def camera_path(layout, image_size, size):
    """layout のカメラのキーから、描くときと同じ camera.CameraPath（frame: source・clamp・plate: full）を作る。"""
    from . import camera
    from . import spec as fxspec
    raw = {"schema_version": "fx-shot/0.3", "output": {"width": size[0], "height": size[1]}, "duration_s": layout["seconds"],
           "assets": {"base": "image.png"},
           "camera": {"keys": layout["keys"], "frame": "source", "clamp": True, "plate": "full", "curve": "smooth"}}
    return camera.CameraPath(fxspec.parse_spec(raw, Path(".")).data["camera"], layout["seconds"], size, plate=image_size)


def edge_times(layout, image_size, size, fps=DEFAULT_FPS):
    """寄りの点のまわり（layout["focus_box"]）が画面の端で切れている（_cut）コマが続く、いちばん長い秒を段ごとに返す。続きは、始まったコマの段に数える（段の境をまたいでも切らない）。段は close・move・
    hit（山場の後の止め）・pull。"""
    from . import camera
    path = camera_path(layout, image_size, size)
    phases, total = layout["phases"], frame_count(layout["seconds"], fps)
    bounds = [("close", phases["close"][1])]
    if phases["move"]:
        bounds.append(("move", phases["move"][1]))
    if phases["impact"] is not None:
        bounds.append(("hit", phases["pull"][0]))
    bounds.append(("pull", layout["seconds"] + 1.0))
    result = {name: 0.0 for name, _ in bounds}
    run_start, run_phase = None, None
    for i in range(total + 1):
        t = i / fps
        cut = i < total and _cut((0.0, 0.0, 1.0, 1.0), camera.screen_box(path, t, layout["focus_box"]))
        if cut and run_start is None:
            run_start, run_phase = i, next(name for name, end in bounds if t < end - 1e-9)
        elif not cut and run_start is not None and run_phase is not None:
            result[run_phase] = max(result[run_phase], round((i - run_start) / fps, 3))
            run_start = None
    return result
