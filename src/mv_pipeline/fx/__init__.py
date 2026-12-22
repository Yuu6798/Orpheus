"""演出エンジン fx（実験的）: 1 枚絵 + 深度 + マスクから、カメラ・空間レイヤー・局所光で動画を作る。

設定スキーマ（fx-shot/0.7。0.6・0.5・0.4・0.3・0.2・0.1 もそのまま読める）は contracts/ の外にあり、昇格にはユーザー承認が要る。
決定論: 同じ spec・seed・環境（ライブラリ版）なら同じフレームを返す。LLM もネットワークも使わない。

このパッケージを import しても cv2 は読み込まない（既存コマンドは cv2 なしで動く）。
cv2 が要るのは layers / light / camera / assets / render / compare / demo。fx 系コマンドだけがそれらを import する。

使い方（CLI や run 管理の担当者向け）:

    from mv_pipeline.fx import spec as fxspec, render
    sp = fxspec.load_spec("path/to/spec.json")         # 検証・既定値補完済みの Spec
    ctx = render.prepare(sp, scale=1.0)                # 前処理は 1 回。ctx.warnings / ctx.size / ctx.variant_notes
    img = render.frame(ctx, t=2.5, variant="both")     # uint8 (H, W, 3) RGB。純関数
    render.render_variant(ctx, "both", "out.mp4", start=0, duration=10)   # ffmpeg へ書き出し

版（variants）は VARIANTS。fingerprint() は fx パッケージの全ファイル（.py と schema）から作る
エンジン指紋で、run の manifest とキャッシュ key に入れる。

モジュールの構成（CLI は `mv fx demo|quick|render|encoders|mix|stills|guides|compare|masks|points|clips|legacy|accept|timeline`。詳細は docs/fx.md・docs/fx-options.md）:
  - spec / timeline / assets / camera / layers / light / color / render: 描画の中核（cv2 を使う。上の使い方）。
  - look: 最終フレームの色調整・周辺減光・粒状感（実制作レンダラと同じ式。spec に look があるときだけ、全版に同じものを掛ける）。
  - compare: 2×2 グリッド動画（書き出し済みの各版を復号して並べる）と、行=時刻・列=版の静止画シート（基準の列つき）と、
    基準の動画と並べた比較動画（`mv fx compare`）。
  - guides: 元画像の目盛り（`mv fx guides`）と、描いたコマに重ねる格子・光・マスクの印（`mv fx stills --guides`）。
  - layering: 透過レイヤーを重ねる式（色づけ・影・光彩・後光）と設定の部品（overlay と spec_layers が共有）。
  - spec_layers: spec の overlays（描画の中で、look の後・最後の丸めの前に全版へ重ねる透過レイヤー）。
  - masks: 計画（fx-masks/0.1）からマスクを作る（`mv fx masks`。外の切り抜き・多角形・GrabCut・飛び地消し・ほかのマスクを避ける）。
  - points: 計画（fx-points/0.1）から、同じ形の小物の位置を数個の例（種）の型紙の照合で拾う（`mv fx points`。hooks の部品に渡す位置の表。
    点数としきい値を報告するだけで、合否は出さない）。
  - clipprep: 生成した動画の下ごしらえ（`mv fx clips`。計画 fx-clips/0.1 から、揺れ止めと色のゲインを掛けて書き、記録を残す）。
  - probe: ffmpeg だけで行う構造検査 check_video（technical_pass。ffprobe 不要）。
  - runs: run ディレクトリ・manifest・キャッシュ（index.json）・stills・accept。key は描画に影響する入力すべて
    （正規化 spec・素材の sha256・codeprint・版の集合・区間・出力寸法と scale・ライブラリ版）から作る。入力を足したら key にも足す。
  - legacy: 外部の実制作レンダラを呼んで run として記録する（cv2 不要・キャッシュしない）。
  - segments / sequence_segments / render_segments / overlay_segments: 区間の並列と使い回し（--jobs・--reuse-shots）。codeprint は、描画に使う
    モジュールだけの指紋。outputs は、run の動画の書き出しと技術検査（形式は mv_pipeline.encode_formats）。
  - grading / blendmode / optics / emitters / mattes / moving / retime / spec_extras: fx-shot/0.7 の色の仕上げ・描画モード・ぼけと残像・放出する粒・
    動くマスク・動画の下地・間のコマ・設定の読み方。sequence_effects は、つないだ画へ掛ける同じ効果（fx-timeline/0.3）。
  - mixdown: 音のミックス（`mv fx mix` と timeline の mix）。sequence_camera3d: 3D へ渡すカメラ（`mv fx timeline camera3d`）。
  - overlay: 透過レイヤー（PNG 連番・アルファつき動画・時刻つきの 1 枚の画像）を土台に重ねて書き出す `mv overlay`（--layers でレイヤーごとの仕上げ・コマ番号のずれ。書き出しは render なので fx extra が要る）。
  - demo: 合成デモ素材と spec.json（cv2 を使う）。
  - sequence: fx-timeline/0.3（`mv fx timeline`。0.2・0.1 もそのまま読める）。複数のショット（spec か動画。動画は速さ・offset・ループ）を時刻順に並べ、
    cut・xfade・black・flash・burn でつなぎ、timeline の look を掛けて 1 本にする。run に timeline.mp4 と mv gate 用の timeline.json を残す
    （timeline は時間の補助関数の名前なので別名）。
  - burn: fx-timeline/0.2 のつなぎの焼け抜け（ノイズの場・しきい値・縁・焦げの式。numpy だけ）。
  - hooks / view / fire: fx-timeline の演出の hooks（--hooks。prepare・shot・final）と、hooks に渡すショットの見え方（素材の座標 → 画面）と、
    火の演出の部品（炎の舌・小さい炎・火の粉・刃の火。実制作の演出の部品と同じ式）。
  - particles: hooks の部品。アルファ（透過の題字カードなど）から取った点へ、光の粒が集まって形になる（字は描かない。時刻と seed だけで決まる）。
  - impact: hooks の部品。山場の一斉に飛ぶ火花・衝撃の輪・閃光・揺れ・点の閃き・暗転（時刻と seed だけで決まる）。
  - quick: `mv fx quick`。一枚絵から spec（camera.frame: source・plate: full）・timeline・hooks（impact）・plan.md を組み、
    下見の一覧と本番を描く（docs/recipes/one-image.md）。カメラの道と段の決め方は quick_layout。
  runs / legacy / probe / sequence / burn は cv2 を import しない（fx accept・fx legacy・fx timeline plan は fx extra なしで動く）。
  例外はすべて io.PipelineError。メッセージは原因と直し方を含む。
"""
import hashlib
from pathlib import Path

SCHEMA_VERSION = "fx-shot/0.7"
SCHEMA_V06 = "fx-shot/0.6"         # 0.7 の新しい項目（docs/fx.md の「fx-shot/0.7 で足した項目」）を使わない spec。0.7 の既定値で読んで同じ絵になる
SCHEMA_V05 = "fx-shot/0.5"         # 0.6 の新しい項目（assets.normal・light.normal_strength/normal_z）を使わない spec。0.6 の既定値で読んで同じ絵になる
SCHEMA_V04 = "fx-shot/0.4"         # 0.5 の新しい項目（layers.planes[].image）を使わない spec。0.5 の既定値で読んで同じ絵になる
SCHEMA_V03 = "fx-shot/0.3"         # 0.4 の新しい項目（assets.background）を使わない spec。0.4 の既定値で読んで同じ絵になる
SCHEMA_V02 = "fx-shot/0.2"         # 0.3 の新しい項目（camera.frame・clamp・punch、faces）を使わない spec。0.3 の既定値で読んで同じ絵になる
SCHEMA_V01 = "fx-shot/0.1"         # 0.2 の新しい項目を使わない 0.1 の spec は、0.2 の既定値で読んで同じ絵になる
VERSION = "0.7"
VARIANTS = ("base", "layers", "light", "both")

_PACKAGE = Path(__file__).resolve().parent


def tree_digest(digest, package):
    """package の下の .py と .json（__pycache__ を除く）の（相対パス, sha256）を、パスの順に digest に足して返す。
    fx・dance・inspection の指紋が使う（種はそれぞれ）。"""
    files = sorted(p for p in package.rglob("*") if p.is_file()
                   and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts)
    for path in files:
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest


def fingerprint():
    """fx パッケージの .py と .schema.json の（相対パス, sha256）と、共通の書き出し（../encode.py）から作る 16 進 64 桁の指紋。

    描画に影響しうるコードを 1 文字でも変えると値が変わる。__pycache__ は含めない。
    """
    digest = hashlib.sha256()
    shared = _PACKAGE.parent / "encode.py"          # fx の書き出し（write_video）の本体
    digest.update(b"../encode.py\0")
    digest.update(hashlib.sha256(shared.read_bytes()).digest())
    return tree_digest(digest, _PACKAGE).hexdigest()
