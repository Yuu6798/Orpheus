# Orpheus

`uv run` が「Required uv version >=0.13.5」で止まったら、`which -a uv` で 0.13.5 以上の uv を探してフルパスで使う（`uv self update` はしない）。

- 対応する手順が分からず依頼の目的から道具を探すときは、ソースや自前スクリプトへ進む前に `uv run orpheus search "目的" --limit 3 --brief` を実行する（候補ごとの id・成熟度・要約・資料・使えるか・starters だけを出す）。引数や前提は `uv run orpheus show ID --brief`（履歴も要るときは `--brief` を外す）。目的に合う `docs/recipes/` があれば、`docs/` の全体より先にそれを読む（一枚の画像から動画: `docs/recipes/one-image.md`。一枚の画像から短い動画を作るだけなら、MV 用のスキル（orpheus-mv-build）と README は読まなくてよい。複数の静止画から歌詞付きの縦の短い動画: `docs/recipes/stills-shorts.md`）。workflow に `starters` があれば自前スクリプトより先に既存例を使い、`model3d ops` と対応する `docs/` の節は、要る道具の分だけ読む（`docs/capabilities.md`）。
- 資料はファイル全体を開かない。道具の節は `uv run orpheus docs ID [ID …] --text` で読む（要る道具はまとめて 1 回で。見出しの一覧は `--toc`、節を名指すなら `uv run orpheus docs docs/FILE.md --section 見出し --text`）。
- 既存動画を背景に使う再仕上げ・部分修正は `workflow.video_refinish` → `docs/recipes/video-refinish.md`。カットと色タグは `mv inspect cuts` で確認でき、通常の SDR で正しい BT.601 系・BT.709 行列なら、色タグを揃えるだけの再圧縮は不要。
- カット表・時刻付き歌詞・絵・音源からの下書きは `workflow.lyric_mv_draft`（[記載範囲で実制作検証済み](docs/production-checks.md#字幕配置と試写)）。まず素材の指示書を読む。入力形式・保護枠は `docs/recipes/lyric-mv-draft.md`。
  1. `uv run --no-sync mv fx draft MATERIAL WORK --sheet-only --placement-pages --brief`。カット表・歌詞を初めて確認し、作業ログに残せるときは `--brief` を `--show-cues` に替える。元の秒数と描画区間、動き・見せ場・字高を一度に確認し、省略分や独自欄は元の JSON を参照。既に両表を読んだ場合は `--brief` で配置を確認する。
  2. まず `WORK/layout.jpg` で顔・見せ場を確認（水色は上下、黄は縦書き）。迷う箇所だけ `layout.01.jpg` 等で4配置を比較。図のみなら `--placement-map` に替える。
  3. 出入りを事前に試す場合は `uv run --no-sync mv fx draft MATERIAL CHECK --sheet-only --motion-sheet --brief` に配置を付け、必要な行を `--show-lines 行ID` で指定。`CHECK/layout.jpg` に各行の開始・中央・最後が並ぶ。
  4. `uv run --no-sync mv fx draft MATERIAL WORK --review --brief --audio-bitrate 320k --encode-preset faster --crf 15` に配置（例 `--place-lines top 行ID --place-lines vertical-right 行ID 行ID`）を追加。容量優先なら末尾の圧縮指定2つを外す。カットのつなぎも確かめる場合は `--cut-sheet` を追加（`draft.cuts.jpg` に各カットの先頭・末尾とフェード、最大36カット）。
  5. 全編復号・原音照合・時刻と配置は要約と `report.json`、絵と歌詞の出入りは MP4 の抜粋 `draft.jpg`・`draft.lyrics.jpg` で確認。警告箇所は調べる。顔や歌唱との同期は自動判定しない。
  6. 受け渡しは `uv run --no-sync mv fx draft-copy WORK OUT --receipt --note "抜粋で確認した点"`。必要なら `--tool "追加で使った道具"`、`--skipped "未実施事項"` も追記（各複数可）。元の記録を保持し、作業用の一覧と、コピーした2点（MP4と追記後の報告書）のSHA-256・報告書の内容・ファイル一覧を照合。`OUT` は新規か空のフォルダー。採否は人に委ねる。
- 新規の歌詞付き MV の本制作は `workflow.lyric_mv_fx` → `docs/recipes/lyric-mv.md` → `examples/fx_mv/run.py` を入口にする。外部スキルなしで辿れる。旧 `workflow.lyric_mv` は安定契約を維持した保守凍結の経路。成熟度と推薦を混同しない。歌詞の透過 PNG は外部で描いたものも使え、Remotion で描く場合はブラウザーだけでなく loopback 通信も要る。
- 道具の効果（トークン・時間・出来の比較など）を測ったら、PR の本文だけでなく `src/orpheus_catalog/evaluations_d/` と `docs/evaluations.md` に記録し、`uv run orpheus validate` を通す。要点は `uv run orpheus evaluations --brief`、参加者を分けた比較は `--kind paired_agent_run` で絞り、詳細は `uv run orpheus evaluations --id EVAL_ID`。
- 動く既存ツールを優先する。3D は段ごとに `model3d ops` の一覧を取り直して読み、使わない部品は理由を記録する。
- contracts/ の入出力契約を無断変更しない。
- 推定を実測扱いしない。合成素材のテストと実曲の評価を区別する。
- 歌詞付き MV の本制作 / 音楽に合わせるダンス編集は `mv workflow plan` で用途と必要工程を確認する。要点は `--brief`、確認結果の全文も残すには `check --out DIR --brief`。制作後は同じ入力の `mv workflow check` を実行し、未実施・未確認を完了扱いにしない。意図した省略は理由付きで記録し、検査の失敗や作品採用と混同しない（`docs/workflow.md`）。fx の歌詞付き Shorts も、全尺・原寸の背景と欠番なしの無変形透過 PNG → overlay → deliver の範囲は `--purpose fx-timeline` を使う（2026-12-07、ユーザーの委任に基づき縦の合成素材で完了を確認して例外を解除）。overlay で足す影・縁・光・板と一定の不透明度は対象に入る（飾りの見え方は測らない）。拡縮・移動・時刻の変更・フェードを overlay でする経路は未対応なので、レシピの確認と未確認事項を報告する。作品採用や任意の外部レンダラーまで完了とみなさない。
- fx / dance に無い描き方を自前のスクリプトで書く前に `docs/external-renderer.md` を読む（既にある部品の表と色の罠。書き出しは `mv_pipeline.encode.write_video`）。
- 作品を作り終えたら、知見の持ち帰りは `docs/after-production.md` の流れ（洗い出し → ユーザーの判断 → 引き継ぎ書と制作後記 → 凍結 → 小さな PR）で進める。
- 制作を採点器開発で止めない。
- 依頼のない送信・公開をしない。素材・鍵・モデル・動画をGitに入れない。
- Pythonの検証は `uv run pytest`、描画コードは `pnpm typecheck`。
- 実描画の検証は、触れた所に合わせる。fx なら `uv run mv fx demo projects/fxdemo` と `uv run mv fx render projects/fxdemo/spec.json`、本体（Remotion）の描画なら `uv run mv demo projects/demo` と `uv run mv render projects/demo`（下の「検証・依存」）。

## 検証・依存

- AI・スクリプトが描画前の検品をするときは `mv gate preflight` に必ず `--strict --poses 現在の姿勢 --keys 空でない原画予定` と、報告の入力一式（`--take`、`--camera`、`--beats`、使用した `--anchors`、`--drawing-poses`、`--cloth`、`--surface-plan`）を指定する。検査表では `mv gate check --strict --require preflight` と `preflight` 内の現物指定を使う。未計測・照合漏れ・非ゼロ終了で描画に進まない（[手順](docs/gate.md#描画前の報告を照合するmv-gate-preflight)）。
- AI・スクリプトが 3D 動画の書き出しを検品するときは `mv gate final 動画 --strict --video-frames 現在の動画の照合報告 --show 描画報告` を使う。分割した区間の報告は `--show` を繰り返して全部渡す。終了コード 0 かつ `status: pass` を確認する。

- 変更は PR 前に `uv run pytest` / `pnpm typecheck` / `pnpm test` を通す。テストは `uv sync --locked --extra analysis --extra fx --extra model3d --extra japanese` の環境が前提（足りない extra のテストは skip される。最後の「未検証あり」と skip の一覧を見る）。描画に触れたら `mv demo → render → verify` も、fx に触れたら `mv fx demo → fx render`（`technical_pass` を確認）も実行する。CI も同じ 3 点 + 合成素材の実描画 + fx の smoke + `pip-audit` を回す。PR では本体のテストと、変更に関係する検査だけを動かし（`.github/ci-scope.py`）、main に入ったあとで全部を動かす。
- 依存は `uv.lock` / `pnpm-lock.yaml` で固定し、直接依存は exact pin。依存を変えたら lock も同じ PR で更新する。
- uv は 0.13.5 以上（GHSA-hq85-5cpj-mr62。`pyproject.toml` の `required-version` と CI の `UV_VERSION` を揃える）。
- GitHub Actions は commit SHA 固定＋版コメント。更新は Dependabot（cooldown 7 日）に任せる。
- CI の smoke は構造検査（technical_pass）であり、作品採用（accepted）や実曲の同期精度ではない。CI から成果物（MP4 等）をアップロードしない。

## 開発の原則

- 生成物の開発中は測定器・検証器の改善や機能追加をしない（2026-09-10 裁定）。例外は `mv gate`（書き出し前の機械的な検査と行・秒の確認表。好みは判定しない。2026-10-31 ユーザー承認、`docs/gate.md`）、`tools/model3d`（自作 3D ツール。設計が検査を実装単位に含む。構造と数値だけを報告し、好みは判定しない。2026-11-03 ユーザー承認、`docs/model3d.md`）、`mv inspect`（生成動画の検品。異常の位置・分類・設定画との照合・時系列の検査を、数値と根拠つきで直す場所に結び付ける。合否・採否・好みは判定しない。VLM は明示した外部プログラムだけで、送信は `--allow-send` のときだけ。2026-11-07 ユーザー依頼、`docs/inspect.md`）、`mv handoff`（別の担当から届いた絵の機械的な検査。決めた範囲の外が元と同じか・大きさ。好みは判定しない。2026-11-16 ユーザー承認、`docs/handoff.md`）だけ。
- 成熟度は操作ごとに `stable`（本体・安定契約）/ `verified`（記載範囲の実制作検証済み）/ `experimental` / `external` を記録する。根拠・限界・昇格条件は `docs/maturity.md` と能力カタログの `maturity_assessment` を読む。試作だけの実績・合成素材だけのテスト・部品の実績から、現行実装や全工程を確認済みとしない。
- fx（演出エンジン）の設定スキーマは `contracts/` の外（`src/mv_pipeline/fx/`）に置く。操作の実制作確認と契約の固定は別に判断する。`contracts/` への昇格はユーザー承認が必要。
