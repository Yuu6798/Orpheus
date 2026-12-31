# workflow：制作目的に沿った工程案内と完了確認

`mv workflow` は制作目的から必要な工程を並べ、現在の入力・出力・検証結果を照合する。動画を書き出しただけで、拍や歌詞の工程まで完了したことにしないための入口。

計画は `contracts/` の既存データと別の JSON に保存する。解析・同期・演出・描画は既存コマンドで進める。`workflow check` の結果は工程の充足状況であり、作品の採用や実曲での同期精度の保証ではない。

素材とカット表、歌詞時刻がそろい、目的が[字幕位置や動きの試写](recipes/lyric-mv-draft.md)なら `mv fx draft` で確認できる。この試写の検査は本制作の工程完了には数えない。

### 保存した記録から要点を確認する

`plan --brief` は計画を保存し、必須・任意の工程名と保存先を表示する。`check --brief` は通常どおり検査し、各工程の状態、理由付きの省略、gate の注意や未実施、次の対応を表示する。長い説明は短くなる。詳細を手元に残すには `--out` を併用する。

```sh
uv run mv workflow plan P/timeline.json --purpose fx-timeline --lyrics --brief
uv run mv workflow check P/workflow.json --out P/check --brief
```

`P/check/workflow_report.json` と Markdown は全文。終了コードは通常と同じで、失敗や必須工程の不足なら 1。`--response-json` を付けた場合は他のコマンドと同様、`--brief` を併用しても構造化した全文を返す。

## 1. 目的を選び、必要な入力と順番を読む

```sh
uv run mv workflow plan projects/song-a/timeline.json --purpose fx-timeline --lyrics
uv run mv workflow plan projects/song-a --purpose lyric-mv
uv run mv workflow plan projects/dance-a/spec.json --purpose dance-edit --lyrics
```

fx は timeline JSON、標準 MV はプロジェクトのディレクトリ、dance は spec のパスを渡す。入力を作る前にも計画できる。計画に並ぶ各工程には、必要な入力、期待する出力、次に使うコマンドがある。計画先を変える場合は `--out PATH` を付ける。

| 目的 | 必要な材料 | 演出担当が決めること |
| --- | --- | --- |
| `fx-timeline` | timeline、音源、歌詞の有無、fx/overlay/deliver の記録、gate設定 | 本編・Shorts・朗読に共通。歌詞ありなら確認済み時刻と透過連番も照合する |
| `lyric-mv` | 音源、歌詞、拍候補、確認した歌詞時刻、storyboard、画像 | 歌詞の意味と時刻を見てカットと動きを選び、歌詞IDをシーンへ対応させる |
| `dance-edit --lyrics` | 音源、人物・背景素材、拍、歌詞時刻、dance spec、描画 run、gate の入力 | フレーズごとのクリップ、カメラ、字幕位置・表示時刻を同じ時間軸で割り当てる |
| `dance-edit --no-lyrics` | 音源、人物・背景素材、拍、dance spec、描画 run、gate の入力 | 歌詞なしの編集。題字・クレジットは歌唱字幕と区別して指定する |

区間ごとの描画・3D の仕上げ・絵コンテ・下書き・振付は、[記録の並びで確かめる用途](#記録の並びで確かめる用途)を使う。

歌詞の有無が分かっている dance では `--lyrics` / `--no-lyrics` を明示する。拍解析は歌詞なしでも実行できる。歌詞文字列だけから実際の歌唱時刻が確定するわけではない。

## 既存runから設定を準備する（experimental）

`mv workflow prepare` は、明示したfx timelineと既存runから、工程確認用の設定を組み立てる。最新runを推測して選ばず、未確認の歌詞時刻を確認済みにしない。fx extraを使い、ローカル記録を読む。描画・検品・外部送信は起動しない。

```sh
uv run mv --response-json workflow prepare P/timeline.json --run P/fx_runs/RUN --deliver P/master.deliver.json --out P/prepared --no-lyrics
uv run mv --response-json workflow prepare --from-plan P/workflow.json --out P/prepared
```

既存の計画・証拠・gate設定がある場合は `--from-plan`、`--fx-evidence`、`--gate-config` で再利用する。記録で特定できる音源・切り出し原点・寸法・fps・尺は継承する。足りないものだけ `--audio`、`--audio-start`、`--overlay-run`、`--lyrics-project`、`--lyric-timeline`、`--measured-lines`、`--confirmed`、`--props`、`--hints` で追加する。制作記録の相対パス起点が呼出元と違う場合は `--record-base` を渡す。JSONの参照はそのJSONの親を起点にする。

| 出力 | 役割 |
| --- | --- |
| `workflow.json` | 用途・歌詞の有無・省略・検品方針を保持した工程計画 |
| `fx-evidence.json` | 選択したrun・音源・deliver・gateの参照 |
| `gate-timeline.json` / `gate.json` | 実際の描画記録・歌詞実測・既存の検査条件をつなぐ設定 |
| `prepare-state.json` | 入力と生成物のハッシュ、準備の状態、再開に必要な選択 |

`status: prepared` は設定の準備ができた状態。`partial` は不足・未確認が残る状態、`blocked` は不正・変更済みの記録などにより続行できない状態。どれも作品採用を意味せず `accepted: false`。設定は可能な範囲で保存し、`recovery.required_inputs` に不足の理由、`next_actions` に次の操作、`resume` に再開対象を返す。`prepared` でも必ず返された `workflow check` を実行し、`overall` を読む。

```sh
# 初回の選択はstateに残る。必要な入力を追加して同じ準備先へ再入場する。
uv run mv --response-json workflow prepare --out P/prepared --confirmed P/confirmed.json
uv run mv --response-json workflow check P/prepared/workflow.json
```

元のtimeline・shot・素材・動画のハッシュ、全尺・原寸、overlayと連番・propsの対応を照合する。歌詞projectを明示した場合は元音源・入力歌詞・現在の確認状態も照合する。外部props・PNG経路に任意のprojectを必須として足すことはしない。試聴確認、歌唱の実測、意図的な省略は利用者の入力を使い、代用品を自動作成しない。

同じ入力での再実行は同じ設定を保持する。生成後に手で編集した設定や壊れたstateは上書きせず、別の出力先へ準備する操作を返す。書込み途中のstateを完了扱いにしない。必要な検品がまだ無い場合は `inspect init` → `inspect check` → 報告を付けた `workflow check` へ進む。古い検品結果は現在の動画へ流用しない。

この設定の準備は `fx-timeline` が対象。記録の一覧を作る用途は[次の節](#記録の並びで確かめる用途)の `--purpose` で準備する。標準 MV と dance-edit は、これまでどおり `plan` と `check` を使う。共通の復旧形式は[構造化応答](capabilities.md#mv-の構造化応答)を参照。

### 同じ位置に出る歌詞と顔を確認する

歌詞だけを描いた1本の連番で、隣り合う行の間に完全に消えるコマが1つ以上ある場合に使う。行ごとに途切れず表示されることが前提。実測の開始・終了が指定と1コマでも違えば、この方式では工程確認を通さない。同時表示・途切れ・隙間なしの切替には従来の行別連番を使う。

```sh
uv run mv gate timeline --frames P/frames --split-on-gaps --lyrics P/props.json --layer band --out P/lyric-timeline.json
uv run mv gate lines P/lines.json P/lines
uv run mv gate faces P/timeline.json --extra P/boxes.json --out P/projected
uv run mv --response-json workflow prepare --from-plan P/workflow.json --out P/prepared \
  --run P/background-run --overlay-run P/overlay-run --deliver P/master.deliver.json \
  --lyric-timeline P/lyric-timeline.json --measured-lines P/lines/lines_measured.json --confirmed P/confirmed.json \
  --faces P/projected/faces.json --overlay-layers P/layers.json
uv run mv --response-json workflow check P/prepared/workflow.json --out P/checks
```

- パスは実際の出力に置き換える。歌詞プロジェクトがある場合は `--lyrics-project` も指定する。`gate lines` は JSON と LRC のどちらでも、行内の全角空白を保持する。改行などの見た目は props の `display` で設定し、確認表と歌詞の `text` は揃える。
- `--faces` には [顔の枠の投影](gate.md) で得た、画面内の時刻と正規化座標を渡す。原画で目視した枠には `estimated: true` を付ける。顔の情報を省くと `face_check: not_configured`。枠だけなら歌詞の矩形と主役の顔、さらに `--overlay-layers` で合成時と同じ設定ファイルを指定すれば同行者も含めて実際の字幕画素を調べる。枠や層の入力を変えたら再度 prepare する。調べられるのは渡した範囲だけ。
- 自動化ではプロセスの終了コードと `result.requirements_met` を確認する。`ok: true` は結果を返せたという意味で、準備の中断や必須工程の失敗でも成立する。`workflow check` の `review_checks` と報告書の「未検査・要確認・不合格」を読む。工程完了時も作品の採用は別途判断する。

## 記録の並びで確かめる用途

2026-12-23 に加えた。描画の記録を順に並べ、sha256 だけで「今の設定と素材 → 各記録 → 最終動画」をつなぐ。確認したのは合成素材だけなので、実制作では結果を記録と見比べながら使う（experimental）。

| `--purpose` | 渡す対象 | 使える記録 |
|---|---|---|
| `fx-segments` | fx timeline | 全編・区間の描画、overlay、`deliver join`。縦の抜き出し、長い朗読、部分の差し替え |
| `dance-frames` | `dance passes`・`dance finish` の設定 | それぞれの記録、model3d の実行、overlay、`deliver join` |
| `story` | 絵コンテのフォルダーか board.json | `story compile` の記録、描画か下書き、overlay、`deliver join` |
| `model3d` | 工程表 recipe.json | 実行の記録、`dance passes`・`finish`、overlay、`deliver join` |
| `fx-draft` | 下書きの材料のフォルダー | 下書きの記録、`deliver join` |
| `terpsichore` | 振付の job | 実行の記録 |

```sh
uv run mv workflow prepare P/timeline.json --purpose fx-segments --no-lyrics --out P/check \
    --record P/fx_runs/RUN_1 --record P/fx_runs/RUN_2 --record P/master.deliver.json
uv run mv workflow check P/check/workflow.json --out P/check/report --brief
```

`prepare` は `workflow.json` と `workflow-chain.json`（`orpheus-workflow-chain/0.1`）を書く。`--record` の順は問わない。つなぐ順は、記録の入力と出力から決まる。

- **対象**: 渡した対象から作った記録が、少なくとも 1 つ要る。別の設定で作った記録を混ぜるときは `--source 設定=理由`。理由は報告に残る。
- **素材**: 今の設定・画像・音が、記録した sha256 と同じか。比べる材料が無いものは、一致に含めず「照合していない入力」に名前を出す。
- **区間**: つないだ順に、すき間も重なりもなく全尺か。一部だけを完成とするなら `--interval 開始秒 長さ`。
  - 止め絵などで中身まで同じ動画になった区間は、つないだ位置ごとに、そこから始まる区間の記録があるかを見る。同じ中身どうしの入れ替わりは動画が同じなので区別しない。足りない記録と、どの位置にも使わない記録があれば止める。
  - 中身が同じ区間の片方に字を重ねたときは、合成の記録に残る土台の場所で、どちらの区間かを決める。土台が描画の出力でなく写しなら、決められないので止める。
  - 区間をつないだ後に、全編へ 1 回で重ねてもよい。重ねた動画は、つないだ区間を引き継ぐ。つなぎの記録は 1 つまでなので、音は `mv overlay --audio` で付ける（音源の先頭から。途中の秒から使う音は、重ねてからつなぐ順にする）。
- **使い回した動画**: 描き直していない前後の動画は `--kept 動画=理由`。理由は残るが、中身が正しいかは照合しない。
- **音**: 対象に音源があれば、最終動画の音の sha256 と開始秒が、対象の指定と同じか。違えば失敗、無音なら未完了。意図した無音は `mv workflow omit PLAN audio --reason "理由"` で残す。
- **最終動画**: 復号し直したコマ数・寸法・音の有無。`--gate-config` を渡すと、`gate check` をこの動画で流し直す。
- **歌詞あり**なら、動画に重ねた透過連番から `mv gate timeline` で測った時刻と、確認済みの時刻（`confirmed`）が要る。一部の区間にだけ重ねた歌詞と、手で書いた時刻表は、未完了のまま。人が確かめたら `omit PLAN lyrics` に理由を書く。

工程が違う記録、下見（縮小）の描画、失敗した実行は、理由を付けて止める。`mv fx render`・`fx legacy`・`fx quick` の記録、比較用の動画、確認版や分割の記録も使えない。代わりに渡す記録は、エラーに出る。
外部で描いたコマは、動画にしてから timeline の素材にすると照合できる。model3d の `needs_review` は、人が確認して流し直すまで未完了のまま。

実際に動く例は `examples/segments/run.py`（区間の描画・差し替え・縦の抜き出し）にある。

### 何と何を結び付けて確かめるか

「一致」と書くのは、下の表で sha256 か値を比べたものだけ。

| 用途 | 対象 ↔ 記録 | 必要な長さと寸法 | 最終動画の音 | 歌詞 | 入力素材 |
|---|---|---|---|---|---|
| `fx-segments` | timeline の sha256 | 対象の timeline（`--interval` があればその区間） | timeline の `audio` の sha256 と、`offset_s` + 区間の開始。`mix` は、描画が書いた `mix.wav` | 全体に 1 回で重ねた連番を測り直す | ショットの絵・動画、hooks、LUT、拍、`mix` の素材 |
| `dance-frames` | 設定の sha256 | 対象の設定で描いた記録 | 設定の `audio` の sha256 と、`offset_s` + 最初のコマ | 同じ | 一覧の JSON と、その中のコマの画像、LUT |
| `story` | 絵コンテの指紋 | 絵コンテから書き出した timeline | 絵コンテが解析した音源の sha256 と 0 秒 | 同じ。下書きなら、今の歌詞の全行を描いたか | 書き出した絵・音。台帳の原画は比べられない |
| `model3d` | 工程表の sha256 | 工程表の出力から描いた最初の記録 | その描画の設定の `audio` | 同じ | 工程表の入力・preset・対応表（semantic_map） |
| `fx-draft` | フォルダーの `cuts.json` の sha256 | 下書きの記録 | フォルダーの `audio.wav` の sha256 と 0 秒 | 今の歌詞の全行を描いたか | フォルダーの中の材料と、書体・配置 |
| `terpsichore` | job の sha256 | なし（動画が無い） | なし | なし | job の `inputs`。`source_sha256` だけの映像は比べられない |

次は比べられないので、完了のときも「見ていない検査」に出る。`--strict` を付けると未完了になる。

- 対象に音の指定が無い動画に、後から付けた音。
- `deliver join` を通さず、描画のときに入れた音。描画の記録に、音源の sha256 が無い。
- `--kept` で使い回した動画の中身。
- fx timeline の無い用途（`dance-frames`・`model3d`・`fx-draft`）に渡した gate の timeline。拍の検査も使わない。

### LUT・mix・features を使う制作で変わる結果

2026-12-23 に、`fx-timeline` と `dance-edit` の照合の漏れを直した。LUT・`mix`・timeline の `features`（音の特徴量）のどれも使わない制作の結果は、報告の中身まで前と同じ。次の制作は、前は `complete` でも変わる。

| 制作 | 変わった後 | 直し方 |
|---|---|---|
| `look` の LUT を、描いた後に差し替えた（`fx-timeline` の全体と動画のショット、`dance-edit`） | `failed` | 今の LUT で描き直す。元の LUT に戻してもよい |
| timeline の `mix` の音源を、描いた後に差し替えた | `failed` | 今の音源で描き直す |
| timeline の `features` のファイルを、描いた後に差し替えた（測り直して中身が変わった場合も含む） | `failed` | 今のファイルで描き直す。元のファイルに戻してもよい |
| `mix` のある timeline に、描画が書いた `mix.wav` 以外の音を付けた。別に仕上げた音や、0 秒以外から付けた音も含む | `failed` | 描画の結果の `mix.wav` を `deliver join --audio` に渡す。別に仕上げた音を使うなら、`mix` をやめて `audio` に指定し、描き直す |
| 比べる欄が記録に無い。または LUT の指紋が合わず、描いた道具の版も今と違う | `complete` のまま。「照合していない入力」に名前が出て、`--strict` なら `incomplete` | 今の版で描き直す |

最後の行の扱いは、`fx-segments` と `dance-frames` でも同じ（前は、道具の版が違うだけで失敗にしていた）。

## fx timeline で作った制作を確認する

[歌詞付きMV](production-checks.md#歌詞付き映像の仕上げ)と[既存動画の再仕上げ](production-checks.md#既存動画の再仕上げ)を実曲で確認した。長尺の朗読と `mv workflow prepare` による設定の準備は引き続き実験的。

本編・縦動画・朗読に、`mv workflow plan TIMELINE --purpose fx-timeline --lyrics` または `--no-lyrics` を使う。必要な記録と順番は下の表と各コマンドの資料で確認する。plan は描かず、check は現在の証拠を照合する。

歌詞付きMVの入口は [公開レシピ](recipes/lyric-mv.md)。外部スキルなしで実行できる [合成素材の通し例](../examples/fx_mv/README.md) もある。

計画の隣に `fx-evidence.json`（`orpheus-fx-evidence/0.1`）を置く。別の場所なら `mv workflow check PLAN --fx-evidence FILE` で指定できる。

```json
{
  "schema_version": "orpheus-fx-evidence/0.1",
  "audio": "song.wav",
  "timeline_run": "fx_runs/RUN_ID",
  "overlay_run": "overlay_runs/RUN_ID",
  "deliver": "master.deliver.json",
  "gate_config": "gate.json",
  "lyrics_project": "lyrics",
  "record_base": "../.."
}
```

この JSON 自身のパスは JSON の親基準。既存の描画・計測記録に残る相対パスは、そのコマンドを呼んだ作業ディレクトリ基準なので、別に `record_base` で指定する（未指定は check の呼出元 cwd）。上はリポジトリ直下から `projects/song-a/...` を使って制作した例。記録の参照が絶対パスなら `record_base` は不要。

- `audio` は deliver join に渡した音源。途中から使う場合は `audio_start_s` も明示する（既定0）。timelineにも音源を指定した場合は音源と時間原点を一致させる。
- `timeline_run` は全尺・原寸の成功run。現在のtimeline、各ショット、画像・マスク・動画・連番をrunのsha256に照合する。`mv fx legacy` や外部の描画結果も、timelineが参照する動画素材として同じ扱いになる。
- `overlay_run` はその背景に歌詞を重ねた成功run。歌詞なしなら省略できる。歌詞連番は、全尺・同じfps/寸法・欠番なしの合成に対応する。overlay で足す影・縁・光・板と、一定の不透明度は使える。ただし表示時刻と箱はPNGから測るので、足した飾りの見え方は測っていないと報告に出る。拡縮・移動・時刻の変更・フェードをした合成は完了にしない。後段の層が歌詞の画素に重なる場合も未対応として止める（複数の歌詞層同士を含む）。重なる層は1本の連番へ焼いてから計測する。重ならない題字や、歌詞のない時間のカードは使える。端数fpsは描画側と同じprobe精度で照合し、コマ数と開始位置は一致を求める。`measured_lines` は gate と同じ歌唱行だけを並べ、`sung: false` の題字は含めない。題字も連番の表示・内容と確認済みの表示時刻は照合する。
- `deliver` は選んだ全尺の背景またはoverlay 1本に音を付けた記録。入力動画、音源、masterがsha256でつながり、technical_passであることを確かめる。プレビューや部分描画は完了にならない。
- `gate_config` は同じmasterを `video` に指定し、`tail: {}` を含める。checkはgate/tailを再実行するため、以前の報告を別動画の証拠として流用できない。要確認・未検査は報告に残る。

歌詞ありの場合、`mv gate timeline` が透過連番から作った記録に、背景runの `clips / seams / flashes / seam_info / flash_info / beats / interval` を合わせ、gateのtimelineにする。`measured.sources` のprops・全コマを現在のファイルおよびoverlayの記録へ照合し、PNGから表示時刻・箱を再計算する。全行が実際に見え、gateの `confirmed` が同じ文・時刻を1対1で覆う必要がある。時刻の許容差はgateの `confirmed_eps_s` と共通。`measured_lines` は `mv gate lines` の出力を指定し、`estimate` を実歌唱の実測へ格上げしない。

`lyrics_project` は任意。指定した場合は現在のanalysis・入力歌詞・正規化音声とpropsの出所を照合する。元音源と正規化WAVのバイト列が同じとは要求せず、source_sha256 と切り出し原点でdeliver音源との関係を確かめる。外部連番だけなら、現在props・連番・confirmedを検査対象とする。

拍は同じrunのgateでpassが必要。解析は必須ではなく、明示したBPM/拍格子でもよい。拍を使わないときは `workflow omit PLAN beats --reason "自由拍で編集する"` と記録し、結果を `complete_with_omissions` とする。工程を案内するplanの `required` を手で変えても完了条件は変わらない。`accepted` は常にfalseで、作品採用は別。

## 2. 標準 MV を進める

```sh
uv run mv init projects/song-a --audio song.wav --lyrics lyrics.txt --start 60 --duration 30
uv run mv analyze projects/song-a
uv run mv import-alignment projects/song-a alignment.json
uv run mv apply-edits projects/song-a reviewed-timings.json
uv run mv export-brief projects/song-a
uv run mv import-storyboard projects/song-a storyboard.json
uv run mv import-assets projects/song-a assets.json
uv run mv render projects/song-a
uv run mv verify projects/song-a
uv run mv workflow check projects/song-a/workflow.json --out projects/song-a/work/workflow-check
```

`alignment.json` は同期モデルなどの結果、`reviewed-timings.json` は音源と照合した修正。既存の確認済み時刻を搬入する場合は `apply-edits` から進められる。外部モデルの実行は [adapters.md](adapters.md)、各 JSON の形式は [runbook.md](runbook.md) を参照。

`export-brief` の解析と世界観を演出担当AIへ渡す。拍候補、歌詞の区切り、意味をもとに storyboard を作り、字幕の時刻は analysis から描く。解析を更新したら新しい brief を出して構成を再確認する。標準 MV の完了確認は工程の接続を検査するもので、全カットの拍同期を自動採点するものではない。

実行可能な全工程の例は [examples/workflow](../examples/workflow/README.md)。合成音源・架空歌詞から始め、推定／確認済みの途中状態も保存する。

## 3. 解析から dance へ渡す

例えば元曲 60〜90 秒を編集する場合、解析と描画の双方を切り出した音源の 0 秒へ揃える。

```sh
uv run mv init projects/dance-a/analysis --audio song.wav --lyrics lyrics.txt --start 60 --duration 30
uv run mv analyze projects/dance-a/analysis
uv run mv import-alignment projects/dance-a/analysis alignment.json
uv run mv apply-edits projects/dance-a/analysis reviewed-timings.json
```

`projects/dance-a/spec.json` に、次のように解析結果と同じ音源を接続する（spec の一部）。

```json
{
  "duration_s": 30.0,
  "audio": {"path": "analysis/work/audio/clip.wav", "offset_s": 0.0},
  "beats": {"path": "analysis/analysis.json"}
}
```

この `beats.path` は解析の `beats_s` を読む。音源は既に切り出しているので、元曲の開始秒 60 を再び足さない。ボーカルを分離した場合も、その遅延を補正して同じ原点へ戻す。

演出担当は確認した `analysis.lyrics[].start_s/end_s` を、dance の `lyrics.lines[].start/end` へ渡す。字幕の画面位置は `lyrics.layers.band.box` のように層の名前ごとに指定する。どのフレーズにどのクリップを置くか決め、必要なカット・カメラアクセントに `{ "beat": 8 }` のような拍参照を使う（0 始まり）。歌詞時刻を機械的に最寄りの拍へ動かさない。詳細は [dance.md](dance.md)。

```sh
uv run mv dance plan projects/dance-a/spec.json
uv run mv dance stills projects/dance-a/spec.json --times 1 10 20 --guides
uv run mv dance render projects/dance-a/spec.json
```

描画結果の run を `gate.json` に指定する。以下のパスは `projects/dance-a/gate.json` 基準で、`RUN_ID` は描画結果の ID に置き換える。

```json
{
  "timeline": "dance_runs/RUN_ID/timeline.json",
  "video": "dance_runs/RUN_ID/dance.mp4",
  "beats": "analysis/analysis.json",
  "measured_lines": "timing/lines_measured.json",
  "confirmed": "timing/confirmed.json",
  "lyric_layers": ["band"],
  "faces": "auto",
  "spec": "spec.json"
}
```

`measured_lines` は `mv gate lines` の出力、`confirmed` は試聴で確かめた時刻。時刻の元になる推定値とボーカルが必要で、形式は [gate.md](gate.md) を参照。`estimate` / `not_found` を実測へ書き換えて検査を通さない。`faces: auto` は顔領域の推定として扱う。

```sh
uv run mv gate check projects/dance-a/gate.json
uv run mv workflow check projects/dance-a/workflow.json --run projects/dance-a/dance_runs/RUN_ID --gate-config projects/dance-a/gate.json --out projects/dance-a/work/workflow-check
```

歌詞なしの計画では歌詞検査用の入力を外せる。必要な検査が `skip` や未解決のままなら、その事実が工程検査にも残る。

## 4. 完了・不足・意図的な省略を分ける

```sh
uv run mv workflow check projects/song-a/workflow.json --out projects/song-a/work/workflow-check
```

標準 MV は現在の run を使い、dance は `--run`、fx は上のevidenceで対象のrunを選ぶ。過去の成功記録があっても、現在の入力と対応しなければ完了にしない。`--out DIR` を指定すると `workflow_report.json` と `workflow_report.md` を保存する。

| 結果 | 意味 | 終了コード |
| --- | --- | --- |
| `complete` | 必要工程の証拠が揃った | 0 |
| `complete_with_omissions` | 意図的な省略を理由付きで残し、その他の必要工程が揃った | 0 |
| `incomplete` | 必要工程が未実施、未確認、または材料不足 | 1 |
| `failed` | 入力の不整合や検査失敗がある | 1 |

### 見ていない検査を見落とさない

必要な工程がそろっても、gate の一部の検査が、入力が無いために飛ばされていることがある。`complete` は「必要な工程の証拠がそろった」だけで、すべての検査をしたという意味ではない。

- `--brief` と報告の要約は、`complete` のときも「見ていない検査 N 件」と名前を出す。
- 結果の JSON では `unperformed`（`none`・`some`・`unknown`）と `unperformed_checks` を読む。`overall` の値は前と同じ。
- ダンス・FX・連結の検査で gate の結果が得られたときは、`verification` の `gate_status` に gate の `overall` をそのまま残す。未検査だけが残った場合、工程の `status` は `pass` でも `gate_status` は `pass_with_skips` になる。
- 残っていたら失敗にしたいときは `workflow check … --strict`。工程がそろっていても終了コードは 1 になる。既定は 0 のまま。

例えば拍に合わせない演出を意図して選んだ場合は、工程 ID と理由を明示する。

```sh
uv run mv workflow omit projects/song-a/workflow.json beats --reason "この作品は自由拍で編集する"
uv run mv workflow check projects/song-a/workflow.json
uv run mv workflow restore projects/song-a/workflow.json beats
```

省略できるのは、未完了の `beats` と `lyrics` の工程。[記録の並びで確かめる用途](#記録の並びで確かめる用途)では、意図した無音の `audio` も省ける。省略理由は計画と結果に残り、検査の成功へ変換されない。既に観測した失敗も省略理由だけでは合格にならない。`restore` はその工程を再び完了条件に戻す。`accepted` は常に別の判断で、工程検査から自動で true にしない。

### 外部の描画経路の扱いと過去の不足

2026-11-12、自前の描画・外部の歌詞連番・手書きffmpegで完成した制作を、`lyric-mv` で確認すると7工程すべてpendingだった。`lyric-mv` は引き続きRemotionのプロジェクトを検査する。過去の不足と [外部描画の事例](external-renderer.md#事例2026-11-11) は、その範囲の記録として残す。

2026-12-07の改善で、fx timeline・overlay・deliverの記録を持つ制作は上の `fx-timeline` へ載せられる。任意の外部レンダラーの成功宣言を取り込む仕組みではない。記録が無い制作を `workflow omit` で実施済みに変えてはいけない。

静止画から作る歌詞付きShortsも、全尺・原寸・外部PNGのplain alpha合成など、上の条件を満たす経路は工程確認の対象にする。2026-12-01の一律除外はその範囲で解除する。未対応の合成や記録の無い旧経路は、未完了/不整合と、外で確かめた内容を分けて報告する。

## 5. 検品（mv inspect）の記録をつなぐ

`mv inspect`（`docs/inspect.md`）は独立した検品のコマンドで、既定の工程には入らない（前からの計画と結果はそのまま）。検品をしたかを制作の記録に残すときは、計画で検品の行を足すか、確認のときに検品の報告を渡す。

```sh
uv run mv workflow plan projects/dance-a/spec.json --purpose dance-edit --inspection required   # 検品を必須にする（optional なら記録だけ）
uv run mv inspect check projects/dance-a/inspect.json                                            # → inspect_report/inspect_report.json
uv run mv workflow check projects/dance-a/workflow.json --run … --gate-config … --inspect-report projects/dance-a/inspect_report/inspect_report.json
```

- **検品の行**（`inspection`）は、計画の `inspection` が `optional` か `required` のとき、または `--inspect-report` を渡したとき（`optional` として）だけ出る。必須にするかは制作ごとに決める（`required` なら、合う検品の記録が無いと `incomplete`）。
- **読めない記録**は検品の工程を `fail` にする。たとえば結果が不明なもの、`clean` と書かれていても要確認の出来事や未実施の検査が残るもの、動画のハッシュが壊れているもの。表示された欄を確認し、必要に応じて `mv inspect check` をやり直す。検品の結果が `review` でも、正しい記録で対象が一致すれば検品を実施したと扱う。
- **照合**: 渡した報告（`inspect-report/0.1`。何度でも渡せる）が、今の何を見たものかを sha256 で確かめる。
  - 最終動画（標準 MV の `runs/<run_id>/video.mp4`、dance の run の `dance.mp4`）を見た報告 → `final_video`
  - dance で、今の spec の素材を見た報告（報告の `run.inputs` の spec の sha256 が今の spec と同じで、見た動画がどれも今の素材の sha256 に入る）→ `spec_sources`。spec の JSON は素材をパスで指すだけなので、同じパスで差し替えた素材は spec の sha256 では見分けられず、見た動画の sha256 も照らす
  - 見た動画がどれも今の素材の sha256 に入る報告 → `assets`
  - どれにも合わない報告は、古いか別の動画の検品として `stale`（`pending`）。
- **状態**（`inspection_state`）: `not_run`（未実施）・`review`（検品済み・要確認の出来事あり）・`clean_with_skips`（見つけた所は無いが、見ていない検査あり）・`clean`・`stale`。要約に、検品の run_id と時刻、要確認の数（演出の時刻と重ならない数）、見ていない検査の数、VLM に見せなかった出来事の数を書く（`inspections` に報告ごとの値）。
- **採否と混ぜない**: 検品済みは「検品をした記録がある」だけで、異常かどうか・作品の採否は人が決める（`accepted` は常に false のまま）。形の違う報告を渡したときは `fail`。

## 実素材確認（2026-11-27）

- **`workflow.dance_edit`（実素材通し確認）**: 歌詞・拍・実音源・緑背景人物動画を備えた実プロジェクトの凍結コピー（4 秒・原寸版と部分描画版）に対し、`mv workflow plan --purpose dance-edit --lyrics` → `mv dance plan` → `mv dance render` → `mv gate check` → `mv workflow check --run ... --gate-config ...` を実行した。部分描画（`--start` / `--duration` / `--scale`）では `workflow check` が `render` を `fail`（部分描画では完了不可）として正しく拒否し、全尺原寸版では 7 工程中 6 工程（`inputs`・`beats`・`direction`・`assets`・`render`・`verification`）が `pass`・`failed: []`、未試聴の `lyrics` 工程のみ理由付きで `pending`（`overall: incomplete`）となることを確認した。人の試聴による歌唱時刻確定が残るため、この時点では `workflow.dance_edit` を実験的とした。2026-12-22 に[試聴で記録した語頭を使う別編集](production-checks.md#ダンス編集)で7工程の完了を確認した。
