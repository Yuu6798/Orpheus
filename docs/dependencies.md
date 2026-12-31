# 依存関係の記録

Python は `uv.lock`、Node は `pnpm-lock.yaml` に解決済みの依存を固定しています。
下の表は今の固定版です（`tests/test_dependency_docs.py` が lock と照合します）。日付のある節は、その時点の記録です。

| 項目 | 採用版 / 環境 |
| --- | --- |
| Python | 3.11〜3.13（CI は 3 つの版すべてで全テスト） |
| Node.js | 22 以上（CI は 22） |
| uv | 0.13.5（`pyproject.toml` の `required-version = ">=0.13.5"` で強制） |
| pnpm | 11.19.0 |
| Remotion関連 | 4.0.549（全パッケージ同版） |
| React / React DOM | 19.2.0 |
| TypeScript | 5.9.3 |
| librosa | 0.11.0 |
| numba / llvmlite | 0.63.1 / 0.46.0（Windows実行確認済みの組合せ） |
| imageio-ffmpeg | 0.8.2。同梱の ffmpeg は 0.7.0 が 7.1、0.8.1 が 9.0.2（Windows はどちらも gyan.dev の essentials 版で libx264 入り）。下の 2026-11-16 の節を参照 |
| Pillow | 13.0.0 |
| opencv-python-headless（fx extra） | 5.1.0.95（Apache-2.0。fx と dance が使う。Windows の OpenCV は色のタグを見ずに BT.601 で読むことがあるので、dance は bt709 の動画を ffmpeg で読む。`docs/dance.md` の制限を参照） |
| pytest（dev） | 9.2.0 |
| Ruff / ty（dev） | 0.17.7 / 1.4.0 |
| pip-audit（audit group） | 2.10.1 |
| JSON Schema | Draft 2020-12 / jsonschema 4.26.0 |

## 2026-12-22 依存監査の期限付き例外

Pillow 13.0.0 の [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) は未修正です。
対象は ImageMath の整数除算と剰余です。本体と付属ツールで対象 API の参照が見つからなかったため、
**2027-01-05 00:00 UTC 未満**に限ってこの版のこの1件だけを警告として記録します。

- 本体、Terpsichore、Daedalus の各 lock で `pip-audit --strict` を実行し、JSON と警告を CI ログに残します。
  結果の欠落、別の指摘、修正版の記載、照会エラー、期限到達のどれかで CI は失敗します。
- `.github/check-dependency-audit.py` は Git 管理下の Python、ノートブック、シェルスクリプトで
  `ImageMath` と `_imagingmath` の参照を検査します。検査自身とそのテストだけを除きます。
  文字列検索のため動的な呼び出しや外部拡張の動作までは保証しません。
- 2026-12-23 に、PyPI の最新版を CI が直接読む検査をやめました。`pip-audit` 自身が PyPI の同じ情報を読み、撤回された勧告を除き、
  修正版の番号も返すので、判定に要るものは結果に揃います。古い結果を使わないために、実行ごとに新しい空のキャッシュを渡します。
  Pillow の新しい版が出ただけ（この勧告が直っていない）では CI は止まりません。

### Pillow の例外の期限

**2026-12-23 の状態**：最新は 13.0.0 のまま、勧告に修正版は無く、撤回もされていません。調べた 11.3.0〜13.0.0 はどれもこの勧告の対象で、
古い版は別の指摘も多いので、下げても解決しません。

気付く仕組みは 3 つです。毎週月曜の定期実行と PR ごとの監査、期限の 14 日前から CI に出る警告（残り日数つき）、修正版が勧告に載った時点の
CI の失敗です。Dependabot の更新 PR も届きます。

**修正版が出たとき**（期限の前でも後でも）:

1. 本体、`tools/model3d`、`tools/terpsichore`、`tools/daedalus` の各 `pyproject.toml` で `Pillow==` を同じ版にします。揃いはテストが見ます。
2. `uv lock`、`uv lock --project tools/terpsichore`、`uv lock --project tools/daedalus` で 3 つの lock を更新します。
   公開から 7 日未満なら、各 lock を管理する `[tool.uv]` に一時的に `exclude-newer-package = { pillow = false }` を足します（下の節）。
3. 変更を同期した環境で全テストと描画の smoke を通します。Pillow は文字と画像の書き出しに使うので、出力の比較
   （`tests/test_output_golden.py`・`tools/check_golden.py`）に差が出たら、差の理由を PR に書きます。
4. 3 つの lock で監査の指摘が 0 件になったら、`.github/check-dependency-audit.py` と専用テストを消し、CI を素の `pip-audit` に戻します。

**修正版が無いまま期限が来たとき**：監査のジョブは失敗し続けます。自動では延びません。担当者は次を確かめ直してから、所有者に選んでもらいます。

- 確かめること：勧告の今の説明・深刻度・攻撃の条件、上流の修正の予定、`ImageMath` を参照していないこと（依存しているほかのパッケージの中も）。
- 選べること：(a) 根拠と新しい期限を PR に書いて所有者が認め、`EXPIRES` を最長 14 日だけ先へ動かす。(b) 監査の失敗を残したまま、ほかの検査が
  通った変更だけを取り込む。(c) 上流の修正コミットから作った版に一時的に替える（配布元の信頼とビルドの手間が増える）。
- CI を通すためだけに期限・対象の版・検査を変えません。

## 新しい版を待つ日数（`exclude-newer`）

本体、Terpsichore、Daedalus の `[tool.uv]` に `exclude-newer = "7 days"` を置いています。`uv lock` で依存を更新するとき、公開から 7 日未満の版を
（直接依存も推移依存も）選びません。乗っ取られた版は数日で見つかって取り下げられることが多いためです。lock に入っている版と、
`uv sync --locked` の動きは変わりません。2026-12-23 に本体と Terpsichore の既存の lock で確認した際、増えたのは `[options]` の記録だけです。

急ぐ修正だけは、そのパッケージに限って `exclude-newer-package = { パッケージ名 = false }` を足し、7 日たったら消します。
Dependabot も通常の更新は 7 日待ちます（`cooldown`）。セキュリティ更新は待たずに PR を作りますが、上の設定で lock の更新が止まることがあるので、
そのときはこの例外を使います。

## Node の監査の範囲

`pnpm audit --audit-level=high` は開発用の依存も含みます（2026-12-23 に広げた）。同日の結果は High 以上が 0 件、Moderate が 2 件（どちらも
Remotion が使う semver の GHSA-rfgr-cjwv-66j6）でした。Remotion は保守凍結の経路なので、Moderate はログに出すだけにしています。

2026-12-31 の監査で High 以上の指摘があったため、`js-yaml` を 4.3.3 に更新し、`@remotion/renderer@4.0.549` が
8.23.0 に固定している `ws` だけを `pnpm-workspace.yaml` で 8.23.4 に差し替えました。renderer の更新時にはこの指定を見直します。
更新後は High 以上が 0 件、Moderate が 3 件（semver が 2 件、postcss-selector-parser が 1 件）です。

## 2026-12-13 更新（Python 配布物のビルド）

本体と model3d のビルドには同じ Hatchling 1.33.0 を使います。
依存の版を変えるときは、両方の `pyproject.toml` の `[build-system]` と
共有する直接依存がそろっているかをテストします。Git のソースアーカイブでは
`.claude/` を除外します。wheel とソース配布物は引き続きパッケージ別の対象一覧から作ります。

## 2026-12-10 更新（Linux CI の出力比較）

同じ Linux x86_64 でも CPU によって描画やカメラ計画のハッシュが変わります。Python 3.11 / 3.13 の CI は各ランナーで、固定コミット `475899a` を専用の仮想環境とその `uv.lock` で実行して比較基準を作ります。PR のテストはその値と出力を完全一致で照合します。[ランナー間で差が出た実行](https://github.com/Yuu6798/Orpheus/actions/runs/48560498836)

この固定コミットを変更前の `474c0e7` と同一ランナーで照合した際、fx と fx timeline の JSON 6 件は元のバイト列の `fx-shot/0.4` を `fx-shot/0.6` に置き換えた値と一致しました。描画フレームと書き出し引数、dance 0.1 の全 144 フレーム、model3d のカメラ計画とレシピの記録は両コミットで一致しました。意図して出力を変える場合は、このように差を確かめて固定コミットを更新します。[両コミットの計測ログ](https://github.com/Yuu6798/Orpheus/actions/runs/48559256342)

## 2026-12-10 更新（Node の依存監査）

Remotion 一式を 4.0.532 から 4.0.549 に更新し、上流が指定する zod 4.6.7 と ws 8.23.0 を採用しました。
cross-spawn は 7.1.2、terser は 5.51.4 に更新しました。いずれも既存の依存範囲内です。
更新後のロックファイルで `pnpm audit` の指摘は6件から0件になりました。
CI の Node ジョブは、本番依存に High 以上の指摘があれば失敗するようにしました（今の範囲は「Node の監査の範囲」）。

## 2026-10-24 更新（安全網）

- **uv 0.13.5 以上**：0.13.4 未満はemSign ECC Root CA - G3を含むCA bundleを同梱します（GHSA-hq85-5cpj-mr62）。古いuvで `uv lock` / `uv sync` を回さないよう、`[tool.uv] required-version` で拒否します。`uv.lock` は0.13.5で再生成し、`revision = 5` のままです。更新は `uv self update` か `pip install -U "uv>=0.13.5"`。
- **Pillow 12.1.1 → 13.0.0**：12.1.1には `pip-audit` が報告する既知の脆弱性が複数あり、修正版は13.0.0です。更新後は `pip-audit` の指摘がゼロです。
- **pytest 9.0.2 → 9.0.3**（dev）。
- **pip-audit 2.10.1**：`[dependency-groups] audit` に置き、`uv.lock` で固定します。実行例：
  `uv sync --locked --only-group audit --no-install-project` →
  `uv export --frozen --all-extras --all-groups --no-emit-project --no-hashes -o req.txt` →
  `uv run --no-sync pip-audit --strict --no-deps --disable-pip -r req.txt`
- **fast-uri 3.1.8 → 3.1.9**（`pnpm update fast-uri --depth Infinity --lockfile-only`）：Remotion bundlerの推移依存で、`pnpm audit --prod` の5件（high 1・moderate 2・low 2）のうち、fast-uriの4件（moderate 2・low 2。修正版は3.1.9以上）が解消します。`package.json` とRemotionの版は変えていません。
- **zod**：この時点では Remotion が 4.5.4 に固定していたため更新を保留し、CI は `pnpm audit` の指摘を警告として記録していました。2026-12-10 の Remotion 更新で解消しました。

## 2026-10-24 更新（fx）

- **opencv-python-headless 4.14.0.94**（`fx` extra・Apache-2.0）：実験的な演出エンジン `mv fx …` だけが使い、既存コマンドは入れなくても動きます。公開2026-07-28、cp37-abi3 の wheel、NumPy 2.3.5・Python 3.11〜3.13 で pytest 通過。導入は `uv sync --locked --extra fx`。（この後の更新は表の版を参照）
- **fx は ffmpeg だけを使い、ffprobe に依存しません**：構造検査（technical_pass）は `ffmpeg -i` と `ffmpeg -progress` で行います。MV の ffmpeg は `ORPHEUS_FFMPEG` の明示指定、実行可能な imageio-ffmpeg 同梱版、PATH の順です（PATH に ffprobe が無い環境でも動きます）。
- CI の python job は `--extra fx` で同期し、pytest の後に合成素材（320x180・2秒）で `mv fx demo → mv fx render` の technical_pass を確認します。

## 2026-12-22 更新（FFmpeg の選び方を 3 パッケージで共通にし、ffprobe を外す）

| 順 | 選ぶもの | 使えないとき |
|---|---|---|
| 0 | model3d だけ：パラメーター `ffmpeg` → `--tool ffmpeg=PATH` | 止まる |
| 1 | `ORPHEUS_FFMPEG`（パス、または PATH の版を指す `system`） | 止まる（別の版に変えない） |
| 2 | imageio-ffmpeg の wheel の実体 | 3 へ |
| 3 | PATH の `ffmpeg` | 止まり、それぞれの理由を出す |

- mv・model3d・terpsichore は別々に入れるパッケージなので、コードは共有せず、同じ規則を `src/mv_pipeline/ffmpeg_runtime.py` と、同じ中身の 2 つの `ffmpeg_tool.py`（model3d・terpsichore）に置きます。`tests/test_ffmpeg_three_packages.py` が、同じ状況で同じ版を選ぶことを確かめます。
- **変わる点**：model3d と terpsichore は、以前は `IMAGEIO_FFMPEG_EXE` に従いました。今は見ません。別の版を使うなら `ORPHEUS_FFMPEG` を指定します。
- `mv verify` などの構造検査は FFmpeg だけで行い、ffprobe も Node も起動しません。コマ数・開始・長さは、復号せずに読んだ全パケットの時刻から求めます。H.264 + AAC の合成動画 2 本（30 fps・30000/1001 fps）では、比べた全部の欄が ffprobe 7.1 と同じでした（MP3 は先頭の無音の扱いで開始時刻の符号が違います）。ffprobe の結果で比べたいときだけ `ORPHEUS_FFPROBE` に実体を指定します。PATH の ffprobe は自動では使いません。
- Remotion の描画（`mv render`・`mv layer render`）は、これまでどおり Remotion 同梱の FFmpeg を自分で使います。

## 2026-12-07 更新（MV の FFmpeg 選択）

`ORPHEUS_FFMPEG=/path/to/ffmpeg` はその実体、`ORPHEUS_FFMPEG=system` は PATH の版を指定します。明示した実体が無い・実行できない場合は止まり、別の版には変えません。未指定なら imageio-ffmpeg の wheel 内の実体を直接調べ、3 秒以内の `-version` が成功した版を使います。同梱版が無い・実行できない場合だけ PATH に進み、理由を診断用に残します。`IMAGEIO_FFMPEG_EXE` はこの選択には使いません。

`uv.lock` はパッケージと各 wheel を固定しますが、同梱バイナリは OS・CPU により異なります。0.8.1 では macOS arm64 は 9.0、Windows arm64 は 9.0.1、Linux x86_64 は 9.0.2 です。異なるプラットフォームで同じ版・バイト列になる保証ではありません。過去の描画を再現するときは run に記録された実体を明示し、入力・コード・依存も合わせます。版が変わると描画のキャッシュ鍵も変わります。

2026-12-22 からは model3d と terpsichore も同じ順に揃えました（下の節）。Blender の版は固定しません。署名による実行制限の回避は行わず、Windows SAC での同梱版の実行は未確認です。

必須の依存監査で検出された `filelock 4.2.4` を、監査用の間接依存として 4.3.3 に更新しました。実行時の直接依存と imageio-ffmpeg の固定版は変更していません。

## 2026-11-03 更新（model3d）

- **orpheus-model3d 0.1.0**（`model3d` extra・`tools/model3d` のパス依存・editable）: 自作の 3D モデリングツール（`docs/model3d.md`）。依存は numpy 2.3.5・jsonschema 4.26.0・Pillow 13.0.0（いずれもルートと同じ版。Pillow は設定画の PNG の読み書き）だけで、新しい第三者の依存は増えない。
- 設定画から初期モデルを作る生成器（TripoSR 固定 commit `107cefdc…`、MIT。重み `stabilityai/TripoSR` revision `5b521936…`、sha256 `429e2c6b…`、約 1.68 GB。torchmcubes `a9ac95aa…`、MPL-2.0。torch 2.5.1+cpu）は**別の仮想環境**に入れ、`uv.lock` には入れない（`tools/model3d/backends/README.md`）。Hunyuan3D-2mv は Tencent の community license で任意の追加の生成器（未接続）。導入は `uv sync --locked --extra model3d`。uv の workspace member にはしていない（member にすると `uv sync --extra analysis …` が member にも同じ extra を求めて止まる。uv 0.13.5 で実測）。
- CI の python job は `--extra fx --extra model3d` で同期し、pytest の後に合成素材で `model3d demo → run` の status を確認する。pip-audit の export は `--no-emit-local` でこのパス依存を除く（PyPI に無いため。依存の numpy・jsonschema は残る）。
- Blender（r6 の再現では 4.5.15）・生成器・リギングの本体は導入しない。別プロセスとして argv で呼ぶ接続口だけで、この環境では未検証。

## 2026-10-30 更新（Windows のスマート アプリ コントロール）

Windows 11 のスマート アプリ コントロール（SAC）が「オン」の PC では、uv が入れる Python（python-build-standalone）に署名が無いため、`python313.dll` の読み込みが止められて Python 自体が起動しません（終了コード `-1058471934` = `0xC0E90002`、CodeIntegrity のイベント 3077・3033）。SAC は「評価中」の間は何も止めず、その後自動でオンになることがあります（Microsoft の説明）。実測した PC でも、以前は動いていた同じ Python が、ある日から止められていました。SAC は一度切ると Windows の版によっては再インストールしないと戻せないため、切らずに次の手順で対処します。手順と結果は 2026-10-30 に、SAC がオンの Windows 11 で実測したものです。

1. **状態を見ます**（読み取りだけ）
   - SAC の状態：`(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy').VerifiedAndReputablePolicyState`（0 = オフ、1 = オン、2 = 評価中）
   - 止められたファイル：`Get-WinEvent -LogName 'Microsoft-Windows-CodeIntegrity/Operational' -MaxEvents 3000 | Where-Object Id -in 3033,3077`。このログは上書き式で（実測した PC では 1MB）、古い記録は残りません。
2. **署名つき Python を置きます**（インストール不要。リポジトリの外で、AppData の外）
   - python.org の NuGet パッケージ（例：`https://api.nuget.org/v3-flatcontainer/python/3.13.17/python.3.13.17.nupkg`。3.13.17 の SHA256 は `DCE409744B088F94C6E37BA41F8100C384C27E029E843237364C602D30D475E5`）を取得し、拡張子を `.zip` にして `%USERPROFILE%\.local\share\orpheus-python\3.13.17` に展開します。
   - `Get-AuthenticodeSignature` で `tools\python.exe` と `tools\python313.dll` が `Valid`・`CN=Python Software Foundation` であることを確かめます。
   - **AppData の下には置きません**：Claude デスクトップアプリのようにパッケージ化されたアプリ（MSIX）の中から AppData に書いたファイルは、アプリ専用の場所（`%LOCALAPPDATA%\Packages\<アプリ>\LocalCache`）へ振り替えられます（実測）。振り替えられたファイルは他のアプリからは見えないため（Microsoft の説明）、そこに置いた Python で作った .venv は、そのアプリの外のターミナルでは基の Python を見失います。
3. **.venv をこの Python で作ります**
   - 同じ PowerShell で `$env:UV_PYTHON_DOWNLOADS = "never"` にしてから、`uv sync --locked --extra analysis --extra fx --python "$env:USERPROFILE\.local\share\orpheus-python\3.13.17\tools\python.exe"` を実行します。既存の .venv が別の Python で作られていれば、uv が消して作り直します。その .venv の python が実行中（別のターミナルやサーバーなど）だと消せずに失敗するので、先に止めます。
   - 確認：`.venv\Scripts\python.exe -c "import sys; print(sys.base_prefix)"` が上の `tools` を指し、`.venv\Scripts\python.exe` の署名が `Valid` であること。
4. **以後は通常どおりです**：署名つき Python の .venv ができれば、`--python` を付けない `uv sync --locked …` でも .venv はそのまま保たれ、`uv run pytest`・`uv run mv …`・`.venv\Scripts\mv.exe`（mv.exe 自体は署名なし）も動きます。
   - .venv を新しく作るとき（.venv を消した・新しく clone した・Python の版を変えた）は、手順 3 のとおり `UV_PYTHON_DOWNLOADS=never` と `--python` を付けます。付けないと、uv が自分で入れた署名なしの Python を選び、また起動しなくなるおそれがあります（未検証）。

- **通ったもの**：署名なしの拡張モジュール（numpy・OpenCV・Pillow・rpds・scipy・soundfile・soxr・scikit-learn・llvmlite・numba・librosa）の import、librosa のリサンプリング（44.1kHz の音声を 22050Hz で読む）、`uv run pytest`（375 passed・1 skipped）、`mv fx render`（1920x1080 の 4 版とグリッドが technical_pass）。uv.exe・Git for Windows・GitHub CLI は署名つきで、そのまま動きました。
- **一度だけ止められた例**：soxr の拡張モジュール（`soxr_ext.pyd`）が 1 回だけ止められ（イベント 3077）、その後の実行では通りました。原因は確かめていません。import が `DLL load failed` と「アプリケーション制御ポリシーによってこのファイルがブロックされました」で失敗したら、手順 1 のログでファイル名を控え、もう一度実行して再現するかを確かめます。
- **未確認**：Node.js・pnpm（Remotion の経路）の SAC 下での動作。

## 2026-11-16 更新（imageio-ffmpeg 0.8.1 の確かめ）

- Dependabot の #125（imageio-ffmpeg 0.7.0 → 0.8.1）で、同梱の ffmpeg が 7.1 から 9.0.2 になる。
  PATH に ffmpeg が無い PC では、fx・dance・deliver・model3d の書き出しと検査がこれを使う。
- どちらの ffmpeg.exe も署名なし。確かめた PC は SAC がオフ（状態 0）だったので、SAC がオンの PC で 9.0.2 が止められないかは
  確かめていない。止められたら、上の手順 1 のログで確かめる。
- ffmpeg 9.0.2 は、mp4 の edit list の長さのミリ秒に満たない分を落として書くことがある。そのままだと `mv deliver join` で
  つなぎ目ごとに後の区間が 1 ms 未満ずつ前にずれたので、join は区間の正確な長さを concat の一覧に添えるようにした（`docs/deliver.md`）。
  7.1 で書いた区間では、添えても結果は同じバイト列。
- 9.0.2 で確かめたこと（Windows。実測）：pytest 全体で落ちたのは、このずれを見つけた 1 件（`mv deliver review-copy` の 2 パスの
  ビットレートの式）だけだった。fx・fx timeline・dance の smoke（CI と同じ合成素材）と `mv demo → render → verify` は
  technical_pass（記録の ffmpeg は 9.0.2）。
- dance の 0.1 のデモの全コマ照合（`tests/test_dance_compat.py`）は、9.0.2 で素材の mp4 のバイト列が変わったため、飛ばされていた
  （全 144 コマは記録と同じだった）。素材のハッシュが違っても全フレームが記録と同じなら通すようにした。

描画は CPU の経路です。
既存HTDemucs/Qwenの実行経路は未設定です。大型モデルを自動導入せず、別環境のCLIを接続できます。

## 利用条件

導入したRemotion 4.0.549の `node_modules/remotion/LICENSE.md` を確認しました。

この版は個人、従業員3名以下の営利組織、非営利組織、商用利用前の評価などにFree Licenseの区分があります。
適用外の組織はCompany Licenseの対象です。価格や資格の判断は公式条件を確認してください（2026-12-10 に同ファイルを読み直して確認。Remotion 5.0 でライセンスが少し変わる旨の注記があり、`mv layer render` もこの条件の下で使う）。
Editor Starterの購入・導入はしていません。

- [導入版のRemotionライセンス](https://github.com/remotion-dev/remotion/blob/v4.0.549/LICENSE.md)
- [公式ライセンス](https://www.remotion.dev/license)
- [公式描画API](https://www.remotion.dev/docs/renderer/render-media)
- [公式字幕データ](https://www.remotion.dev/docs/captions/)

FFmpegの版は各analysisのprovenanceへ記録します。Qwen/Demucsの版とモデルは利用する別環境の実値を設定し、モデルの利用条件も別途確認してください。
画像API・有料クラウド・有料テンプレートの契約や課金はこの実装では行いません。
