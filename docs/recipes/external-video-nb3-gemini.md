# 外部画像（NB3）と外部動画生成で長尺 MV を組む（レシピ）

外部の画像生成エンジン（Gemini Nano Banana 3 など、`mv handoff run` 経由）でキーフレーム原画を揃え、外部の I2V（Image-to-Video）動画生成モデル（Gemini Omni 1.2 Flash など）でアクション・中景〜寄りカットを動かし、Orpheus の `mv sheet`・`mv gate`・`mv inspect` で検品しながら長尺 MV を組み上げる手順と実戦知見。

- **成熟度**: `mv gate flashes` の[全画面の明滅の計数](../production-checks.md#全画面の明滅の計数)と `mv gate tail` は記載範囲で実制作検証済み。`mv handoff request` / `run` と `mv inspect check` は実験的（[成熟度一覧](../maturity.md)）。Orpheus 本体はネットワークを呼ばず、外部送信は明示したアダプタ＋`--allow-send` のみに限定する。
- **採点しない**: 機械検品は異常候補・明滅回数・余韻秒数を出すだけで、絵柄の一貫性・表情・演出の採否は必ず人が確認する。素材・動画・API 鍵・料金情報は Git に入れない。

## 1. 動く画と静止画（2.5D）の境界を先に分ける

全カットを一律に動画生成へ渡すと、人物が小さく映る引きの固定カットで衣装や顔が崩れやすい（長尺 80 カットの実制作で、遠景の引き固定 4 群で衣装・シルエット崩れが発生し、正規の高解像度静止画＋2.5D へ切り替えて解消した）。

| カット種別 | 推奨する作り方 | 理由 |
|---|---|---|
| 引きの固定カット（人物が画面内で小さい画） | 高解像度の基準静止画 ＋ 緩やかな 2.5D（ズーム／パン／光・粒子エフェクト） | I2V で小さい人物を動かすと顔・角・装飾・衣装が溶けやすい |
| 中景〜寄りのアクション・斬撃・手元・表情変化 | NB3 で 2K キーフレーム原画を生成 → 目視検品 → I2V で 4〜6 秒動画化 | 人物が大きく写る構図では I2V でも衣装・顔の維持率が高い |
| 静物・短い足元カット（2 秒未満）・目元分割 | 2K 静止画 ＋ 2.5D パン／ズーム | 解剖学的破綻や不自然な動きを避けつつテンポを保てる |

## 2. 二段目視ゲート（NB3 2K 原画 → 外部動画生成）

不良原画をそのまま動画生成へ渡すと、動画側で破綻が増幅して手戻りが大きくなる。必ず **原画の目視合格 → 動画生成 → 8 コマ目視合格** の二段ゲートを通す。

### 段 1: NB3 キーフレーム生成（`mv handoff run`）

`docs/recipes/external-image-layers.md` と同じ `adapter_gemini.json`（`scripts/image_gemini.py`・`sends_data: true`）を使う。

```json
{
  "schema_version": "image-job/0.1",
  "kind": "generate",
  "inputs": [
    {"role": "reference", "path": "ref_character_a.png"},
    {"role": "reference", "path": "ref_scene_base.png"}
  ],
  "prompt": "Match the exact painterly style, lighting, and character design of the attached references. ...",
  "settings": {"aspect_ratio": "16:9", "image_size": "2K", "thinking_level": "high"}
}
```

```sh
uv run mv handoff request job_cut.json --out projects/work/pkt_cut
uv run mv handoff run job_cut.json --adapter projects/work/adapter_gemini.json --out projects/work/pkt_cut --allow-send
```

- **多参照（2〜5 枚）**: キャラ設定画・舞台基準画・隣接カット画をまとめて参照に渡すと画風と衣装のブレが減る。
- **プロンプトの固定項目**:
  - 画風固定（フラットな 2D アニメ調や太い黒輪郭へ崩さない旨を明記）。
  - 武器・持ち手固定（右手一本・左手を空ける・納刀／抜刀の状態を明示）。
  - 歌詞帯の余白（上帯に歌詞を置くカットでは上 25〜30% を暗い空や背景で空ける）。
  - 禁止要素（文字・UI・意図しない光源色・複数人物間での発光色のにじみ）。
- **再生成時の保全**: `mv handoff run --force` は前回の `outputs/` と `result.json` を自動で `history/run_NNN/` へ退避する（seed 指定不可のため、前の案を失わない）。

### 段 2: 外部動画生成（I2V）と生成直後の検品

動画の依頼も、[`video-job` の束](../handoff.md#4-動画の依頼の束video-job)か `scripts/video_gemini_omni.py` の一覧で、画像と同じように記録を残して投入できる。
変えた依頼だけを作り直す動作と再開は [外部動画アダプタ](../video-gemini-omni.md)、累計の上限は [外部 API の予算・台帳](../external-api.md)。

- **入力画像の最適化**: 2K PNG をそのまま送らず、1080p（1920×1080）高品質 JPEG（例: q=95）へ揃えて送ると通信量とタイムアウトを抑えられる。
- **並列数とレート制御**:
  - 並列ワーカーは 2〜3 に抑え、投入間に数秒（例: 6 秒）の stagger を入れる。
  - **HTTP 402（残高不足）や日次レート上限（RPD 超過）はリトライせず即停止**する（指数バックオフで再送しても回復せず、無駄な待機とリクエスト消費になる）。
- **生成直後の 8 コマ目視（`mv sheet`）**:
  ```sh
  uv run mv sheet projects/work/clips/cut01.mp4 --out projects/work/qa/cut01_qa8.jpg --count 8 --brief
  ```
  全 8 コマで衣装・顔・武器の持ち替え・二刀化・物理破綻（机の上に乗る等）を確認する。
- **終盤破綻の「トリム救済」**:
  - 動画クリップの前半〜中盤は高品質だが終盤（例: 4〜6 秒目）で急に棒立ちポーズへワープしたり余計なエフェクトが出る場合、再生成せず **破綻手前の時刻までをトリム範囲として使う** ことで追加送信ゼロで救える（例: 5 秒動画の `0.55〜3.65 秒` や `2.65〜5.95 秒` のみ採用）。

## 3. レンダリングと Orpheus 機械検品の回し方

1. **純関数・区間分割レンダラにする**:
   - コマ番号 `k`（または時刻 `t`）だけで 1 コマが決まる構造にし、書き出しは [`mv_pipeline.encode.write_video`](../external-renderer.md)（BT.709）＋ `seg_<start>_<end>.mp4` ＋ `mv deliver join` に乗せる。
   - 特定カットの修正時は、該当区間（例: 6 分割のうち 1 区間）だけ再描画し、変更のない区間はビット同一のまま再結合すれば版上げ時間を大幅に短縮できる。
   - 縦パンやカメラ移動に `ease`（終端減速）を掛けると、カット終端の数コマが同一画になって `mv inspect` の `freeze` として検出されることがある。等速パンにするか終端停止の有無を確認する。
2. **書き出しごとの自動ゲートと検品**:
   ```sh
   uv run mv gate flashes projects/work/master.mp4
   uv run mv gate tail projects/work/master.mp4
   uv run mv inspect init projects/work/master.mp4 --out projects/work/inspect --id master_v1 \
       --cuts 2.411,4.383 --reference ref_a.png@char_a
   uv run mv inspect check projects/work/inspect/inspect.json --out projects/work/inspect/report
   ```
   - `mv gate flashes` は落雷・決着一閃などの強い演出を追加した版ごとに必ず回し、画面全体の明滅回数が安全目安内に収まることを確認する。
   - `mv inspect check` は **合成済み完成動画（人物マスク無し）では `shape`・`costume`・`reference`・`continuity.vanish` が `skipped` になる**（[docs/inspect.md](../inspect.md)）。
   - したがって実務上は、**機械検品（`freeze`・前後カットとの輝度段差 `flicker`・意図しない `jump` の捕捉）** と、**全カットの開始・中間・終端を並べた目視監査シート（衣装崩れ・物理破綻・クリップ使い回し・歌詞被りの捕捉）** を必ず併用する。
3. **比較動画の作成**:
   - 前版や確認版との並列比較は `mv sheet before.mp4 --with after.mp4 --out compare.mp4 --labels BEFORE,AFTER` を使う（自前で ffmpeg `hstack` を書き直さない。[docs/sheet.md](../sheet.md)）。

## 実制作での確認記録

- 2026-12-12 に、長尺 MV 1 作品（4:40.17・6,724 コマ・24 fps・80 カット）で `mv handoff run`（`scripts/image_gemini.py`、2K `generate` 38 パケット / 39 実行）＋外部動画生成（1080p 58 クリップ）＋`mv gate flashes`/`tail`＋`mv inspect check`（7 版連続）を通して記録した（[効果の記録](../evaluations.md) の `eval.external_image.nb3_full_mv.2026-12-12`）。
- 詳細仕様: [docs/handoff.md](../handoff.md)・[docs/inspect.md](../inspect.md)・[docs/sheet.md](../sheet.md)・[docs/external-renderer.md](../external-renderer.md)。
