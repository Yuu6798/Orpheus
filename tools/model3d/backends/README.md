# backends — 初期モデルの生成器（別プロセス）

`generate.initial_model` が argv で呼ぶ script。model3d のパッケージには torch もニューラルの重みも入れない。
設定（`docs/adapters.md` と同じ形。`tool`・`version`・`argv`・`outputs.obj`、任意で `license`・`weights`・`kind`）の argv は
**ローカルで実行するプログラム**なので、自分で確かめたものだけを使う。置き換え: `{prepared}`（前処理済み PNG）、`{out_dir}`、
`{resolution}`、`{threshold}`、`{seed}`、`{work}`。

| script | 中身 | 動く場所 |
|---|---|---|
| `standin_initial_model.py` | 生成器の代役。前処理済み PNG の前景の輪郭の箱を頂点色付きの OBJ に書く（生成ではない） | model3d の venv（numpy・Pillow）。デモ・テスト・CI |
| `triposr_initial_model.py` | 固定した公開 TripoSR（MIT）のネットワークと重みで、設定画 1 枚から初期モデルを作る。密度場 → marching cubes → 頂点色は自作の順で呼ぶ。`--verify-original` で元の抽出と座標・向き付き三角形・RGBA を許容差 0 で比べる | **別の仮想環境**（torch CPU・trimesh・torchmcubes MPL-2.0）。CI では動かない |
| `fetch_triposr_weights.py` | 固定 revision の `model.ckpt`（約 1.68 GB）を取得し sha256 を照合する。違えば採用しない | ネットワークのある環境 |
| `triposr_example.json` | 設定の例（パスは置き換える） | — |
| `visual_hull_initial_model.py` | 何枚かの視点の輪郭から升目を削る（学習モデルなし）。`generate.initial_model_views` が `{views}` を渡して呼ぶ | numpy・Pillow のある Python |
| `hunyuan3d_mv_initial_model.py` | 利用者が用意した Hunyuan3D-2mv を呼ぶ口。利用条件への同意の印と重みの sha256 を確かめてから読み込む。**本物では未検証** | **別の仮想環境**（torch・hy3dgen・手元の重み）。取得はしない |
| `multi_view_example.json` | 何枚かの視点の設定の例（`kind: multi_view`） | — |

## TripoSR の環境（2026-11-03 のユーザーの検証と同じ固定）

Linux・Python 3.12・gcc/g++。GPU も有料 API も要らない。重みは別途取得する。

`--source` は固定 commit の **Git checkout のルート**を指定する（`.git` のない展開 ZIP は受け付けない）。
実行前に commit・未コミット変更・未追跡ファイルと checkpoint の sha256 を照合する。確認できなければ依存の import や
モデルのロードに進まず終了コード **2** で止まる。自作したファイルや出力は source の外に置く。

```sh
git clone https://github.com/VAST-AI-Research/TripoSR /path/TripoSR && git -C /path/TripoSR checkout --detach 107cefdc244c39106fa830359024f6a2f1c78871   # --source に渡す clean checkout
python3.12 -m venv /path/triposr_env
/path/triposr_env/bin/python -m pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
/path/triposr_env/bin/python -m pip install numpy==1.26.4 Pillow==10.1.0 trimesh==4.0.5 omegaconf==2.3.0 transformers==4.35.0 huggingface-hub==0.17.3 einops==0.7.0 safetensors==0.8.0
CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=1 /path/triposr_env/bin/python -m pip install --no-build-isolation --no-deps /path/torchmcubes-a9ac95aa329957ba646e7bb057f825f5dfa77f38
python3 tools/model3d/backends/fetch_triposr_weights.py /path/triposr_weights   # config.yaml は TripoSR の HF 配布の固定 revision から置く
```

固定: TripoSR `107cefdc244c39106fa830359024f6a2f1c78871`、HF `stabilityai/TripoSR` revision `5b521936…`（model.ckpt sha256 `429e2c6b…`）、
torchmcubes `a9ac95aa…`。DINO の補助 config は固定 revision `f205d5d8…` を `HF_HUB_CACHE` に置き、`HF_HUB_OFFLINE=1` で動かす。
依存全体の版はユーザーの記録（requirements_cpu.txt）にある。ここに書いた最小の組は未検証なので、動かないときは記録の版に揃える。

`result.json` は宣言した固定値を `expected_pins` に、実測した source commit・Python ファイルの sha256・config.yaml の sha256 を
別に残す。固定値と照合するのは source commit（clean checkout）と checkpoint の sha256。
config.yaml はハッシュの記録のみ、torchmcubes の commit は実行時には未照合で、`pin_verification` でも区別する。
`--verify-original` で元の抽出との比較が不一致なら、比較結果と出力を診断用に残し、終了コード **4** を返す。
ファイルが残っていても成功ではない。空・非有限のメッシュは終了コード **3**。

これらの異常系は合成の Git checkout と代役の依存でテストする。本物の TripoSR 推論と Blender の実行検証には数えない。

## ライセンスと範囲

- TripoSR のコードと公開の重みは MIT、torchmcubes は MPL-2.0。依存全体を MIT として一括表示しない。
- Hunyuan3D-2mv（正面・左・背面・右の同時入力）は Tencent Hunyuan 3D 2.0 Community License で、MIT と同じ条件の OSS として扱わない。
  この repo に入れたのは呼ぶ口だけで、コードも重みも含まず、取得もしない。使える地域・用途・規模は利用者が条件を読んで確かめる。
- 今の実証は正面 1 枚（`single_view_only: true`）。背面・側面は入力から拘束していない。
