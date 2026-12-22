# 配布物と、入っているもの（mv features）

いまの入れ方で使えるものは、次の命令で分かります。足りないものには、足し方も出ます。

```sh
orpheus-mv features
```

## 何がどこに入るか

| 機能 | ソース一式 | Python の配布物（wheel） | Windows 制作体験版 |
| --- | --- | --- | --- |
| 歌詞付き動画、時刻と発音の編集、ワークベンチ、fx・ダンス | あり | あり（`[fx]` が必要） | あり |
| 音の解析 | あり | あり（`[analysis]` が必要） | なし |
| 資料と機能カタログ（`orpheus`） | あり | あり | あり |
| Remotion の描画 | あり（Node.js が必要） | なし | なし |
| `tools/model3d` | あり | なし。別の配布物 `orpheus-model3d` | なし |
| `tools/terpsichore`・`tools/gpu_job`・`scripts/`・`examples/` | あり | なし | なし |

wheel に無い機能は、ソース一式から使います。`mv` は多くのシステムでファイルを移す命令と同じ名前なので、同じ中身を `orpheus-mv` でも呼べます。端末で直接打つときは `orpheus-mv` を使ってください。

## 通信なしで最初の準備をする（Windows 制作体験版）

依存関係の wheel を体験版に同梱すると、受け取った人は初回から通信なしで始められます。wheel は Git に入れません。
通信できる PC で、固定した版とハッシュのまま集めます。使う人と同じ OS・CPU・Python の版で行ってください。

```sh
uv export --locked --no-dev --extra fx --no-emit-project -o requirements.txt
python -m pip download --require-hashes --only-binary :all: -r requirements.txt -d wheels
uv run --no-sync python -m tools.preview --windows --wheels wheels --out projects/windows-offline.zip
```

`--wheels` は、固定したハッシュの一覧に無いファイルを断ります。受け取った側は `wheels/` があると、そこからだけ入れます。
同梱すると第三者のソフトを再配布することになります。[依存ツールと利用条件](dependencies.md) を確かめてください。

## フォルダーを移したとき

移した先で `Start-Orpheus.cmd`（macOS・Linux は `Start-Orpheus.command`・`Start-Orpheus.sh`）を開くと、環境の場所を直してから始まります。
使っていた Python を消した場合も作り直します。ソース版と、同梱の wheel を使わない体験版では、作り直しに通信が要ることがあります。

## 署名について

いまの配布物には署名がありません。`--verify` は次のとおり、それを結果に書きます。

```sh
uv run --no-sync python -m tools.preview --windows --verify projects/windows.zip
```

- `signature.signed` が `false` なら、隣に署名のファイルがありません。`null` は、ファイルはあるが正しさを確かめていないことを表します。
- SHA-256 の照合で分かるのは、壊れと入れ違いです。作った人の証明にはなりません。

次の作業には、配る人自身の証明書・アカウント・費用が要ります。このリポジトリでは行っていません。

| 配り方 | 配る人が用意するもの | 手順 |
| --- | --- | --- |
| Windows の署名 | コード署名の証明書か、署名のサービス | `signtool sign /fd SHA256 /tr 時刻の証明の場所 /td SHA256` は実行ファイルや MSIX に付けます。`.cmd` と ZIP には付けられないので、先に MSIX などの入れ物が要ります |
| macOS の署名と公証 | Apple Developer Program | アプリの形にまとめ、`codesign`、`notarytool submit`、`stapler staple` の順に行います。端末用のスクリプトだけでは公証の対象になりません |
| PyPI | PyPI のアカウント、配布名の確保 | `uv build` で作り、[Trusted Publishing](https://docs.pypi.org/trusted-publishers/) で送ります。名前の空きと、wheel に入れる資料の公開範囲を先に確かめます |
| Microsoft Store | 開発者の登録 | 署名できる MSIX を作り、審査に出します |

保護機能を切って起動するよう、受け取る人に案内しないでください。

## 確かめたこと

Windows で、ソース版と体験版の初回起動、2 回目、フォルダーの移動、元の Python の削除を、通信を止めて確かめました（取得済みの依存関係を使用）。
同梱の wheel から入れる流れは、小さな合成の wheel で試験しています。macOS と Linux の起動用スクリプトは、代役の uv と Python で分岐を確かめ、実機の確認は CI に任せています。
