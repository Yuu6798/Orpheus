"""制作の言葉で道具を探すための、文字の 2 文字組の索引（orpheus search の補い）。

日本語の問いは語で区切られていないので、問いと各項目の文（要約・別名・タグ・工程・資料の節）を 2 文字ずつに切り、
BM25 で近さを数える。資料の節は orpheus docs と同じ抜き方（docs_reader）で、制作の言葉（「見切れ」「めり込む」など）を拾う。
問いの言い回しの差は、下の言い換えの表で資料の言葉に寄せる（問いに足すだけで、元の言葉は消さない）。
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

from ._capability_catalog_impl import CatalogError

K1, B = 1.2, 0.75
DOC_CHARS = 3000                 # 項目ごとに索引に入れる資料の節の字数の上限
_KEEP = re.compile(r"[^0-9a-zぁ-んァ-ヶー一-龥々〆ヵヶ]+")

# 制作の言い回し → 資料の言葉（問いにどれかがあれば、右を問いに足す）。言葉の対応で、道具の名指しではない。
SYNONYMS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("1枚絵", "一枚絵", "止め絵", "静止画", "イラスト1枚", "絵1枚"), "一枚の画像 静止画"),
    (("つなぐ", "つないで", "繋ぐ", "繋いで", "つなげ", "繋げ", "1本に", "一本に"), "つなぎ 結合 区間"),
    (("縦にし", "縦長", "縦画面", "縦の動画", "9:16", "ショート", "shorts"), "縦 Shorts"),
    (("字幕", "テロップ"), "歌詞 字幕 重ねる"),
    (("見切れ", "顔が切れ", "顔切れ", "顔がはみ出"), "顔の見切れ face_cut"),
    (("ちらつ", "チラつ", "フリッカー", "明滅"), "明滅 flicker"),
    (("崩れ", "破綻", "おかしい所", "変な所", "傷"), "破綻 異常 検品"),
    (("検収",), "検品 確認"),
    (("最終チェック", "最後のチェック", "書き出し前"), "書き出し前 検査 最後"),
    (("下見", "ざっと見", "軽い版", "低解像度", "軽い解像度"), "確認用 下見 小さい版 preview"),
    (("完成版", "仕上げ", "mp4にし"), "書き出し 元データ 音を付ける"),
    (("曲をつけ", "音をつけ", "曲を付け", "音を付け", "音声をつけ"), "音を付ける 結合"),
    (("分けたい", "分割", "小分け", "ずつに分け"), "分ける 片 split"),
    (("ずれ", "合ってない", "合わない", "早く出", "遅れて出"), "ずれ 時刻 合わせる"),
    (("bpm", "テンポ", "拍の位置", "ビート"), "拍 BPM 拍の格子"),
    (("倍テン", "半テン", "テンポを倍", "テンポが倍", "テンポを半分", "テンポが半分"), "倍 半分 拍"),
    (("音が切れ", "最後の音", "曲の終わり", "フェードアウト"), "音の終わり 末尾"),
    (("タイトル", "曲名", "題名"), "題字 タイトル"),
    (("めり込", "突き抜け", "貫通", "埋まる"), "貫通 押し出す めり込む"),
    (("周りを回る", "ぐるっと回る", "ぐるっと", "回り込む", "オービット"), "周りを回る カメラ orbit"),
    (("踊らせ", "ダンスさせ", "モーションを載せ", "動きを載せ", "載せ替え"), "動きを移す 骨 リターゲット"),
    (("戻ってきた画像", "返ってきた画像", "直してもらった画像", "局所合成"), "受け渡し 画像 検査 範囲の外"),
    (("色がおかしい", "色空間", "bt.709", "bt709"), "BT.709 色"),
    (("差し替え", "前の版", "変わってない"), "前の版 比べる 並べる"),
)


# 2 つの言い方がそろったときだけ足す（片方だけでは別の意味になりやすい語の組）
COMBINATIONS: tuple[tuple[tuple[str, ...], tuple[str, ...], str], ...] = (
    (("字幕", "歌詞", "テロップ"), ("ずれ", "早く出", "遅れて出", "早い", "遅い", "合ってない", "合わない"), "歌い出し 行と秒 確認表 時刻のずれ"),
)


def _normal(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text)).casefold()


def bigrams(text: Any) -> list[str]:
    compact = _KEEP.sub(" ", _normal(text))
    grams: list[str] = []
    for chunk in compact.split():
        if len(chunk) == 1:
            grams.append(chunk)
        grams.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return grams


def expand(query: str) -> str:
    """問いに、言い換えの表で資料の言葉を足した文字列（元の問いは残す）。"""
    q = _normal(query)
    extra = [target for variants, target in SYNONYMS if any(_normal(variant) in q for variant in variants)]
    extra += [target for first, second, target in COMBINATIONS
              if any(_normal(word) in q for word in first) and any(_normal(word) in q for word in second)]
    return " ".join([query, *extra])


def _item_text(item: dict[str, Any], doc_text: str) -> str:
    """要約と別名は重く（3 回）、タグ・工程・入力は 1 回、資料の節は 1 回。"""
    summary = str(item.get("summary", ""))
    aliases = " ".join(str(v) for v in item.get("aliases", []))
    tags = " ".join(str(v) for v in item.get("tags", []))
    steps = " ".join(str(step.get("purpose", "")) for step in item.get("steps", []) if isinstance(step, dict))
    ident = str(item.get("id", "")).replace(".", " ").replace("_", " ")
    return " ".join([summary] * 3 + [aliases] * 3 + [ident, tags, steps, doc_text])


def _doc_text(item: dict[str, Any]) -> str:
    from . import docs_reader                     # docs_reader は capability_catalog を読むので、使うときに読む
    if not docs_reader.item_docs(item):
        return ""
    try:
        result = docs_reader.excerpt_for_item(item, max_chars=DOC_CHARS)
    except CatalogError:                          # 資料の無い配布物・読めない資料では、資料なしで数える
        return ""
    return "\n".join(section["text"] for section in result["sections"])


class Index:
    """カタログの全項目の 2 文字組の索引（BM25）。"""

    def __init__(self, items: list[dict[str, Any]]):
        self.ids = [item["id"] for item in items]
        self.tf = [Counter(bigrams(_item_text(item, _doc_text(item)))) for item in items]
        self.length = [sum(counts.values()) for counts in self.tf]
        self.average = (sum(self.length) / len(self.length)) if self.length else 0.0
        df: Counter[str] = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(items)
        self.idf = {gram: math.log(1 + (n - count + 0.5) / (count + 0.5)) for gram, count in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        """項目の id → BM25 の値（問いの 2 文字組は重ねて数えない）。"""
        grams = set(bigrams(expand(query)))
        out: dict[str, float] = {}
        for ident, counts, length in zip(self.ids, self.tf, self.length):
            value = 0.0
            for gram in grams:
                tf = counts.get(gram)
                if tf:
                    value += self.idf[gram] * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self.average))
            if value:
                out[ident] = value
        return out


_CACHE: tuple[Any, Index] | None = None


def index_for(catalog: dict[str, Any]) -> Index:
    """同じカタログ（同じオブジェクト）には同じ索引を返す（テストで何度も検索するとき用）。"""
    global _CACHE
    if _CACHE is None or _CACHE[0] is not catalog:
        _CACHE = (catalog, Index([*catalog.get("capabilities", []), *catalog.get("workflows", [])]))
    return _CACHE[1]
