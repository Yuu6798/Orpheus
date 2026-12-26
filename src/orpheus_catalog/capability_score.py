"""能力カタログの検索の点数。語の正規化・2 文字ずつの重なり・項目の重み。カタログの組み立てには触れない。"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache as _lru_cache
from typing import Any


@_lru_cache(maxsize=4096)
def _normal_str(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _normal(value: Any) -> str:
    return _normal_str(value if isinstance(value, str) else str(value))


_NGRAM_DROP = re.compile(r"[^0-9a-zぁ-んァ-ン一-龥々ー]+")
_TERM_SPLIT = re.compile(r"[\s、。,.!?！？/]+")
_BETWEEN_NOUNS = re.compile(r"(?<=[ァ-ヶー一-龥々]{2})の(?=[ァ-ヶー一-龥々])")
_INTENT_WORDS = ("したい", "作りたい", "作る", "直す", "確認", "調べる", "仕上げる")
_FULL_FIELDS = (("aliases", 180), ("summary", 140), ("tags", 90), ("inputs", 45), ("steps", 75), ("starters", 95), ("assets", 55))
_TERM_FIELDS = (("aliases", 42), ("summary", 32), ("tags", 24), ("id", 20), ("steps", 18), ("starters", 26), ("assets", 16))


def _ngrams(text: str, n=2) -> set[str]:
    return set(_ngrams_norm(_normal(text), n))


@_lru_cache(maxsize=2048)
def _ngrams_norm(norm_text: str, n=2) -> frozenset[str]:
    # Compare 「歌詞の時刻」 like 「歌詞時刻」. 「鉄道の時刻」 then shares only 「時刻」.
    compact = _NGRAM_DROP.sub("", _BETWEEN_NOUNS.sub("", norm_text))
    return frozenset(compact[i:i+n] for i in range(max(0, len(compact)-n+1))) if len(compact) >= n else (frozenset((compact,)) if compact else frozenset())


# A shared action or the generic request for a demo alone does not identify a specific object.
# For example, 「歌詞のタイミングを直す」 and 「視線を直す」 only share 「を直す」.
_ACTION_GRAMS = frozenset().union(*(_ngrams_norm(text) for text in (
    "を直す", "を直したい", "を作る", "を作りたい", "を確認", "を調べる", "を仕上げる", "したい",
    "に合わせて", "を合わせる", "を合成", "をつなぐ", "を探す", "が消える", "を受け取る", "してほしい", "のデモ",
)))


def _prepare_query(query: str) -> tuple[str, list[str], frozenset[str], bool]:
    q = _normal(query)
    terms = [term for term in _TERM_SPLIT.split(q) if len(term) >= 2]
    qgrams = _ngrams_norm(q)
    has_intent = any(word in q for word in _INTENT_WORDS)
    return q, terms, qgrams, has_intent


def _item_fields(item: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    aliases = [_normal(v) for v in item.get("aliases", [])]
    fields = {
        "id": _normal(item.get("id", "")),
        "summary": _normal(item.get("summary", "")),
        "aliases": " ".join(aliases),
        "tags": " ".join(_normal(v) for v in item.get("tags", [])),
        "inputs": " ".join(_normal(v) for v in item.get("inputs", item.get("required_inputs", []))),
        "steps": " ".join(_normal(v.get("purpose", "")) for v in item.get("steps", [])),
        "starters": " ".join(_normal(v) for starter in item.get("starters", [])
                             for v in (starter.get("id", ""), starter.get("summary", ""), starter.get("docs", ""))),
        "assets": " ".join(_normal(v) for asset in item.get("asset_expectations", [])
                           for v in (asset.get("name", ""), asset.get("purpose", ""), asset.get("source", ""))),
    }
    return aliases, fields


def _best_ngram_alias(q: str, qgrams: frozenset[str], aliases: list[str]) -> tuple[float, str | None]:
    best_cov = 0.0
    best_alias = ""
    max_shared_grams = 0
    for alias in aliases:
        grams = _ngrams_norm(alias)
        if not grams:
            continue
        common = qgrams & grams
        if not common or (common <= _ACTION_GRAMS and alias not in q and q not in alias):
            continue
        coverage = len(common) / len(grams)
        if coverage < 0.45:
            continue
        max_shared_grams = max(max_shared_grams, len(common - _ACTION_GRAMS))
        if coverage > best_cov or (coverage == best_cov and alias > best_alias):
            best_cov, best_alias = coverage, alias
    if not best_alias:
        return 0.0, None
    # 同じ組の各命令が継承する「低音」との一致だけで並ぶ場合は「低音の弱い所」のように
    # 共通する文字の組が多い命令を優先する。加点は 1 未満に抑える。
    return best_cov * 125 + min(max_shared_grams, 8) / 10, f"目的の別名に近い: {best_alias} ({best_cov:.2f})"


def _score_fields(q: str, terms: list[str], fields: dict[str, str], reasons: list[str]) -> float:
    score = 0.0
    if fields["id"] == q:
        score += 1000
        reasons.append("id が完全一致")
    elif q in fields["id"]:
        score += 180
        reasons.append("id に一致")
    if q:
        for field, weight in _FULL_FIELDS:
            if q in fields[field]:
                score += weight
                reasons.append(f"{field} に問い合わせ全体が一致")
    for term in terms:
        score += sum(weight for field, weight in _TERM_FIELDS if term in fields[field])
    return score


def _score(query: str, item: dict[str, Any], _prepared: tuple[str, list[str], frozenset[str], bool] | None = None) -> tuple[float, list[str]]:
    q, terms, qgrams, has_intent = _prepare_query(query) if _prepared is None else _prepared
    reasons: list[str] = []
    aliases, fields = _item_fields(item)
    score = _score_fields(q, terms, fields, reasons)
    exact = [alias for alias in aliases if len(alias) >= 2 and (alias in q or q in alias)]
    if exact:
        score += min(140, 55 * len(exact))
        reasons.append("別名: " + ", ".join(exact[:3]))
    # A more specific task such as 「口パクの下書き」 wins a tie with 「口パク」.
    longest = max((len(alias) for alias in exact if alias in q), default=0)
    score += min(5, longest / 2)
    if q in aliases and len(q) >= 2:
        score += 150
        reasons.append("別名が完全一致")
    if qgrams and aliases:
        bonus, reason = _best_ngram_alias(q, qgrams, aliases)
        if reason is not None:
            score += bonus
            reasons.append(reason)
    semantic = score
    if semantic < 10:
        return 0, []
    if item.get("kind") == "workflow":
        score += 12
        if semantic >= 20 and has_intent:
            score += 90
            reasons.append("目的文なので workflow を優先")
    if item.get("availability", {}).get("available"):
        score += 2
    return score, list(dict.fromkeys(reasons))[:5]
