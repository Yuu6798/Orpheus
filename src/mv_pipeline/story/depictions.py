"""Bound evidence for a partly hidden trait. Instructions are not observations."""

import json
import re

from ..io import PipelineError
from ..validate import require
from .common import attributes, digest, fields, ident, text


def claim_key(row):
    return row["subject"], row["era"], row["field"]


def claim_hash(row):
    return digest({k: v for k, v in row.items() if k != "approval"})


def citations(item):
    for row in item.get("depictions", []):
        yield row["record"]
        if "parent" in row:
            yield row["parent"]["id"]


def _hash(value, expected):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) and value == expected


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "制作指示の JSON に同じキーが複数あります")
        obj[key] = value
    return obj


def _source(source, key, quote, parent):
    """Check the actual field values for JSON; reject ID substrings in free text."""
    if source.lstrip().startswith(("{", "[")):
        try:
            document = json.loads(source, object_pairs_hook=_unique_fields)
        except (RecursionError, ValueError) as error:
            raise PipelineError(f"{key}: 制作指示の JSON が壊れています") from error
        require(
            isinstance(document, dict)
            and document.get("id") == key
            and isinstance(document.get("prompt"), str)
            and quote in document["prompt"],
            f"{key}: 原画IDと指示本文の引用が一致しません",
        )
        if parent:
            refs = document.get("refs")
            require(
                isinstance(refs, list) and (parent in refs or "~" + parent in refs),
                f"{key}: 参照元の原画IDがありません",
            )
    else:
        for token in (key, parent):
            if token:
                require(
                    re.search(r"(?<![\w.-])" + re.escape(token) + r"(?![\w.-])", source),
                    f"{key}: 制作指示に原画IDがありません",
                )
        require(quote in source, f"{key}: 制作指示に引用がありません")


def _validate(item, row, assets, read):
    key = item["id"]
    fields(
        row,
        "subject era field value image_sha256 record record_sha256 quote parent reviewer visibility observation note approval",
        key,
    )
    who = ident(row.get("subject"))
    era = text(row.get("era"), key)
    prop = ident(row.get("field"))
    attributes({who: {prop: row.get("value")}}, item["subjects"], key)
    require(
        item["kind"] == "image" and item["verified"] and era != "*" and era in item["eras"],
        f"{key}: 検査対象の時代・原画を確認してください",
    )
    require(
        prop not in item.get("features", {}).get(who, {}), f"{key}: 直接確認と設定指定は同じ属性に重ねられません"
    )
    require(_hash(row.get("image_sha256"), item.get("sha256")), f"{key}: 設定と原画の指紋が異なります")
    for name in ("reviewer", "note", "quote"):
        text(row.get(name), key + "." + name)
    require(row.get("visibility") in ("partial", "hidden"), f"{key}: 見える範囲が必要です")
    require(
        row.get("observation") in ("consistent", "unseen", "conflict")
        and (row["visibility"] == "hidden") == (row["observation"] == "unseen"),
        f"{key}: 可視範囲と観察が一致しません",
    )
    ref = assets.get(ident(row.get("record")))
    require(
        ref
        and ref["kind"] == "reference"
        and ref["verified"]
        and who in ref["subjects"]
        and era in ref["eras"]
        and _hash(row.get("record_sha256"), ref.get("sha256")),
        f"{key}: 制作指示の対象・時代・指紋を確認してください",
    )
    if "parent" in row:
        parent = row["parent"]
        fields(parent, "id image_sha256 claim_sha256", key + ".parent")
        other = assets.get(ident(parent.get("id")))
        require(
            other
            and other["id"] != key
            and _hash(parent.get("image_sha256"), other.get("sha256"))
            and other["sha256"] != item["sha256"],
            f"{key}: 参照元の原画が異なります",
        )
        require(isinstance(other.get("depictions"), list), "参照元の指示がありません")
        matches = [
            p
            for p in other["depictions"]
            if isinstance(p, dict) and (p.get("subject"), p.get("era"), p.get("field")) == claim_key(row)
        ]
        require(
            len(matches) == 1
            and matches[0].get("observation") in ("consistent", "unseen")
            and digest(matches[0].get("value")) == digest(row["value"])
            and _hash(parent.get("claim_sha256"), claim_hash(matches[0])),
            f"{key}: 参照元の設定を引き継げません",
        )
    if read is not None:
        _source(read(ref), key, row["quote"], row.get("parent", {}).get("id"))
    if "approval" in row:
        app = row["approval"]
        fields(app, "by note claim_sha256", key + ".approval")
        text(app.get("by"), key + ".approval.by")
        text(app.get("note"), key + ".approval.note")
        require(
            row["observation"] != "conflict" and _hash(app.get("claim_sha256"), claim_hash(row)),
            f"{key}: 承認と根拠が一致しません",
        )


def validate(assets, locate=None):
    docs = {}

    def read(ref):
        k = ref["id"]
        if k not in docs:
            assert locate is not None
            p = locate(ref)
            try:
                require(p.stat().st_size <= 4 * 1024 * 1024, "指示の引用元は4 MiB以下のテキストが必要です")
                docs[k] = p.read_text("utf-8-sig")
            except (UnicodeError, OSError) as e:
                raise PipelineError(f"{k}: 指示をUTF-8で読めません") from e
        return docs[k]

    for item in assets.values():
        rows = item.get("depictions", [])
        require(isinstance(rows, list), "depictions は配列で指定してください")
        seen = set()
        for row in rows:
            _validate(item, row, assets, read if locate is not None else None)
            key = claim_key(row)
            require(key not in seen, "同じ人物・時代・特徴に複数の指示があります")
            seen.add(key)


def check(report, item, era, label):
    """Return False if and only if ordinary visual evidence should be checked."""
    for row in item.get("depictions", []):
        if claim_key(row) != (label["subject"], era, label["field"]):
            continue
        conflict = (digest(row["value"]) == digest(label["expected"])) != (label["op"] == "is")
        observed = row["observation"]
        evidence = {
            **label,
            "asset": item["id"],
            "asset_source": item["source"],
            "actual": None,
            "specified": row["value"],
            "visibility": row["visibility"],
            "observation": observed,
            "record": row["record"],
            "claim_sha256": claim_hash(row),
            "reviewer": row["reviewer"],
            "detail": row["note"],
            "parent": row.get("parent", {}).get("id"),
        }
        report("error" if conflict else "match", "attribute_direction", **evidence)
        if observed == "conflict":
            report("error", "depiction_conflict", **evidence)
        elif not conflict:
            approval = row.get("approval")
            report(
                "match" if approval else "unknown",
                "depiction_approved" if approval else "depiction_review",
                approval=approval,
                **evidence,
            )
        return True
    return False
