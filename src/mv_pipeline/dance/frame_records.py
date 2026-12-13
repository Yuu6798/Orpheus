"""File-based inputs from model3d shared by dance passes and dance finish."""
import math
from pathlib import Path
from typing import TypeGuard

from ..io import PipelineError, safe_path


def finite(value: object) -> TypeGuard[int | float]:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def fps(record: dict, label: str) -> float:
    rate = record.get("fps")
    if not finite(rate) or rate <= 0:
        raise PipelineError(f"{label} の fps は 0 より大きい有限の数にしてください")
    return float(rate)


def _positive_integer(value) -> bool:
    return (type(value) is int or isinstance(value, float) and value.is_integer()) and value > 0


def images(record: dict, label: str) -> tuple[Path, tuple[int, int]]:
    directory = record.get("directory")
    if not isinstance(directory, str) or not directory.strip():
        raise PipelineError(f"{label} の directory に画像フォルダーを指定してください")
    size = record.get("resolution")
    if not isinstance(size, list) or len(size) != 2 or not all(_positive_integer(n) for n in size):
        raise PipelineError(f"{label} の resolution は正の整数の [幅, 高さ] にしてください")
    return Path(directory), (int(size[0]), int(size[1]))


def numbers(values, label: str) -> set[int]:
    if not isinstance(values, list) or not all(_positive_integer(n) for n in values):
        raise PipelineError(f"{label} は正の整数の配列にしてください")
    unique = {int(n) for n in values}
    if len(unique) != len(values):
        raise PipelineError(f"{label} の T が重なっています")
    return unique


def by_frame(rows, label: str) -> dict[int, dict]:
    if not isinstance(rows, list):
        raise PipelineError(f"{label} の frames は配列にしてください")
    result = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not _positive_integer(row.get("T")):
            raise PipelineError(f"{label} の frames[{index}].T は 1 以上の整数にしてください")
        t = int(row["T"])
        if t in result:
            raise PipelineError(f"{label} の T が重なっています: {t}")
        result[t] = row
    return result


def image_path(directory: Path, row: dict, label: str) -> Path:
    try:
        return safe_path(directory, row.get("file"))
    except (PipelineError, OSError, ValueError) as error:
        raise PipelineError(f"{label} の T {row['T']} の file は directory 内の相対パスにしてください") from error
