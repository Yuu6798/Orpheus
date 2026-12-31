"""任意の extra が足りない環境で、黙って緑にならないよう最初と最後に知らせる（止めはしない。CI は skip を不合格にする）。"""
from importlib.util import find_spec

EXTRAS = {"analysis": ("librosa",), "fx": ("cv2",), "japanese": ("janome", "wordfreq"), "model3d": ("model3d",)}
missing = [extra for extra, modules in EXTRAS.items() if not all(map(find_spec, modules))]
SYNC = "uv sync --locked " + " ".join(f"--extra {extra}" for extra in EXTRAS)


def pytest_report_header():
    return f"注意: extra が足りません（{', '.join(missing)}）。関係するテストは skip されます。全部を動かすには: {SYNC}" if missing else None


def pytest_terminal_summary(terminalreporter):
    skipped = len(terminalreporter.stats.get("skipped", ()))
    if missing and skipped:
        terminalreporter.write_line(
            f"未検証あり: {skipped} 件を skip しました（足りない extra: {', '.join(missing)}）。{SYNC}", yellow=True)
