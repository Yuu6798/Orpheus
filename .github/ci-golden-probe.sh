#!/usr/bin/env bash
# Diagnostic step for the existing Ubuntu/Python matrix; no release or write permissions.
set -euo pipefail
old=474c0e7d9a611874753df1ff7014df0aba7fb0a1
new=475899a564aa5f1c7bc8c4f5b0c0f7e7bfc88c51
for sha in "$old" "$new"; do
  target="$RUNNER_TEMP/ref-$sha"
  git fetch --no-tags --depth=1 origin "$sha"
  mkdir -p "$target"
  git archive "$sha" | tar -x -C "$target"
  (
    cd "$target"
    uv sync --locked --extra fx --extra model3d
    # Capture the unmodified renderer/test's local variables just before golden lookup.
    python - <<'PY'
from pathlib import Path
p = Path("tests/test_dance_compat.py")
s = p.read_text()
marker = "    record = json.loads(RECORD.read_text"
assert s.count(marker) == 1
p.write_text(s.replace(marker, '    Path("dance-ref.json").write_text(json.dumps({environment(): {"assets": assets, "frames": frames}}))\n    return\n' + marker))
PY
    ORPHEUS_UPDATE_GOLDEN=1 uv run --no-sync pytest -q --basetemp "$target/pytest-out" tests/test_output_golden.py tests/test_dance_compat.py tools/model3d/tests/test_m3d_output_golden.py
    python - "$sha" <<'PY'
import json, sys
from pathlib import Path
for name, path in (("mv", "tests/data/output_golden_mv.json"), ("model3d", "tools/model3d/tests/data/output_golden_model3d.json"), ("dance01", "dance-ref.json")):
    data = {k:v for k,v in json.loads(Path(path).read_text()).items() if k.startswith("Linux-")}
    assert len(data) == 1, (name, data.keys())
    print("REFERENCE", sys.argv[1], name, json.dumps(data, separators=(",",":"), sort_keys=True))
for p in sorted(Path("pytest-out").glob("*/demo/spec.json")):
    if p.parent.parent.is_symlink():
        continue
    print("DEMO_SPEC", sys.argv[1], p.as_posix(), p.read_bytes().hex())
PY
  )
done
