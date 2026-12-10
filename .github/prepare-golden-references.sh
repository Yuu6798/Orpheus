#!/usr/bin/env bash
# Compare on the same CPU. Only the fixed, reviewed tree records expected outputs.
set -euo pipefail
reference=475899a564aa5f1c7bc8c4f5b0c0f7e7bfc88c51
scratch=$(mktemp -d "$RUNNER_TEMP/orpheus-golden.XXXXXXXX")
mkdir "$scratch/source" "$scratch/expected"
git fetch --no-tags --depth=1 origin "$reference"
git archive "$reference" | tar -x -C "$scratch/source"
cd "$scratch/source"
unset PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT ORPHEUS_GOLDEN_DIR
uv sync --locked --extra analysis --extra fx --extra model3d

# Capture the 0.1 demo using the historical renderer.
uv run --no-sync python - <<'PY'
import hashlib
import json
from pathlib import Path

import model3d
import mv_pipeline
from mv_pipeline.dance import compose, demo, spec
from mv_pipeline.fx import timeline
from mv_pipeline.io import sha256

root = Path.cwd()
assert all(Path(pkg.__file__).resolve().is_relative_to(root) for pkg in (model3d, mv_pipeline))
out = root.parent / "dance-demo"
demo.create(out, schema="0.1")
assets = {name: sha256(out / name) for name in ("stage.png", "clip_a.mp4", "clip_b.mp4")}
ctx = compose.prepare(spec.load_spec(out / "spec.json"))
try:
    frames = [hashlib.sha256(compose.frame(ctx, timeline.frame_time(i, ctx.fps)).tobytes()).hexdigest()
              for i in range(timeline.frame_count(ctx.duration, ctx.fps))]
finally:
    ctx.close()
(root.parent / "expected" / "dance_01_frames.json").write_text(
    json.dumps({"ci-reference": {"assets": assets, "frames": frames}}), encoding="utf-8")
PY

records=(tests/data/output_golden_mv.json tools/model3d/tests/data/output_golden_model3d.json)
# Start with empty records in the disposable archive so only this run's measurements are exported.
for record in "${records[@]}"; do echo '{}' > "$record"; done
ORPHEUS_UPDATE_GOLDEN=1 uv run --no-sync pytest -q tests/test_output_golden.py tools/model3d/tests/test_m3d_output_golden.py
uv run --no-sync python - "${records[@]}" <<'PY'
import json
import sys
from pathlib import Path

for path in map(Path, sys.argv[1:]):
    (measured,) = json.loads(path.read_text(encoding="utf-8")).values()
    (Path("../expected") / path.name).write_text(json.dumps({"ci-reference": measured}), encoding="utf-8")
PY
echo "ORPHEUS_GOLDEN_DIR=$scratch/expected" >> "$GITHUB_ENV"
