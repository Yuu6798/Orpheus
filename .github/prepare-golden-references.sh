#!/usr/bin/env bash
# Keep the same fixed Git reference and the same CPU for CI and local comparisons.
set -euo pipefail
scratch=$(mktemp -d "$RUNNER_TEMP/orpheus-golden.XXXXXXXX")
python tools/check_golden.py --fetch --prepare "$scratch/expected"
echo "ORPHEUS_GOLDEN_DIR=$scratch/expected" >> "$GITHUB_ENV"
