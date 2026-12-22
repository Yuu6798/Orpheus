#!/bin/sh
# macOS and Linux launcher. Shared by the source checkout and the packaged trial; prepare.py holds the actual setup.
cd -- "$(dirname -- "$0")" || exit 1
export PYTHONUTF8=1
check=
[ "${1-}" = "--check" ] && check=--check
env_py=.venv-orpheus/bin/python
packed=
body=tools/preview/prepare.py
if [ -f prepare.py ]; then packed=1; body=prepare.py; fi

fail() {
  echo "$1"
  echo "These numbers are explained in Windows-Help.html (Japanese) and in docs/en/getting-started.md of the source repository."
  exit 1
}

supported() {
  "$1" -I -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null
}

state=3
if [ -f "$body" ] && [ -x "$env_py" ]; then
  "$env_py" -I -X utf8 "$body" --verify
  state=$?
fi
[ "$state" -eq 1 ] && fail "[ORP-02] Could not prepare Orpheus. Check the extracted files, runtime, network and permissions."
if [ "$state" -ne 0 ]; then
  # Missing, moved, or its Python is gone.
  uv=$(command -v uv)
  python=${ORPHEUS_PYTHON-}
  if [ -n "$packed" ] && [ -z "$uv" ] && [ -z "$python" ]; then
    for name in python3.13 python3.12 python3.11 python3; do
      if command -v "$name" >/dev/null && supported "$name"; then python=$(command -v "$name"); break; fi
    done
  fi
  if [ -z "$packed" ]; then
    [ -n "$uv" ] || fail "[ORP-01] Orpheus needs uv 0.13.5 or later in PATH. https://docs.astral.sh/uv/"
  elif [ -z "$uv" ] && [ -z "$python" ]; then
    fail "[ORP-01] Provide uv 0.13.5 or later, or Python 3.11-3.13 with Tk, venv and pip."
  fi
  [ -f "$body" ] || fail "[ORP-02] Files are missing. Extract the whole archive to a new folder."
  echo 'Preparing Orpheus in this folder. This needs an internet connection unless "wheels" is included.'
  if [ -n "$packed" ] && [ -n "$python" ]; then
    "$python" -I -X utf8 "$body"
  elif [ -n "$packed" ]; then
    "$uv" --config-file uv.toml run --no-project --python ">=3.11,<3.14" python -I -X utf8 "$body" --uv "$uv"
  else
    "$uv" run --no-project --python ">=3.11,<3.14" python -I -X utf8 "$body" --uv "$uv"
  fi || fail "[ORP-02] Could not prepare Orpheus. Check the extracted files, runtime, network and permissions."
fi
"$env_py" -I -X utf8 -m mv_pipeline.start $check || fail "[ORP-03] Could not start Orpheus. Check Python, Tk and FFmpeg."
