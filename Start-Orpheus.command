#!/bin/sh
# Double-click entry for macOS Finder.
exec /bin/sh "$(dirname -- "$0")/Start-Orpheus.sh" "$@"
