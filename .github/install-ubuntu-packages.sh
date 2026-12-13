#!/usr/bin/env bash
# Only Ubuntu packages are required here. Do not refresh third-party feeds
# preinstalled on the runner, or change its system-wide source configuration.
set -euo pipefail

sources=/etc/apt/sources.list.d/ubuntu.sources
if [[ ! -s "$sources" ]]; then
  echo "::error::Ubuntu package sources not found at $sources" >&2
  exit 1
fi

opts=(
  -o "Dir::Etc::sourcelist=$sources"
  -o "Dir::Etc::sourceparts=-"
  -o "Acquire::Retries=3"
  -o "APT::Update::Error-Mode=any"
)
sudo apt-get "${opts[@]}" update -qq
sudo apt-get "${opts[@]}" install -y --no-install-recommends "$@"
