#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run before launching the pipeline; never overwrite local changes.
git pull --ff-only origin "$(git branch --show-current)"
