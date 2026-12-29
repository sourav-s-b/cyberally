#!/usr/bin/env bash
# Stage the code + scorer needed by the closed-loop evolution kernel.
# Usage: bash kaggle/evolution_large/package_dataset.sh [OUT_DIR]
# Upload: kaggle datasets version -p "$OUT" -m "..." -r zip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-/tmp/opencode/cyberally-evolution-code}"
rm -rf "$OUT"
mkdir -p "$OUT"
rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv*' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache' \
  --exclude 'blue/.cache' \
  --exclude 'blue/.pytest_cache' \
  --exclude 'cage-challenge-4/.pytest_cache' \
  --exclude 'runs/' \
  --exclude 'worktrees/' \
  --exclude 'frontend/' \
  --exclude 'docs/' \
  --exclude 'ppt/' \
  --exclude 'assets/' \
  --exclude 'results/' \
  --exclude 'ops/' \
  --exclude 'cyberally_discord_bot' \
  --exclude 'blue/assets/' \
  --exclude 'blue/results/' \
  --exclude 'ignore-*.md' \
  "$ROOT/" "$OUT/"

mkdir -p "$OUT/blue/results/event_time_rl"
cp "$ROOT/blue/results/event_time_rl/scorer.pkl" \
   "$OUT/blue/results/event_time_rl/scorer.pkl"
cp "$ROOT/kaggle/evolution_large/dataset-metadata.json" \
   "$OUT/dataset-metadata.json"
if GIT_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"; then
  printf '%s\n' "$GIT_HEAD" > "$OUT/SOURCE_COMMIT"
fi
echo "Packaged to $OUT"
du -sh "$OUT" | tail -1
