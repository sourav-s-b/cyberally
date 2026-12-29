#!/usr/bin/env bash
# Stage the code + research artifacts needed by Liquid study kernels.
# Usage: bash kaggle/liquid_study/package_dataset.sh [OUT_DIR]
# Upload: kaggle datasets version -p "$OUT" -m "..." -r zip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-/tmp/opencode/cyberally-liquid-study-code}"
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

# Runtime research artifacts (not weights from earlier experiments besides the
# fixed Athena default defender checkpoint used as the comparison baseline).
mkdir -p "$OUT/blue/results/event_time_rl"
cp "$ROOT/blue/results/event_time_rl/scorer.pkl" \
   "$OUT/blue/results/event_time_rl/scorer.pkl"
mkdir -p "$OUT/blue/results/models"
cp -r "$ROOT/blue/results/models/bc_fact_attn1_20261002" \
      "$OUT/blue/results/models/bc_fact_attn1_20261002"

cp "$ROOT/kaggle/liquid_study/dataset-metadata.json" \
   "$OUT/dataset-metadata.json"
if GIT_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"; then
  printf '%s\n' "$GIT_HEAD" > "$OUT/SOURCE_COMMIT"
fi
echo "Packaged to $OUT"
du -sh "$OUT" | tail -1
