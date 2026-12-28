#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-/tmp/opencode/cyberally-evolution-code}"
rm -rf "$OUT"
mkdir -p "$OUT"
# copy only what the evolution run needs
rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv*' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'runs/' \
  --exclude 'frontend/node_modules' \
  --exclude 'frontend/dist' \
  --exclude 'blue/results/models' \
  --exclude 'blue/results/bc_demos*' \
  --exclude 'blue/results/ppo*' \
  --exclude 'blue/results/residual*' \
  --exclude 'blue/results/hybrid*' \
  --exclude 'blue/results/attention*' \
  --exclude 'blue/results/handoff*' \
  --exclude 'blue/results/main32*' \
  --exclude 'blue/results/op3*' \
  --exclude 'blue/results/op1*' \
  --exclude 'blue/results/factorized*' \
  --exclude 'blue/results/red_team*' \
  --exclude 'blue/results/finite*' \
  --exclude 'blue/results/event_time_rl/budget*' \
  --exclude 'blue/results/event_time_rl/carry*' \
  --exclude 'blue/results/event_time_rl/full*' \
  --exclude 'blue/results/event_time_rl/hero*' \
  --exclude 'blue/results/event_time_rl/long*' \
  --exclude 'blue/results/event_time_rl/pretrain*' \
  --exclude 'blue/results/event_time_rl/qwen*' \
  --exclude 'blue/results/event_time_rl/quick*' \
  --exclude 'blue/results/event_time_rl/s1*' \
  --exclude 'blue/results/event_time_rl/s2*' \
  --exclude 'blue/results/event_time_rl/s3*' \
  --exclude 'blue/results/event_time_rl/s4*' \
  --exclude 'blue/results/event_time_rl/s5*' \
  --exclude 'blue/results/event_time_rl/smoke*' \
  --exclude 'blue/results/event_time_rl/tiny*' \
  --exclude 'blue/results/event_time_rl/validate*' \
  --exclude 'blue/results/xai*' \
  --exclude 'blue/results/attention*' \
  --exclude 'cyberally_discord_bot' \
  "$ROOT/" "$OUT/cyberally/"

# keep scorer (needed)
mkdir -p "$OUT/cyberally/blue/results/event_time_rl"
cp "$ROOT/blue/results/event_time_rl/scorer.pkl" "$OUT/cyberally/blue/results/event_time_rl/scorer.pkl" 2>/dev/null || true

cp "$ROOT/kaggle/evolution_g3/dataset-metadata.json" "$OUT/dataset-metadata.json"
echo "Packaged to $OUT"
du -sh "$OUT" | tail -1
