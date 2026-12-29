#!/usr/bin/env bash
# Stage the code + research artifacts needed by Liquid study kernels.
# Usage: bash kaggle/liquid_study/package_dataset.sh [OUT_DIR]
# Upload: kaggle datasets version -p "$OUT" -m "..." -r zip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-/tmp/opencode/cyberally-liquid-study-code}"
rm -rf "$OUT"
mkdir -p "$OUT"

python3 - "$ROOT" "$OUT" <<'PY'
import shutil
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
skip_names = {
    ".git", ".venv", ".venv-train", ".venv-train-cuda", ".pytest_cache",
    ".cache", "__pycache__", "runs", "worktrees", "frontend", "docs",
    "ppt", "assets", "results", "ops", "cyberally_discord_bot",
}

def ignore(directory, names):
    ignored = []
    for name in names:
        if name in skip_names or name.startswith(".venv"):
            ignored.append(name)
        elif name.startswith("ignore-") and name.endswith(".md"):
            ignored.append(name)
        elif name.endswith(".pyc"):
            ignored.append(name)
    return ignored

shutil.copytree(root, out / "cyberally", ignore=ignore)
PY

# Runtime research artifacts (not weights from earlier experiments besides the
# fixed Athena default defender checkpoint used as the comparison baseline).
mkdir -p "$OUT/cyberally/blue/results/event_time_rl"
cp "$ROOT/blue/results/event_time_rl/scorer.pkl" \
   "$OUT/cyberally/blue/results/event_time_rl/scorer.pkl"
mkdir -p "$OUT/cyberally/blue/results/models"
cp -r "$ROOT/blue/results/models/bc_fact_attn1_20261002" \
      "$OUT/cyberally/blue/results/models/bc_fact_attn1_20261002"

cp "$ROOT/kaggle/liquid_study/dataset-metadata.json" \
   "$OUT/dataset-metadata.json"
if GIT_HEAD="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"; then
  printf '%s\n' "$GIT_HEAD" > "$OUT/cyberally/SOURCE_COMMIT"
fi
echo "Packaged to $OUT"
du -sh "$OUT" | tail -1
