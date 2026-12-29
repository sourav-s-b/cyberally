"""Use this worktree's project modules with the isolated test interpreter."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "cage-challenge-4"):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)
