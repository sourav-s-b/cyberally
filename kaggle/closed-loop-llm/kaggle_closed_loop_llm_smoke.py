import os, subprocess, sys, pathlib

REPO = "https://github.com/sourav-s-b/cyberally.git"
BRANCH = os.environ.get("CYBERALLY_BRANCH", "blue/closed-loop-llm-kaggle-plan")
WORK = pathlib.Path("/kaggle/working")
SRC = WORK / "cyberally"

def run(cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)

if not SRC.exists():
    run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(SRC)])
else:
    run(["git", "-C", str(SRC), "pull", "--ff-only"])

sys.path.insert(0, str(SRC))
run([sys.executable, "scripts/kaggle_closed_loop_llm.py",
     "--mode", os.environ.get("CYBERALLY_MODE", "dry-run"),
     "--generations", os.environ.get("CYBERALLY_GENERATIONS", "10"),
     "--candidates-per-generation", os.environ.get("CYBERALLY_CANDIDATES", "8"),
     "--out", str(WORK / "closed_loop_llm")], cwd=str(SRC))

print("DONE", flush=True)
