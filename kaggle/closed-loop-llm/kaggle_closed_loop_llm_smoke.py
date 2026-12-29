import os, shutil, subprocess, sys, time
from pathlib import Path

REPO = "https://github.com/sourav-s-b/cyberally.git"
BRANCH = os.environ.get("CYBERALLY_BRANCH", "blue/closed-loop-llm-kaggle-plan")
MODE = os.environ.get("CYBERALLY_MODE", "run")  # run|dry-run
GENERATIONS = os.environ.get("CYBERALLY_GENERATIONS", "3")
CANDIDATES = os.environ.get("CYBERALLY_CANDIDATES", "4")
ITERS = os.environ.get("CYBERALLY_ITERS", "4")
EPS_PER_ITER = os.environ.get("CYBERALLY_EPS_PER_ITER", "2")
STEPS = os.environ.get("CYBERALLY_STEPS", "400")
THREADS = os.environ.get("CYBERALLY_THREADS", "2")
ARCH = os.environ.get("CYBERALLY_ARCH", "fixed")
SEED = os.environ.get("CYBERALLY_TRAINING_RNGS", "0")
TRAINING_RNGS = SEED.split()

WORK = Path("/kaggle/working")
SRC = WORK / "cyberally"

def run(cmd, cwd=None, check=True):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd)
    if check and r.returncode != 0:
        raise SystemExit(r.returncode)
    return r.returncode

if SRC.exists():
    shutil.rmtree(SRC)
run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(SRC)])
os.chdir(SRC)
print(f"[setup] source={SRC}", flush=True)

# ---- install deps (for real CAGE4 runs) ----
if MODE == "run":
    cage = Path("cage-challenge-4")
    if (cage / "setup.py").exists():
        run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4", "--no-deps"])
    elif (cage / "CybORG" / "setup.py").exists():
        run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4/CybORG", "--no-deps"])
    sys.path.insert(0, str((cage / "CybORG").resolve()))
    sys.path.insert(0, str(cage.resolve()))
    run([sys.executable, "-m", "pip", "install", "-q", "numpy", "scipy", "scikit-learn", "gym==0.26.2", "prettytable", "matplotlib"], check=False)
    run([sys.executable, "-c", "from blue.core.wrapper import CC4MARLEnv; print('CAGE4 OK')"])

scorer = "blue/results/event_time_rl/scorer.pkl"
if not Path(scorer).exists():
    for p in Path("/kaggle/input").rglob("scorer.pkl"):
        scorer = str(p)
        break
print(f"[setup] scorer={scorer}", flush=True)

cmd = [
    sys.executable, "-u", "scripts/kaggle_closed_loop_llm.py",
    "--mode", MODE,
    "--generations", str(GENERATIONS),
    "--candidates-per-generation", str(CANDIDATES),
    "--arch", ARCH,
    "--training-rngs", *TRAINING_RNGS,
    "--scorer", scorer,
    "--steps", str(STEPS),
    "--threads", str(THREADS),
    "--iters", str(ITERS),
    "--eps-per-iter", str(EPS_PER_ITER),
    "--train-seeds", "8201", "8202", "8203", "8204",
    "--new-eval-seeds", "8205", "8206",
    "--old-eval-seeds", "8207", "8208",
    "--retention-seeds", "8209", "8210",
    "--seed-offset-step", "3",
    "--out", str(WORK / "closed_loop_llm"),
]
t0 = time.time()
run(cmd)
print(f"[done] finished in {time.time()-t0:.1f}s mode={MODE}", flush=True)

out = WORK / "evolution_out"
out.mkdir(parents=True, exist_ok=True)
manifest = WORK / "closed_loop_llm"
if manifest.exists():
    shutil.copytree(manifest, out / "closed_loop_llm", dirs_exist_ok=True)
run(["find", str(out), "-maxdepth", "4", "-type", "f"], check=False)
