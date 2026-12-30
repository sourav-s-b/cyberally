import hashlib, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

REPO = "https://github.com/sourav-s-b/cyberally.git"
BRANCH = os.environ.get("CYBERALLY_BRANCH", "blue/closed-loop-llm-kaggle-plan")
MODE = os.environ.get("CYBERALLY_MODE", "run")  # run|dry-run
GENERATIONS = os.environ.get("CYBERALLY_GENERATIONS", "2")
CANDIDATES = os.environ.get("CYBERALLY_CANDIDATES", "4")
ITERS = os.environ.get("CYBERALLY_ITERS", "2")
EPS_PER_ITER = os.environ.get("CYBERALLY_EPS_PER_ITER", "2")
STEPS = os.environ.get("CYBERALLY_STEPS", "200")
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

EXPECTED_SCORER_SHA = "ec4026a3c81c2746253f306fd7add00a07f42fe13533b856fb6b4d01b8402fcd"

def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def ensure_scorer():
    scorer = Path("blue/results/event_time_rl/scorer.pkl")
    if scorer.exists() and file_sha(scorer) == EXPECTED_SCORER_SHA:
        return scorer
    # Prefer the pinned repo artifact archive (weights stay out of git; zip is tracked).
    archive = Path("blue/assets/dashboard-models.zip")
    if archive.exists():
        with zipfile.ZipFile(archive) as zf:
            member = "blue/results/event_time_rl/scorer.pkl"
            data = zf.read(member)
        if hashlib.sha256(data).hexdigest() != EXPECTED_SCORER_SHA:
            raise RuntimeError("scorer member in dashboard-models.zip has unexpected sha256")
        scorer.parent.mkdir(parents=True, exist_ok=True)
        scorer.write_bytes(data)
        return scorer
    # Fallback: any matching scorer attached under /kaggle/input.
    for candidate in Path("/kaggle/input").rglob("scorer.pkl"):
        if file_sha(candidate) == EXPECTED_SCORER_SHA:
            return candidate
    raise FileNotFoundError(
        "event_time_rl scorer.pkl missing and no matching artifact found in dashboard-models.zip or /kaggle/input"
    )

scorer = str(ensure_scorer())
print(f"[setup] scorer={scorer} sha256={file_sha(scorer)}", flush=True)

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
