import os, shutil, subprocess, sys, time
from pathlib import Path

# ---- config (override via Kaggle env/secrets) ----
GENERATIONS = int(os.environ.get("CYBERALLY_GENERATIONS", "3"))
ITERS = int(os.environ.get("CYBERALLY_ITERS", "6"))
EPS_PER_ITER = int(os.environ.get("CYBERALLY_EPS_PER_ITER", "4"))
STEPS = int(os.environ.get("CYBERALLY_STEPS", "400"))
THREADS = int(os.environ.get("CYBERALLY_THREADS", "4"))
ARCH = os.environ.get("CYBERALLY_ARCH", "fixed")
SEED = os.environ.get("CYBERALLY_TRAINING_RNGS", "0")
TRAINING_RNGS = [int(x) for x in SEED.split()]
CYCLE_PREFIX = os.environ.get("CYBERALLY_CYCLE_PREFIX", "kaggle-g3")
MANIFEST_DIR = "/kaggle/working/closed_loop"

print("[debug] /kaggle/input:", flush=True)
for p in sorted(Path("/kaggle/input").glob("*")) if Path("/kaggle/input").exists() else []:
    print("  -", p, "->", [x.name for x in sorted(p.glob("*"))[:10]], flush=True)

# ---- locate code ----
def has_code(p: Path) -> bool:
    return (p / "blue").exists() and (p / "loop_eval").exists()

src = None
search_roots = [Path("/kaggle/input"), Path("/kaggle/working"), Path(".")]
for root in search_roots:
    if not root.exists():
        continue
    if has_code(root):
        src = root
        break
    # walk a few levels deep
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        # prune deep/noisy dirs
        depth = len(dp.relative_to(root).parts)
        if depth > 5:
            dirnames[:] = []
            continue
        if has_code(dp):
            src = dp
            break
    if src:
        break

if src is None:
    print("[error] Could not find source code. /kaggle/input tree:", flush=True)
    for p in Path("/kaggle/input").rglob("*") if Path("/kaggle/input").exists() else []:
        print("  ", p, flush=True)
        if len(str(p)) > 500:
            break
    raise SystemExit("Could not find source code in /kaggle/input. Attach cyberally-evolution-code dataset.")

work = Path("/kaggle/working/cyberally")
if work.exists():
    shutil.rmtree(work)
shutil.copytree(src, work, ignore=shutil.ignore_patterns(".git", ".venv*", "__pycache__", "runs", "*.pyc"))
os.chdir(work)
print(f"[setup] source={src} work={work}", flush=True)

# ---- install deps ----
def run(cmd, check=True):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if check and r.returncode != 0:
        raise SystemExit(r.returncode)
    return r.returncode

# install CAGE4 / CybORG (no-deps: upstream pins old torch incompatible with Kaggle Python)
cage = Path("cage-challenge-4")
if (cage / "setup.py").exists():
    run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4", "--no-deps"])
elif (cage / "CybORG" / "setup.py").exists():
    run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4/CybORG", "--no-deps"])
# fallbacks for imports
sys.path.insert(0, str((cage / "CybORG").resolve()))
sys.path.insert(0, str(cage.resolve()))

# deps (torch usually preinstalled on Kaggle; don't downgrade it)
run([sys.executable, "-m", "pip", "install", "-q", "numpy", "scipy", "scikit-learn", "gym==0.26.2", "prettytable", "matplotlib"], check=False)

# ---- smoke check ----
run([sys.executable, "-c", "from blue.core.wrapper import CC4MARLEnv; print('CAGE4 OK')"])

scorer = "blue/results/event_time_rl/scorer.pkl"
if not Path(scorer).exists():
    for p in Path("/kaggle/input").rglob("scorer.pkl"):
        scorer = str(p)
        break
print(f"[setup] scorer={scorer}", flush=True)

# ---- run evolution ----
cmd = [
    sys.executable, "-u", "-m", "loop_eval.closed_loop", "evolve",
    "--cycle-prefix", CYCLE_PREFIX,
    "--generations", str(GENERATIONS),
    "--arch", ARCH,
    "--training-rngs", *[str(x) for x in TRAINING_RNGS],
    "--scorer", scorer,
    "--steps", str(STEPS),
    "--threads", str(THREADS),
    "--iters", str(ITERS),
    "--eps-per-iter", str(EPS_PER_ITER),
    "--manifest-dir", MANIFEST_DIR,
    "--train-seeds", "8465", "8466", "8467", "8468",
    "--new-eval-seeds", "8417", "8418",
    "--old-eval-seeds", "8419", "8420",
    "--retention-seeds", "8421", "8422",
]
print("[run] starting scripted evolution", flush=True)
t0 = time.time()
run(cmd)
print(f"[done] evolution finished in {time.time()-t0:.1f}s", flush=True)

# ---- copy key outputs ----
out = Path("/kaggle/working/evolution_out")
out.mkdir(parents=True, exist_ok=True)
manifest = Path(MANIFEST_DIR)
if manifest.exists():
    shutil.copytree(manifest, out / "closed_loop", dirs_exist_ok=True)
for p in Path(MANIFEST_DIR).glob("*_evolution.json"):
    shutil.copy2(p, out / p.name)
print("[done] outputs copied to /kaggle/working/evolution_out", flush=True)
run(["find", "/kaggle/working/evolution_out", "-maxdepth", "3", "-type", "f"], check=False)
