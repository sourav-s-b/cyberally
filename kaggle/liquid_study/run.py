import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---- study config (override via Kaggle env variables) ----
EPOCHS = int(os.environ.get("CYBERALLY_EPOCHS", "160"))
BATCH_SEQS = int(os.environ.get("CYBERALLY_BATCH_SEQS", "25"))
THREADS = int(os.environ.get("CYBERALLY_THREADS", "4"))
DEMO_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_DEMO_SEEDS",
    " ".join(str(s) for s in range(8501, 8513))).split()]
EVAL_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_EVAL_SEEDS",
    " ".join(str(s) for s in range(8531, 8563))).split()]
RL_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_RL_SEEDS",
    " ".join(str(s) for s in range(8513, 8521))).split()]
RL_ITERS = int(os.environ.get("CYBERALLY_RL_ITERS", "6"))
RL_EPS_PER_ITER = int(os.environ.get("CYBERALLY_RL_EPS_PER_ITER", "4"))
RL_LR = float(os.environ.get("CYBERALLY_RL_LR", "1e-4"))
STEPS = int(os.environ.get("CYBERALLY_STEPS", "400"))
WORKERS = int(os.environ.get("CYBERALLY_EVAL_WORKERS", "4"))

WORK = Path("/kaggle/working/liquid_study")
OUT = Path("/kaggle/working/liquid_study_out")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, check=True):
    log("+ " + " ".join(str(c) for c in cmd))
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd])
    log(f"  done rc={r.returncode} in {time.time()-t0:.1f}s")
    if check and r.returncode != 0:
        raise SystemExit(r.returncode)
    return r.returncode


def has_code(p: Path) -> bool:
    return (p / "blue").exists() and (p / "loop_eval").exists()


# ---- locate attached dataset source ----
src = None
search_roots = [Path("/kaggle/input"), Path("/kaggle/working"), Path(".")]
for root in search_roots:
    if not root.exists():
        continue
    if has_code(root):
        src = root
        break
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        depth = len(dp.relative_to(root).parts)
        if depth > 6:
            dirnames[:] = []
            continue
        if has_code(dp):
            src = dp
            break
    if src:
        break
if src is None:
    raise SystemExit("Could not find cyberally source in /kaggle/input; attach the code dataset.")

repo = Path("/kaggle/working/cyberally")
if repo.exists():
    shutil.rmtree(repo)
shutil.copytree(src, repo, ignore=shutil.ignore_patterns(
    ".git", ".venv*", "__pycache__", "runs", "*.pyc"))
os.chdir(repo)
log(f"source={src} repo={repo}")
log(f"config: epochs={EPOCHS} demos={DEMO_SEEDS} eval={EVAL_SEEDS} "
    f"rl_seeds={RL_SEEDS} steps={STEPS}")

# ---- install CAGE4 / deps (same no-deps fix as evolution kernel) ----
cage = Path("cage-challenge-4")
if (cage / "setup.py").exists():
    run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4", "--no-deps"])
elif (cage / "CybORG" / "setup.py").exists():
    run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4/CybORG", "--no-deps"])
sys.path.insert(0, str((cage / "CybORG").resolve()))
sys.path.insert(0, str(cage.resolve()))
run([sys.executable, "-m", "pip", "install", "-q",
     "numpy", "scipy", "scikit-learn", "gym==0.26.2",
     "prettytable", "matplotlib"], check=False)
run([sys.executable, "-c",
     "import torch; from blue.core.wrapper import CC4MARLEnv; "
     "print('CAGE4 OK torch', torch.__version__)"])

WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# ---- 1) fresh teacher demos (seeds 8501+, stronger mix) ----
demos = WORK / "demos_8501_8512.npz"
run([sys.executable, "-u", "-m", "blue.training.collect_bc",
     "--seeds", *DEMO_SEEDS, "--steps", STEPS,
     "--mix", "lancer_v2,rr", "--workers", WORKERS,
     "--out", demos])


# ---- 2) BC: GRU vs Liquid fixed-dt vs Liquid event-dt, identical data/flags ----
def bc_train(name, agent, event_dt=False):
    out = WORK / "models" / name
    cmd = [sys.executable, "-u", "-m", "blue.training.bc",
           "--agent", agent, "--attn-layers", "1",
           "--demos", demos, "--epochs", EPOCHS,
           "--early-stop-patience", "25",
           "--batch-seqs", BATCH_SEQS, "--threads", THREADS,
           "--out", out]
    if event_dt:
        cmd.append("--event-dt")
    run(cmd)
    return out


models = {
    "liquid_dt_bc": bc_train("liquid_event_dt", "rnn_factorized_liquid", True),
    "gru_bc": bc_train("gru_fact_attn1", "rnn_factorized", False),
    "liquid_fixed_bc": bc_train("liquid_fixed_dt", "rnn_factorized_liquid", False),
}

# ---- 3) held-out native-reward evaluation of BC models ----
eval_bc = WORK / "eval_bc.json"
cmd = [sys.executable, "-u", "-m", "blue.training.liquid_study", "eval"]
for name, path in models.items():
    cmd += ["--model", f"{name}={path}"]
cmd += ["--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
        "--steps", STEPS, "--workers", WORKERS, "--out", eval_bc]
run(cmd)

# ---- 4) PPO fine-tune with shaped +/- rewards (training-only shaping) ----
rl_models = {}
for name, init_name in (("liquid_dt_rl", "liquid_dt_bc"),
                        ("gru_rl", "gru_bc")):
    out = WORK / "rl" / name
    run([sys.executable, "-u", "-m", "blue.training.liquid_study", "rl",
         "--init-model-dir", models[init_name], "--out", out,
         "--iters", RL_ITERS, "--eps-per-iter", RL_EPS_PER_ITER,
         "--steps", STEPS, "--train-seeds", *RL_SEEDS,
         "--red-modes", "discovery", "finite",
         "--lr", RL_LR, "--epochs", "2", "--minibatch", "256",
         "--threads", THREADS, "--shaping", "--seed", "0"])
    rl_models[name] = out

# ---- 5) held-out native-reward evaluation of RL models ----
eval_rl = WORK / "eval_rl.json"
cmd = [sys.executable, "-u", "-m", "blue.training.liquid_study", "eval"]
for name, path in rl_models.items():
    cmd += ["--model", f"{name}={path}"]
cmd += ["--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
        "--steps", STEPS, "--workers", WORKERS, "--out", eval_rl]
run(cmd)

# ---- 6) paired report vs GRU BC baseline ----
summary_json = OUT / "summary.json"
summary_md = OUT / "summary.md"
run([sys.executable, "-u", "-m", "blue.training.liquid_study", "report",
     "--inputs", eval_bc, eval_rl, "--baseline", "gru_bc",
     "--out", summary_json, "--markdown", summary_md])

# ---- copy compact artifacts ----
shutil.copy2(eval_bc, OUT / "eval_bc.json")
shutil.copy2(eval_rl, OUT / "eval_rl.json")
shutil.copy2(demos, OUT / demos.name)
if (demos.with_suffix(".json")).exists():
    shutil.copy2(demos.with_suffix(".json"), OUT / demos.with_suffix(".json").name)
for group, table in (("models", models), ("rl", rl_models)):
    for name, path in table.items():
        dst = OUT / group / name
        (dst / "0").mkdir(parents=True, exist_ok=True)
        for rel in ("0/agent.th", "bc_manifest.json", "liquid_rl_manifest.json"):
            p = Path(path) / rel
            if p.exists():
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
log("wrote artifacts to " + str(OUT))
if summary_md.exists():
    log("SUMMARY:\n" + summary_md.read_text())
run(["find", str(OUT), "-maxdepth", "4", "-type", "f"], check=False)
log("LIQUID STUDY COMPLETE")
