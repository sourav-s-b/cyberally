import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---- stronger event-time study config (override via env vars) ----
EPOCHS = int(os.environ.get("CYBERALLY_EPOCHS", "180"))
BATCH_SEQS = int(os.environ.get("CYBERALLY_BATCH_SEQS", "25"))
THREADS = int(os.environ.get("CYBERALLY_THREADS", "4"))
DEMO_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_DEMO_SEEDS",
    " ".join(str(s) for s in range(8663, 8687))).split()]
RL_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_RL_SEEDS",
    " ".join(str(s) for s in range(8687, 8699))).split()]
EVAL_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_EVAL_SEEDS",
    " ".join(str(s) for s in range(8711, 8743))).split()]
RL_ITERS = int(os.environ.get("CYBERALLY_RL_ITERS", "8"))
RL_EPS_PER_ITER = int(os.environ.get("CYBERALLY_RL_EPS_PER_ITER", "4"))
RL_LR = float(os.environ.get("CYBERALLY_RL_LR", "1e-4"))
STEPS = int(os.environ.get("CYBERALLY_STEPS", "400"))
WORKERS = int(os.environ.get("CYBERALLY_EVAL_WORKERS", "4"))

WORK = Path("/kaggle/working/eventdt_strengthen")
OUT = Path("/kaggle/working/eventdt_strengthen_out")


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


src = None
for root in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
    if not root.exists():
        continue
    if has_code(root):
        src = root
        break
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        if len(dp.relative_to(root).parts) > 6:
            dirnames[:] = []
            continue
        if has_code(dp):
            src = dp
            break
    if src:
        break
if src is None:
    raise SystemExit("Could not find cyberally source in /kaggle/input")

repo = Path("/kaggle/working/cyberally")
if repo.exists():
    shutil.rmtree(repo)
shutil.copytree(src, repo, ignore=shutil.ignore_patterns(
    ".git", ".venv*", "__pycache__", "runs", "*.pyc"))
os.chdir(repo)
_sc = repo / "SOURCE_COMMIT"
if _sc.exists():
    os.environ["CYBERALLY_SOURCE_COMMIT"] = _sc.read_text().strip()
log(f"source={src} repo={repo}")
log(f"config: epochs={EPOCHS} demos={DEMO_SEEDS} eval={EVAL_SEEDS} "
    f"rl_seeds={RL_SEEDS} steps={STEPS}")

cage = Path("cage-challenge-4")
if (cage / "setup.py").exists():
    run([sys.executable, "-m", "pip", "install", "-q", "-e",
         "cage-challenge-4", "--no-deps"])
elif (cage / "CybORG" / "setup.py").exists():
    run([sys.executable, "-m", "pip", "install", "-q", "-e",
         "cage-challenge-4/CybORG", "--no-deps"])
sys.path.insert(0, str((cage / "CybORG").resolve()))
sys.path.insert(0, str(cage.resolve()))
run([sys.executable, "-m", "pip", "install", "-q",
     "numpy", "scipy", "scikit-learn", "gym==0.26.2",
     "prettytable", "matplotlib"], check=False)
run([sys.executable, "-c",
     "import torch; from blue.core.wrapper import CC4MARLEnv; "
     "print('CAGE4 OK torch', torch.__version__)"])

athena_dir = repo / "blue/results/models/bc_fact_attn1_20261002"
if not (athena_dir / "0/agent.th").exists():
    for p in Path("/kaggle/input").rglob("bc_fact_attn1_20261002"):
        if (p / "0/agent.th").exists():
            athena_dir = p
            break
if not (athena_dir / "0/agent.th").exists():
    raise SystemExit("Athena checkpoint not found")

WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

demos = WORK / "demos_8663_8686.npz"
run([sys.executable, "-u", "-m", "blue.training.collect_bc",
     "--seeds", *DEMO_SEEDS, "--steps", STEPS,
     "--mix", "lancer_v2,rr", "--red-mix", "discovery,finite",
     "--workers", WORKERS, "--out", demos])


def bc_train(name, event_dt):
    out = WORK / "models" / name
    cmd = [sys.executable, "-u", "-m", "blue.training.bc",
           "--agent", "rnn_factorized_liquid", "--attn-layers", "1",
           "--demos", demos, "--epochs", EPOCHS,
           "--early-stop-patience", "30",
           "--batch-seqs", BATCH_SEQS, "--threads", THREADS,
           "--seed", "0", "--out", out]
    if event_dt:
        cmd.append("--event-dt")
    run(cmd)
    return out


bc_models = {
    "liquid_dt_bc": bc_train("liquid_event_dt", True),
    "liquid_fixed_bc": bc_train("liquid_fixed_dt", False),
}

eval_bc = WORK / "eval_bc.json"
cmd = [sys.executable, "-u", "-m", "blue.training.liquid_study", "eval"]
for name, path in bc_models.items():
    cmd += ["--model", f"{name}={path}"]
cmd += ["--model", f"athena={athena_dir}"]
cmd += ["--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
        "--steps", STEPS, "--workers", WORKERS, "--out", eval_bc]
run(cmd)

rl_models = {}
for name, init_name in (("liquid_dt_rl", "liquid_dt_bc"),
                        ("liquid_fixed_rl", "liquid_fixed_bc")):
    out = WORK / "rl" / name
    run([sys.executable, "-u", "-m", "blue.training.liquid_study", "rl",
         "--init-model-dir", bc_models[init_name], "--out", out,
         "--iters", RL_ITERS, "--eps-per-iter", RL_EPS_PER_ITER,
         "--steps", STEPS, "--train-seeds", *RL_SEEDS,
         "--red-modes", "discovery", "finite",
         "--lr", RL_LR, "--epochs", "2", "--minibatch", "256",
         "--threads", THREADS, "--shaping", "--seed", "0"])
    rl_models[name] = out

eval_rl = WORK / "eval_rl.json"
cmd = [sys.executable, "-u", "-m", "blue.training.liquid_study", "eval"]
for name, path in rl_models.items():
    cmd += ["--model", f"{name}={path}"]
cmd += ["--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
        "--steps", STEPS, "--workers", WORKERS, "--out", eval_rl]
run(cmd)

eval_baselines = WORK / "eval_baselines.json"
run([sys.executable, "-u", "-m", "blue.training.liquid_study", "baselines",
     "--name", "sleep", "masked_random", "round_robin",
     "suspicion_sweep",
     "--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
     "--steps", STEPS, "--workers", WORKERS, "--out", eval_baselines])

all_inputs = [eval_bc, eval_rl, eval_baselines]
reports = {}
for baseline in ("liquid_fixed_bc", "liquid_dt_bc", "athena", "liquid_dt_rl"):
    sj = WORK / f"summary_vs_{baseline}.json"
    sm = WORK / f"summary_vs_{baseline}.md"
    run([sys.executable, "-u", "-m", "blue.training.liquid_study", "report",
         "--inputs", *all_inputs, "--baseline", baseline,
         "--out", sj, "--markdown", sm])
    reports[baseline] = {"json": str(sj), "markdown": str(sm)}

for src_path, name in ((eval_bc, "eval_bc.json"),
                       (eval_rl, "eval_rl.json"),
                       (eval_baselines, "eval_baselines.json")):
    shutil.copy2(src_path, OUT / name)
shutil.copy2(demos, OUT / demos.name)
if demos.with_suffix(".json").exists():
    shutil.copy2(demos.with_suffix(".json"),
                 OUT / demos.with_suffix(".json").name)
for baseline, rep in reports.items():
    shutil.copy2(rep["json"], OUT / f"summary_vs_{baseline}.json")
    shutil.copy2(rep["markdown"], OUT / f"summary_vs_{baseline}.md")
for group, table in (("models", bc_models), ("rl", rl_models)):
    for name, path in table.items():
        dst = OUT / group / name
        (dst / "0").mkdir(parents=True, exist_ok=True)
        for rel in ("0/agent.th", "bc_manifest.json",
                    "liquid_rl_manifest.json"):
            p = Path(path) / rel
            if p.exists():
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)

log("wrote artifacts to " + str(OUT))
for baseline, rep in reports.items():
    md = Path(rep["markdown"])
    if md.exists():
        log(f"SUMMARY vs {baseline}:\n" + md.read_text())
run(["find", str(OUT), "-maxdepth", "4", "-type", "f"], check=False)
log("EVENT-DT STRENGTHEN COMPLETE")
