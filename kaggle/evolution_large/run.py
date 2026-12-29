import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---- larger paired-episode evolution config (override via env vars) ----
GENERATIONS = int(os.environ.get("CYBERALLY_GENERATIONS", "3"))
ITERS = int(os.environ.get("CYBERALLY_ITERS", "6"))
EPS_PER_ITER = int(os.environ.get("CYBERALLY_EPS_PER_ITER", "4"))
STEPS = int(os.environ.get("CYBERALLY_STEPS", "400"))
THREADS = int(os.environ.get("CYBERALLY_THREADS", "4"))
ARCH = os.environ.get("CYBERALLY_ARCH", "fixed")
TRAINING_RNGS = [int(x) for x in os.environ.get(
    "CYBERALLY_TRAINING_RNGS", "0").split()]
CYCLE_PREFIX = os.environ.get("CYBERALLY_CYCLE_PREFIX", "kaggle-g4")
TRAIN_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_TRAIN_SEEDS", "8201 8202 8203 8204").split()]
NEW_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_NEW_SEEDS",
    " ".join(str(s) for s in range(8205, 8213))).split()]
OLD_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_OLD_SEEDS",
    " ".join(str(s) for s in range(8213, 8221))).split()]
RETENTION_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_RETENTION_SEEDS",
    " ".join(str(s) for s in range(8221, 8229))).split()]
SEED_OFFSET_STEP = int(os.environ.get("CYBERALLY_SEED_OFFSET_STEP", "30"))
RETENTION_GATE = os.environ.get("CYBERALLY_RETENTION_GATE", "credible")
MAX_REGRESSION = float(os.environ.get("CYBERALLY_MAX_REGRESSION", "10.0"))
MANIFEST_DIR = "/kaggle/working/closed_loop"
OUT = Path("/kaggle/working/evolution_large_out")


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


print("[debug] /kaggle/input:", flush=True)
for p in (sorted(Path("/kaggle/input").glob("*"))
          if Path("/kaggle/input").exists() else []):
    print("  -", p, "->",
          [x.name for x in sorted(p.glob("*"))[:10]], flush=True)

# ---- locate source ----
src = None
for root in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
    if not root.exists():
        continue
    if has_code(root):
        src = root
        break
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        if len(dp.relative_to(root).parts) > 5:
            dirnames[:] = []
            continue
        if has_code(dp):
            src = dp
            break
    if src:
        break
if src is None:
    raise SystemExit(
        "Could not find source code in /kaggle/input. Attach "
        "cyberally-evolution-code dataset.")

work = Path("/kaggle/working/cyberally")
if work.exists():
    shutil.rmtree(work)
shutil.copytree(src, work, ignore=shutil.ignore_patterns(
    ".git", ".venv*", "__pycache__", "runs", "*.pyc"))
os.chdir(work)
_sc = work / "SOURCE_COMMIT"
if _sc.exists():
    os.environ["CYBERALLY_SOURCE_COMMIT"] = _sc.read_text().strip()
log(f"source={src} work={work}")
log(f"config: generations={GENERATIONS} iters={ITERS} "
    f"eps_per_iter={EPS_PER_ITER} threads={THREADS}")
log(f"seed plan: train={TRAIN_SEEDS} new={NEW_SEEDS} old={OLD_SEEDS} "
    f"retention={RETENTION_SEEDS} offset_step={SEED_OFFSET_STEP}")
log(f"gate: retention_gate={RETENTION_GATE} "
    f"max_regression={MAX_REGRESSION}")

# ---- install deps ----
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
     "from blue.core.wrapper import CC4MARLEnv; print('CAGE4 OK')"])

scorer = "blue/results/event_time_rl/scorer.pkl"
if not Path(scorer).exists():
    for p in Path("/kaggle/input").rglob("scorer.pkl"):
        scorer = str(p)
        break
log(f"scorer={scorer}")

# ---- run larger paired-episode evolution ----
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
    "--train-seeds", *[str(s) for s in TRAIN_SEEDS],
    "--new-eval-seeds", *[str(s) for s in NEW_SEEDS],
    "--old-eval-seeds", *[str(s) for s in OLD_SEEDS],
    "--retention-seeds", *[str(s) for s in RETENTION_SEEDS],
    "--seed-offset-step", str(SEED_OFFSET_STEP),
    "--retention-gate", RETENTION_GATE,
    "--max-regression", str(MAX_REGRESSION),
]
t0 = time.time()
run(cmd)
log(f"evolution finished in {time.time()-t0:.1f}s")

# ---- retention / gate sensitivity analysis ----
def gate_decision(dec, *, max_regression, retention_gate,
                  min_new_lower_bound=0.0):
    reasons = []
    new = dec.get("new") or {}
    old = dec.get("old") or {}
    ret = dec.get("retention") or {}
    new_ci = new.get("bootstrap_95") or [0.0, 0.0]
    if new_ci[0] <= min_new_lower_bound:
        reasons.append("new_lower_bound")
    if old.get("mean", 0.0) < -max_regression:
        reasons.append("old_regression")
    ret_ci = ret.get("bootstrap_95") or [0.0, 0.0]
    if retention_gate == "mean":
        if ret.get("mean", 0.0) < -max_regression:
            reasons.append("retention_regression")
    else:
        if (ret.get("mean", 0.0) < -max_regression
                and ret_ci[1] < 0):
            reasons.append("credible_retention_regression")
    return ("promote" if not reasons else "reject"), reasons


def build_retention_analysis(manifest_dir: str, prefix: str, config: dict):
    root = Path(manifest_dir)
    evo_path = root / f"{prefix}_evolution.json"
    evo = json.loads(evo_path.read_text()) if evo_path.exists() else {}
    analysis = {
        "config": config,
        "generations": [],
        "gate_sensitivity": [],
    }
    for round_rec in evo.get("rounds", []):
        mp = Path(round_rec.get("manifest_path", ""))
        if not mp.exists():
            continue
        manifest = json.loads(mp.read_text())
        gen_entry = {
            "generation": round_rec.get("generation"),
            "cycle_id": round_rec.get("cycle_id"),
            "status": manifest.get("status"),
            "promoted": manifest.get("promoted"),
            "primary_gate": manifest.get("gate"),
            "candidates": [],
        }
        for dec in manifest.get("decisions", []):
            entry = {
                "candidate_id": dec.get("candidate_id"),
                "decision": dec.get("decision"),
                "rationale": dec.get("rationale"),
                "new": dec.get("new"),
                "old": dec.get("old"),
                "retention": dec.get("retention"),
            }
            gen_entry["candidates"].append(entry)
            for gate in ("mean", "credible"):
                for thr in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
                    verdict, reasons = gate_decision(
                        dec, max_regression=thr, retention_gate=gate)
                    analysis["gate_sensitivity"].append({
                        "generation": round_rec.get("generation"),
                        "candidate_id": dec.get("candidate_id"),
                        "retention_gate": gate,
                        "max_regression": thr,
                        "decision": verdict,
                        "reasons": reasons,
                    })
        analysis["generations"].append(gen_entry)
    return analysis


config = {
    "cycle_prefix": CYCLE_PREFIX, "generations": GENERATIONS,
    "iters": ITERS, "eps_per_iter": EPS_PER_ITER, "steps": STEPS,
    "threads": THREADS, "arch": ARCH,
    "training_rngs": TRAINING_RNGS,
    "seed_plan_base": {
        "train": TRAIN_SEEDS, "new": NEW_SEEDS,
        "old": OLD_SEEDS, "retention": RETENTION_SEEDS},
    "seed_offset_step": SEED_OFFSET_STEP,
    "retention_gate": RETENTION_GATE,
    "max_regression": MAX_REGRESSION,
}
analysis = build_retention_analysis(MANIFEST_DIR, CYCLE_PREFIX, config)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "retention_analysis.json").write_text(
    json.dumps(analysis, indent=2) + "\n")

# Human-readable retention analysis.
lines = ["# Larger paired-episode evolution retention analysis", "",
         f"primary retention gate: {RETENTION_GATE}, "
         f"max regression: {MAX_REGRESSION}", ""]
for gen in analysis["generations"]:
    lines.append(f"## Generation {gen['generation']} "
                 f"({gen['cycle_id']}): {gen['status']}")
    for cand in gen["candidates"]:
        lines.append(f"- candidate `{cand['candidate_id']}` -> "
                     f"{cand['decision']}: {cand['rationale']}")
        for suite in ("new", "old", "retention"):
            st = cand.get(suite) or {}
            ci = st.get("bootstrap_95") or [0, 0]
            lines.append(
                f"  - {suite}: n_pairs={st.get('n_pairs')} "
                f"mean={st.get('mean', 0.0):+.2f} "
                f"95% CI [{ci[0]:+.2f},{ci[1]:+.2f}]")
            by_red = st.get("by_red") or {}
            for red, rs in by_red.items():
                rci = rs.get("bootstrap_95") or [0, 0]
                lines.append(
                    f"    - {red}: n={rs.get('n_pairs')} "
                    f"mean={rs.get('mean', 0.0):+.2f} "
                    f"95% CI [{rci[0]:+.2f},{rci[1]:+.2f}]")
    lines.append("")
lines.append("## Sensitivity")
for gate in ("mean", "credible"):
    lines.append(f"### retention gate = {gate}")
    for thr in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
        rows = [r for r in analysis["gate_sensitivity"]
                if r["retention_gate"] == gate
                and r["max_regression"] == thr]
        summary = ", ".join(
            f"g{r['generation']}={r['decision']}" for r in rows)
        lines.append(f"- max_regression={thr:g}: {summary}")
    lines.append("")
md = "\n".join(lines)
(OUT / "retention_analysis.md").write_text(md + "\n")
log("RETENTION ANALYSIS:\n" + md)

# ---- copy key outputs (weights kept, checkpoint.pt omitted) ----
manifest = Path(MANIFEST_DIR)
if manifest.exists():
    dst = OUT / "closed_loop"
    shutil.copytree(manifest, dst, dirs_exist_ok=True)
    for p in list(dst.rglob("checkpoint.pt")):
        p.unlink()
for p in Path(MANIFEST_DIR).glob("*_evolution.json"):
    shutil.copy2(p, OUT / p.name)
log("wrote artifacts to " + str(OUT))
run(["find", str(OUT), "-maxdepth", "3", "-type", "f"], check=False)
log("EVOLUTION LARGE COMPLETE")
