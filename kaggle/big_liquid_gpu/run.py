import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# ---- big Liquid GPU study config (override via env vars) ----
EPOCHS = int(os.environ.get("CYBERALLY_EPOCHS", "80"))
EARLY_STOP_PATIENCE = int(os.environ.get("CYBERALLY_EARLY_STOP_PATIENCE", "25"))
BATCH_SEQS = int(os.environ.get("CYBERALLY_BATCH_SEQS", "128"))
THREADS = int(os.environ.get("CYBERALLY_THREADS", "4"))
HIDDEN_DIM = int(os.environ.get("CYBERALLY_HIDDEN_DIM", "1024"))
SLOT_EMB = int(os.environ.get("CYBERALLY_SLOT_EMB", "512"))
ATTN_LAYERS = int(os.environ.get("CYBERALLY_ATTN_LAYERS", "4"))
ATTN_HEADS = int(os.environ.get("CYBERALLY_ATTN_HEADS", "8"))
ATTN_FF = int(os.environ.get("CYBERALLY_ATTN_FF", "2048"))
GRAD_CHECKPOINT = os.environ.get("CYBERALLY_GRAD_CHECKPOINT", "1") == "1"
DEMO_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_DEMO_SEEDS",
    " ".join(str(s) for s in range(8801, 8833))).split()]
RL_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_RL_SEEDS",
    " ".join(str(s) for s in range(8833, 8841))).split()]
EVAL_SEEDS = [int(x) for x in os.environ.get(
    "CYBERALLY_EVAL_SEEDS",
    " ".join(str(s) for s in range(8861, 8877))).split()]
RL_ITERS = int(os.environ.get("CYBERALLY_RL_ITERS", "2"))
RL_EPS_PER_ITER = int(os.environ.get("CYBERALLY_RL_EPS_PER_ITER", "4"))
RL_LR = float(os.environ.get("CYBERALLY_RL_LR", "1e-4"))
STEPS = int(os.environ.get("CYBERALLY_STEPS", "400"))
WORKERS = int(os.environ.get("CYBERALLY_EVAL_WORKERS", "4"))

WORK = Path("/kaggle/working/big_liquid_gpu")
OUT = Path("/kaggle/working/big_liquid_gpu_out")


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


class GpuSampler:
    def __init__(self, interval=5.0):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def _sample(self):
        queries = (
            "index,name,utilization.gpu,memory.used,memory.total,"
            "temperature.gpu,power.draw",
            "index,name,utilization.gpu,memory.used,memory.total",
        )
        text = None
        for fields in queries:
            try:
                text = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={fields}",
                     "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL, timeout=5)
                if text.strip():
                    break
            except Exception:
                continue
        if not text:
            return
        now = time.time()
        keys = ("utilization_gpu_pct", "memory_used_mb",
                "memory_total_mb", "temperature_c", "power_w")
        for line in text.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            rec = {"t": round(now, 2), "gpu": parts[0], "name": parts[1]}
            for key, raw in zip(keys, parts[2:]):
                try:
                    rec[key] = float(raw)
                except ValueError:
                    rec[key] = None
            self.samples.append(rec)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()
        return self.samples


def _summarize_gpu_samples(samples):
    by_gpu = {}
    for rec in samples:
        by_gpu.setdefault(rec.get("gpu", "?"), []).append(rec)
    summary = {}
    for gpu, rows in sorted(by_gpu.items()):
        def vals(key):
            return [r[key] for r in rows if r.get(key) is not None]
        util = vals("utilization_gpu_pct")
        mem = vals("memory_used_mb")
        power = vals("power_w")
        temp = vals("temperature_c")
        summary[gpu] = {
            "name": rows[0].get("name"),
            "n_samples": len(rows),
            "util_mean_pct": round(sum(util) / len(util), 1) if util else None,
            "util_max_pct": max(util) if util else None,
            "util_min_pct": min(util) if util else None,
            "util_mean_busy_pct": round(
                sum(u for u in util if u is not None) /
                max(1, sum(1 for u in util if u is not None)), 1)
            if util else None,
            "memory_used_max_mb": max(mem) if mem else None,
            "memory_total_mb": max(vals("memory_total_mb"))
            if vals("memory_total_mb") else None,
            "power_max_w": max(power) if power else None,
            "temperature_max_c": max(temp) if temp else None,
        }
    return summary


def _summarize_phase(sampler, phase, t0, t1):
    rows = [r for r in list(sampler.samples)
            if t0 <= r.get("t", 0.0) <= t1]
    summary = _summarize_gpu_samples(rows)
    log(f"gpu phase={phase} elapsed={t1-t0:.1f}s "
        f"summary={json.dumps(summary)}")
    return {"phase": phase, "start": round(t0, 2),
            "end": round(t1, 2), "summary": summary}


# ---- locate attached dataset source ----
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
log(f"config: hidden={HIDDEN_DIM} slot_emb={SLOT_EMB} "
    f"attn_layers={ATTN_LAYERS} attn_heads={ATTN_HEADS} attn_ff={ATTN_FF} "
    f"batch_seqs={BATCH_SEQS} epochs={EPOCHS} grad_checkpoint={GRAD_CHECKPOINT} "
    f"demos={len(DEMO_SEEDS)} eval={len(EVAL_SEEDS)} rl_iters={RL_ITERS}")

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
     "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
     "'available', torch.cuda.is_available(), "
     "'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); "
     "assert torch.cuda.is_available(), 'CUDA GPU required for big Liquid run'"])

athena_dir = repo / "blue/results/models/bc_fact_attn1_20261002"
if not (athena_dir / "0/agent.th").exists():
    for p in Path("/kaggle/input").rglob("bc_fact_attn1_20261002"):
        if (p / "0/agent.th").exists():
            athena_dir = p
            break
if not (athena_dir / "0/agent.th").exists():
    raise SystemExit("Athena checkpoint not found in attached dataset")
log(f"athena_dir={athena_dir}")

WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

# Parameter count report
run([sys.executable, "-u", "-c", (
    "from types import SimpleNamespace as SN; "
    "from blue.policies.liquid import LiquidFactorizedAgent; "
    f"a = LiquidFactorizedAgent(872, SN(hidden_dim={HIDDEN_DIM}, "
    f"n_actions=155, n_agents=5, use_rnn=True, attn_layers={ATTN_LAYERS}, "
    f"slot_emb={SLOT_EMB}, attn_heads={ATTN_HEADS}, attn_ff={ATTN_FF})); "
    "print('actor_params', sum(p.numel() for p in a.parameters()))")])

# ---- fresh demos (mixed red opponents + mixed teachers) ----
demos = WORK / "demos_big.npz"
run([sys.executable, "-u", "-m", "blue.training.collect_bc",
     "--seeds", *DEMO_SEEDS, "--steps", STEPS,
     "--mix", "lancer_v2,rr", "--red-mix", "discovery,finite",
     "--workers", WORKERS, "--out", demos])

# ---- big Liquid BC on GPU ----
bc_out = WORK / "models" / "big_liquid_bc"
cmd = [sys.executable, "-u", "-m", "blue.training.bc",
       "--agent", "rnn_factorized_liquid",
       "--hidden-dim", str(HIDDEN_DIM),
       "--slot-emb", str(SLOT_EMB),
       "--attn-layers", str(ATTN_LAYERS),
       "--attn-heads", str(ATTN_HEADS),
       "--attn-ff", str(ATTN_FF),
       "--event-dt", "--demos", str(demos),
       "--epochs", str(EPOCHS),
       "--early-stop-patience", str(EARLY_STOP_PATIENCE),
       "--batch-seqs", str(BATCH_SEQS),
       "--threads", str(THREADS),
       "--device", "cuda",
       "--seed", "0", "--out", str(bc_out)]
if GRAD_CHECKPOINT:
    cmd.append("--grad-checkpoint")

gpu_sampler = GpuSampler(interval=5.0).start()
gpu_phases = []
bc_log = OUT / "bc_train.log"
with open(bc_log, "w") as lf:
    log("+ " + " ".join(str(c) for c in cmd) + f"  (log -> {bc_log})")
    phase_t0 = time.time()
    proc = subprocess.Popen([str(c) for c in cmd],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="")
        lf.write(line)
    rc = proc.wait()
    log(f"  done rc={rc} in {time.time()-phase_t0:.1f}s")
gpu_phases.append(_summarize_phase(gpu_sampler, "bc_train",
                                   phase_t0, time.time()))
if rc != 0:
    gpu_sampler.stop()
    raise SystemExit(rc)

# ---- optional big Liquid PPO on GPU ----
rl_out = WORK / "rl" / "big_liquid_rl"
rl_ok = False
if RL_ITERS > 0:
    rl_cmd = [sys.executable, "-u", "-m", "blue.training.liquid_study", "rl",
              "--init-model-dir", str(bc_out), "--out", str(rl_out),
              "--device", "cuda", "--threads", str(THREADS),
              "--iters", str(RL_ITERS),
              "--eps-per-iter", str(RL_EPS_PER_ITER),
              "--steps", str(STEPS), "--train-seeds", *RL_SEEDS,
              "--red-modes", "discovery", "finite",
              "--lr", str(RL_LR), "--epochs", "2",
              "--minibatch", "256", "--shaping", "--seed", "0"]
    log("+ " + " ".join(str(c) for c in rl_cmd))
    phase_t0 = time.time()
    r = subprocess.run([str(c) for c in rl_cmd])
    log(f"  done rc={r.returncode} in {time.time()-phase_t0:.1f}s")
    gpu_phases.append(_summarize_phase(gpu_sampler, "rl_train",
                                       phase_t0, time.time()))
    rl_ok = r.returncode == 0 and (rl_out / "0" / "agent.th").exists()
    if not rl_ok:
        log("WARNING: big Liquid RL failed or produced no checkpoint; "
            "continuing with BC-only evaluation")

# ---- held-out native-reward evaluation ----
eval_big_bc = WORK / "eval_big_bc.json"
phase_t0 = time.time()
run([sys.executable, "-u", "-m", "blue.training.liquid_study", "eval",
     "--model", f"big_liquid_bc={bc_out}",
     "--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
     "--steps", STEPS, "--device", "cuda", "--workers", "1",
     "--out", eval_big_bc])
gpu_phases.append(_summarize_phase(gpu_sampler, "eval_big_bc_gpu",
                                   phase_t0, time.time()))

eval_inputs = [eval_big_bc]
if rl_ok:
    eval_big_rl = WORK / "eval_big_rl.json"
    phase_t0 = time.time()
    run([sys.executable, "-u", "-m", "blue.training.liquid_study", "eval",
         "--model", f"big_liquid_rl={rl_out}",
         "--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
         "--steps", STEPS, "--device", "cuda", "--workers", "1",
         "--out", eval_big_rl])
    gpu_phases.append(_summarize_phase(gpu_sampler, "eval_big_rl_gpu",
                                       phase_t0, time.time()))
    eval_inputs.append(eval_big_rl)

gpu_samples = gpu_sampler.stop()
gpu_summary = _summarize_gpu_samples(gpu_samples)
log(f"gpu sampler overall summary: {json.dumps(gpu_summary)}")

eval_athena = WORK / "eval_athena.json"
run([sys.executable, "-u", "-m", "blue.training.liquid_study", "eval",
     "--model", f"athena={athena_dir}",
     "--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
     "--steps", STEPS, "--device", "cpu", "--workers", str(WORKERS),
     "--out", eval_athena])
eval_inputs.append(eval_athena)

eval_baselines = WORK / "eval_baselines.json"
run([sys.executable, "-u", "-m", "blue.training.liquid_study", "baselines",
     "--name", "sleep", "masked_random", "round_robin",
     "suspicion_sweep",
     "--seeds", *EVAL_SEEDS, "--red-modes", "discovery", "finite",
     "--steps", STEPS, "--workers", str(WORKERS),
     "--out", eval_baselines])
eval_inputs.append(eval_baselines)

reports = {}
for baseline in ("athena", "big_liquid_bc", "sleep"):
    sj = WORK / f"summary_vs_{baseline}.json"
    sm = WORK / f"summary_vs_{baseline}.md"
    run([sys.executable, "-u", "-m", "blue.training.liquid_study", "report",
         "--inputs", *eval_inputs, "--baseline", baseline,
         "--out", sj, "--markdown", sm])
    reports[baseline] = {"json": str(sj), "markdown": str(sm)}

# ---- copy artifacts ----
for src_path, name in ((eval_big_bc, "eval_big_bc.json"),
                       (eval_athena, "eval_athena.json"),
                       (eval_baselines, "eval_baselines.json")):
    shutil.copy2(src_path, OUT / name)
if rl_ok:
    shutil.copy2(eval_big_rl, OUT / "eval_big_rl.json")
shutil.copy2(demos, OUT / demos.name)
if demos.with_suffix(".json").exists():
    shutil.copy2(demos.with_suffix(".json"),
                 OUT / demos.with_suffix(".json").name)
for baseline, rep in reports.items():
    shutil.copy2(rep["json"], OUT / f"summary_vs_{baseline}.json")
    shutil.copy2(rep["markdown"], OUT / f"summary_vs_{baseline}.md")

for name, path in (("big_liquid_bc", bc_out),
                   ("big_liquid_rl", rl_out if rl_ok else None)):
    if path is None:
        continue
    dst = OUT / "models" / name
    (dst / "0").mkdir(parents=True, exist_ok=True)
    for rel in ("0/agent.th", "bc_manifest.json",
                "liquid_rl_manifest.json"):
        p = Path(path) / rel
        if p.exists():
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)

# ---- GPU evidence report ----
def _load_json(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}

bc_manifest = _load_json(bc_out / "bc_manifest.json")
rl_manifest = _load_json(rl_out / "liquid_rl_manifest.json")
gpu_report = {
    "config": {
        "hidden_dim": HIDDEN_DIM, "slot_emb": SLOT_EMB,
        "attn_layers": ATTN_LAYERS, "attn_heads": ATTN_HEADS,
        "attn_ff": ATTN_FF, "batch_seqs": BATCH_SEQS,
        "epochs": EPOCHS, "grad_checkpoint": GRAD_CHECKPOINT,
        "event_dt": True, "demos": len(DEMO_SEEDS),
        "eval_seeds": EVAL_SEEDS, "rl_iters": RL_ITERS,
        "rl_completed": rl_ok,
    },
    "sampler_summary": gpu_summary,
    "sampler_phases": gpu_phases,
    "sampler_samples": gpu_samples,
    "bc_manifest_gpu": {
        k: bc_manifest.get(k) for k in
        ("cuda_device_name", "gpu_peak_allocated_mb",
         "gpu_peak_reserved_mb", "elapsed_s", "device")
    },
    "rl_manifest_gpu": {
        k: rl_manifest.get(k) for k in
        ("gpu_peak_allocated_mb", "gpu_peak_reserved_mb",
         "device", "elapsed_s")
    } if rl_manifest else None,
}
(OUT / "gpu_report.json").write_text(json.dumps(gpu_report, indent=2) + "\n")
log("GPU REPORT:\n" + json.dumps(
    {k: v for k, v in gpu_report.items() if k != "sampler_samples"},
    indent=2))
log("wrote artifacts to " + str(OUT))
for baseline, rep in reports.items():
    md = Path(rep["markdown"])
    if md.exists():
        log(f"SUMMARY vs {baseline}:\n" + md.read_text())
run(["find", str(OUT), "-maxdepth", "4", "-type", "f"], check=False)
log("BIG LIQUID GPU COMPLETE")
