import hashlib, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

REPO = "https://github.com/sourav-s-b/cyberally.git"
BRANCH = os.environ.get("CYBERALLY_BRANCH", "blue/closed-loop-llm-kaggle-plan")
MODE = os.environ.get("CYBERALLY_MODE", "run")  # run|dry-run
GENERATIONS = os.environ.get("CYBERALLY_GENERATIONS", "4")
CANDIDATES = os.environ.get("CYBERALLY_CANDIDATES", "1")
ITERS = os.environ.get("CYBERALLY_ITERS", "50")
EPS_PER_ITER = os.environ.get("CYBERALLY_EPS_PER_ITER", "8")
STEPS = os.environ.get("CYBERALLY_STEPS", "200")
THREADS = os.environ.get("CYBERALLY_THREADS", "2")
ARCH = os.environ.get("CYBERALLY_ARCH", "fixed")
SEED = os.environ.get("CYBERALLY_TRAINING_RNGS", "0")
TRAINING_RNGS = SEED.split()
# LLM candidate loop stays off until a single fixed config reliably beats untrained.
CANDIDATE_PROVIDER = os.environ.get(
    "CYBERALLY_CANDIDATE_PROVIDER", "deterministic"
)
DEVICE = os.environ.get("CYBERALLY_DEVICE", "cuda" if MODE == "run" else "cpu")
# Default 1 shifts every generation's whole seed block so train/eval seeds
# never repeat across generations.
SEED_HOLD_GENERATIONS = os.environ.get("CYBERALLY_SEED_HOLD_GENERATIONS", "1")
OLLAMA_MODEL = os.environ.get("CYBERALLY_OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_ENDPOINT = os.environ.get("CYBERALLY_OLLAMA_ENDPOINT", "http://127.0.0.1:11434")
OLLAMA_SEED = os.environ.get("CYBERALLY_OLLAMA_SEED", "42")
OLLAMA_TEMPERATURE = os.environ.get("CYBERALLY_OLLAMA_TEMPERATURE", "0.0")
OLLAMA_MAX_REQUESTS = os.environ.get(
    "CYBERALLY_OLLAMA_MAX_REQUESTS", str(max(8, int(GENERATIONS) * int(CANDIDATES) * 2))
)
LLM_MAX_TRAINING_RNG = os.environ.get("CYBERALLY_LLM_MAX_TRAINING_RNG", "4")
LLM_MIN_ITERS = os.environ.get("CYBERALLY_LLM_MIN_ITERS", "50")
LLM_MAX_ITERS = os.environ.get("CYBERALLY_LLM_MAX_ITERS", "100")
LLM_MIN_EPS_PER_ITER = os.environ.get("CYBERALLY_LLM_MIN_EPS_PER_ITER", "8")
LLM_MAX_EPS_PER_ITER = os.environ.get("CYBERALLY_LLM_MAX_EPS_PER_ITER", "8")
LLM_MIN_STEPS = os.environ.get("CYBERALLY_LLM_MIN_STEPS", "200")
LLM_MAX_STEPS = os.environ.get("CYBERALLY_LLM_MAX_STEPS", STEPS)

WORK = Path("/kaggle/working")
SRC = WORK / "cyberally"


def run(cmd, cwd=None, check=True, env=None):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if check and r.returncode != 0:
        raise SystemExit(r.returncode)
    return r.returncode


def http_json(method, path, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_ENDPOINT.rstrip("/") + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return json.loads(resp.read(1024 * 1024))


def endpoint_ready(endpoint=None):
    try:
        return http_json("GET", "/api/version", timeout=2)
    except Exception:
        return None


def installed_models(tags):
    models = (tags or {}).get("models", [])
    if isinstance(models, dict):
        models = list(models.values())
    out = {}
    for item in models:
        if isinstance(item, dict):
            for key in ("name", "model"):
                if item.get(key):
                    out[str(item[key])] = item
    return out


def ensure_ollama():
    """Ensure a local Ollama server is running and the configured model is pulled."""
    if CANDIDATE_PROVIDER != "ollama":
        return
    ollama = shutil.which("ollama")
    if ollama is None:
        print("[setup] ollama missing; installing local Ollama binary", flush=True)
        if shutil.which("zstd") is None:
            apt_prefix = [] if os.geteuid() == 0 else ["sudo"]
            run(apt_prefix + ["apt-get", "update", "-qq"], check=False)
            run(apt_prefix + ["apt-get", "install", "-y", "-qq", "zstd"], check=False)
        run(["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh"], check=False)
        ollama = shutil.which("ollama")
        if ollama is None and os.access("/usr/local", os.W_OK):
            if shutil.which("zstd"):
                run([
                    "bash", "-lc",
                    "curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst | "
                    "zstd -d | tar -xf - -C /usr/local",
                ])
            else:
                run([
                    "bash", "-lc",
                    "mkdir -p /tmp/ollama-dl && cd /tmp/ollama-dl && "
                    "curl -fL https://ollama.com/download/ollama-linux-amd64.tgz -o ollama.tgz && "
                    "tar -xzf ollama.tgz -C /usr/local",
                ])
            ollama = shutil.which("ollama")
        if ollama is None:
            raise SystemExit("failed to install Ollama binary")

    # Use Ollama's default model store under HOME instead of overriding
    # OLLAMA_MODELS; pulls and /api/tags must see the same store.
    env = os.environ.copy()
    env["OLLAMA_HOST"] = OLLAMA_ENDPOINT

    tags = endpoint_ready(OLLAMA_ENDPOINT)
    if tags is None:
        log_path = WORK / "ollama_serve.log"
        log_handle = log_path.open("wb")
        proc = subprocess.Popen(
            [ollama, "serve"], env=env, stdout=log_handle, stderr=subprocess.STDOUT
        )
        print(f"[setup] started ollama serve pid={proc.pid} log={log_path}", flush=True)
        for _ in range(90):
            tags = endpoint_ready(OLLAMA_ENDPOINT)
            if tags is not None:
                break
            if proc.poll() is not None:
                break
            time.sleep(1)
        if tags is None:
            tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
            raise SystemExit(f"ollama serve failed to become ready:\n{tail}")

    def tags_payload():
        try:
            return http_json("GET", "/api/tags", timeout=30)
        except Exception as exc:
            return {"error": repr(exc), "models": []}

    tags = tags_payload()
    names = installed_models(tags)
    print(f"[setup] ollama tags before pull: {sorted(names)}", flush=True)
    if OLLAMA_MODEL not in names:
        print(f"[setup] pulling ollama model {OLLAMA_MODEL}", flush=True)
        run([ollama, "pull", OLLAMA_MODEL], env=env)

    tags = tags_payload()
    for _ in range(5):
        names = installed_models(tags)
        if OLLAMA_MODEL in names:
            break
        time.sleep(1)
        tags = tags_payload()
    names = installed_models(tags)
    print(f"[setup] /api/tags after pull: {json.dumps(tags)[:2000]}", flush=True)
    printed = subprocess.run(
        [ollama, "list"], env=env, text=True, capture_output=True
    )
    print(f"[setup] ollama list rc={printed.returncode}:\n{printed.stdout}\n{printed.stderr}", flush=True)
    models_dir = Path.home() / ".ollama" / "models"
    files = []
    if models_dir.exists():
        for path in list(models_dir.rglob("*"))[:80]:
            if path.is_file():
                files.append(f"{path.relative_to(models_dir)}({path.stat().st_size})")
    print(f"[setup] model store {models_dir}: {files[:40]}", flush=True)

    smoke_ok = False
    smoke_error = None
    try:
        smoke = http_json(
            "POST", "/api/chat",
            {
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": "Reply with OK"}],
                "stream": False,
                "options": {"num_predict": 8, "temperature": 0},
            },
            timeout=180,
        )
        smoke_ok = smoke.get("done") is True
        print(f"[setup] ollama smoke text: {json.dumps(smoke)[:500]}", flush=True)
    except Exception as exc:
        smoke_error = repr(exc)
        print(f"[setup] ollama smoke failed: {smoke_error}", flush=True)

    if not smoke_ok:
        raise SystemExit(
            f"ollama model {OLLAMA_MODEL} failed a direct /api/chat smoke test; "
            f"tags={sorted(names)} error={smoke_error}"
        )
    if OLLAMA_MODEL not in names:
        print(
            f"[setup] warning: {OLLAMA_MODEL} responds to /api/chat but is absent "
            f"from /api/tags; continuing with digest fallback",
            flush=True,
        )
    print(f"[setup] ollama model ready: {OLLAMA_MODEL}", flush=True)


if SRC.exists():
    shutil.rmtree(SRC)
run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(SRC)])
os.chdir(SRC)
print(f"[setup] source={SRC}", flush=True)
print(
    "[setup] mode=%s provider=%s generations=%s candidates=%s model=%s "
    "device=%s seed_hold=%s"
    % (MODE, CANDIDATE_PROVIDER, GENERATIONS, CANDIDATES, OLLAMA_MODEL,
       DEVICE, SEED_HOLD_GENERATIONS),
    flush=True,
)

# ---- install deps (for real CAGE4 runs) ----
if MODE == "run":
    cage = Path("cage-challenge-4")
    if (cage / "setup.py").exists():
        run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4", "--no-deps"])
    elif (cage / "CybORG" / "setup.py").exists():
        run([sys.executable, "-m", "pip", "install", "-q", "-e", "cage-challenge-4/CybORG", "--no-deps"])
    sys.path.insert(0, str((cage / "CybORG").resolve()))
    sys.path.insert(0, str(cage.resolve()))
    run([sys.executable, "-m", "pip", "install", "-q", "numpy", "scipy", "gym==0.26.2", "prettytable", "matplotlib"], check=False)
    # Scorer pickle was created with scikit-learn 1.7.2; Kaggle preinstalls 1.6.1.
    run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "scikit-learn==1.7.2"], check=False)
    run([sys.executable, "-c", "import sklearn; print('sklearn', sklearn.__version__)"], check=False)
    run([sys.executable, "-c", "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"], check=False)
    if DEVICE == "cuda":
        rc = run([sys.executable, "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"], check=False)
        if rc != 0:
            raise SystemExit("CUDA device requested but torch.cuda.is_available() is false")
    run([sys.executable, "-c", "from blue.core.wrapper import CC4MARLEnv; print('CAGE4 OK')"])

# ---- ensure local Ollama for real LLM candidate proposals ----
ensure_ollama()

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
    "--candidate-provider", CANDIDATE_PROVIDER,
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
    "--seed-hold-generations", SEED_HOLD_GENERATIONS,
    "--device", DEVICE,
    "--ollama-endpoint", OLLAMA_ENDPOINT,
    "--ollama-model", OLLAMA_MODEL,
    "--ollama-seed", OLLAMA_SEED,
    "--ollama-temperature", OLLAMA_TEMPERATURE,
    "--ollama-max-requests", OLLAMA_MAX_REQUESTS,
    "--llm-max-training-rng", LLM_MAX_TRAINING_RNG,
    "--llm-min-iters", LLM_MIN_ITERS,
    "--llm-max-iters", LLM_MAX_ITERS,
    "--llm-min-eps-per-iter", LLM_MIN_EPS_PER_ITER,
    "--llm-max-eps-per-iter", LLM_MAX_EPS_PER_ITER,
    "--llm-min-steps", LLM_MIN_STEPS,
    "--llm-max-steps", LLM_MAX_STEPS,
    "--out", str(WORK / "closed_loop_llm"),
]
t0 = time.time()
run(cmd)
print(f"[done] finished in {time.time()-t0:.1f}s mode={MODE} provider={CANDIDATE_PROVIDER}", flush=True)

out = WORK / "evolution_out"
out.mkdir(parents=True, exist_ok=True)
manifest = WORK / "closed_loop_llm"
if manifest.exists():
    shutil.copytree(manifest, out / "closed_loop_llm", dirs_exist_ok=True)
run(["find", str(out), "-maxdepth", "4", "-type", "f"], check=False)
