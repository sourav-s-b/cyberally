"""Liquid CfC research helper: held-out eval, shaped-reward PPO fine-tune,
and paired report.

Subcommands
-----------
eval
    Evaluate one or more saved actor checkpoints on fresh seeds with the
    native CAGE4 reward (no shaping), optionally in parallel processes.
rl
    Fine-tune a saved actor (Liquid-CfC or factorized GRU) with fresh
    on-policy rollouts and PPO. ``--shaping`` enables the training-only
    positive/negative wrapper shaping (+clear, +confirm, -vandalism).
    Evaluation must stay native-only.
report
    Merge eval JSON files and report paired 95% confidence intervals.

This is a research harness, not a dashboard dependency.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace as SN

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_EPYMARL_SRC = ROOT / "third_party" / "epymarl" / "src"
if _EPYMARL_SRC.exists() and str(_EPYMARL_SRC) not in sys.path:
    sys.path.insert(0, str(_EPYMARL_SRC))

DEFAULT_ENV_KWARGS = {
    "temporal_features": ["ages", "belief"],
    "include_root_session": True,
}


def source_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return os.environ.get("CYBERALLY_SOURCE_COMMIT", "unknown")


# ---------------------------------------------------------------------------
# Checkpoint / manifest inspection
# ---------------------------------------------------------------------------
def _manifest_candidates(path: Path) -> list[Path]:
    cands = []
    for base in (path, path.parent, path.parent.parent):
        for name in ("liquid_rl_manifest.json", "bc_manifest.json",
                     "manifest.json"):
            p = base / name
            if p not in cands:
                cands.append(p)
    return cands


def resolve_model_spec(path: str | os.PathLike) -> dict:
    """Resolve a model root (or checkpoint dir) into runtime metadata."""
    p = Path(path).resolve()
    if (p / "0" / "agent.th").exists():
        ckpt_dir, root = p / "0", p
    elif (p / "agent.th").exists():
        ckpt_dir = p
        root = p.parent if p.name == "0" else p
    else:
        raise FileNotFoundError(f"no agent.th under {p} or {p / '0'}")

    manifest = {}
    for cand in _manifest_candidates(root):
        if cand.exists():
            try:
                manifest = json.loads(cand.read_text())
                break
            except (OSError, ValueError):
                pass

    agent_type = manifest.get("agent")
    hidden_dim = manifest.get("hidden_dim")
    attn_layers = manifest.get("attn_layers", 0)
    bilinear_history = manifest.get("bilinear_history", 0)
    event_dt = bool(manifest.get("event_dt", False))
    slot_emb = manifest.get("slot_emb")
    attn_heads = manifest.get("attn_heads")
    attn_ff = manifest.get("attn_ff")
    if not agent_type or hidden_dim is None:
        import torch
        state = torch.load(ckpt_dir / "agent.th", map_location="cpu",
                           weights_only=True)
        keys = set(state)
        if "rnn.time.weight" in keys and "slot_enc.weight" in keys:
            agent_type = "rnn_factorized_liquid"
        elif "slot_enc.weight" in keys:
            agent_type = "rnn_factorized"
        elif "fc2.weight" in keys:
            agent_type = "rnn"
        else:
            raise ValueError(f"unrecognised actor layout in {ckpt_dir}")
        hidden_dim = hidden_dim or int(state["fc1.weight"].shape[0])
        if not attn_layers:
            attn_layers = len({k.split(".")[2] for k in keys
                               if k.startswith("slot_attn.layers.")
                               and len(k.split(".")) > 3})
        if not bilinear_history:
            bilinear_history = int(any(k.startswith("history_proj.")
                                       for k in keys))
        if slot_emb is None and "slot_enc.weight" in state:
            slot_emb = int(state["slot_enc.weight"].shape[0])
    if slot_emb is None and (Path(root) / "0" / "agent.th").exists():
        import torch
        state = torch.load(Path(root) / "0" / "agent.th",
                           map_location="cpu", weights_only=True)
        slot_emb = (int(state["slot_enc.weight"].shape[0])
                    if "slot_enc.weight" in state else 32)
    if event_dt and agent_type != "rnn_factorized_liquid":
        event_dt = False
    env_kwargs = manifest.get("env_kwargs") or DEFAULT_ENV_KWARGS
    return {
        "root": str(root),
        "ckpt_dir": str(ckpt_dir),
        "agent_type": agent_type,
        "hidden_dim": int(hidden_dim),
        "attn_layers": int(attn_layers or 0),
        "slot_emb": int(slot_emb if slot_emb is not None else 32),
        "attn_heads": int(attn_heads if attn_heads is not None else 4),
        "attn_ff": int(attn_ff if attn_ff is not None else 128),
        "bilinear_history": int(bilinear_history or 0),
        "event_dt": event_dt,
        "env_kwargs": {
            "temporal_features": list(env_kwargs.get(
                "temporal_features", DEFAULT_ENV_KWARGS["temporal_features"])),
            "include_root_session": bool(env_kwargs.get(
                "include_root_session",
                DEFAULT_ENV_KWARGS["include_root_session"])),
        },
    }


# ---------------------------------------------------------------------------
# Held-out parallel evaluation
# ---------------------------------------------------------------------------
_EVAL_POLICY_CACHE: dict = {}


def _eval_cell(job: dict) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from blue.core.baselines import run_episode
    from blue.policies.eval_mappo import GreedyCheckpointPolicy

    spec = job["spec"]
    device = job.get("device", "cpu")
    key = (job["model"], spec["ckpt_dir"], device)
    policy = _EVAL_POLICY_CACHE.get(key)
    if policy is None:
        policy = GreedyCheckpointPolicy(
            spec["ckpt_dir"], hidden_dim=spec["hidden_dim"],
            env_info=job["env_info"], agent_type=spec["agent_type"],
            attn_layers=spec["attn_layers"],
            slot_emb=spec.get("slot_emb", 32),
            attn_heads=spec.get("attn_heads", 4),
            attn_ff=spec.get("attn_ff", 128),
            bilinear_history=spec["bilinear_history"],
            event_dt=spec["event_dt"], device=device)
        _EVAL_POLICY_CACHE[key] = policy
    env_kwargs = dict(job["env_kwargs"])
    env_kwargs["temporal_features"] = tuple(env_kwargs["temporal_features"])
    res = run_episode(
        policy, seed=int(job["seed"]), steps=int(job["steps"]),
        snapshot_steps=(int(job["steps"]),), mask_mode="validity",
        red_agent=job["red"], **env_kwargs)
    return {
        "model": job["model"],
        "red": job["red"],
        "seed": int(job["seed"]),
        "return": float(res["cumulative_return"]),
        "steps": int(res["steps"]),
        "final": res["final"],
    }


def cmd_eval(args) -> int:
    from blue.core.wrapper import CC4MARLEnv

    model_args = {}
    for item in args.model:
        if "=" not in item:
            raise SystemExit(f"--model must be name=path, got {item!r}")
        name, path = item.split("=", 1)
        model_args[name] = resolve_model_spec(path)
    if not model_args:
        raise SystemExit("at least one --model name=path is required")

    # Probe env_info once from the common env config (all models in this
    # study use the same Blue-visible feature layout).
    env_kwargs = dict(DEFAULT_ENV_KWARGS)
    probe = CC4MARLEnv(steps=int(args.steps), **env_kwargs)
    env_info = probe.get_env_info()
    probe.close()
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        device = "cuda"
    elif args.device == "cpu":
        device = "cpu"
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and int(args.workers) > 1:
        print("[eval] warning: multiple workers on CUDA; using workers=1",
              flush=True)
        args.workers = 1

    cells = []
    for name, spec in model_args.items():
        for red in args.red_modes:
            for seed in args.seeds:
                cells.append({
                    "model": name, "spec": spec, "env_info": env_info,
                    "env_kwargs": env_kwargs, "red": red, "seed": int(seed),
                    "steps": int(args.steps), "device": device,
                })
    print(f"[eval] {len(cells)} cells ({len(model_args)} models, "
          f"{len(args.red_modes)} red x {len(args.seeds)} seeds), "
          f"workers={args.workers}, device={device}", flush=True)

    results: dict = {}
    t0 = time.time()
    if args.workers <= 1:
        iterator = map(_eval_cell, cells)
        for i, r in enumerate(iterator, 1):
            results.setdefault(r["model"], {}).setdefault(
                r["red"], {})[str(r["seed"])] = {
                    "return": r["return"], "steps": r["steps"],
                    "final": r["final"]}
            print(f"[eval {i}/{len(cells)}] {r['model']} {r['red']} "
                  f"seed={r['seed']} return={r['return']:.1f} "
                  f"t={time.time()-t0:.0f}s", flush=True)
    else:
        import concurrent.futures as cf
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=args.workers,
                                    mp_context=ctx) as pool:
            futs = [pool.submit(_eval_cell, c) for c in cells]
            for i, fut in enumerate(cf.as_completed(futs), 1):
                r = fut.result()
                results.setdefault(r["model"], {}).setdefault(
                    r["red"], {})[str(r["seed"])] = {
                        "return": r["return"], "steps": r["steps"],
                        "final": r["final"]}
                print(f"[eval {i}/{len(cells)}] {r['model']} {r['red']} "
                      f"seed={r['seed']} return={r['return']:.1f} "
                      f"t={time.time()-t0:.0f}s", flush=True)

    payload = {
        "meta": {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_commit": source_commit(),
            "seeds": [int(s) for s in args.seeds],
            "red_modes": list(args.red_modes),
            "steps": int(args.steps),
            "mask_mode": "validity",
            "eval_reward": "native-only; shaping disabled",
            "env_kwargs": env_kwargs,
            "models": model_args,
            "workers": int(args.workers),
            "device": device,
        },
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[eval] wrote {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Heuristic / randomized control evaluation
# ---------------------------------------------------------------------------
def _baseline_cell(job: dict) -> dict:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from blue.core import baselines
    from blue.core.baselines import run_episode

    name = job["name"]
    seed = int(job["seed"])
    if name == "sleep":
        policy = baselines.SleepBaseline()
    elif name == "round_robin":
        policy = baselines.RoundRobinBaseline()
    elif name == "masked_random":
        policy = baselines.MaskedRandomBaseline(seed=seed * 1009 + 17)
    elif name == "suspicion_sweep":
        policy = baselines.SuspicionSweepBaseline()
    else:
        raise ValueError(f"unknown baseline {name!r}")
    env_kwargs = dict(job["env_kwargs"])
    env_kwargs["temporal_features"] = tuple(env_kwargs["temporal_features"])
    res = run_episode(
        policy, seed=seed, steps=int(job["steps"]),
        snapshot_steps=(int(job["steps"]),), mask_mode="validity",
        red_agent=job["red"], **env_kwargs)
    return {
        "model": name, "red": job["red"], "seed": seed,
        "return": float(res["cumulative_return"]),
        "steps": int(res["steps"]), "final": res["final"],
    }


def cmd_baselines(args) -> int:
    env_kwargs = dict(DEFAULT_ENV_KWARGS)
    cells = [
        {"name": name, "red": red, "seed": int(seed),
         "steps": int(args.steps), "env_kwargs": env_kwargs}
        for name in args.name
        for red in args.red_modes
        for seed in args.seeds
    ]
    print(f"[baselines] {len(cells)} cells, workers={args.workers}",
          flush=True)
    results: dict = {}
    import concurrent.futures as cf
    import multiprocessing as mp
    if args.workers <= 1:
        iterator = map(_baseline_cell, cells)
        for i, r in enumerate(iterator, 1):
            results.setdefault(r["model"], {}).setdefault(
                r["red"], {})[str(r["seed"])] = {
                    "return": r["return"], "steps": r["steps"],
                    "final": r["final"]}
            print(f"[baseline {i}/{len(cells)}] {r['model']} {r['red']} "
                  f"seed={r['seed']} return={r['return']:.1f}", flush=True)
    else:
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=args.workers,
                                    mp_context=ctx) as pool:
            futs = [pool.submit(_baseline_cell, c) for c in cells]
            for i, fut in enumerate(cf.as_completed(futs), 1):
                r = fut.result()
                results.setdefault(r["model"], {}).setdefault(
                    r["red"], {})[str(r["seed"])] = {
                        "return": r["return"], "steps": r["steps"],
                        "final": r["final"]}
                print(f"[baseline {i}/{len(cells)}] {r['model']} {r['red']} "
                      f"seed={r['seed']} return={r['return']:.1f}",
                      flush=True)
    payload = {
        "meta": {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_commit": source_commit(),
            "seeds": [int(s) for s in args.seeds],
            "red_modes": list(args.red_modes),
            "steps": int(args.steps),
            "mask_mode": "validity",
            "eval_reward": "native-only; shaping disabled",
            "env_kwargs": env_kwargs,
            "models": {n: {"baseline": n} for n in args.name},
            "workers": int(args.workers),
        },
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[baselines] wrote {out}", flush=True)
    return 0


# ---------------------------------------------------------------------------
# PPO fine-tuning on fresh on-policy rollouts (shaped training reward)
# ---------------------------------------------------------------------------
def _build_actor(spec: dict, input_shape: int):
    from blue.policies import factorized, liquid
    args = SN(hidden_dim=spec["hidden_dim"], n_actions=155, n_agents=5,
              use_rnn=True, attn_layers=spec["attn_layers"],
              slot_emb=spec.get("slot_emb", 32),
              attn_heads=spec.get("attn_heads", 4),
              attn_ff=spec.get("attn_ff", 128),
              bilinear_history=spec["bilinear_history"])
    if spec["agent_type"] == "rnn_factorized_liquid":
        actor = liquid.LiquidFactorizedAgent(input_shape, args)
    elif spec["agent_type"] == "rnn_factorized":
        actor = factorized.FactorizedRNNAgent(input_shape, args)
    else:
        raise ValueError(f"rl unsupported agent_type: {spec['agent_type']}")
    import torch
    state = torch.load(Path(spec["ckpt_dir"]) / "agent.th",
                       map_location="cpu", weights_only=True)
    actor.load_state_dict(state, strict=True)
    return actor


def _mean(x):
    return float(np.mean(x)) if len(x) else 0.0


def rollout_episode(actor, spec, env, seed, steps, red, event_dt,
                    gamma=0.99, sample_seed=0, device=None):
    """Run one episode with fresh stochastic decisions; return decisions +
    per-episode diagnostics. States are stored at decision time."""
    import torch
    from blue.core.wrapper import BLUE_AGENTS

    if device is None:
        device = torch.device("cpu")
    env.reset(seed=seed)
    hidden = {a: torch.zeros(1, spec["hidden_dim"], device=device)
              for a in BLUE_AGENTS}
    steps_seen = {a: 0 for a in BLUE_AGENTS}
    last_free = {a: 0 for a in BLUE_AGENTS}
    onehot = np.eye(5, dtype=np.float32)
    decisions = []
    rewards = []
    torch.manual_seed(int(sample_seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(sample_seed))
    np.random.seed(int(sample_seed) % (2 ** 32 - 1))
    for tick in range(steps):
        acts = {}
        for i, agent in enumerate(BLUE_AGENTS):
            steps_seen[agent] += 1
            mask = np.asarray(env.get_avail_agent_actions(i), dtype=bool)
            busy_only = int(mask.sum()) <= 1
            if event_dt and busy_only:
                acts[agent] = 0
                continue
            obs = np.concatenate(
                [env.get_obs_agent(i), onehot[i]]).astype(np.float32)
            x = torch.from_numpy(obs).unsqueeze(0).to(device)
            dt = None
            if event_dt:
                dt = float(max(1, steps_seen[agent]
                               - last_free[agent]))
            with torch.no_grad():
                if event_dt:
                    logits, h = actor(x, hidden[agent], dt=dt)
                else:
                    logits, h = actor(x, hidden[agent])
            hidden[agent] = h
            if event_dt:
                last_free[agent] = steps_seen[agent]
            if busy_only:
                acts[agent] = 0
                continue
            masked = logits.squeeze(0).clone()
            masked[~torch.from_numpy(mask).to(device)] = -1e9
            logp_all = torch.log_softmax(masked, dim=-1)
            probs = logp_all.exp()
            action = int(torch.multinomial(probs, 1).item())
            decisions.append({
                "agent": i, "tick": tick, "obs": obs,
                "hidden": hidden[agent].detach().cpu().numpy()
                .reshape(-1).astype(np.float32),
                "mask": mask.astype(np.float32), "action": action,
                "logp": float(logp_all[action].item()),
                "dt": float(dt) if event_dt else 1.0,
            })
            acts[agent] = action
        _, rew, terminated, truncated, _ = env.step(acts)
        rewards.append(float(rew[0]))
        if terminated or truncated:
            break
    # Discounted future return from every tick (Monte Carlo credit).
    ret_from = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for k in range(len(rewards) - 1, -1, -1):
        running = rewards[k] + gamma * running
        ret_from[k] = running
    for dec in decisions:
        dec["return"] = float(ret_from[dec["tick"]])
    env_return = float(np.sum(rewards))
    return decisions, {"episode_return": env_return, "steps": len(rewards),
                       "decisions": len(decisions)}


def ppo_update(actor, opt, rows, event_dt, *, epochs=2, minibatch=256,
               clip=0.2, entropy_coef=0.01, grad_clip=1.0, seed=0,
               device=None):
    import torch
    import torch.nn.functional as F
    if device is None:
        device = torch.device("cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    obs = torch.from_numpy(np.stack([r["obs"] for r in rows])).to(device)
    hid = torch.from_numpy(np.stack([r["hidden"] for r in rows])).to(device)
    mask = (torch.from_numpy(np.stack([r["mask"] for r in rows]))
            .to(device) > 0.5)
    actions = torch.tensor([r["action"] for r in rows], dtype=torch.long,
                           device=device)
    old_logp = torch.tensor([r["logp"] for r in rows], dtype=torch.float32,
                            device=device)
    dt = (torch.tensor([r["dt"] for r in rows], dtype=torch.float32,
                       device=device) if event_dt else None)
    returns = torch.tensor([r["return"] for r in rows], dtype=torch.float32,
                           device=device)
    adv = returns - returns.mean()
    sd = adv.std(unbiased=False)
    if float(sd) > 1e-6:
        adv = adv / sd
    n = len(rows)
    stats = {"policy_steps": 0, "entropy": 0.0, "kl": 0.0,
             "clip_fraction": 0.0, "grad_norm": 0.0}
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, minibatch):
            ix = perm[start:start + minibatch]
            if event_dt:
                logits, _ = actor(obs[ix], hid[ix], dt=dt[ix])
            else:
                logits, _ = actor(obs[ix], hid[ix])
            masked = logits.masked_fill(~mask[ix], -1e9)
            logp_all = torch.log_softmax(masked, dim=-1)
            probs = logp_all.exp()
            logp = logp_all.gather(1, actions[ix, None]).squeeze(1)
            ratio = torch.exp(logp - old_logp[ix])
            s1 = ratio * adv[ix]
            s2 = ratio.clamp(1 - clip, 1 + clip) * adv[ix]
            policy_loss = -torch.minimum(s1, s2).mean()
            safe_logp = logp_all.masked_fill(~mask[ix], 0.0)
            entropy = -(probs * safe_logp).sum(-1).mean()
            loss = policy_loss - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(actor.parameters(),
                                                   grad_clip)
            opt.step()
            stats["policy_steps"] += 1
            stats["entropy"] = float(entropy.detach())
            stats["grad_norm"] = float(gnorm)
            with torch.no_grad():
                approx_kl = float((old_logp[ix] - logp).mean())
                clip_frac = float(((ratio - 1).abs() > clip).float().mean())
            stats["kl"] = approx_kl
            stats["clip_fraction"] = clip_frac
    return stats


def cmd_rl(args) -> int:
    import torch
    from blue.core import wrapper
    from blue.core.wrapper import CC4MARLEnv

    torch.set_num_threads(max(1, args.threads))
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))
        torch.cuda.reset_peak_memory_stats(device)
        print(f"[rl] device=cuda name={torch.cuda.get_device_name(device)}",
              flush=True)
    else:
        print("[rl] device=cpu", flush=True)
    spec = resolve_model_spec(args.init_model_dir)
    if spec["agent_type"] not in ("rnn_factorized_liquid",
                                  "rnn_factorized"):
        raise SystemExit("rl supports liquid/factorized actors")
    event_dt = bool(spec["event_dt"])
    env_kwargs = spec["env_kwargs"]
    probe = CC4MARLEnv(steps=int(args.steps), **env_kwargs)
    env_info = probe.get_env_info()
    obs_dim = env_info["obs_shape"] + env_info["n_agents"]
    probe.close()
    if obs_dim != 872:
        print(f"[rl] warning obs_dim={obs_dim}, expected 872 for BC demos",
              flush=True)
    actor = _build_actor(spec, obs_dim).to(device)
    actor.train()
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)

    shaping_cfg = None
    if args.shaping:
        shaping_cfg = {
            "clear": float(args.shaping_clear),
            "confirm": float(args.shaping_confirm),
            "vandalism": float(args.shaping_vandalism),
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "0").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "liquid_rl_manifest.json"
    history = []
    start_iter = 0
    if args.resume and manifest_path.exists() and (out / "0" / "agent.th").exists():
        old = json.loads(manifest_path.read_text())
        history = list(old.get("history") or [])
        start_iter = len(history)
        state = torch.load(out / "0" / "agent.th", map_location="cpu",
                           weights_only=True)
        actor.load_state_dict(state, strict=True)
        print(f"[rl] resumed at iter {start_iter}", flush=True)

    def state_cpu(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: state_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [state_cpu(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(state_cpu(v) for v in obj)
        return obj

    # Kept on disk after each iteration so a stopped kernel still leaves
    # the latest actor + manifest for inspection/reporting.
    manifest = {
        "agent": spec["agent_type"],
        "hidden_dim": spec["hidden_dim"],
        "attn_layers": spec["attn_layers"],
        "slot_emb": spec.get("slot_emb", 32),
        "attn_heads": spec.get("attn_heads", 4),
        "attn_ff": spec.get("attn_ff", 128),
        "bilinear_history": spec["bilinear_history"],
        "event_dt": event_dt,
        "env_kwargs": {
            "temporal_features": list(env_kwargs["temporal_features"]),
            "include_root_session": bool(env_kwargs["include_root_session"]),
        },
        "init_model_dir": str(Path(args.init_model_dir).resolve()),
        "init_spec": spec,
        "source_commit": source_commit(),
        "shape_reward": shaping_cfg,
        "eval_reward": "native-only; shaping is training-only",
        "device": str(device),
        "config": {
            "steps": int(args.steps), "iters": int(args.iters),
            "eps_per_iter": int(args.eps_per_iter),
            "train_seeds": [int(s) for s in args.train_seeds],
            "red_modes": list(args.red_modes),
            "lr": float(args.lr), "gamma": float(args.gamma),
            "epochs": int(args.epochs), "minibatch": int(args.minibatch),
            "clip": float(args.clip), "entropy_coef": float(args.entropy_coef),
            "grad_clip": float(args.grad_clip), "seed": int(args.seed),
            "shaping": bool(args.shaping), "threads": int(args.threads),
            "device": str(device),
        },
        "status": "running",
        "history": history,
    }
    print(f"[rl] init={spec['root']} agent={spec['agent_type']} "
          f"event_dt={event_dt} shaping={shaping_cfg} device={device} out={out}",
          flush=True)

    def save(status="running"):
        torch.save(state_cpu(actor.state_dict()), out / "0" / "agent.th")
        manifest.update(
            status=status,
            actor_sha256=__import__("hashlib").sha256(
                (out / "0" / "agent.th").read_bytes()).hexdigest())
        if device.type == "cuda":
            manifest["gpu_peak_allocated_mb"] = round(
                torch.cuda.max_memory_allocated(device) / 1024**2, 1)
            manifest["gpu_peak_reserved_mb"] = round(
                torch.cuda.max_memory_reserved(device) / 1024**2, 1)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    t0 = time.time()
    for it in range(start_iter, args.iters):
        rows = []
        ep_logs = []
        for e in range(args.eps_per_iter):
            global_ep = it * args.eps_per_iter + e
            red = args.red_modes[global_ep % len(args.red_modes)]
            seed = int(args.train_seeds[global_ep % len(args.train_seeds)])
            env = CC4MARLEnv(
                seed=seed, steps=int(args.steps), red_agent=red,
                shaping=shaping_cfg,
                temporal_features=tuple(env_kwargs["temporal_features"]),
                include_root_session=bool(env_kwargs["include_root_session"]))
            decisions, diag = rollout_episode(
                actor, spec, env, seed, int(args.steps), red, event_dt,
                gamma=float(args.gamma),
                sample_seed=args.seed * 100003 + global_ep + 1,
                device=device)
            env.close()
            rows.extend(decisions)
            ep_logs.append({
                "red": red, "seed": seed,
                "episode_return": diag["episode_return"],
                "steps": diag["steps"], "decisions": diag["decisions"],
                "shaped": shaping_cfg is not None,
            })
            print(f"[rl iter {it+1}/{args.iters} ep {e+1}/{args.eps_per_iter}] "
                  f"red={red} seed={seed} "
                  f"return={diag['episode_return']:.1f} "
                  f"decisions={diag['decisions']} "
                  f"t={time.time()-t0:.0f}s", flush=True)
        if not rows:
            raise RuntimeError("empty rollout; no decisions recorded")
        stats = ppo_update(
            actor, opt, rows, event_dt, epochs=args.epochs,
            minibatch=args.minibatch, clip=args.clip,
            entropy_coef=args.entropy_coef, grad_clip=args.grad_clip,
            seed=args.seed + it + 1, device=device)
        row = {
            "iteration": it + 1, "episodes": ep_logs,
            "return_mean": _mean([e["episode_return"] for e in ep_logs]),
            "decisions": len(rows), **stats,
        }
        history.append(row)
        manifest["history"] = history
        save("running" if it + 1 < args.iters else "complete")
        print(f"[rl iter {it+1}] mean_return={row['return_mean']:.1f} "
              f"decisions={row['decisions']} kl={stats['kl']:.4f} "
              f"entropy={stats['entropy']:.4f} "
              f"clip={stats['clip_fraction']:.3f} "
              f"t={time.time()-t0:.0f}s", flush=True)

    manifest["status"] = "complete"
    save("complete")
    print(f"[rl] wrote {out / '0' / 'agent.th'} ({time.time()-t0:.0f}s)",
          flush=True)
    return 0


# ---------------------------------------------------------------------------
# Paired report
# ---------------------------------------------------------------------------
def _ci95(vals: np.ndarray) -> tuple[float, float]:
    n = len(vals)
    if n <= 1:
        m = float(vals.mean()) if n else float("nan")
        return m, m
    m = float(vals.mean())
    se = float(vals.std(ddof=1) / np.sqrt(n))
    try:
        from scipy import stats
        crit = float(stats.t.ppf(0.975, n - 1))
    except Exception:
        crit = 1.96
    return m - crit * se, m + crit * se


def cmd_report(args) -> int:
    merged: dict = {}
    metas = []
    for path in args.inputs:
        data = json.loads(Path(path).read_text())
        metas.append({"path": path, "meta": data.get("meta", {})})
        for model, reds in data.get("results", {}).items():
            for red, seed_map in reds.items():
                for seed, rec in seed_map.items():
                    merged.setdefault(model, {}).setdefault(
                        red, {})[str(seed)] = float(rec["return"]
                                                   if isinstance(rec, dict)
                                                   else rec)
    baseline = args.baseline
    models = sorted(merged)
    reds = sorted({r for m in merged.values() for r in m})
    summary = {"models": {}, "pairwise_vs_baseline": {}}
    for model in models:
        summary["models"][model] = {}
        for red in reds:
            seed_map = merged.get(model, {}).get(red, {})
            if not seed_map:
                continue
            seeds = sorted(seed_map, key=lambda x: int(x))
            vals = np.array([seed_map[s] for s in seeds], dtype=float)
            lo, hi = _ci95(vals)
            summary["models"][model][red] = {
                "n": len(vals), "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "ci95": [lo, hi],
                "seeds": [int(s) for s in seeds],
                "returns": [float(v) for v in vals],
            }
    if baseline and baseline in merged:
        summary["pairwise_vs_baseline"][baseline] = {}
        for model in models:
            if model == baseline:
                continue
            summary["pairwise_vs_baseline"][baseline][model] = {}
            for red in reds:
                a = merged.get(model, {}).get(red, {})
                b = merged.get(baseline, {}).get(red, {})
                common = sorted(set(a) & set(b), key=lambda x: int(x))
                if not common:
                    continue
                diff = np.array([a[s] - b[s] for s in common], dtype=float)
                lo, hi = _ci95(diff)
                summary["pairwise_vs_baseline"][baseline][model][red] = {
                    "n": len(common), "diff_mean": float(diff.mean()),
                    "diff_ci95": [lo, hi],
                    "win": bool(lo > 0),
                    "loss": bool(hi < 0),
                    "seeds": [int(s) for s in common],
                    "diffs": [float(v) for v in diff],
                }
    out = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_commit": source_commit(),
        "baseline": baseline,
        "inputs": metas,
        "summary": summary,
    }
    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2) + "\n")

    # Human-readable table.
    lines = ["# Liquid study paired summary", ""]
    for red in reds:
        lines.append(f"## Red = {red}")
        lines.append("")
        lines.append("| model | n | mean | 95% CI | vs baseline diff (95% CI) |")
        lines.append("|---|---:|---:|---|---|")
        for model in models:
            s = summary["models"][model].get(red)
            if not s:
                continue
            diff_txt = ""
            if baseline and baseline in merged and model != baseline:
                d = summary["pairwise_vs_baseline"][baseline][model].get(red)
                if d:
                    verdict = "win" if d["win"] else (
                        "loss" if d["loss"] else "tie")
                    diff_txt = (f"{d['diff_mean']:+.2f} "
                                f"[{d['diff_ci95'][0]:+.2f},"
                                f"{d['diff_ci95'][1]:+.2f}] ({verdict})")
            lines.append(
                f"| {model} | {s['n']} | {s['mean']:.2f} | "
                f"[{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] | {diff_txt} |")
        lines.append("")
    table = "\n".join(lines)
    print(table, flush=True)
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(table + "\n")
    if args.out:
        print(f"[report] wrote {args.out}", flush=True)
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval", help="native-reward parallel evaluation")
    ev.add_argument("--model", action="append", default=[],
                    metavar="NAME=PATH", help="model root or checkpoint dir")
    ev.add_argument("--seeds", type=int, nargs="+", required=True)
    ev.add_argument("--red-modes", nargs="+", default=["discovery", "finite"],
                    choices=("discovery", "finite"))
    ev.add_argument("--steps", type=int, default=400)
    ev.add_argument("--workers", type=int, default=1)
    ev.add_argument("--device", choices=("auto", "cpu", "cuda"),
                    default="cpu")
    ev.add_argument("--out", required=True)
    ev.set_defaults(func=cmd_eval)

    rl = sub.add_parser("rl", help="PPO fine-tune with fresh rollouts")
    rl.add_argument("--init-model-dir", required=True)
    rl.add_argument("--out", required=True)
    rl.add_argument("--iters", type=int, default=6)
    rl.add_argument("--eps-per-iter", type=int, default=4)
    rl.add_argument("--steps", type=int, default=400)
    rl.add_argument("--train-seeds", type=int, nargs="+",
                    default=[8513, 8514, 8515, 8516, 8517, 8518, 8519, 8520])
    rl.add_argument("--red-modes", nargs="+", default=["discovery", "finite"],
                    choices=("discovery", "finite"))
    rl.add_argument("--lr", type=float, default=1e-4)
    rl.add_argument("--gamma", type=float, default=0.99)
    rl.add_argument("--epochs", type=int, default=2)
    rl.add_argument("--minibatch", type=int, default=256)
    rl.add_argument("--clip", type=float, default=0.2)
    rl.add_argument("--entropy-coef", type=float, default=0.01)
    rl.add_argument("--grad-clip", type=float, default=1.0)
    rl.add_argument("--seed", type=int, default=0)
    rl.add_argument("--threads", type=int, default=4)
    rl.add_argument("--device", choices=("auto", "cpu", "cuda"),
                    default="cpu")
    rl.add_argument("--shaping", action="store_true",
                    help="use training-only +/- wrapper shaping")
    rl.add_argument("--shaping-clear", type=float, default=3.0)
    rl.add_argument("--shaping-confirm", type=float, default=1.0)
    rl.add_argument("--shaping-vandalism", type=float, default=-3.0)
    rl.add_argument("--resume", action="store_true")
    rl.set_defaults(func=cmd_rl)

    bl = sub.add_parser("baselines",
                        help="native-reward evaluation of heuristic/random controls")
    bl.add_argument("--name", nargs="+", required=True,
                    choices=("sleep", "masked_random", "round_robin",
                             "suspicion_sweep"))
    bl.add_argument("--seeds", type=int, nargs="+", required=True)
    bl.add_argument("--red-modes", nargs="+", default=["discovery", "finite"],
                    choices=("discovery", "finite"))
    bl.add_argument("--steps", type=int, default=400)
    bl.add_argument("--workers", type=int, default=1)
    bl.add_argument("--out", required=True)
    bl.set_defaults(func=cmd_baselines)

    rp = sub.add_parser("report", help="paired CI report over eval JSON files")
    rp.add_argument("--inputs", nargs="+", required=True)
    rp.add_argument("--baseline", default="gru_bc")
    rp.add_argument("--out", default=None)
    rp.add_argument("--markdown", default=None)
    rp.set_defaults(func=cmd_report)
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
