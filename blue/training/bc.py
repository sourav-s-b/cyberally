"""Supervised behavior-cloning pre-training of the MAPPO RNN actor.

Trains RNNAgent (same geometry as training/eval: obs+id input, 155 actions)
with cross-entropy against round-robin teacher trajectories, carrying GRU
state across each full episode. Writes a standard checkpoint layout
(<out>/0/agent.th) loadable via EPyMARL --checkpoint-path for PPO fine-tune.
"""

import argparse
import json
import os
from types import SimpleNamespace as SN

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="BC pre-train MAPPO actor")
    parser.add_argument("--demos", default="blue/results/bc_demos_rr.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--opt-lr", type=float, default=5e-5,
                        help="lr stamped into the saved optimiser states. "
                             "EPyMARL resume restores optimiser state "
                             "wholesale INCLUDING lr, so fine-tune runs "
                             "inherit this, not --lr. Set it to the "
                             "intended PPO lr.")
    parser.add_argument("--batch-seqs", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="episode-blocked validation fraction (V1; "
                             "agents of an episode stay together)")
    parser.add_argument("--val-seed", type=int, default=0,
                        help="seed for the blocked split (inner/nested "
                             "splits vary this)")
    parser.add_argument("--early-stop-patience", type=int, default=8,
                        help="Prechelt strips of rising val-loss before "
                             "stop + best restore; 0 = legacy fixed "
                             "--epochs (reproducible)")
    parser.add_argument("--attn-layers", type=int, default=0,
                        help="cross-slot self-attention layers in the "
                             "factorized head (proposal 03); 0 = off")
    parser.add_argument("--bilinear-history", type=int, default=0,
                        choices=(0, 1),
                        help="bilinear slot x history host term in the "
                             "factorized head (F2); 0 = legacy additive")
    parser.add_argument("--agent", default="rnn",
                        choices=("rnn", "rnn_factorized", "rnn_factorized_liquid"),
                        help="actor head to distill into (proposal 02/03; "
                             "rnn_factorized_liquid = CfC/Liquid temporal encoder ablation)")
    parser.add_argument("--aux-host-weight", type=float, default=0.0,
                        help="auxiliary CE on the factorized host selector "
                             "(host index of non-global teacher actions; "
                             "needs --agent rnn_factorized; proposal 02 "
                             "phase 2: distill WHAT host, not just WHAT id)")
    parser.add_argument("--event-dt", action="store_true",
                        help="Liquid only: update the recurrent state only on "
                             "free decision ticks, passing elapsed ticks as dt "
                             "(event-time CfC training; busy ticks skipped)")
    parser.add_argument("--threads", type=int, default=1,
                        help="torch CPU threads for this process")
    parser.add_argument("--device", default="auto",
                        choices=("auto", "cpu", "cuda"),
                        help="train on CPU or CUDA (auto uses CUDA if built "
                             "and available)")
    parser.add_argument("--slot-emb", type=int, default=32,
                        help="slot embedding width for factorized/Liquid "
                             "attention and heads (default 32)")
    parser.add_argument("--attn-heads", type=int, default=4,
                        help="attention heads when attn_layers > 0")
    parser.add_argument("--attn-ff", type=int, default=128,
                        help="feed-forward width in each slot-attention layer")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="checkpoint the recurrent step (recompute in "
                             "backward) to fit large GPU models without OOM")
    parser.add_argument("--out", default=None)
    cli = parser.parse_args()
    if cli.event_dt and cli.agent != "rnn_factorized_liquid":
        raise SystemExit("--event-dt requires --agent rnn_factorized_liquid")

    import torch as th
    from torch.utils.data import TensorDataset
    th.set_num_threads(max(1, cli.threads))
    if cli.device == "cuda":
        if not th.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is unavailable")
        device = th.device("cuda")
    elif cli.device == "cpu":
        device = th.device("cpu")
    else:
        device = th.device("cuda" if th.cuda.is_available() else "cpu")
    if device.type == "cuda":
        th.cuda.manual_seed_all(cli.seed)
        th.cuda.reset_peak_memory_stats(device)
        print(f"[device] cuda name={th.cuda.get_device_name(device)} "
              f"mem_total={th.cuda.get_device_properties(device).total_memory/2**30:.1f}GiB",
              flush=True)
    else:
        print("[device] cpu", flush=True)
    th.manual_seed(cli.seed)
    np.random.seed(cli.seed)

    import sys
    _REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from blue.common import val_split as valsplit
    from blue.common import logutil
    sys.path.insert(0, os.path.join(_REPO_ROOT, "third_party", "epymarl", "src"))
    from modules.agents import REGISTRY as agent_REGISTRY
    from blue.policies import factorized, liquid
    agent_REGISTRY["rnn_factorized"] = factorized.FactorizedRNNAgent
    agent_REGISTRY["rnn_factorized_liquid"] = liquid.LiquidFactorizedAgent
    data = np.load(cli.demos)
    obs = data["obs"]        # (E, A, T, D)
    actions = data["actions"]
    masks = data["masks"]    # (E, A, T, N)
    lengths = data["lengths"]
    n_eps, n_agents, max_len, obs_dim = obs.shape
    n_actions = int(data["masks"].shape[3])
    print(f"demos: {n_eps} eps x {n_agents} agents x {max_len} ticks, "
          f"obs {obs_dim}, actions {n_actions}", flush=True)

    # Flatten episodes x agents into independent sequences.
    seq_obs = th.from_numpy(obs.reshape(-1, max_len, obs_dim))
    seq_act = th.from_numpy(actions.reshape(-1, max_len))
    seq_mask = th.from_numpy(masks.reshape(-1, max_len, n_actions))
    seq_len = th.from_numpy(np.repeat(lengths, n_agents))
    n_seqs = seq_obs.shape[0]
    # V1: episode-blocked split BEFORE any fitting (class weights included).
    seq_episode = np.repeat(np.arange(n_eps), n_agents)
    train_eps, val_eps = valsplit.blocked_split(n_eps, cli.val_frac,
                                                cli.val_seed)
    train_idx, val_idx = valsplit.seq_split(seq_episode, train_eps)
    print(f"split: {len(train_eps)} train eps / {len(val_eps)} val eps "
          f"(seed {cli.val_seed})", flush=True)
    stopper = valsplit.EarlyStopper(patience=cli.early_stop_patience)

    args = SN(hidden_dim=cli.hidden_dim, n_actions=n_actions, use_rnn=True,
              n_agents=n_agents, attn_layers=cli.attn_layers,
              bilinear_history=cli.bilinear_history,
              slot_emb=cli.slot_emb, attn_heads=cli.attn_heads,
              attn_ff=cli.attn_ff)
    agent = agent_REGISTRY[cli.agent](obs_dim, args).to(device)
    opt = th.optim.Adam(agent.parameters(), lr=cli.lr)
    # Inverse-sqrt class weights: the teacher is ~55% Sleep and exact
    # teacher-action prediction is hard (cross-slot argmax through a flat
    # head; the sweep cursor itself IS recoverable from obs, see proposal
    # 12), so unweighted CE collapses to majority-class prediction and
    # never learns rare remediation.
    freq = np.bincount(actions[train_eps].reshape(-1),
                       minlength=n_actions).astype(np.float64)
    weight = th.from_numpy((1.0 / np.sqrt(freq + 1.0)).astype(np.float32))
    weight = weight * (n_actions / weight.sum())
    loss_fn = th.nn.CrossEntropyLoss(weight=weight.to(device),
                                     reduction="none")

    torder = train_idx.copy()
    prog = logutil.Progress(cli.epochs)
    hist = []  # per-epoch curve rows -> train_log.jsonl
    tot_nonsleep_correct = tot_nonsleep = 0
    host_correct = host_toks = 0
    use_aux = cli.aux_host_weight > 0
    if use_aux and cli.agent not in ("rnn_factorized", "rnn_factorized_liquid"):
        raise SystemExit("--aux-host-weight needs a factorized agent")
    aux_fn = th.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")

    def _step(x, h, dt=None):
        if use_aux:
            return (agent.decompose(x, h) if dt is None
                    else agent.decompose(x, h, dt=dt))
        return agent(x, h) if dt is None else agent(x, h, dt=dt)

    def _run_step(x, h, dt=None):
        if not cli.grad_checkpoint:
            return _step(x, h, dt)
        # Non-reentrant checkpoint works even when x/h are initially
        # leaves without grad; the parameters still receive gradients.
        if not (x.requires_grad or h.requires_grad):
            h = h.detach().requires_grad_(True)
        if dt is None:
            return th.utils.checkpoint.checkpoint(
                lambda xx, hh: _step(xx, hh, None), x, h,
                use_reentrant=False)
        return th.utils.checkpoint.checkpoint(
            lambda xx, hh, dd: _step(xx, hh, dd), x, h, dt,
            use_reentrant=False)

    for epoch in range(1, cli.epochs + 1):
        np.random.shuffle(torder)
        tot_loss, tot_correct, tot_toks = 0.0, 0, 0
        for start in range(0, len(torder), cli.batch_seqs):
            idx = torder[start:start + cli.batch_seqs]
            b_obs = seq_obs[idx].to(device)
            b_act = seq_act[idx].to(device)
            b_len = seq_len[idx].to(device)
            b_mask = seq_mask[idx].to(device)
            b, t, _ = b_obs.shape
            h = th.zeros(b, cli.hidden_dim, device=device)
            hh = h
            in_episode = (th.arange(t, device=device).unsqueeze(0)
                          < b_len.unsqueeze(1))
            free_bool = (b_mask.sum(-1) > 1) & in_episode
            if cli.event_dt:
                # Event-time CfC: update only on free decision ticks, with
                # dt = elapsed ticks since the previous decision (busy ticks
                # are forced Sleep and carry no learning signal).
                logits = th.zeros(b, t, n_actions, device=device)
                hosts = th.zeros(b, t, 51, device=device) if use_aux else None
                last_free = th.full((b,), -1, dtype=th.long, device=device)
                for step in range(t):
                    rows = th.nonzero(free_bool[:, step], as_tuple=False
                                      ).squeeze(1)
                    if rows.numel() == 0:
                        continue
                    dt = (float(step) - last_free[rows].float()).clamp(min=1.0)
                    if use_aux:
                        q, h_new, hs, _, _ = _run_step(
                            b_obs[rows, step], hh[rows], dt=dt)
                        hosts[rows, step] = hs
                    else:
                        q, h_new = _run_step(
                            b_obs[rows, step], hh[rows], dt=dt)
                    hh[rows] = h_new
                    logits[rows, step] = q
                    last_free[rows] = step
            else:
                logits = []
                hosts = [] if use_aux else None
                for step in range(t):
                    if use_aux:
                        q, hh, hs, _, _ = _run_step(b_obs[:, step], hh)
                        hosts.append(hs)
                    else:
                        q, hh = _run_step(b_obs[:, step], hh)
                    logits.append(q)
                logits = th.stack(logits, dim=1)  # (b, t, n_actions)
            # Zero the loss on busy ticks (mask sum<=1: teacher always Sleeps
            # there and obs shows pending) so Sleep-noise gradients cannot
            # drown the rare free-decision signal.
            free = (b_mask.sum(-1) > 1).float()
            mask = in_episode.float() * free
            # Guard the all-busy degenerate batch (never observed; would NaN).
            denom = mask.sum().clamp(min=1)
            loss = (loss_fn(logits.reshape(-1, n_actions),
                            b_act.reshape(-1)).reshape(b, t) * mask).sum() / denom
            host_acc_term = ""
            if use_aux:
                host_logits = (hosts if isinstance(hosts, th.Tensor)
                               else th.stack(hosts, dim=1))  # (b, t, 51)
                host_tgt = ((b_act - 2) // 3).clone()
                host_tgt[(b_act < 2)] = -100  # Sleep/Monitor: no host
                aux = (aux_fn(host_logits.reshape(-1, host_logits.shape[-1]),
                              host_tgt.reshape(-1)).reshape(b, t)
                       * mask).sum() / denom
                loss = loss + cli.aux_host_weight * aux
                with th.no_grad():
                    hpred = host_logits.argmax(-1)
                    hmask = (host_tgt != -100) & mask.bool()
                    host_correct += int(((hpred == host_tgt) * hmask).sum())
                    host_toks += int(hmask.sum())
                    host_acc_term = (f" host-acc "
                                     f"{host_correct / max(host_toks, 1):.4f}")
            opt.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(agent.parameters(), 10.0)
            opt.step()
            with th.no_grad():
                pred = logits.argmax(-1)
                correct = (pred == b_act) * mask.bool()
                non_sleep = (b_act != 0) * mask.bool()
                tot_correct += int(correct.sum())
                tot_nonsleep_correct += int((correct * non_sleep).sum())
                tot_nonsleep += int(non_sleep.sum())
                tot_toks += int(mask.sum())
                tot_loss += float(loss) * int(mask.sum())
            print(f"epoch {epoch:3d} loss {tot_loss/tot_toks:.4f} "
                  f"acc {tot_correct/tot_toks:.4f} "
                  f"nonsleep-acc {tot_nonsleep_correct/max(tot_nonsleep,1):.4f}"
                  f"{host_acc_term if use_aux else ''}",
                  flush=True)
        # V1 validation pass (no grad, same masking/weights, hidden
        # zero-init per sequence exactly as in training).
        with th.no_grad():
            v_loss, v_toks = 0.0, 0
            for start in range(0, len(val_idx), cli.batch_seqs):
                idx = val_idx[start:start + cli.batch_seqs]
                b_obs = seq_obs[idx].to(device)
                b_act = seq_act[idx].to(device)
                b_len = seq_len[idx].to(device)
                b_mask = seq_mask[idx].to(device)
                b, t, _ = b_obs.shape
                hh = th.zeros(b, cli.hidden_dim, device=device)
                in_episode = (th.arange(t, device=device).unsqueeze(0)
                              < b_len.unsqueeze(1))
                if cli.event_dt:
                    logits = th.zeros(b, t, n_actions, device=device)
                    last_free = th.full((b,), -1, dtype=th.long,
                                        device=device)
                    free_bool = (b_mask.sum(-1) > 1) & in_episode
                    for step in range(t):
                        rows = th.nonzero(free_bool[:, step], as_tuple=False
                                          ).squeeze(1)
                        if rows.numel() == 0:
                            continue
                        dt = (float(step)
                              - last_free[rows].float()).clamp(min=1.0)
                        q, h_new = agent(b_obs[rows, step], hh[rows], dt=dt)
                        hh[rows] = h_new
                        logits[rows, step] = q
                        last_free[rows] = step
                else:
                    logits = []
                    for step in range(t):
                        q, hh = agent(b_obs[:, step], hh)
                        logits.append(q)
                    logits = th.stack(logits, dim=1)
                free = (b_mask.sum(-1) > 1).float()
                mask = in_episode.float() * free
                denom = mask.sum().clamp(min=1)
                vl = (loss_fn(logits.reshape(-1, n_actions),
                              b_act.reshape(-1)).reshape(b, t)
                      * mask).sum() / denom
                v_loss += float(vl) * int(mask.sum())
                v_toks += int(mask.sum())
            val_loss = v_loss / max(v_toks, 1)
        hist.append({"epoch": epoch, "elapsed_s": round(prog.elapsed(), 1),
                     "train_loss": tot_loss / tot_toks,
                     "train_acc": tot_correct / tot_toks,
                     "train_nonsleep_acc": (tot_nonsleep_correct
                                            / max(tot_nonsleep, 1)),
                     "val_loss": val_loss,
                     "val_best": stopper.best,
                     "val_best_epoch": stopper.best_epoch})
        print(f"epoch {epoch:3d} val-loss {val_loss:.4f} "
              f"(best {stopper.best if stopper.best is not None else float('nan'):.4f} "
              f"@{stopper.best_epoch}) "
              f"{prog.line(epoch)}", flush=True)
        if device.type == "cuda":
            print(f"  [gpu] epoch={epoch} "
                  f"alloc_mb={th.cuda.memory_allocated(device)/1024**2:.0f} "
                  f"peak_alloc_mb={th.cuda.max_memory_allocated(device)/1024**2:.0f} "
                  f"peak_reserved_mb={th.cuda.max_memory_reserved(device)/1024**2:.0f}",
                  flush=True)
        if stopper.update(epoch, val_loss, agent):
            print(f"early stop at epoch {epoch} "
                  f"(best val {stopper.best:.4f} @{stopper.best_epoch})",
                  flush=True)
            break
    stopper.restore(agent)

    stamp = th.__version__  # noqa: keep linters quiet about unused import shape
    del stamp
    import datetime
    out = cli.out or ("blue/results/models/bc_rr_"
                      + datetime.datetime.now(datetime.timezone.utc)
                      .strftime("%Y%m%dT%H%M%SZ"))
    ckpt_dir = os.path.join(out, "0")
    os.makedirs(ckpt_dir, exist_ok=True)

    def to_cpu(obj):
        if isinstance(obj, th.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: to_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_cpu(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(to_cpu(v) for v in obj)
        return obj

    th.save(to_cpu(agent.state_dict()), os.path.join(ckpt_dir, "agent.th"))
    # Full resume quad: EPyMARL load_models also restores critic.th and
    # both Adam states, so save a fresh critic (matching training geometry)
    # plus initial optimiser states. Fine-tune re-learns the value head.
    sys.path.insert(0, os.path.join(_REPO_ROOT, "third_party", "epymarl", "src"))
    from modules.critics import REGISTRY as critic_REGISTRY
    import blue.core.wrapper as wrapper
    probe = wrapper.CC4MARLEnv(steps=10, temporal_features=("ages", "belief"),
                               include_root_session=True)
    state_shape = probe.get_env_info()["state_shape"]
    probe.close()
    critic_args = SN(n_actions=n_actions, n_agents=5, hidden_dim=cli.hidden_dim,
                     obs_individual_obs=False, obs_last_action=False,
                     obs_agent_id=True)
    critic = critic_REGISTRY["cv_critic"]({"state": {"vshape": state_shape}},
                                          critic_args)
    # Fresh optimiser states at --opt-lr (NOT the BC-training opt, whose
    # 1e-3 lr would otherwise override the fine-tune --lr on resume).
    save_agent_opt = th.optim.Adam(agent.parameters(), lr=cli.opt_lr)
    save_critic_opt = th.optim.Adam(critic.parameters(), lr=cli.opt_lr)
    th.save(to_cpu(critic.state_dict()), os.path.join(ckpt_dir, "critic.th"))
    th.save(to_cpu(save_agent_opt.state_dict()),
            os.path.join(ckpt_dir, "agent_opt.th"))
    th.save(to_cpu(save_critic_opt.state_dict()),
            os.path.join(ckpt_dir, "critic_opt.th"))
    gpu_stats = {}
    if device.type == "cuda":
        gpu_stats = {
            "cuda_device_name": th.cuda.get_device_name(device),
            "gpu_peak_allocated_mb": round(
                th.cuda.max_memory_allocated(device) / 1024**2, 1),
            "gpu_peak_reserved_mb": round(
                th.cuda.max_memory_reserved(device) / 1024**2, 1),
        }
    with open(os.path.join(out, "bc_manifest.json"), "w") as f:
        json.dump({"demos": cli.demos, "epochs": cli.epochs, "lr": cli.lr,
                   "opt_lr": cli.opt_lr, "agent": cli.agent,
                   "aux_host_weight": cli.aux_host_weight,
                   "attn_layers": cli.attn_layers,
                   "attn_heads": cli.attn_heads,
                   "attn_ff": cli.attn_ff,
                   "slot_emb": cli.slot_emb,
                   "bilinear_history": cli.bilinear_history,
                   "hidden_dim": cli.hidden_dim, "seed": cli.seed,
                   "event_dt": bool(cli.event_dt),
                   "grad_checkpoint": bool(cli.grad_checkpoint),
                   "device": str(device),
                   **gpu_stats,
                   "elapsed_s": round(prog.elapsed(), 1),
                   "weighted": True,
                   "val_frac": cli.val_frac, "val_seed": cli.val_seed,
                   "val_eps": [int(e) for e in val_eps],
                   **{"val_" + k: v for k, v in
                      stopper.summary().items()},
                   "final_acc": tot_correct / tot_toks,
                   "final_nonsleep_acc": (tot_nonsleep_correct
                                          / max(tot_nonsleep, 1))}, f, indent=1)
    with open(os.path.join(out, "train_log.jsonl"), "w") as f:
        for row in hist:
            f.write(json.dumps(row) + "\n")
    print("wrote", ckpt_dir + "/agent.th", flush=True)


if __name__ == "__main__":
    main()
