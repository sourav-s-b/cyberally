"""Return-conditioned supervised training (RvS rung 1, proposal 14).

Same loop as blue.training.bc on the factorized head, but the GRU also
sees returns-to-go (team RTG / RTG_SCALE appended to obs), trained with
cross-entropy against the logged teacher action. At eval (blue.policies.eval_rvs)
the policy is conditioned on a HIGH target return instead of the true RTG.

Data must carry per-tick team rewards (blue.training.collect_bc --mix logs).
"""

import argparse
import json
import os
from types import SimpleNamespace as SN

import numpy as np

RTG_SCALE = 100.0


def compute_rtg(rewards, lengths):
    """Per-episode returns-to-go, normalized. rewards (E, T) team reward."""
    E, T = rewards.shape
    rtg = np.zeros_like(rewards)
    for e in range(E):
        t = int(lengths[e])
        rtg[e, :t] = np.cumsum(rewards[e, :t][::-1])[::-1] / RTG_SCALE
    return rtg.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="RvS pre-train factorized actor")
    parser.add_argument("--demos", default="blue/results/offline_logs_14.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-seqs", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="episode-blocked validation fraction (V1)")
    parser.add_argument("--val-seed", type=int, default=0)
    parser.add_argument("--early-stop-patience", type=int, default=8,
                        help="Prechelt strips before stop + best restore; "
                             "0 = legacy fixed --epochs")
    parser.add_argument("--attn-layers", type=int, default=0)
    parser.add_argument("--bilinear-history", type=int, default=0,
                        choices=(0, 1))
    parser.add_argument("--agent", default="rnn_factorized",
                        choices=("rnn", "rnn_factorized"))
    parser.add_argument("--aux-host-weight", type=float, default=0.0)
    parser.add_argument("--out", default=None)
    cli = parser.parse_args()

    import torch as th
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
    from blue.policies import factorized
    agent_REGISTRY["rnn_factorized"] = factorized.FactorizedRNNAgent
    data = np.load(cli.demos)
    obs = data["obs"]        # (E, A, T, D)
    actions = data["actions"]
    masks = data["masks"]
    rewards = data["rewards"]  # (E, T) team reward; REQUIRED for RvS
    lengths = data["lengths"]
    n_eps, n_agents, max_len, obs_dim = obs.shape
    n_actions = int(data["masks"].shape[3])
    rtg = compute_rtg(rewards, lengths)  # (E, T)
    print(f"demos: {n_eps} eps x {n_agents} agents x {max_len} ticks, "
          f"obs {obs_dim}, actions {n_actions}")
    print(f"episode returns: min {rewards.sum(1).min():.1f} "
          f"max {rewards.sum(1).max():.1f} mean {rewards.sum(1).mean():.1f}")

    # Flatten episodes x agents; RTG is team-shared so repeat per agent.
    seq_obs = th.from_numpy(obs.reshape(-1, max_len, obs_dim))
    seq_rtg = th.from_numpy(np.repeat(rtg, n_agents, axis=0)
                            .reshape(-1, max_len, 1))
    seq_in = th.cat([seq_obs, seq_rtg], dim=-1)
    seq_act = th.from_numpy(actions.reshape(-1, max_len))
    seq_mask = th.from_numpy(masks.reshape(-1, max_len, n_actions))
    seq_len = th.from_numpy(np.repeat(lengths, n_agents))
    n_seqs = seq_in.shape[0]
    in_dim = obs_dim + 1
    # V1: episode-blocked split BEFORE any fitting (class weights included).
    seq_episode = np.repeat(np.arange(n_eps), n_agents)
    train_eps, val_eps = valsplit.blocked_split(n_eps, cli.val_frac,
                                                cli.val_seed)
    train_idx, val_idx = valsplit.seq_split(seq_episode, train_eps)
    print(f"split: {len(train_eps)} train eps / {len(val_eps)} val eps "
          f"(seed {cli.val_seed})")
    stopper = valsplit.EarlyStopper(patience=cli.early_stop_patience)

    freq = np.bincount(actions[train_eps].reshape(-1),
                       minlength=n_actions).astype(np.float64)
    weight = th.from_numpy((1.0 / np.sqrt(freq + 1.0)).astype(np.float32))
    weight = weight * (n_actions / weight.sum())
    loss_fn = th.nn.CrossEntropyLoss(weight=weight, reduction="none")

    args = SN(hidden_dim=cli.hidden_dim, n_actions=n_actions, use_rnn=True,
              n_agents=n_agents, attn_layers=cli.attn_layers,
              bilinear_history=cli.bilinear_history,
              rtg_dim=1)  # trailing RTG scalar; heads see obs+id as before
    if cli.agent != "rnn_factorized":
        raise SystemExit("RvS needs rnn_factorized (flat head has no RTG split)")
    agent = agent_REGISTRY[cli.agent](in_dim, args)
    opt = th.optim.Adam(agent.parameters(), lr=cli.lr)

    order = train_idx.copy()
    prog = logutil.Progress(cli.epochs)
    hist = []  # per-epoch curve rows -> train_log.jsonl
    tot_nonsleep_correct = tot_nonsleep = 0
    host_correct = host_toks = 0
    use_aux = cli.aux_host_weight > 0
    if use_aux and cli.agent != "rnn_factorized":
        raise SystemExit("--aux-host-weight needs --agent rnn_factorized")
    aux_fn = th.nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    for epoch in range(1, cli.epochs + 1):
        np.random.shuffle(order)
        tot_loss, tot_correct, tot_toks = 0.0, 0, 0
        for start in range(0, len(order), cli.batch_seqs):
            idx = order[start:start + cli.batch_seqs]
            b_in = seq_in[idx]
            b_act = seq_act[idx]
            b_len = seq_len[idx]
            b, t, _ = b_in.shape
            h = th.zeros(b, cli.hidden_dim)
            logits = []
            hosts = [] if use_aux else None
            hh = h
            for step in range(t):
                if use_aux:
                    q, hh, hs, _, _ = agent.decompose(b_in[:, step], hh)
                    hosts.append(hs)
                else:
                    q, hh = agent(b_in[:, step], hh)
                logits.append(q)
            logits = th.stack(logits, dim=1)
            free = (seq_mask[idx].sum(-1) > 1).float()
            mask = ((th.arange(t).unsqueeze(0) < b_len.unsqueeze(1)).float()
                    * free)
            denom = mask.sum().clamp(min=1)
            loss = (loss_fn(logits.reshape(-1, n_actions),
                            b_act.reshape(-1)).reshape(b, t) * mask).sum() / denom
            host_acc_term = ""
            if use_aux:
                host_logits = th.stack(hosts, dim=1)
                host_tgt = ((b_act - 2) // 3).clone()
                host_tgt[(b_act < 2)] = -100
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
        # V1 validation pass (no grad, same masking/weights).
        with th.no_grad():
            v_loss, v_toks = 0.0, 0
            for start in range(0, len(val_idx), cli.batch_seqs):
                idx = val_idx[start:start + cli.batch_seqs]
                b_in = seq_in[idx]
                b_act = seq_act[idx]
                b_len = seq_len[idx]
                b, t, _ = b_in.shape
                hh = th.zeros(b, cli.hidden_dim)
                logits = []
                for step in range(t):
                    q, hh = agent(b_in[:, step], hh)
                    logits.append(q)
                logits = th.stack(logits, dim=1)
                free = (seq_mask[idx].sum(-1) > 1).float()
                mask = ((th.arange(t).unsqueeze(0)
                         < b_len.unsqueeze(1)).float() * free)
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
        if stopper.update(epoch, val_loss, agent):
            print(f"early stop at epoch {epoch} "
                  f"(best val {stopper.best:.4f} @{stopper.best_epoch})",
                  flush=True)
            break
    stopper.restore(agent)

    import datetime
    out = cli.out or ("blue/results/models/rvs_"
                      + datetime.datetime.now(datetime.timezone.utc)
                      .strftime("%Y%m%dT%H%M%SZ"))
    ckpt_dir = os.path.join(out, "0")
    os.makedirs(ckpt_dir, exist_ok=True)
    th.save(agent.state_dict(), os.path.join(ckpt_dir, "agent.th"))
    # NOTE: no critic quad — the (obs+RTG) input dim matches no EPyMARL
    # actor layout, so there is no fine-tune resume path yet (proposal 16
    # would need an RvS-aware updater). Eval only via blue.policies.eval_rvs.
    with open(os.path.join(out, "rvs_manifest.json"), "w") as f:
        json.dump({"demos": cli.demos, "epochs": cli.epochs, "lr": cli.lr,
                   "agent": cli.agent,
                   "aux_host_weight": cli.aux_host_weight,
                   "attn_layers": cli.attn_layers,
                   "bilinear_history": cli.bilinear_history,
                   "hidden_dim": cli.hidden_dim, "seed": cli.seed,
                   "rtg_scale": RTG_SCALE, "weighted": True,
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
    print("wrote", ckpt_dir + "/agent.th")


if __name__ == "__main__":
    main()
