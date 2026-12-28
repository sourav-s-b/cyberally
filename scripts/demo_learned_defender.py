"""Run one CAGE4 episode with a black-box learned defender (default: Athena).

Usage:
  ./.venv-train/bin/python scripts/demo_learned_defender.py
  ./.venv-train/bin/python scripts/demo_learned_defender.py --defender bc_fact_attn1_20261002/0 --red finite --seed 7629 --steps 400
"""

from __future__ import annotations

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from blue.core.wrapper import BLUE_AGENTS, CC4MARLEnv
from blue.policies.defender import load_defender


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--defender", default="bc_fact_attn1_20261002/0",
                    help="Catalog defender id or baseline name (black-box swap point)")
    ap.add_argument("--red", default="discovery")
    ap.add_argument("--seed", type=int, default=7629)
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args()

    env_kwargs = {}
    if args.defender not in ("round_robin", "masked_random", "sleep"):
        from blue.model_catalog import get_model
        from blue.policies.defender import catalog_env_kwargs
        model = get_model(args.defender)
        env_kwargs = catalog_env_kwargs(model)
    env = CC4MARLEnv(seed=args.seed, steps=args.steps, red_agent=args.red, **env_kwargs)
    env_info = env.get_env_info()
    policy, label = load_defender(args.defender, seed=args.seed, env_info=env_info)
    policy.reset()
    obs = env.reset(seed=args.seed)
    total = 0.0
    for t in range(1, args.steps + 1):
        acts = {a: int(policy.select(env, a)) for a in BLUE_AGENTS}
        obs, rew, term, trunc, info = env.step(acts)
        total += float(rew[0])
        if term or trunc:
            break
    print(f"defender={label}")
    print(f"red={args.red} seed={args.seed} steps={t}")
    print(f"cumulative_reward={total:.2f}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
