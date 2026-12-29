"""Retraining-in-the-twin attempt (item 3) with a tiny numpy softmax policy.

Why this exists
---------------
CAGE4-trained weights (e.g. Athena) feed the 51-host/155-action CAGE4 geometry.
``cage4_adapter.py`` maps log-derived lab observations into that geometry so a
CAGE4 policy can drive lab actions as a black box. That mapper is *not* a claim
of transfer: the action semantics and timescale differ. This module trains a
fresh small policy **in the OWASP twin** over the same log-derived CAGE4 host
feature vector plus compact traffic/service counters, using rule-teacher
demonstrations. It is a reproducible baseline/attempt, not a validated
improvement over the rule defender.

Only ``blue_observation()`` fields (log/HTTP derived) enter features and labels.
Weights/artifacts stay under ignored ``runs/`` or ``results/``; tests use temp
directories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from environment.owasp.actions import BlueAction, RedAction
from environment.owasp.env import OWASPJuiceShopEnv
from environment.owasp.observations import validate_blue_observation

from .cage4_adapter import lab_host_vector

FEATURE_VERSION = "lab-cage4-hostvec-plus-traffic-v1"
ACTIONS = ("monitor", "detect", "block_ip", "restart")
ATTACK_SEQUENCE = (
    RedAction.DISCOVER_APPLICATION,
    RedAction.DISCOVER_API,
    RedAction.SQL_INJECTION,
    RedAction.BROKEN_AUTHENTICATION,
    RedAction.IDOR,
    RedAction.XSS,
)


def extra_traffic_features(observation: dict) -> list[float]:
    traffic = observation.get("traffic") or {}
    service = observation.get("service") or {}
    defender = observation.get("defender") or {}
    return [
        float(traffic.get("status_2xx", 0) or 0),
        float(traffic.get("status_4xx", 0) or 0),
        float(traffic.get("status_5xx", 0) or 0),
        float(traffic.get("rate_limited", 0) or 0),
        float(traffic.get("auth_failures", 0) or 0),
        float(traffic.get("sql_keyword_requests", 0) or 0),
        float(traffic.get("xss_payload_requests", 0) or 0),
        float(traffic.get("idor_path_requests", 0) or 0),
        float(bool(service.get("web_server_up", True))),
        float(bool(service.get("paused", False))),
        float(len(defender.get("blocked_ips") or [])),
    ]


def twin_features(observation: dict) -> np.ndarray:
    """Log-derived feature vector for the twin-retrained policy."""
    validate_blue_observation(observation)
    base = lab_host_vector(observation, temporal_features=(),
                           include_root_session=True)
    return np.asarray(list(base) + extra_traffic_features(observation),
                      dtype=np.float32)


def teacher_action(observation: dict) -> str:
    """Rule teacher over observable lab fields only."""
    traffic = observation.get("traffic") or {}
    service = observation.get("service") or {}
    defender = observation.get("defender") or {}
    if service.get("paused"):
        return "restart"
    if int(traffic.get("status_5xx", 0) or 0) > 0:
        return "restart"
    if int(traffic.get("sql_keyword_requests", 0) or 0) > 0 or int(
            traffic.get("xss_payload_requests", 0) or 0) > 0 or int(
            traffic.get("idor_path_requests", 0) or 0) > 0:
        if not defender.get("blocked_ips"):
            return "block_ip"
    if int(traffic.get("requests", 0) or 0) > 0:
        return "detect"
    return "monitor"


def _record_episode(env) -> tuple[list[np.ndarray], list[str]]:
    xs, ys = [], []
    obs = env.blue_observation()
    for red_action in ATTACK_SEQUENCE:
        action = teacher_action(obs)
        xs.append(twin_features(obs))
        ys.append(action)
        obs = env.step(red_action, BlueAction(action)).blue_observation
    xs.append(twin_features(obs))
    ys.append(teacher_action(obs))
    return xs, ys


def collect_twin_demos(*, seeds=(8501, 8502), include_unhealthy=False):
    """Collect (features, action_label) demonstrations from twin episodes.

    ``include_unhealthy`` adds a scenario variant with SQLi patched so the
    twin emits 5xx traffic and the rule teacher demonstrates ``restart``.
    """
    all_x, all_y = [], []
    for seed in seeds:
        env = OWASPJuiceShopEnv(seed=seed)
        env.reset()
        xs, ys = _record_episode(env)
        all_x.extend(xs)
        all_y.extend(ys)
        if include_unhealthy:
            bad = OWASPJuiceShopEnv(seed=seed)
            bad.reset()
            bad.state.sql_injection_exposed = False
            xs, ys = _record_episode(bad)
            all_x.extend(xs)
            all_y.extend(ys)
    return np.stack(all_x), all_y


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_softmax(xs: np.ndarray, labels, *, actions=ACTIONS, epochs: int = 400,
                lr: float = 0.5, l2: float = 1e-3) -> dict:
    """Fit a deterministic standardized multinomial logistic policy."""
    actions = tuple(actions)
    index = {name: i for i, name in enumerate(actions)}
    unknown = sorted({label for label in labels if label not in index})
    if unknown:
        raise ValueError(f"labels not in action list: {unknown}")
    x = np.asarray(xs, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("xs must be a nonempty 2-D array")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    normalized = (x - mean) / std
    y = np.asarray([index[label] for label in labels], dtype=np.int64)
    n, dim = normalized.shape
    n_actions = len(actions)
    weights = np.zeros((dim, n_actions), dtype=np.float64)
    bias = np.zeros(n_actions, dtype=np.float64)
    rows = np.arange(n)
    for _ in range(int(epochs)):
        probs = _softmax(normalized @ weights + bias)
        probs[rows, y] -= 1.0
        probs /= n
        weights -= lr * (normalized.T @ probs + l2 * weights)
        bias -= lr * probs.sum(axis=0)
    return {
        "feature_version": FEATURE_VERSION,
        "actions": list(actions),
        "mean": mean,
        "std": std,
        "weights": weights,
        "bias": bias,
    }


def model_probabilities(model: dict, observation: dict) -> np.ndarray:
    features = twin_features(observation).astype(np.float64)
    normalized = (features - np.asarray(model["mean"])) / np.asarray(model["std"])
    return _softmax((normalized @ np.asarray(model["weights"])
                     + np.asarray(model["bias"]))[None, :])[0]


def predict_action(model: dict, observation: dict) -> str:
    probs = model_probabilities(model, observation)
    return str(model["actions"][int(np.argmax(probs))])


def save_model(path: str | Path, model: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        feature_version=np.asarray(model["feature_version"]),
        actions=np.asarray(model["actions"]),
        mean=np.asarray(model["mean"]),
        std=np.asarray(model["std"]),
        weights=np.asarray(model["weights"]),
        bias=np.asarray(model["bias"]),
    )


def load_model(path: str | Path) -> dict:
    data = np.load(Path(path), allow_pickle=False)
    return {
        "feature_version": str(data["feature_version"]),
        "actions": [str(a) for a in data["actions"].tolist()],
        "mean": data["mean"],
        "std": data["std"],
        "weights": data["weights"],
        "bias": data["bias"],
    }


class TwinRetrainedDefender:
    """Policy adapter with the same ``decide(outcomes, observation)`` API."""

    def __init__(self, model: dict):
        if model.get("feature_version") != FEATURE_VERSION:
            raise ValueError("incompatible twin model feature_version")
        self.model = model
        self.label = "twin_retrained_softmax"

    def decide(self, outcomes, observation=None) -> dict:
        if observation is None:
            raise ValueError("observation is required")
        probs = model_probabilities(self.model, observation)
        index = int(np.argmax(probs))
        return {
            "action": str(self.model["actions"][index]),
            "reason": f"{self.label} argmax over log-derived features",
            "confidence": float(probs[index]),
        }

    def act(self, observation: dict) -> dict:
        return self.decide([], observation)


def evaluate_twin(model: dict, *, seeds=(8511, 8512)) -> dict:
    """Greedy closed-loop twin evaluation with rule-vs-retrained comparison."""
    rows = []
    for seed in seeds:
        env = OWASPJuiceShopEnv(seed=seed)
        env.reset()
        steps = 0
        total_reward = 0.0
        for red_action in ATTACK_SEQUENCE:
            obs = env.blue_observation()
            action = predict_action(model, obs)
            step = env.step(red_action, BlueAction(action))
            total_reward += float(step.reward)
            steps += 1
        rows.append({
            "seed": seed,
            "steps": steps,
            "total_reward": total_reward,
            "compromised": bool(env.ground_truth()["compromised"]),
            "blocked_ips": sorted(env.state.blocked_ips),
        })
    return {
        "schema_version": "twin-policy-eval-v1",
        "feature_version": FEATURE_VERSION,
        "seeds": list(seeds),
        "episodes": rows,
        "mean_reward": (sum(r["total_reward"] for r in rows) / len(rows)
                        if rows else None),
        "compromised_episodes": sum(r["compromised"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[8501, 8502])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[8511, 8512])
    parser.add_argument("--include-unhealthy", action="store_true",
                        help="add patched-SQLi twin scenario demos for restart")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--out", default=None,
                        help="save weights under an ignored path e.g. runs/twin_policy.npz")
    args = parser.parse_args(argv)
    xs, ys = collect_twin_demos(seeds=args.train_seeds,
                                include_unhealthy=args.include_unhealthy)
    model = fit_softmax(xs, ys, epochs=args.epochs)
    evaluation = evaluate_twin(model, seeds=args.eval_seeds)
    result = {
        "schema_version": "twin-policy-train-v1",
        "feature_version": FEATURE_VERSION,
        "train_seeds": args.train_seeds,
        "eval_seeds": args.eval_seeds,
        "train_samples": int(xs.shape[0]),
        "feature_dim": int(xs.shape[1]),
        "action_counts": {a: int(ys.count(a)) for a in ACTIONS},
        "eval": evaluation,
        "artifact": str(args.out) if args.out else None,
        "note": "fixture/twin-trained attempt; not validated against real lab",
    }
    if args.out:
        save_model(args.out, model)
        manifest = Path(args.out).with_suffix(".manifest.json")
        manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
