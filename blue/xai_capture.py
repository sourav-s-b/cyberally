"""Record factual XAI for a headless evaluation episode.

The dashboard builds per-decision and per-episode explanations from the live
environment while it steps. The evaluation harness in
``blue.training.architecture_compare`` runs the same CAGE4 wrapper without a
dashboard process, so this module reproduces the dashboard's snapshot logic in a
small, dependency-free capture object that plugs into
``blue.training.mappo_guide.run_team_episode`` through its optional
``step_hooks`` argument.

It records only Blue-visible facts plus the recorded action result. Privileged
simulator truth (compromised/root counts) is stored under
``evaluation_only`` and is never used for policy input or as explanation
evidence, matching ``blue.xai``'s honesty contract.
"""
from __future__ import annotations

from datetime import datetime, timezone

from blue.core.baselines import count_compromised, decode_index
from blue.core.wrapper import BLUE_AGENTS
from blue.xai import build_decision_explanation, build_episode_summary


def _zone_label(env, agent: str, host: str | None) -> str | None:
    if not host:
        return None
    subnets = env.subnets.get(agent, {}).get(host, ())
    text = ", ".join(sorted(map(str, subnets)))
    return text or None


class XaiEpisodeCapture:
    """Collect per-decision XAI for one rollout episode.

    Pass an instance as ``step_hooks`` to ``run_team_episode``; call
    :meth:`summary` after the rollout returns to obtain the per-episode report
    and :meth:`decisions` for the SIEM NDJSON rows.
    """

    def __init__(self, *, seed: int, horizon: int, policy: str, red_agent: str):
        self.seed = seed
        self.horizon = horizon
        self.policy = policy
        self.red_agent = red_agent
        self.decisions: list[dict] = []
        self.events: list[dict] = []
        self.blue_trace: list[dict] = []
        self.reward_history: list[dict] = []
        self.cumulative_reward = 0.0
        self.tick = 0
        self.status = "running"
        self._before: dict[str, dict] = {}
        self._env = None

    # run_team_episode step hooks -------------------------------------
    def before_step(self, env, tick: int, actions: dict) -> None:
        self._env = env
        self.tick = tick
        self._before = {}
        for agent in BLUE_AGENTS:
            action, host = decode_index(env, agent, int(actions[agent]))
            awaiting = env._awaiting.get(agent)
            tracker = env.trackers[agent]
            last_result = tracker.last_result.get(host) if host else None
            idx = BLUE_AGENTS.index(agent)
            mask = list(env.get_avail_agent_actions(idx))
            chosen_index = int(actions[agent])
            legal = bool(0 <= chosen_index < len(mask) and mask[chosen_index])
            self._before[agent] = {
                "action": action,
                "target": host,
                "evidence_before": tracker.state.get(host, "UNKNOWN") if host else None,
                "pending_before": bool(awaiting),
                "last_action": last_result[0] if last_result else None,
                "last_result": last_result[1] if last_result else None,
                "submitted_legal": legal,
                "mask_size": int(sum(1 for value in mask if value)),
            }

    def after_step(self, env, tick: int, actions: dict, rewards) -> None:
        reward = float(rewards[0]) if rewards is not None else 0.0
        self.tick = tick
        self.cumulative_reward += reward
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.reward_history.append({
            "tick": tick,
            "reward": round(reward, 4),
            "cumulative": round(self.cumulative_reward, 4),
        })
        for agent in BLUE_AGENTS:
            before = self._before.get(agent)
            if before is None:
                continue
            action = before["action"]
            host = before["target"]
            observation = env.env.get_last_observation(agent).data
            success = observation.get("success")
            if success is not None:
                result = str(success)
            elif action in ("Analyse", "Remove", "Restore") and host in env._awaiting.get(agent, (None, None)):
                result = "pending"
            else:
                result = "issued"
            tracker = env.trackers[agent]
            evidence_after = tracker.state.get(host, "UNKNOWN") if host else None
            xai_result = result if action not in ("Sleep", "Monitor") else None
            explanation = build_decision_explanation(
                step=tick,
                agent=agent,
                action=action,
                target=host,
                result=xai_result,
                policy=self.policy,
                evidence_before=before["evidence_before"],
                evidence_after=evidence_after,
                pending_before=before["pending_before"],
                pending_after=bool(env._awaiting.get(agent)),
                last_action=before["last_action"],
                last_result=before["last_result"],
                submitted_legal=before["submitted_legal"],
                mask_size=before["mask_size"],
                mechanism=self.policy,
                zone_label=_zone_label(env, agent, host),
            )
            self.decisions.append(explanation)
            self.events.append({
                "time": stamp,
                "step": tick,
                "type": "defense",
                "agent": agent,
                "action": action,
                "target": host,
                "result": result,
                "reward": reward,
                "explanation": explanation,
            })
            self.blue_trace.append({
                "time": stamp,
                "step": tick,
                "agent": agent,
                "action": action,
                "target": host,
                "result": result,
                "reward": round(reward, 4),
                "explanation": explanation,
            })

    # finalisation ----------------------------------------------------
    def _hosts(self, env) -> list[dict]:
        hosts = []
        for agent in BLUE_AGENTS:
            tracker = env.trackers[agent]
            awaiting = env._awaiting.get(agent)
            for host in env.hostnames[agent]:
                last_result = tracker.last_result.get(host)
                hosts.append({
                    "name": host,
                    "agent": agent,
                    "blue_evidence": tracker.state.get(host, "UNKNOWN"),
                    "pending": host in getattr(tracker, "pending_until", {}),
                    "pending_action": (awaiting[1] if awaiting and awaiting[0] == host else None),
                    "last_action": last_result[0] if last_result else None,
                    "last_result": last_result[1] if last_result else None,
                })
        return hosts

    def summary(self, env=None, *, terminated: bool = False) -> dict:
        env = env if env is not None else self._env
        if env is None:
            raise RuntimeError("XaiEpisodeCapture.summary called before any rollout step")
        self.status = "complete" if terminated else "truncated"
        compromised, root = count_compromised(env)
        state = {
            "status": self.status,
            "scenario": "CAGE4 Enterprise",
            "simulator": "CybORG CAGE4 EnterpriseScenarioGenerator",
            "red_agent": self.red_agent,
            "blue_policy": self.policy,
            "seed": self.seed,
            "tick": self.tick,
            "horizon": self.horizon,
            "native_team_reward_cumulative": round(self.cumulative_reward, 3),
            "reward_history": list(self.reward_history),
            "evaluation_only": {
                "red_occupied_hosts": compromised,
                "red_root_hosts": root,
                "note": "Privileged simulator truth for evaluation; never used by the Blue policy.",
            },
            "hosts": self._hosts(env),
            "events": list(self.events),
            "blue_trace": list(self.blue_trace),
        }
        return build_episode_summary(state)
