"""Local web dashboard backed by the project's CAGE4 simulator.

Run from the repository root with ``.venv-train/bin/python -m
blue.dashboard_server`` to enable local checkpoint discovery/loading. This
adapter uses the existing CAGE4 wrapper and policies. It is a local research
UI, not a network service or a real-host control interface.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network
import importlib.util
import mimetypes
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse
from zipfile import BadZipFile

try:
    from blue.core import wrapper
    from blue.core.baselines import (
        MaskedRandomBaseline,
        RoundRobinBaseline,
        SleepBaseline,
        count_compromised,
        decode_index,
    )
    from blue.model_catalog import catalog as model_catalog, get_model
    from blue.model_bundle import install_bundled_models
    from blue.xai import build_decision_explanation, build_episode_summary
except ModuleNotFoundError as exc:
    raise SystemExit(
        "CAGE4 dashboard dependencies are missing from this Python interpreter. "
        "Use the project training environment: ./.venv-train/bin/python -m blue.dashboard_server "
        "(Windows: .venv-train\\Scripts\\python.exe -m blue.dashboard_server)."
    ) from exc


from loop_eval.siem_export_ndjson import bulk_lines
from loop_eval.soc import Collector, FILTERS, Store
from loop_eval.soc_auditor import ollama_rank, report
from loop_eval.soc_metrics import Evaluation

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = ROOT / "frontend"
DIST_ROOT = FRONTEND_ROOT / "dist"
TICK_SECONDS = 0.6
MAX_EVENTS = 500
MAX_RED_TRACE = 90
MAX_BLUE_TRACE = 200
MAX_STEPS = 1500
MAX_SPEED = 8.0
MIN_SPEED = 0.1
LLM_RED_AGENT = "llm-planner"
LLM_RED_MODEL = "qwen2.5:3b"
LLM_RED_MAX_REQUESTS = 36
LLM_RED_PLAN_INTERVAL = 20
LLM_RED_MAX_PLANS = 2
LLM_RED_TIMEOUT_SECONDS = 45.0

ZONE_INFO = {
    "restricted_zone_a": ("Restricted Zone A", "restricted"),
    "operational_zone_a": ("Operational Zone A", "operational"),
    "restricted_zone_b": ("Restricted Zone B", "restricted"),
    "operational_zone_b": ("Operational Zone B", "operational"),
    "public_access_zone": ("Public Access Zone", "public"),
    "admin_network": ("Admin Network", "admin"),
    "office_network": ("Office Network", "office"),
    "contractor_network": ("Contractor Network", "contractor"),
    "internet": ("Internet", "internet"),
}


def _host_zone(host_name: str) -> tuple[str, str, str]:
    zone_id = str(host_name).split("_subnet", 1)[0]
    label, kind = ZONE_INFO.get(
        zone_id,
        (zone_id.replace("_", " ").title() or "Unknown zone", "shared"),
    )
    return zone_id, label, kind


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def load_lab_logs(limit: int = 50) -> list[dict]:
    """Read lab demo JSONL audit records (real-attack pipeline)."""
    runs = ROOT / "runs"
    records = []
    if not runs.exists():
        return records
    for path in sorted(runs.glob("lab_demo*.jsonl")):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
        except Exception:
            continue
    records.sort(key=lambda r: r.get("ts", 0), reverse=True)
    return records[:limit]


class Dashboard:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.env = None
        self.policy = None
        self.policy_name = None
        self.policy_meta = None
        self.red_name = None
        self.status = "idle"
        self.seed = None
        self.steps = 400
        self.tick = 0
        self.started_at = None
        self.cumulative_reward = 0.0
        self.speed = 1.0
        self.events = deque(maxlen=MAX_EVENTS)
        self.reward_history = deque(maxlen=400)
        self.red_trace = deque(maxlen=MAX_RED_TRACE)
        self._red_marks = {}
        self.blue_trace = deque(maxlen=MAX_BLUE_TRACE)
        self.error = None
        self.soc = None
        self.soc_evaluation = None
        self.soc_store = None
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @staticmethod
    def _validate_speed(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("speed must be a number")
        value = float(value)
        if not MIN_SPEED <= value <= MAX_SPEED:
            raise ValueError(f"speed must be between {MIN_SPEED:g} and {MAX_SPEED:g}")
        return value

    @staticmethod
    def _policy(name: str, seed: int):
        from blue.policies.defender import load_baseline
        policy, label = load_baseline(name, seed=seed)
        return policy

    def _build_policy(self, model, policy_name: str, seed: int):
        # Single black-box swap point: all defender loading goes through
        # blue.policies.defender so dashboard/lab/eval can swap models by id.
        from blue.policies.defender import load_baseline, load_catalog_defender
        if model is None:
            return load_baseline(policy_name, seed=seed)
        return load_catalog_defender(
            model, seed=seed, env_info=self.env.get_env_info(), root=ROOT)

    def start(self, payload: dict) -> dict:
        seed = payload.get("seed", 7629)
        steps = payload.get("steps", 400)
        red_name = payload.get("red_agent", "discovery")
        red_model = payload.get("red_model", LLM_RED_MODEL)
        policy_name = payload.get("blue_policy", "round_robin")
        speed = self._validate_speed(payload.get("speed", 1.0))
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        if (isinstance(steps, bool) or not isinstance(steps, int)
                or not 3 <= steps <= MAX_STEPS):
            raise ValueError(f"steps must be an integer from 3 to {MAX_STEPS}")
        red_choices = set(wrapper.RED_AGENTS) | {LLM_RED_AGENT}
        if not isinstance(red_name, str) or red_name not in red_choices:
            raise ValueError(f"unknown CAGE4 Red variant: {red_name}")
        if not isinstance(red_model, str) or not red_model.strip():
            raise ValueError("red_model must be a non-empty Ollama model tag")
        red_model = red_model.strip()
        model = None
        temporal_features = ()
        include_root_session = True
        if policy_name not in ("round_robin", "masked_random", "sleep"):
            model = get_model(policy_name)
            temporal_features = tuple(model["temporal_features"])
            include_root_session = model["include_root_session"]
        with self.lock:
            if self.env is not None:
                self.env.close()
            self.env = None
            self.status = "idle"
            self.error = None
            if red_name == LLM_RED_AGENT:
                from red.blue_env import CC4LLMEnv
                try:
                    self.env = CC4LLMEnv(
                        seed=seed, steps=steps,
                        temporal_features=temporal_features,
                        include_root_session=include_root_session,
                        llm_config={
                            "model": red_model,
                            "timeout_seconds": LLM_RED_TIMEOUT_SECONDS,
                            "max_requests": LLM_RED_MAX_REQUESTS,
                        },
                        planner_config={
                            "interval": LLM_RED_PLAN_INTERVAL,
                            "max_plans_per_agent": LLM_RED_MAX_PLANS,
                        })
                except ValueError as exc:
                    self.error = f"LLM Red unavailable: {exc}"
                    raise
                except OSError as exc:
                    self.error = (
                        "LLM Red needs local Ollama at 127.0.0.1:11434 with "
                        f"{red_model} installed: {exc}")
                    raise ValueError(self.error) from exc
            else:
                self.env = wrapper.CC4MARLEnv(
                    seed=seed, steps=steps, red_agent=red_name,
                    temporal_features=temporal_features,
                    include_root_session=include_root_session)
            self.env.reset(seed=seed)
            try:
                policy, policy_label = self._build_policy(
                    model, policy_name, seed)
            except Exception as exc:
                self.env.close()
                self.env = None
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                raise
            policy.reset()
            self.policy = policy
            self.soc = Collector()
            self.soc_evaluation = Evaluation()
            self.soc_hosts = set().union(*self.env.hostnames.values())
            self.soc_evaluation.observe(0, self.soc_hosts, self.env._compromised_set(), [])
            self._soc_store().ingest(self.soc.observations(
                self.env, wrapper.BLUE_AGENTS, datetime.now(timezone.utc).isoformat()))
            self.policy_name = policy_label
            self.policy_meta = model
            self.red_name = red_name
            self.seed = seed
            self.steps = steps
            self.tick = 0
            self.cumulative_reward = 0.0
            self.speed = speed
            self.events.clear()
            self.reward_history.clear()
            self.red_trace.clear()
            self._red_marks.clear()
            self.blue_trace.clear()
            self.error = None
            self.started_at = time.monotonic()
            self.status = "running"
            self._event("system", "CAGE4 episode started", {
                "seed": seed, "horizon": steps,
                "red_agent": red_name, "blue_policy": policy_name,
                **({"red_model": red_model} if red_name == LLM_RED_AGENT else {}),
            })
            return self._state_locked()

    def control(self, running: bool, speed=None) -> dict:
        with self.lock:
            if self.env is None:
                raise ValueError("launch a CAGE4 episode first")
            if self.status in ("complete", "error", "stopped"):
                raise ValueError("the episode has already ended; launch a new one")
            if speed is not None:
                self.speed = self._validate_speed(speed)
            self.status = "running" if running else "paused"
            self._event("system", "CAGE4 episode resumed" if running else "CAGE4 episode paused", {
                "speed": self.speed,
            })
            return self._state_locked()

    def stop(self) -> dict:
        with self.lock:
            if self.env is None:
                raise ValueError("launch a CAGE4 episode first")
            if self.status in ("complete", "error", "stopped"):
                raise ValueError("the episode has already ended; launch a new one")
            self.status = "stopped"
            self._event("system", "CAGE4 episode stopped", {"step": self.tick})
            return self._state_locked()

    def _event(self, kind: str, description: str, details: dict) -> None:
        self.events.appendleft({
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": self.tick,
            "type": kind,
            "description": description,
            **details,
        })

    def _run(self) -> None:
        while True:
            time.sleep(TICK_SECONDS / getattr(self, "speed", 1.0))
            with self.lock:
                if self.status != "running" or self.env is None:
                    continue
                try:
                    chosen = {
                        agent: int(self.policy.select(self.env, agent))
                        for agent in wrapper.BLUE_AGENTS
                    }
                    decoded = {
                        agent: decode_index(self.env, agent, chosen[agent])
                        for agent in wrapper.BLUE_AGENTS
                    }
                    xai_before = {}
                    for agent in wrapper.BLUE_AGENTS:
                        agent_idx = wrapper.BLUE_AGENTS.index(agent)
                        action, host = decoded[agent]
                        awaiting_before = self.env._awaiting.get(agent)
                        tracker = self.env.trackers[agent]
                        last_result = tracker.last_result.get(host) if host else None
                        mask = list(self.env.get_avail_agent_actions(agent_idx))
                        chosen_index = int(chosen[agent])
                        submitted_legal = bool(
                            0 <= chosen_index < len(mask)
                            and mask[chosen_index]
                        )
                        xai_before[agent] = {
                            "action": action,
                            "target": host,
                            "evidence_before": tracker.state.get(host, "UNKNOWN") if host else None,
                            "pending_before": bool(awaiting_before),
                            "last_action": last_result[0] if last_result else None,
                            "last_result": last_result[1] if last_result else None,
                            "submitted_legal": submitted_legal,
                            "mask_size": int(sum(1 for value in mask if value)),
                        }
                    self.soc.before_step(self.env, chosen, decoded)
                    _, rewards, terminated, truncated, _ = self.env.step(chosen)
                    soc_events = self.soc.after_step(self.env, wrapper.BLUE_AGENTS)
                    self._soc_store().ingest(soc_events)
                    self.soc_evaluation.observe(self.env._tick, self.soc_hosts,
                                                self.env._compromised_set(), soc_events)
                    if hasattr(self.policy, "observe_step"):
                        self.policy.observe_step(chosen, rewards)
                    self.tick += 1
                    reward = float(rewards[0])
                    self.cumulative_reward += reward
                    self.reward_history.append({
                        "tick": self.tick,
                        "reward": round(reward, 4),
                        "cumulative": round(self.cumulative_reward, 4),
                    })
                    policy_name = self.policy_name or type(self.policy).__name__
                    policy_rationale = getattr(self.policy, "last_reason", None)
                    mechanism = getattr(self.policy, "last_mechanism", None) or type(self.policy).__name__
                    for agent in wrapper.BLUE_AGENTS:
                        action, host = decoded[agent]
                        observation = self.env.env.get_last_observation(agent).data
                        success = observation.get("success")
                        if success is not None:
                            result = str(success)
                        elif action in ("Analyse", "Remove", "Restore") and host in self.env._awaiting.get(agent, (None, None)):
                            result = "pending"
                        else:
                            result = "issued"
                        before = xai_before[agent]
                        tracker = self.env.trackers[agent]
                        evidence_after = tracker.state.get(host, "UNKNOWN") if host else None
                        zone_label = _host_zone(host)[1] if host else None
                        xai_result = result if action not in ("Sleep", "Monitor") else None
                        explanation = build_decision_explanation(
                            step=self.tick,
                            agent=agent,
                            action=action,
                            target=host,
                            result=xai_result,
                            policy=policy_name,
                            evidence_before=before["evidence_before"],
                            evidence_after=evidence_after,
                            pending_before=before["pending_before"],
                            pending_after=bool(self.env._awaiting.get(agent)),
                            last_action=before["last_action"],
                            last_result=before["last_result"],
                            submitted_legal=before["submitted_legal"],
                            mask_size=before["mask_size"],
                            mechanism=mechanism,
                            policy_rationale=str(policy_rationale) if policy_rationale else None,
                            zone_label=zone_label,
                        )
                        self._event("defense", f"Chose {action} on {host}", {
                            "agent": agent, "action": action, "target": host,
                            "result": result, "reward": reward,
                            "explanation": explanation,
                        })
                        self.blue_trace.appendleft({
                            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "step": self.tick,
                            "agent": agent,
                            "action": action,
                            "target": host,
                            "result": result,
                            "reward": round(reward, 4),
                            "explanation": explanation,
                        })
                    self._capture_red_trace()
                    red_total, red_root = count_compromised(self.env)
                    self._event("evaluation", "Privileged CAGE4 Red-session snapshot", {
                        "red_occupied_hosts": red_total,
                        "red_root_hosts": red_root,
                        "evaluation_only": True,
                    })
                    if terminated or truncated:
                        self.status = "complete"
                        self._event("system", "CAGE4 episode completed", {})
                except Exception as exc:  # surface simulator errors in the dashboard
                    self.status = "error"
                    self.error = f"{type(exc).__name__}: {exc}"
                    self._event("system", "CAGE4 episode stopped with an error", {"error": self.error})

    def _capture_red_trace(self) -> None:
        """Record Red actions and planner metadata; never feed them to Blue."""
        interfaces = getattr(self.env.env, "agent_interfaces", {})
        executed = getattr(self.env.env, "action", {}) or {}
        for name in sorted(interfaces):
            if not name.startswith("red_agent_"):
                continue
            agent = interfaces[name].agent
            decision = getattr(agent, "last_decision", None)
            if not isinstance(decision, dict):
                decision = None
            actions = executed.get(name) or []
            action = actions[-1] if actions else getattr(agent, "last_action", None)
            action_name = (decision.get("selected_action") if decision else None)
            if action_name is None and action is not None:
                action_name = type(action).__name__
            parameters = (decision.get("selected_parameters") if decision else None)
            if parameters is None and action is not None:
                parameters = action.get_params()
            parameters = self._json_safe(parameters or {})
            target = None
            for key in ("hostname", "ip_address", "subnet"):
                if parameters.get(key) not in (None, ""):
                    target = parameters[key]
                    break
            result = None
            try:
                success = self.env.env.get_last_observation(name).data.get("success")
                if success is not None:
                    result = getattr(success, "name", None) or str(success)
            except (AttributeError, KeyError, TypeError):
                pass
            marker = (
                self.tick,
                action_name,
                json.dumps(parameters, sort_keys=True, default=str),
                decision.get("decision") if decision else None,
            )
            if self._red_marks.get(name) == marker:
                continue
            self._red_marks[name] = marker
            latency = decision.get("latency_seconds") if decision else None
            self.red_trace.appendleft({
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "step": self.tick,
                "agent": name,
                "goal": decision.get("goal") if decision else None,
                "focus_ip": decision.get("focus_ip") if decision else None,
                "action": action_name,
                "target": target,
                "result": result,
                "parameters": parameters,
                "plan_status": ((decision.get("plan_status")
                                 or decision.get("fallback_reason"))
                                if decision else "native"),
                "plan_attempts": decision.get("plan_attempts") if decision else None,
                "prompt_sha256": decision.get("prompt_sha256") if decision else None,
                "latency_seconds": (round(float(latency), 3)
                                    if isinstance(latency, (int, float)) else None),
            })

    def _red_llm_state(self) -> dict | None:
        if self.red_name != LLM_RED_AGENT or self.env is None:
            return None
        client = getattr(self.env, "llm_client", None)
        model = getattr(self.env, "llm_model", {}) or {}
        if client is None:
            return None
        return {
            "mode": "ollama",
            "model": client.config.model,
            "digest": model.get("digest"),
            "ollama_version": model.get("ollama_version"),
            "requests": client.requests,
            "budget": client.config.max_requests,
            "usage": dict(client.usage),
            "planner_interval": LLM_RED_PLAN_INTERVAL,
            "max_plans_per_agent": LLM_RED_MAX_PLANS,
        }

    def _state_locked(self) -> dict:
        if self.env is None:
            return {
                "status": "idle", "connected": True, "simulator": "CybORG CAGE4",
                "tick": 0, "horizon": self.steps, "events": [],
                "speed": self.speed, "reward_history": [],
                "red_llm": None, "red_trace": [], "blue_trace": [],
                "xai_episode": build_episode_summary({"status": "idle", "events": []}),
            }
        compromised, root = count_compromised(self.env)
        hosts = []
        for agent in wrapper.BLUE_AGENTS:
            tracker = self.env.trackers[agent]
            awaiting = self.env._awaiting.get(agent)
            for host in self.env.hostnames[agent]:
                zone_id, zone_label, zone_kind = _host_zone(host)
                last_result = tracker.last_result.get(host)
                hosts.append({
                    "name": host,
                    "agent": agent,
                    "subnet": ", ".join(sorted(map(str, self.env.subnets[agent].get(host, [])))),
                    "zone_id": zone_id,
                    "zone_label": zone_label,
                    "zone_kind": zone_kind,
                    "blue_evidence": tracker.state.get(host, "UNKNOWN"),
                    "pending": host in tracker.pending_until,
                    "pending_action": (awaiting[1] if awaiting and awaiting[0] == host
                                       else None),
                    "last_action": last_result[0] if last_result else None,
                    "last_result": last_result[1] if last_result else None,
                    "last_analysis": getattr(tracker, "last_analysis", {}).get(host) if host else None,
                    "last_remediation": getattr(tracker, "last_remediation", {}).get(host) if host else None,
                })
        elapsed = max(0, int(time.monotonic() - self.started_at)) if self.started_at else 0
        state = {
            "status": self.status,
            "connected": True,
            "simulator": "CybORG CAGE4 EnterpriseScenarioGenerator",
            "scenario": "CAGE4 Enterprise",
            "red_agent": self.red_name,
            "red_llm": self._red_llm_state(),
            "red_trace": list(self.red_trace),
            "blue_trace": list(self.blue_trace),
            "blue_policy": self.policy_name,
            "blue_policy_model": self.policy_meta,
            "seed": self.seed,
            "soc_episode_id": self.soc.episode_id if self.soc else None,
            "tick": self.tick,
            "horizon": self.steps,
            "elapsed_seconds": elapsed,
            "speed": self.speed,
            "tick_seconds": round(TICK_SECONDS / self.speed, 3),
            "native_team_reward_cumulative": round(self.cumulative_reward, 3),
            "reward_history": list(self.reward_history),
            "evaluation_only": {
                "red_occupied_hosts": compromised,
                "red_root_hosts": root,
                "note": "Privileged simulator truth for evaluation; never used by the Blue policy.",
            },
            "hosts": hosts,
            "events": list(self.events),
            "error": self.error,
        }
        state["xai_episode"] = build_episode_summary(state)
        return state

    def _soc_store(self):
        with self.lock:
            if self.soc_store is None:
                path = Path(os.environ.get("CYBERALLY_SIEM_DB", ROOT / "results" / "soc.sqlite3"))
                path.parent.mkdir(parents=True, exist_ok=True)
                self.soc_store = Store(path)
            return self.soc_store

    def soc_state(self, filters):
        store = self._soc_store()
        with self.lock:
            episode_id = self.soc.episode_id if self.soc else None
            metrics = None
            if episode_id and filters.get("episode_id", episode_id) == episode_id:
                incidents = store.search(incidents=True, episode_id=episode_id,
                                         limit=2**63 - 1)
                metrics = self.soc_evaluation.summary(incidents)
        return {"events": store.search(**filters),
                "incidents": store.search(incidents=True, **filters),
                "evaluation_only": metrics}

    def state(self) -> dict:
        with self.lock:
            return self._state_locked()

    @staticmethod
    def _json_safe(value):
        if isinstance(value, dict):
            return {str(key): Dashboard._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [Dashboard._json_safe(item) for item in value]
        if isinstance(value, (IPv4Address, IPv4Network, IPv6Address, IPv6Network)):
            return str(value)
        if hasattr(value, "item"):
            try:
                return value.item()
            except (ValueError, TypeError):
                pass
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    def blue_view(self) -> dict:
        """Return the per-agent Blue cache only; never include evaluation truth."""
        with self.lock:
            if self.env is None:
                return {"status": "idle", "tick": 0, "horizon": self.steps,
                        "agents": []}
            agents = []
            for agent in wrapper.BLUE_AGENTS:
                tracker = self.env.trackers[agent]
                hosts = []
                awaiting = self.env._awaiting.get(agent)
                for host in self.env.hostnames[agent]:
                    zone_id, zone_label, zone_kind = _host_zone(host)
                    last_result = tracker.last_result.get(host)
                    hosts.append({
                        "name": host,
                        "subnets": sorted(map(str, self.env.subnets[agent].get(host, []))),
                        "zone_id": zone_id,
                        "zone_label": zone_label,
                        "zone_kind": zone_kind,
                        "evidence": tracker.state.get(host, "UNKNOWN"),
                        "pending": host in tracker.pending_until,
                        "pending_action": (awaiting[1] if awaiting and awaiting[0] == host
                                           else None),
                        "last_action": last_result[0] if last_result else None,
                        "last_result": last_result[1] if last_result else None,
                        "observation": self._json_safe(self.env.views[agent].get(host, {})),
                    })
                pending_action = self.env._awaiting.get(agent)
                agents.append({
                    "name": agent,
                    "hosts": hosts,
                    "pending_action": ({"host": pending_action[0],
                                        "action": pending_action[1]}
                                       if pending_action else None),
                })
            return {
                "status": self.status,
                "simulator": "CybORG CAGE4",
                "tick": self.tick,
                "horizon": self.steps,
                "blue_policy": self.policy_name,
                "agents": agents,
                "blue_trace": list(self.blue_trace),
                "xai_per_decision": [
                    entry["explanation"] for entry in self.blue_trace
                    if entry.get("explanation")
                ],
                "xai_episode_source": "/api/state#xai_episode",
                "view_scope": "Blue-owned hosts, retained Blue observations and Blue evidence tracker only.",
            }


dashboard = Dashboard()


def _frontend_file(path: str) -> Path | None:
    """Map a dashboard URL to a file under frontend/dist, rejecting traversal."""
    if path in {"/", "/index.html", "/frontend", "/frontend/", "/frontend/index.html"}:
        return DIST_ROOT / "index.html"
    assets_root = (DIST_ROOT / "assets").resolve()
    for prefix in ("/assets/", "/frontend/assets/"):
        if path.startswith(prefix):
            candidate = (assets_root / path[len(prefix):]).resolve()
            if candidate.is_relative_to(assets_root) and candidate.is_file():
                return candidate
            return None
    return None


class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        print("[dashboard] " + fmt % args)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _payload(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 16384:
            raise ValueError("request body is too large")
        if not length:
            return {}
        value = json.loads(self.rfile.read(length))
        if not isinstance(value, dict):
            raise ValueError("request body must be a JSON object")
        return value

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path == "/api/soc":
            query = parse_qs(url.query)
            return self._json(200, dashboard.soc_state(
                {key: query[key][0] for key in FILTERS & query.keys()}))
        if path == "/api/soc/export":
            query = parse_qs(url.query)
            filters = {key: query[key][0] for key in FILTERS & query.keys()}
            events = dashboard._soc_store().search(limit=2**63 - 1, **filters)
            body = "".join(bulk_lines(events, "cyberally-soc")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/state":
            return self._json(200, dashboard.state())
        if path == "/api/blue-view":
            return self._json(200, dashboard.blue_view())
        if path == "/api/models":
            try:
                return self._json(200, {
                    "models": model_catalog(),
                    "torch_available": _torch_available(),
                })
            except Exception as exc:
                print(f"[dashboard] model catalog unavailable: {exc}")
                return self._json(200, {
                    "models": [],
                    "catalog_error": f"{type(exc).__name__}: {exc}",
                    "torch_available": _torch_available(),
                })
        if path == "/api/lab-log":
            return self._json(200, {"records": load_lab_logs()})
        if path == "/api/export":
            return self._json(200, dashboard.state())
        if path.startswith("/api/"):
            return self._json(404, {"error": "unknown API endpoint"})
        # Chrome DevTools probes this path; answer quietly to keep the log clean.
        if path.startswith("/.well-known/"):
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not (DIST_ROOT / "index.html").is_file():
            return self._json(
                503,
                {
                    "error": (
                        "frontend build missing; run "
                        "`cd frontend && npm install && npm run build`"
                    )
                },
            )
        file_path = _frontend_file(path)
        if file_path is None:
            return self._json(404, {"error": "file not found"})
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(file_path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            payload = self._payload()
            path = urlparse(self.path).path
            if path == "/api/soc/report":
                incident_id = payload.get("incident_id")
                if not isinstance(incident_id, str):
                    raise ValueError("incident_id is required")
                store = dashboard._soc_store()
                incident = store.incident(incident_id)
                if incident is None:
                    return self._json(404, {"error": "incident not found"})
                evidence = store.evidence(incident)
                model = os.environ.get("CYBERALLY_SOC_OLLAMA_MODEL")
                rank = (lambda facts: ollama_rank(model, facts)) if model else None
                return self._json(200, report(incident, evidence, rank=rank))
            if path == "/api/start":
                return self._json(200, dashboard.start(payload))
            if path == "/api/control":
                running = payload.get("running")
                if not isinstance(running, bool):
                    raise ValueError("running must be a boolean")
                return self._json(200, dashboard.control(running, payload.get("speed")))
            if path == "/api/stop":
                return self._json(200, dashboard.stop())
            return self._json(404, {"error": "unknown API endpoint"})
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            print(f"[dashboard] request failed: {type(exc).__name__}: {exc}")
            return self._json(500, {
                "error": f"{type(exc).__name__}: {exc}",
            })


def main() -> None:
    try:
        installed_models = install_bundled_models()
    except (BadZipFile, OSError, ValueError) as exc:
        raise SystemExit(f"Could not install bundled dashboard models: {exc}") from exc
    if installed_models:
        print(f"[dashboard] Installed {installed_models} bundled model files.")

    port = int(os.environ.get("CYBERALLY_DASHBOARD_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"CAGE4 dashboard: http://127.0.0.1:{port}")
    if not _torch_available():
        print("[dashboard] PyTorch not found: saved actor checkpoints will be unavailable.")
        print("[dashboard] Restart with ./.venv-train/bin/python -m blue.dashboard_server to load them.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with dashboard.lock:
            if dashboard.env is not None:
                dashboard.env.close()


if __name__ == "__main__":
    main()
