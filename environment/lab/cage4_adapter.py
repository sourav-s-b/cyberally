"""Point 3 integration: CAGE4-observation feature mapper + lab policy adapter.

This is the bridge that lets a CAGE4-trained black-box defender (for example
Athena ``bc_fact_attn1_20261002/0``) act on the one-host OWASP lab through the
same 10 base features and optional temporal groups used by ``blue.core``.

Honesty notes:
- The mapping is a documented projection from log-derived lab observations to
  CAGE4-shaped host evidence. It is not a claim that Juice Shop HTTP logs are
  CAGE4 host telemetry, nor that weights trained on CAGE4 are validated for the
  real lab without twin/lab fine-tuning and fresh evaluation.
- Only log/HTTP-derived observation fields are used; no privileged twin truth.
"""

from __future__ import annotations

from ipaddress import IPv4Network

import numpy as np

from blue.core.masking import BlueZoneTracker
from blue.core.obs_features import (
    ROOT_SESSION_INDEX,
    VECTOR_LEN,
    host_to_temporal,
    host_to_vector,
    temporal_len,
)
from blue.policies.defender import load_defender

LAB_HOST_NAME = "juice-shop"
LAB_HOST_IP = "10.0.0.10"
LAB_SUBNET = IPv4Network("10.0.0.0/24")
LAB_MAX_HOSTS = 51
LAB_N_ACTIONS = 155
LAB_N_AGENTS = 5
LAB_HORIZON = 400

# CAGE4 action index on host slot 0 -> (native name, lab action)
# Slot layout mirrors blue.core.wrapper: 0 Sleep, 1 Monitor, then per-host
# Analyse/Remove/Restore. Host slot 0 occupies indices 2,3,4.
LAB_ACTION_MAP = {
    0: ("Sleep", "monitor"),
    1: ("Monitor", "monitor"),
    2: ("Analyse", "detect"),
    3: ("Remove", "block_ip"),
    4: ("Restore", "restart"),
}


def lab_observation_to_cage4_host_view(observation: dict) -> dict:
    """Project a log/HTTP-derived lab observation to a CAGE4 host-view dict.

    Mapping (all fields are observed request/log facts):
    - 401/403 responses -> failed Sessions entries (unknown/foreign type);
      200 login responses -> an authenticated-looking local session entry.
    - each logged HTTP request -> one Process row with one Connection whose
      remote address is the observed client IP (external to LAB_SUBNET).
    - suspicious request indicators -> UNKNOWN Files rows with density 0.9.
    """
    logs = list(observation.get("recent_logs") or [])
    sessions = []
    processes = []
    for index, event in enumerate(logs):
        if not isinstance(event, dict):
            continue
        status = event.get("status")
        path = str(event.get("path", "/"))
        client_ip = str(event.get("client_ip") or "203.0.113.10")
        if status in (401, 403):
            sessions.append({
                "username": "unknown",
                "Type": "UNKNOWN",
                "agent": "external",
            })
        elif status == 200 and "login" in path.lower():
            sessions.append({
                "username": "session",
                "Type": "NETWORK",
                "agent": "lab_session",
            })
        processes.append({
            "PID": index + 1,
            "PPID": 0,
            "process_name": "juice-shop",
            "Connections": [{
                "local_address": LAB_HOST_IP,
                "remote_address": client_ip,
                "local_port": 3000,
                "remote_port": 0,
            }],
        })
    traffic = observation.get("traffic") or {}
    suspicious = [
        int(traffic.get("sql_keyword_requests", 0) or 0),
        int(traffic.get("xss_payload_requests", 0) or 0),
        int(traffic.get("idor_path_requests", 0) or 0),
        int(traffic.get("status_5xx", 0) or 0),
    ]
    files = []
    for index, count in enumerate(suspicious):
        for j in range(max(0, count)):
            files.append({
                "Path": "/var/log/lab",
                "File Name": f"indicator-{index}-{j}",
                "Known File": "UNKNOWN",
                "Density": 0.9,
            })
    return {
        "Interface": [{"ip_address": LAB_HOST_IP, "Subnet": LAB_SUBNET}],
        "Sessions": sessions,
        "Processes": processes,
        "Files": files,
    }


def lab_host_vector(observation: dict, *, include_root_session: bool = True,
                    temporal_features: tuple[str, ...] = (),
                    tracker: BlueZoneTracker | None = None,
                    tick: int = 0, horizon: int = LAB_HORIZON,
                    pending_busy: bool = False) -> list[float]:
    view = lab_observation_to_cage4_host_view(observation)
    row = host_to_vector(view, "lab_defender", [LAB_SUBNET])
    if not include_root_session:
        del row[ROOT_SESSION_INDEX]
    tracker = tracker or BlueZoneTracker([LAB_HOST_NAME])
    observed_at = {"Processes": tick, "Files": tick, "Sessions": tick}
    row += host_to_temporal(tracker, LAB_HOST_NAME, observed_at, tick,
                            horizon, pending_busy, temporal_features)
    return [float(x) for x in row]


class LabPolicyEnv:
    """Minimal CAGE4-shaped env facade for ``policy.select(env, agent)``."""

    def __init__(self, *, temporal_features: tuple[str, ...] = (),
                 include_root_session: bool = True,
                 max_hosts: int = LAB_MAX_HOSTS,
                 n_actions: int = LAB_N_ACTIONS,
                 horizon: int = LAB_HORIZON):
        if not isinstance(max_hosts, int) or max_hosts < 1:
            raise ValueError("max_hosts must be a positive integer")
        self.temporal_features = tuple(temporal_features or ())
        self.include_root_session = bool(include_root_session)
        self.temporal_len = temporal_len(self.temporal_features)
        self.base_len = (VECTOR_LEN if self.include_root_session
                         else VECTOR_LEN - 1)
        self.host_vector_len = self.base_len + self.temporal_len
        self.max_hosts = int(max_hosts)
        self.obs_size = self.max_hosts * self.host_vector_len
        self.n_actions = int(n_actions)
        self.horizon = int(horizon)
        self.tracker = BlueZoneTracker([LAB_HOST_NAME])
        self.tick = 0
        self.observation: dict = {}
        self._last_suspicious: int | None = None
        self.reset()

    def reset(self, observation: dict | None = None) -> None:
        self.tick = 0
        self.tracker = BlueZoneTracker([LAB_HOST_NAME])
        self._last_suspicious = None
        self.set_observation(observation or {"recent_logs": [], "traffic": {}})

    def set_observation(self, observation: dict) -> None:
        self.tick += 1
        self.observation = dict(observation or {})
        traffic = self.observation.get("traffic") or {}
        suspicious = (int(traffic.get("sql_keyword_requests", 0) or 0)
                      + int(traffic.get("xss_payload_requests", 0) or 0)
                      + int(traffic.get("idor_path_requests", 0) or 0))
        view = lab_observation_to_cage4_host_view(self.observation)
        # Feed the tracker using only observable view contents. No rounded truth.
        if self._last_suspicious is None or suspicious != self._last_suspicious:
            self.tracker.note_analyse_result(LAB_HOST_NAME, view, self.tick)
            self._last_suspicious = suspicious
        else:
            self.tracker.last_analysis[LAB_HOST_NAME] = self.tick

    def get_obs_agent(self, agent_id: int) -> np.ndarray:
        obs = np.zeros((self.max_hosts, self.host_vector_len),
                       dtype=np.float32)
        if int(agent_id) == 0:
            obs[0] = np.asarray(lab_host_vector(
                self.observation,
                include_root_session=self.include_root_session,
                temporal_features=self.temporal_features,
                tracker=self.tracker,
                tick=max(1, self.tick),
                horizon=self.horizon,
                pending_busy=False), dtype=np.float32)
        return obs.flatten()

    def get_avail_agent_actions(self, agent_id: int) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=np.int64)
        mask[0] = 1  # Sleep always legal
        if int(agent_id) == 0:
            mask[1] = 1  # Monitor
            mask[2] = 1  # Analyse -> detect
            mask[3] = 1  # Remove -> block_ip
            mask[4] = 1  # Restore -> restart
        return mask

    def get_total_actions(self) -> int:
        return self.n_actions

    def get_obs_size(self) -> int:
        return self.obs_size

    def get_env_info(self, n_agents: int = LAB_N_AGENTS) -> dict:
        return {
            "state_shape": self.obs_size * n_agents,
            "obs_shape": self.obs_size,
            "n_actions": self.n_actions,
            "n_agents": n_agents,
            "episode_limit": self.horizon,
            "temporal_features": list(self.temporal_features),
            "include_root_session": self.include_root_session,
            "host_vector_len": self.host_vector_len,
        }


def decode_lab_action(action_index: int) -> dict:
    native, lab_action = LAB_ACTION_MAP.get(int(action_index),
                                             ("Sleep", "monitor"))
    return {
        "cage4_action_index": int(action_index),
        "cage4_action": native,
        "action": lab_action,
        "target": None,
    }


def cage4_env_info_from_model(model: dict | None = None, *,
                              temporal_features: tuple[str, ...] = (),
                              include_root_session: bool = True) -> dict:
    if model is not None:
        temporal_features = tuple(model.get("temporal_features") or ())
        include_root_session = bool(model.get("include_root_session", True))
    env = LabPolicyEnv(temporal_features=temporal_features,
                       include_root_session=include_root_session)
    return env.get_env_info()


class LearnedLabDefender:
    """Use a CAGE4-trained black-box defender to choose lab actions.

    ``defender`` can be a policy object or a catalog/baseline id. The policy's
    ``reset()`` and ``select(env, agent)`` interface is unchanged.
    """

    def __init__(self, defender="bc_fact_attn1_20261002/0", *, seed: int = 0,
                 defender_name: str | None = None,
                 temporal_features: tuple[str, ...] | None = None,
                 include_root_session: bool | None = None,
                 target_ip: str = "203.0.113.10"):
        self.defender_name = defender_name or (
            defender if isinstance(defender, str) else type(defender).__name__)
        self.seed = int(seed)
        self.target_ip = target_ip
        if isinstance(defender, str):
            from blue.model_catalog import get_model
            if defender in ("round_robin", "masked_random", "sleep"):
                model = None
                tf = tuple(temporal_features or ())
                root = True if include_root_session is None else bool(include_root_session)
            else:
                model = get_model(defender)
                tf = tuple(model.get("temporal_features") or ())
                root = bool(model.get("include_root_session", True))
            env_info = cage4_env_info_from_model(
                model, temporal_features=tf, include_root_session=root)
            self.policy, self.label = load_defender(
                defender, seed=self.seed, env_info=env_info)
            self.temporal_features = tf
            self.include_root_session = root
        else:
            self.policy = defender
            self.label = self.defender_name
            self.temporal_features = tuple(temporal_features or ())
            self.include_root_session = (
                True if include_root_session is None else bool(include_root_session))
            # Allow a fake/test policy to publish geometry if it wishes.
            self.temporal_features = tuple(
                getattr(defender, "temporal_features", self.temporal_features))
            self.include_root_session = bool(
                getattr(defender, "include_root_session",
                        self.include_root_session))
        self.env = LabPolicyEnv(
            temporal_features=self.temporal_features,
            include_root_session=self.include_root_session)
        self.reset()

    def reset(self) -> None:
        self.env.reset()
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def act(self, observation: dict) -> dict:
        self.env.set_observation(observation)
        action_index = int(self.policy.select(self.env, "blue_agent_0"))
        decision = decode_lab_action(action_index)
        if decision["action"] in ("block_ip", "throttle"):
            traffic = observation.get("traffic") or {}
            decision["target"] = str(
                traffic.get("last_client_ip") or self.target_ip)
        decision["reason"] = (
            f"{self.label} selected CAGE4 index {action_index} "
            f"({decision['cage4_action']}) -> lab {decision['action']}")
        decision["confidence"] = None
        return decision

    # Same policy interface as RuleLabDefender.
    def decide(self, outcomes, observation=None) -> dict:
        return self.act(observation or {})
