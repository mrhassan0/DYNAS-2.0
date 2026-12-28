"""Small, observable episode context shared by every TD/control architecture.

No reward, sensitive-host identity, hidden state, or teacher prediction enters
these features. History uses the observation's action-result success bit.
"""
from collections import deque

import numpy as np

from .nasim.envs.host_vector import HostVector

CONTEXT_VERSION = 1
HISTORY_LIMIT = 16
GLOBAL_FEATURES = (
    'elapsed_fraction', 'remaining_fraction', 'history_available',
    'history_fraction', 'recent_failure_fraction', 'consecutive_failure_fraction',
    'same_target_failure_fraction', 'no_progress_fraction',
    'last_action_success', 'has_last_action',
)
HOST_FEATURES = ('recent_attempt_fraction', 'recent_host_failure_fraction', 'last_target')
CONTEXT_WIDTH = len(GLOBAL_FEATURES) + len(HOST_FEATURES)


def runtime_context_width():
    from config import config
    return 24 if getattr(config,'td_decision_v6',False) else CONTEXT_WIDTH


def runtime_context_version():
    from config import config
    return 3 if getattr(config,'td_decision_v6',False) else CONTEXT_VERSION


def observed_progress(raw):
    rows = np.asarray(raw)[:-1]
    if not len(rows):
        return np.zeros(7, dtype=np.float32)
    hosts = [HostVector(row) for row in rows]
    return np.asarray([
        sum(bool(h.discovered) for h in hosts),
        sum(bool(h.reachable) for h in hosts),
        sum(bool(h.compromised) for h in hosts),
        sum(int(h.access) >= 2 for h in hosts),
        sum(sum(bool(v) for v in h.os.values()) for h in hosts),
        sum(sum(bool(v) for v in h.services.values()) for h in hosts),
        sum(sum(bool(v) for v in h.processes.values()) for h in hosts),
    ], dtype=np.float32)


class DecisionContext:
    def __init__(self, raw, step_limit, *, step=0, history_available=True):
        self.limit = max(1, int(step_limit))
        self.step = int(step)
        self.history_available = bool(history_available)
        self.history = deque(maxlen=HISTORY_LIMIT)
        self.last_action = None
        self.no_progress = 0
        self.highwater = observed_progress(raw)

    def advance(self, raw, action, step):
        self.step = int(step)
        addr, action_id = action
        if int(action_id) != -1:
            self.history.append((tuple(int(x) for x in addr), bool(np.asarray(raw)[-1, 0])))
            self.last_action = {'target': [int(x) for x in addr], 'action_id': int(action_id)}
        current = observed_progress(raw)
        self.no_progress = 0 if np.any(current > self.highwater) else self.no_progress + 1
        self.highwater = np.maximum(self.highwater, current)

    def values(self, address):
        history = list(self.history)
        failures = 0
        for _, success in reversed(history):
            if success:
                break
            failures += 1
        same_failures = 0
        for target, success in reversed(history):
            if success or target != history[-1][0]:
                break
            same_failures += 1
        available = self.history_available
        last = history[-1] if history else None
        elapsed = min(1., max(0., self.step / self.limit))
        attempts = sum(target == address for target, _ in history)
        host_failures = sum(target == address and not ok for target, ok in history)
        return np.asarray([
            elapsed, 1. - elapsed, float(available), len(history) / HISTORY_LIMIT,
            sum(not ok for _, ok in history) / HISTORY_LIMIT,
            failures / HISTORY_LIMIT, same_failures / HISTORY_LIMIT,
            min(1., self.no_progress / self.limit) if available else 0.,
            float(last[1]) if last else 0., float(last is not None),
            attempts / HISTORY_LIMIT, host_failures / HISTORY_LIMIT,
            float(last is not None and last[0] == address),
        ], dtype=np.float32)

    def append_matrix(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        addresses = [HostVector(row).address for row in obs[:-1]]
        extra = np.stack([self.values(tuple(addr)) for addr in addresses] + [np.zeros(CONTEXT_WIDTH, dtype=np.float32)])
        return np.concatenate([obs, extra], axis=1)

    def append_graph(self, graph):
        x, edges, nodes, positions = graph
        extra = np.stack([self.values(tuple(int(v) for v in addr)) for addr in nodes])
        # env_utils creates subnet rows with zero trailing observation fields.
        extra[np.asarray(x)[:, 0] != 0] = 0
        return (np.concatenate([np.asarray(x, dtype=np.float32), extra], axis=1), edges, nodes, positions)

    def add_to_summary(self, summary):
        """Expose exactly the additional numbers present in the student input."""
        result = dict(summary)
        result['recent_actions'] = []
        result['active_goal'] = None
        result['active_goal_remaining_horizon'] = None
        result['decision_context'] = dict(zip(GLOBAL_FEATURES, map(float, self.values(None)[:len(GLOBAL_FEATURES)])))
        result['hosts'] = [dict(h, **dict(zip(HOST_FEATURES, map(float, self.values(tuple(map(int, h['addr'].split('.'))))[len(GLOBAL_FEATURES):])))) for h in summary['hosts']]
        return result


def pad_teacher_features(features, width, context_enabled=False):
    """Insert absent last-action columns before trailing context features."""
    x = np.asarray(features, dtype=np.float32)
    missing = width - x.shape[1]
    if missing < 0:
        raise ValueError(f'Teacher observation has {x.shape[1]} features, expected {width}')
    if not missing:
        return x
    if context_enabled:
        width=runtime_context_width()
        return np.concatenate([x[:, :-width], np.zeros((len(x), missing), dtype=np.float32), x[:, -width:]], axis=1)
    return np.pad(x, ((0, 0), (0, missing)))
