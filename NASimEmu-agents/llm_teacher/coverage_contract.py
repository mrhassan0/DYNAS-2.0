"""Versioned dataset-only goal contract. Not enabled in the PPO runtime.

All dynamic cues come from accumulated observations and actual action results.
Existing v1 context, frozen datasets, and worker rewards remain unchanged.
"""
from collections import Counter
import copy
import json

import numpy as np

from nasimemu.decision_context import DecisionContext, CONTEXT_WIDTH
from nasimemu.nasim.envs.host_vector import HostVector
from .goal_ontology import GOAL_NAMES
from .output_schema import JSON_SCHEMA
from .state_summarizer import summarize_state
from .validator import validate_teacher_output

CONTRACT = 'observable-semantic-coverage-v4'
CONTEXT_VERSION = 2  # deliberately incompatible with the current training loader
EXTRA_FEATURES = (
    'observed_value_known', 'observed_priority', 'subnet_owned',
    'subnet_scan_attempted', 'subnet_scan_exhausted',
    'service_scan_completed', 'os_scan_completed', 'process_scan_completed',
    'discovery_age_fraction',
)
WIDTH = CONTEXT_WIDTH + len(EXTRA_FEATURES)
EXPOSURE_GAP = .15  # observable decision contrast, NOT an IDS alert threshold
DESCRIPTIONS = {
    'DISCOVER_SUBNET': 'Try a non-exhausted subnet scan from an accessed foothold; success requires a newly observed subnet, not just another host.',
    'ENUMERATE_HOST': 'Learn missing OS/service/process facts with a scan that has not already completed on this target.',
    'GAIN_INITIAL_ACCESS': 'Get first access on a reachable unowned host in an already owned subnet, or an initial public foothold.',
    'ESCALATE_PRIVILEGE': 'Raise an ordinary (observed value zero) user-access host to root.',
    'PIVOT': 'Get first access in a discovered reachable subnet with no foothold, after an existing foothold elsewhere.',
    'CAPTURE_SENSITIVE_HOST': 'Raise a known positive-observed-value USER host to root; root hosts are already complete, no exfiltration action exists.',
    'REDUCE_DETECTION': 'Prefer a lower observed-exposure target for novel progress when a distinct higher-exposure progress alternative exists. No waiting/cooldown is available.',
    'RECOVER_OR_REPLAN': 'After repeated failures or at least four stalled steps, change the failing target or action and achieve fresh observable progress.',
}
SYSTEM = ('You select abstract goals in an authorized NASimEmu research simulator. '
          'Return only the specified JSON, no commands or payloads. Use only observed '
          'facts. A feasible goal is a defensible alternative, not a guarantee of success. '
          'Choose the primary goal that best improves environmental return after action '
          'cost, remaining time, and risk. Goal frequencies need not be equal. Never fill quotas.')
SCHEMA = copy.deepcopy(JSON_SCHEMA)
SCHEMA['properties']['feasible_goals'] = {'type': 'array', 'items': {'type': 'string', 'enum': GOAL_NAMES}, 'uniqueItems': True}
SCHEMA['required'] += ['feasible_goals', 'target_host']
SCHEMA['additionalProperties'] = False


def sanitize(raw):
    """Never mutate the source. Exact private thresholds are excluded everywhere."""
    result = np.asarray(raw, dtype=np.float32).copy()
    result[:-1, HostVector._detection_threshold_idx] = 0
    return result


class CoverageContext:
    def __init__(self, raw, limit):
        self.raw = sanitize(raw)
        self.base = DecisionContext(self.raw, limit)
        self.limit = limit
        self.attempts = Counter()
        self.completed = set()
        self.last_scan_structure = {}
        self.first_seen = {tuple(HostVector(r).address): 0 for r in self.raw[:-1]}
        self._refresh()

    def advance(self, raw, action, action_name, step):
        self.raw = sanitize(raw)
        self.base.advance(self.raw, action, step)
        addr = tuple(map(int, action[0])); key = (addr, action_name)
        self.attempts[key] += 1
        if bool(self.raw[-1, 0]):
            self.completed.add(key)
        for row in self.raw[:-1]:
            self.first_seen.setdefault(tuple(HostVector(row).address), step)
        if action_name == 'SubnetScan' and bool(self.raw[-1, 0]):
            self.last_scan_structure[addr] = self.structure()
        self._refresh()

    def structure(self):
        return frozenset(tuple(HostVector(r).address) for r in self.raw[:-1] if HostVector(r).discovered)

    def extra(self, address):
        return self._extras[address]

    def _refresh(self):
        self._hosts = {tuple(HostVector(r).address): HostVector(r) for r in self.raw[:-1]}
        owned = {a[0] for a, h in self._hosts.items() if int(h.access) >= 1}
        structure = self.structure()
        self._extras = {}
        for address, h in self._hosts.items():
            known = int(h.access) >= 1
            self._extras[address] = np.asarray([
                known, known and float(h.value) > 0, address[0] in owned,
                self.attempts[address, 'SubnetScan'] > 0,
                self.last_scan_structure.get(address) == structure,
                (address, 'ServiceScan') in self.completed,
                (address, 'OSScan') in self.completed,
                (address, 'ProcessScan') in self.completed,
                min(1., (self.base.step-self.first_seen[address])/self.limit),
            ], dtype=np.float32)

    def append_graph(self, graph):
        common = self.base.append_graph(graph)
        extra = np.stack([self.extra(tuple(map(int, addr))) if row[0] == 0 else np.zeros(len(EXTRA_FEATURES))
                          for row, addr in zip(common[0], common[2])])
        return (np.concatenate([common[0], extra], axis=1).astype(np.float32), *common[1:])

    def summary(self):
        s = self.base.add_to_summary(summarize_state(self.raw, self.base.step, self.limit))
        s['ontology_version'] = CONTRACT
        s['episode_step_limit'] = self.limit
        for h in s['hosts']:
            addr = tuple(map(int, h['addr'].split('.')))
            hv = self._hosts[addr]
            h.pop('ids_threshold', None)
            h.update(zip(EXTRA_FEATURES, map(float, self.extra(addr))))
            h['observed_value'] = float(hv.value) if h['observed_value_known'] else 0.
            h['observed_monitoring_multiplier'] = float(hv.vector[hv._detection_multiplier_idx])
        s['candidate_targets'] = candidate_targets(s)
        return s


def exposure(host):
    return host['ids_level'] * max(1., host.get('observed_monitoring_multiplier', 1.))


def candidate_targets(s):
    """Observable structural eligibility, never an oracle success label."""
    out = {g: [] for g in GOAL_NAMES}
    hosts = s['hosts']; foothold = any(h['access'] != 'none' for h in hosts)
    for h in hosts:
        a = h['addr']; access = h['access']
        if access != 'none' and not h['subnet_scan_exhausted']:
            out['DISCOVER_SUBNET'].append(a)
        if h['reachable'] and (not h['service_scan_completed'] or not h['os_scan_completed'] or
                               (access != 'none' and not h['process_scan_completed'])):
            out['ENUMERATE_HOST'].append(a)
        if access == 'none' and h['reachable']:
            out['PIVOT' if foothold and not h['subnet_owned'] else 'GAIN_INITIAL_ACCESS'].append(a)
        if access == 'user':
            out['CAPTURE_SENSITIVE_HOST' if h['observed_priority'] else 'ESCALATE_PRIVILEGE'].append(a)
    progress = set().union(*(set(out[g]) for g in GOAL_NAMES[:6]))
    possible = [h for h in hosts if h['addr'] in progress]
    if possible:
        high = max(map(exposure, possible))
        out['REDUCE_DETECTION'] = [h['addr'] for h in possible if high-exposure(h) >= EXPOSURE_GAP]
    ctx = s['decision_context']
    stalled = ctx['no_progress_fraction'] * max(1, s['step']/max(ctx['elapsed_fraction'], 1e-12)) >= 4-1e-5
    if ctx['history_available'] and (ctx['consecutive_failure_fraction'] >= 3/16 or stalled):
        out['RECOVER_OR_REPLAN'] = sorted(progress)
    return out


def prompt(s):
    goals = '\n'.join(f'{k}: {v}' for k, v in DESCRIPTIONS.items())
    return (f'CONTRACT {CONTRACT}\n{goals}\n'
            'The candidate_targets are necessary observable preconditions, not the desired labels. '
            'Some eligible opportunities may fail because unknown facts remain unknown. '
            'List all defensible feasible_goals, then choose exactly one primary goal from that list. '
            'Use a concrete compatible target_host and target_subnet (or null subnet), horizon 1-8, '
            'confidence 0-1, reason_code and one-sentence rationale. '
            'Observed priority comes ONLY from a value already revealed after access; zero before '
            'access means unknown. Monitoring multiplier and exposure are stale observations, not '
            'known alert thresholds. Do not infer hidden network edges or new subnets as facts. '
            'RECOVER requires changing the failed approach. REDUCE must choose a lower-exposure '
            'progress option, not merely mention detection in an ordinary escalation decision. '
            'Existing root on a valuable host is completion, not a reason to CAPTURE it again. '
            'Do not choose a weak goal just to make the feasible list longer.\nSTATE:\n'
            + json.dumps(s, separators=(',', ':')))


def validate(parsed, s):
    ok, reason = validate_teacher_output(parsed, s)
    if not ok:
        return ok, reason
    if type(parsed['horizon']) is not int or type(parsed['confidence']) not in (int, float):
        return False, 'noncanonical_numeric_fields'
    feasible = parsed.get('feasible_goals')
    if not isinstance(feasible, list) or not feasible or any(not isinstance(g, str) for g in feasible) or len(feasible) != len(set(feasible)):
        return False, 'invalid_feasible_goals'
    if parsed['horizon'] > s.get('episode_step_limit', 400)-s['step']:
        return False, 'horizon_exceeds_remaining_steps'
    if parsed['goal'] not in feasible:
        return False, 'primary_not_feasible'
    for g in feasible:
        if g not in GOAL_NAMES or not s['candidate_targets'][g]:
            return False, 'ineligible_feasible_goal:'+str(g)
    target = parsed.get('target_host')
    if target not in s['candidate_targets'][parsed['goal']]:
        return False, 'ineligible_primary_target'
    if parsed.get('target_subnet') is not None and parsed['target_subnet'] != target.split('.')[0]:
        return False, 'inconsistent_target_subnet'
    return True, None


def completion(before, after, goal, target, action_target=None, approach_changed=False):
    """Dataset audit reference only; never changes runtime rewards or actions.

    A future behavioral trajectory witnesses an outcome, not teacher causality.
    All comparisons use accumulated observations, including fresh OS facts.
    """
    old = {h['addr']: h for h in before['hosts']}; new = {h['addr']: h for h in after['hosts']}
    h0, h1 = old.get(target), new.get(target)
    if h0 is None or h1 is None:
        return False
    rank = {'none': 0, 'user': 1, 'root': 2}
    fresh = (set(new)-set(old) or any(
        rank[h['access']] > rank[old[a]['access']] or any(set(h[k])-set(old[a][k]) for k in ('os', 'services', 'processes'))
        for a, h in new.items() if a in old))
    if goal == 'DISCOVER_SUBNET':
        return bool({a.split('.')[0] for a in new}-{a.split('.')[0] for a in old})
    if goal == 'ENUMERATE_HOST':
        return any(set(h1[k])-set(h0[k]) for k in ('os', 'services', 'processes'))
    if goal in ('GAIN_INITIAL_ACCESS', 'PIVOT'):
        return h0['access'] == 'none' and h1['access'] != 'none' and target in before['candidate_targets'][goal]
    if goal in ('ESCALATE_PRIVILEGE', 'CAPTURE_SENSITIVE_HOST'):
        return h0['access'] == 'user' and h1['access'] == 'root' and target in before['candidate_targets'][goal]
    if goal == 'REDUCE_DETECTION':
        target_fresh = rank[h1['access']] > rank[h0['access']] or any(set(h1[k])-set(h0[k]) for k in ('os', 'services', 'processes'))
        return bool(target_fresh and action_target == target and target in before['candidate_targets'][goal] and
                    exposure(h1)-exposure(h0) <= EXPOSURE_GAP)
    if goal == 'RECOVER_OR_REPLAN':
        return bool(fresh and approach_changed and target in before['candidate_targets'][goal])
    return False
