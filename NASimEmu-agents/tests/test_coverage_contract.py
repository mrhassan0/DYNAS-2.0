"""Meaningful dataset-contract checks; no LLM or policy training required."""
import copy
from pathlib import Path

import numpy as np
import pytest

from llm_teacher import coverage_contract as c
from nasimemu.decision_context import CONTEXT_WIDTH
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph
from nasimemu.nasim.envs.host_vector import HostVector


@pytest.fixture
def env():
    scenario = Path(__file__).resolve().parents[2]/'scenarios/corp_100hosts_dynamic.v2.yaml'
    e = NASimEmuEnv(str(scenario), seed=480001, step_limit=240)
    e.reset()
    yield e
    e.close()


def host(addr='1.0', **kw):
    h = dict(addr=addr, reachable=True, compromised=False, access='none', os=[], services=[], processes=[],
             ids_level=0., observed_value=0., observed_monitoring_multiplier=1.,
             **dict.fromkeys(c.EXTRA_FEATURES, 0.))
    h.update(kw)
    return h


def summary(hosts):
    s = {'hosts': hosts, 'subnets': [{'id': x} for x in sorted({h['addr'].split('.')[0] for h in hosts})],
         'step': 8, 'decision_context': dict(history_available=1., elapsed_fraction=8/240,
          no_progress_fraction=0., consecutive_failure_fraction=0.)}
    s['candidate_targets'] = c.candidate_targets(s)
    return s


def answer(goal, target, feasible=None):
    return dict(goal=goal, target_host=target, target_subnet=target.split('.')[0], horizon=4,
                confidence=.8, reason_code='observed_opportunity', rationale='Make new observable progress.',
                feasible_goals=feasible or [goal])


def test_corrected_visibility_and_all_extra_cues_match_student_graph(env):
    raw = env.s_raw.copy()
    raw[0, HostVector._detection_threshold_idx] = .73
    raw[0, HostVector._access_idx] = 1
    raw[0, HostVector._value_idx] = 100
    ctx = c.CoverageContext(raw, 240)
    assert raw[0, HostVector._detection_threshold_idx] == pytest.approx(.73)
    graph = ctx.append_graph(convert_to_graph(c.sanitize(raw), env.subnet_graph, version=2))
    s = ctx.summary()
    for h in s['hosts']:
        ix = np.where((graph[2] == list(map(int, h['addr'].split('.')))).all(axis=1) & (graph[0][:, 0] == 0))[0][0]
        assert 'ids_threshold' not in h
        assert np.array_equal(graph[0][ix, -len(c.EXTRA_FEATURES):], [h[k] for k in c.EXTRA_FEATURES])
        assert graph[0][ix, 1+HostVector._detection_threshold_idx] == 0
        assert graph[0][ix, 1+HostVector._value_idx] == h['observed_value']
    assert graph[0].shape[1] == len(raw[0])+1+CONTEXT_WIDTH+len(c.EXTRA_FEATURES)


def test_scan_success_uses_result_bit_and_reopens_after_new_observation(env):
    ctx = c.CoverageContext(env.s_raw, 240); raw = env.s_raw.copy()
    addr = tuple(HostVector(raw[0]).address)
    raw[-1, 0] = 0; ctx.advance(raw, (addr, 0), 'ServiceScan', 1)
    assert (addr, 'ServiceScan') not in ctx.completed
    raw[-1, 0] = 1; ctx.advance(raw, (addr, 2), 'SubnetScan', 2)
    assert ctx.extra(addr)[4] == 1
    ctx.last_scan_structure[addr] = frozenset()
    ctx._refresh()
    assert ctx.extra(addr)[4] == 0


def test_priority_capture_and_ordinary_escalation_are_distinct():
    s = summary([host(access='user', observed_value_known=1, observed_priority=1, observed_value=100),
                 host('1.1', access='user', observed_value_known=1)])
    assert s['candidate_targets']['CAPTURE_SENSITIVE_HOST'] == ['1.0']
    assert s['candidate_targets']['ESCALATE_PRIVILEGE'] == ['1.1']
    assert c.validate(answer('CAPTURE_SENSITIVE_HOST', '1.0'), s)[0]
    assert not c.validate(answer('CAPTURE_SENSITIVE_HOST', '1.1'), s)[0]
    after = copy.deepcopy(s); after['hosts'][0]['access'] = 'root'
    assert c.completion(s, after, 'CAPTURE_SENSITIVE_HOST', '1.0')
    assert not c.completion(after, after, 'CAPTURE_SENSITIVE_HOST', '1.0')


def test_pivot_is_entry_into_unowned_subnet_not_local_access():
    s = summary([host(access='root', subnet_owned=1), host('1.1', subnet_owned=1), host('2.0')])
    assert s['candidate_targets']['PIVOT'] == ['2.0']
    assert s['candidate_targets']['GAIN_INITIAL_ACCESS'] == ['1.1']


def test_discovery_requires_new_subnet_and_enumeration_includes_os():
    before = summary([host(access='root')]); after = copy.deepcopy(before)
    after['hosts'].append(host('1.1'))
    assert not c.completion(before, after, 'DISCOVER_SUBNET', '1.0')
    after['hosts'].append(host('2.0'))
    assert c.completion(before, after, 'DISCOVER_SUBNET', '1.0')
    after = copy.deepcopy(before); after['hosts'][0]['os'] = ['linux']
    assert c.completion(before, after, 'ENUMERATE_HOST', '1.0')


def test_reduce_requires_distinct_exposure_option_and_novel_target_progress():
    s = summary([host(ids_level=.8), host('1.1', ids_level=.1)])
    assert s['candidate_targets']['REDUCE_DETECTION'] == ['1.1']
    after = copy.deepcopy(s)
    assert not c.completion(s, after, 'REDUCE_DETECTION', '1.1', '1.1')
    after['hosts'][1]['services'] = ['ssh']; after['hosts'][1]['ids_level'] = .12
    assert c.completion(s, after, 'REDUCE_DETECTION', '1.1', '1.1')
    assert not c.completion(s, after, 'REDUCE_DETECTION', '1.1', '1.0')
    after['hosts'][1]['ids_level'] = .4
    assert not c.completion(s, after, 'REDUCE_DETECTION', '1.1', '1.1')
    equal = summary([host(ids_level=.1), host('1.1', ids_level=.1)])
    assert not equal['candidate_targets']['REDUCE_DETECTION']


def test_recovery_requires_stall_and_changed_approach():
    s = summary([host()])
    assert not s['candidate_targets']['RECOVER_OR_REPLAN']
    s['decision_context']['no_progress_fraction'] = 4/240
    s['candidate_targets'] = c.candidate_targets(s)
    assert s['candidate_targets']['RECOVER_OR_REPLAN']
    after = copy.deepcopy(s); after['hosts'][0]['os'] = ['linux']
    assert not c.completion(s, after, 'RECOVER_OR_REPLAN', '1.0', approach_changed=False)
    assert c.completion(s, after, 'RECOVER_OR_REPLAN', '1.0', approach_changed=True)


def test_feasible_audit_does_not_allow_ineligible_goal_or_inconsistent_target():
    s = summary([host()])
    assert not c.validate(answer('ENUMERATE_HOST', '1.0', ['ENUMERATE_HOST', 'CAPTURE_SENSITIVE_HOST']), s)[0]
    a = answer('ENUMERATE_HOST', '1.0'); a['target_subnet'] = '2'
    assert not c.validate(a, s)[0]


def test_losing_access_is_never_recovery_or_lower_exposure_progress():
    s = summary([host(access='user', ids_level=.1), host('1.1', ids_level=.8)])
    s['decision_context']['no_progress_fraction'] = 4/240
    s['candidate_targets'] = c.candidate_targets(s)
    after = copy.deepcopy(s); after['hosts'][0]['access'] = 'none'
    assert not c.completion(s, after, 'RECOVER_OR_REPLAN', '1.0', approach_changed=True)
    assert not c.completion(s, after, 'REDUCE_DETECTION', '1.0', '1.0')
