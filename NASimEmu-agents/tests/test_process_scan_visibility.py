"""Process enumeration must not disclose the private IDS threshold."""
from pathlib import Path

import numpy as np
import pytest

from nasimemu.env import NASimEmuEnv
from nasimemu.nasim.envs.utils import AccessLevel


@pytest.fixture
def environment():
    scenario=Path(__file__).resolve().parents[2]/'scenarios/corp_100hosts_dynamic.v2.yaml'
    env=NASimEmuEnv(str(scenario),step_limit=20,seed=201001,training_mode=True)
    env.reset()
    yield env
    env.close()


def test_process_observation_retains_facts_and_public_ids_but_hides_threshold(environment):
    env=environment;host=env.env.current_state.get_host(tuple(env.host_index[0]))
    host.vector[host._detection_level_idx]=.41
    host.vector[host._detection_threshold_idx]=.73
    host.vector[host._detection_multiplier_idx]=2.
    observation=host.observe(address=True,processes=True)
    assert observation[host._detection_threshold_idx]==0
    assert observation[host._detection_level_idx]==pytest.approx(.41)
    assert observation[host._detection_multiplier_idx]==2.
    assert all(observation[host._get_process_idx(i)]==value for i,value in enumerate(host.processes.values()))
    full=env.env.current_state.get_initial_observation(fully_obs=True)
    assert full.tensor[env.env.current_state.get_host_idx(host.address),host._detection_threshold_idx]==pytest.approx(.73)


def test_successful_process_scan_does_not_leak_threshold_into_accumulated_observation(environment):
    env=environment;target=tuple(env.host_index[0]);host=env.env.current_state.get_host(target)
    host.compromised=True;host.access=AccessLevel.USER
    host.detection_level=.41;host.detection_threshold=.73
    host.vector[host._detection_level_idx]=.41
    host.vector[host._detection_threshold_idx]=.73
    _,_,done,info=env.step((target,3))
    assert not done and bool(info['s_raw'][-1,0])
    row=next(row for row in info['s_raw'][:-1] if tuple(type(host)(row).address)==target)
    assert row[host._detection_threshold_idx]==0
    assert row[host._detection_level_idx]==pytest.approx(.41)
    assert np.array_equal(row[host._process_start_idx:host._process_start_idx+host.num_processes],
                          host.vector[host._process_start_idx:host._process_start_idx+host.num_processes])
