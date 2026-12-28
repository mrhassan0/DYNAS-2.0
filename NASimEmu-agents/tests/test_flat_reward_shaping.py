"""--llm_shaping for the flat baselines (GNN / Invariant / Attention).

* The matrix observation (Invariant / Attention) must give exactly the same
  potentials as the graph_v2 observation (GNN, Pen-DHRL) of the same state.
* Passing the goals explicitly (flat nets: teacher-head predictions) must give
  the same shaping terms as reading them from raw_a[2] (Pen-DHRL), so the
  Pen-DHRL path is unchanged.
"""
import os

import numpy as np
import torch

from config import config
from llm_teacher.goal_ontology import GOAL_NAMES
from llm_teacher.potential_functions import compute_all_potentials
from llm_teacher.reward_shaping import compute_shaping_terms
from nasim_problem.aux_goal import matrix_potential_inputs
from nasimemu import env_utils
from nasimemu.env import NASimEmuEnv
from nasimemu.nasim.envs.host_vector import HostVector

SCENARIO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "scenarios",
    "corp_100hosts_dynamic.v2.yaml",
)


def _ensure_config_initialized():
    if not hasattr(config, "device"):
        from types import SimpleNamespace
        config.init(SimpleNamespace(
            batch=1, epoch=10, alpha_h=0.1, force_continue_epochs=0,
            emb_dim=8, mp_iterations=1, seed=None, device="cpu", cpus=1,
            lr=1e-3, max_norm=3., sched_lr_factor=None, sched_lr_min=None,
            sched_lr_rate=None, sched_alpha_h_factor=None, sched_alpha_h_min=None,
            sched_alpha_h_rate=None, max_epochs=None, load_model=None,
        ))


def _states(n_steps=60, seed=7):
    """Matrix observations (with -augment_with_action) along a scripted episode
    that scans and exploits known hosts, plus their graph_v2 conversions."""
    env = NASimEmuEnv(scenario_name=SCENARIO, step_limit=n_steps + 10, observation_format="matrix",
                      augment_with_action=True, seed=seed, training_mode=False)
    s = env.reset()
    rng = np.random.default_rng(seed)
    # convert right away: a reset regenerates the scenario and its subnet graph
    mats, graphs = [s], [env_utils.convert_to_graph(s, env.subnet_graph, version=2)]
    for _ in range(n_steps):
        hosts = s[:-1]
        target = np.array(HostVector(hosts[rng.integers(len(hosts))]).address)
        s, r, d, i = env.step((target, int(rng.integers(len(env.action_list)))))
        if d:
            break
        mats.append(s)
        graphs.append(env_utils.convert_to_graph(s, env.subnet_graph, version=2))
    return mats, graphs


class _GraphNet:
    """Stands in for GNN / Pen-DHRL: no potential_inputs(), so the
    prepare_batch() path of reward_shaping is used."""
    @staticmethod
    def prepare_batch(s_batch):
        from nasim_problem.nasim_net_gnn_mact import NASimNetGNN_MAct
        return NASimNetGNN_MAct.prepare_batch(s_batch)


class _MatrixNet:
    def potential_inputs(self, s_batch):
        return matrix_potential_inputs(s_batch, "cpu")


def setup_module():
    _ensure_config_initialized()


def test_matrix_and_graph_layouts_give_identical_potentials():
    mats, graphs = _states()
    assert len(mats) > 20
    gb = _GraphNet.prepare_batch(graphs)
    phi_g = compute_all_potentials(gb[2], gb[3], len(graphs))
    mb, mind, n = matrix_potential_inputs(mats, "cpu")
    phi_m = compute_all_potentials(mb, mind, n)
    nontrivial = 0
    for name in GOAL_NAMES:
        assert torch.allclose(phi_g[name], phi_m[name], atol=1e-6), name
        nontrivial += int(phi_g[name].std() > 0)
    assert nontrivial >= 3, "states never change the potentials, so this test proves nothing"


def _trace(states, goals, batch):
    T = len(states) // batch
    trace = []
    for t in range(T):
        s = states[t * batch:(t + 1) * batch]
        g = goals[t * batch:(t + 1) * batch]
        raw_a = (None, None, torch.tensor(g))
        trace.append((s, raw_a, [1] * batch, np.zeros(batch), s, np.zeros(batch, dtype=bool)))
    return trace


def test_explicit_goals_match_raw_a_path_and_layouts_agree():
    mats, graphs = _states()
    batch = 4
    n = (len(mats) // batch) * batch
    rng = np.random.default_rng(0)
    goals = rng.integers(len(GOAL_NAMES), size=n)

    trace_g = _trace(graphs[:n], goals, batch)
    via_raw_a = compute_shaping_terms(trace_g, _GraphNet(), 0.99, 0.7, "cpu")
    via_goals = compute_shaping_terms(trace_g, _GraphNet(), 0.99, 0.7, "cpu",
                                      goals=[t[1][2] for t in trace_g])
    trace_m = _trace(mats[:n], goals, batch)
    via_matrix = compute_shaping_terms(trace_m, _MatrixNet(), 0.99, 0.7, "cpu",
                                       goals=[t[1][2] for t in trace_m])
    assert any(np.abs(f).sum() > 0 for f in via_raw_a)
    for a, b, c in zip(via_raw_a, via_goals, via_matrix):
        assert np.allclose(a, b, atol=1e-6)
        assert np.allclose(a, c, atol=1e-6)
