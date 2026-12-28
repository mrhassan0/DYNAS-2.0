"""Real flat models: full policy bounds, exact fallback and faithful PPO replay."""
import copy
import os

import numpy as np
import pytest
import torch
import wandb

from config import config
from llm_teacher.label_states import _build_dhrl_net
from llm_teacher.flat_guard import guarded_distill_step, policy_drift
from llm_teacher.distillation_loss import goal_distillation_loss
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph
from nasim_problem.nasim_net_gnn_mact import NASimNetGNN_MAct
from nasim_problem.nasim_net_inv_mact import NASimNetInvMAct
from nasim_problem.nasim_net_xatt_mact import NASimNetXAttMAct

SCENARIO = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'scenarios', 'corp_100hosts_dynamic.v2.yaml')


@pytest.fixture(params=[NASimNetGNN_MAct, NASimNetInvMAct, NASimNetXAttMAct])
def model(request, monkeypatch):
    old = dict(vars(config))
    _build_dhrl_net(SCENARIO, 40)
    config.batch = 2; config.cpus = 1; config.mp_iterations = 2; config.opt_lr = .0007
    config.aux_goal_head = True; config.flat_replay_recorded_stop = True
    config.stop_consistent_v_target = True
    probe = NASimEmuEnv(scenario_name=SCENARIO, step_limit=40, seed=4, observation_format='matrix', augment_with_action=True)
    config.node_dim = probe.reset().shape[1] + 1; probe.close()
    fmt = 'graph_v2' if request.param is NASimNetGNN_MAct else 'matrix'
    envs = [NASimEmuEnv(scenario_name=SCENARIO, step_limit=40, seed=7+i, observation_format=fmt,
                       augment_with_action=True, training_mode=False) for i in range(2)]
    states = [e.reset() for e in envs]
    teacher = []
    for s, e in zip(states, envs):
        graph = s if fmt == 'graph_v2' else convert_to_graph(s, e.subnet_graph, version=2)
        teacher.append((graph[0][:, :-config.action_dim], *graph[1:]))
    torch.manual_seed(4)
    net = request.param()
    monkeypatch.setattr(wandb, 'log', lambda *a, **kw: None)
    def objective():
        return goal_distillation_loss(net(teacher, only_subgoal_logits=True), torch.tensor([0, 3]), torch.ones(2))
    try:
        yield net, states, teacher, envs, objective
    finally:
        for e in envs: e.close()
        vars(config).clear(); vars(config).update(old)


def test_full_policy_probe_is_deterministic_normalized_and_matches_acting(model):
    net, states, _, _, _ = model
    rng = torch.get_rng_state().clone()
    v, p, group = net(states, only_policy_stats=True)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.allclose(torch.zeros(2).scatter_add_(0, group, p), torch.ones(2), atol=1e-6)
    starts = torch.cat([torch.tensor([0]), torch.where(group[1:] != group[:-1])[0]+1])
    forced = (torch.zeros(2, dtype=torch.long), torch.zeros(2, 1, dtype=torch.bool))
    _, actual_v, actual_p, _ = net(states, force_action=forced)
    assert torch.allclose(v, actual_v.flatten())
    assert torch.allclose(p[starts], actual_p.flatten())


def test_recorded_continuation_and_stop_survive_critic_changes(model):
    net, states, _, _, _ = model
    net.value_function.weight.data.zero_(); net.value_function.bias.data.fill_(-1.)
    net.no_terminate_mask = np.ones(2, dtype=bool)
    a, _, pi, raw = net(states)
    assert all(x[1] != -1 for x in a) and not raw[1].any()
    net.no_terminate_mask = None
    a2, _, pi2, _ = net(states, force_action=raw)
    assert all(x[1] != -1 for x in a2) and torch.allclose(pi, pi2)
    a, _, _, raw = net(states)
    assert all(x[1] == -1 for x in a)
    net.value_function.bias.data.fill_(1.)
    a2, _, pi2, raw2 = net(states, force_action=raw)
    assert all(x[1] == -1 for x in a2) and raw2[1].all() and (pi2 == .5).all()


def test_accepted_update_learns_teacher_within_bounds(model):
    net, states, _, _, objective = model
    net.value_function.bias.data.fill_(5.)
    before = float(objective().detach())
    result = guarded_distill_step(net, objective, states, max_kl=1., max_value_drift=1., backtracks=1)
    assert not result['head_only'] and result['loss'] < before
    assert result['stop_flips'] == 0 and result['policy_kl'] <= 1. and result['value_drift'] <= 1.


def test_rejection_restores_actor_critic_and_their_adam_state_exactly(model):
    net, states, _, _, objective = model
    v, p, _ = net(states, only_policy_stats=True)
    (v.square().mean() + p[p > 0].log().mean()*.1 + objective()).backward()
    net.opt.step(); net.opt.zero_grad(set_to_none=True)
    weights = copy.deepcopy(net.state_dict())
    moments = {name: copy.deepcopy(net.opt.state.get(param, {})) for name, param in net.named_parameters()}
    result = guarded_distill_step(net, objective, states, max_kl=0., max_value_drift=0., backtracks=0)
    assert result['head_only'] and result['scale'] == 0 and result['stop_flips'] == 0
    changed = False
    for name, param in net.named_parameters():
        if name.startswith('goal_head.'):
            changed |= not torch.equal(weights[name], param)
        else:
            assert torch.equal(weights[name], param), name
            for key, value in moments[name].items():
                actual = net.opt.state[param][key]
                assert torch.equal(value, actual) if torch.is_tensor(value) else value == actual
    assert changed


def test_stop_flip_is_rejected_even_when_other_bounds_allow_it(model):
    net, states, _, _, _ = model
    net.value_function.weight.data.zero_(); net.value_function.bias.data.fill_(1.)
    for g in net.opt.param_groups: g['lr'] = 3.
    def objective():
        return net.value_function.bias.sum() + .001 * net.goal_head.weight.square().sum()
    result = guarded_distill_step(net, objective, states, max_kl=100., max_value_drift=100., backtracks=0)
    assert result['head_only'] and net.value_function.bias.item() == 1.


def test_line_search_accepts_reduced_encoder_step(model):
    net, states, _, _, _ = model
    net.value_function.weight.data.zero_(); net.value_function.bias.data.fill_(1.)
    for g in net.opt.param_groups: g['lr'] = .75
    def objective():
        return net.value_function.bias.sum() + 1e-6 * net.goal_head.weight.sum()
    result = guarded_distill_step(net, objective, states, max_kl=1., max_value_drift=.4, backtracks=3)
    assert not result['head_only'] and result['scale'] == .5 and result['rejected'] == 1
    assert result['value_drift'] <= .4 and result['stop_flips'] == 0


def test_failing_fallback_restores_even_loaded_adam_tensors(model):
    net, states, _, _, objective = model
    objective().backward(); net.opt.step(); net.opt.zero_grad(set_to_none=True)
    net.value_function.weight.data.zero_(); net.value_function.bias.data.fill_(1.)
    for g in net.opt.param_groups: g['lr'] = 3.
    weights = copy.deepcopy(net.state_dict())
    moments = {name: copy.deepcopy(net.opt.state.get(p, {})) for name, p in net.named_parameters()}
    calls = 0
    def failing_objective():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError('failed after head-only Adam step')
        return net.value_function.bias.sum() + .001 * net.goal_head.weight.square().sum()
    with pytest.raises(RuntimeError, match='after head-only'):
        guarded_distill_step(net, failing_objective, states, max_kl=0., max_value_drift=0., backtracks=0)
    for name, p in net.named_parameters():
        assert torch.equal(weights[name], p)
        assert moments[name].keys() == net.opt.state.get(p, {}).keys()
        for key, value in moments[name].items():
            actual = net.opt.state[p][key]
            assert torch.equal(value, actual) if torch.is_tensor(value) else value == actual


def test_nonfinite_teacher_loss_rolls_back_and_restores_trainability(model):
    net, states, _, _, _ = model
    before = copy.deepcopy(net.state_dict())
    with pytest.raises(FloatingPointError, match='teacher loss'):
        guarded_distill_step(net, lambda: net.goal_head.weight.sum()*float('nan'), states)
    assert all(torch.equal(v, net.state_dict()[k]) for k,v in before.items())
    assert all(p.requires_grad for p in net.parameters())


def test_real_ppo_update_accepts_recorded_flat_actions(model):
    net, states, _, envs, _ = model
    net.force_continue = True
    trace = []
    for _ in range(config.ppo_t):
        a, _, _, raw = net(states)
        results = [e.step(x) for e,x in zip(envs,a)]
        sn, r, d, info = zip(*results)
        trace.append((states, raw, [int(x[1] != -1) for x in a], np.array(r), [i['s_true'] for i in info], np.array(d)))
        states = list(sn)
    net.force_continue = False
    target = type(net)(); target.load_state_dict(net.state_dict())
    loss, entropy, norm, _ = net.update(trace, target)
    assert np.isfinite([loss, entropy, norm]).all()


def test_kl_ignores_zero_mass_actions_and_detects_policy_change():
    old = (torch.tensor([1.]), torch.tensor([0., .5, .5]), torch.tensor([0,0,0]))
    assert policy_drift(old, old)['policy_kl'] == 0
    new = (torch.tensor([1.]), torch.tensor([0., .25, .75]), torch.tensor([0,0,0]))
    assert policy_drift(old, new)['policy_kl'] > 0


def test_legacy_tensor_actions_remain_supported_when_flag_is_off(model):
    net, states, _, _, _ = model
    config.flat_replay_recorded_stop = False
    net.force_continue = True
    _, _, p, raw = net(states)
    assert torch.is_tensor(raw)
    _, _, p2, _ = net(states, force_action=raw)
    assert torch.equal(p, p2)


def test_resume_rejects_guard_and_replay_changes(model):
    import main
    from types import SimpleNamespace
    _net, _states, _, _, _ = model
    args = SimpleNamespace(flat_td_guard=True, flat_replay_recorded_stop=True)
    saved = main.run_config_dict(args, config)
    assert saved['flat_guard_version'] == 1
    for name, value in [('flat_td_guard', False), ('flat_replay_recorded_stop', False),
                        ('flat_td_max_kl', .02), ('flat_td_max_value_drift', .1),
                        ('flat_td_backtracks', 1)]:
        with pytest.raises(SystemExit, match=name):
            main.validate_resume_run_config(saved, SimpleNamespace(**{**vars(args), name: value}), config)
    for name in ('flat_td_guard', 'flat_replay_recorded_stop'):
        legacy = {k: v for k, v in saved.items() if k != name}
        with pytest.raises(SystemExit, match='predates this setting'):
            main.validate_resume_run_config(legacy, args, config)
