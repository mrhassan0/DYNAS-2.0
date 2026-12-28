"""Goal guidance must not pay for costly loops or update the stopping critic."""
import numpy as np
import pytest
import torch

from config import config
from llm_teacher.goal_ontology import GOAL_INDEX
from llm_teacher.goal_success import novel_credit_events
from nasim_problem.nasim_net_base_hrl import NASimNetDHRL
from tests.test_dhrl_goal_semantics import setup_module as init_config, flags, rollout, make_envs, twin, as_arrays


def setup_module():
    init_config()


def credit_flags(**kw):
    return flags(goal_success=True, true_switch=True, recorded_stop=True, credit=.5, **kw)


def test_reacquiring_observed_counts_cannot_farm_credit():
    prev = torch.tensor([[5., 10., 2., 1., 5., .8]])
    high = prev[:, :5].clone(); paid = torch.tensor([False])
    cur = prev.clone(); cur[:, 1] += 1
    ev, high, paid = novel_credit_events(prev, cur, high, paid)
    assert ev[0, GOAL_INDEX['ENUMERATE_HOST']]
    drop = cur.clone(); drop[:, 1] -= 3
    _, high, paid = novel_credit_events(cur, drop, high, paid)
    ev, high, paid = novel_credit_events(drop, cur, high, paid)
    assert not ev.any()  # restoring lost facts is not new progress
    new = cur.clone(); new[:, 1] += 1
    ev, _, _ = novel_credit_events(cur, new, high, paid)
    assert ev[0, GOAL_INDEX['ENUMERATE_HOST']]


def test_detection_raise_and_lower_loop_pays_at_most_once():
    high_state = torch.tensor([[5., 10., 2., 1., 5., .8]])
    low_state = high_state.clone(); low_state[:, 5] = .4
    high = high_state[:, :5].clone(); paid = torch.tensor([False])
    ev, high, paid = novel_credit_events(high_state, low_state, high, paid)
    assert ev[0, GOAL_INDEX['REDUCE_DETECTION']]
    _, high, paid = novel_credit_events(low_state, high_state, high, paid)
    ev, _, _ = novel_credit_events(high_state, low_state, high, paid)
    assert not ev.any()


def test_credit_never_promotes_zero_or_negative_environment_advantage():
    with credit_flags():
        v = torch.zeros(4, requires_grad=True)
        pw = torch.full((4,), .2, requires_grad=True)
        loss = NASimNetDHRL._goal_credit_loss(v, pw, pw.detach(), torch.tensor([-1., 0., 2., 2.]),
                                              torch.tensor([True, True, True, False]))
        loss.backward()
        assert v.grad is None  # the critic is not trained toward credit
        assert pw.grad[0] == 0 and pw.grad[1] == 0 and pw.grad[3] == 0
        assert pw.grad[2] < 0


def test_novelty_is_recorded_once_reset_per_episode_and_never_paid_for_stop(monkeypatch):
    with credit_flags(batch=2):
        net = NASimNetDHRL()
        prev = torch.tensor([[5., 10., 2., 1., 5., .8]]).repeat(2, 1)
        cur = prev.clone(); cur[:, 1] += 1
        net.gs_prev_counts = prev
        monkeypatch.setattr(net, '_progress_counts_of', lambda _: cur)
        raw = (torch.zeros(2, dtype=torch.long), torch.tensor([False, True]),
               torch.full((2,), GOAL_INDEX['ENUMERATE_HOST']), torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
        first = net.record_goal_credit([None, None], raw)
        assert first[5].tolist() == [True, False]
        net.gs_prev_counts = prev
        assert not net.record_goal_credit([None, None], raw)[5].any()
        snapshot = net._gs_snapshot()
        net.reset_state(np.array([True, False]))
        assert net.gc_has_prev.tolist() == [False, True]
        net.gs_prev_counts = prev
        assert net.record_goal_credit([None, None], raw)[5].tolist() == [True, False]
        net._gs_restore(snapshot)
        assert not net.record_goal_credit([None, None], raw)[5].any()
        net.reset_state()
        assert net.gc_highwater is None and net.gc_detection_paid is None


def test_update_uses_environment_targets_without_a_future_bonus(monkeypatch):
    with credit_flags(batch=4):
        net = NASimNetDHRL()
        trace, h0 = rollout(net, make_envs(), config.ppo_t)
        assert all(len(t[1]) == 6 for t in trace)
        def capture(s, a, a_cnt, done, vt, vtw, h, goal_credit):
            assert vt is vtw
            assert not any(k.startswith('worker_value_head.') for k in net.state_dict())
            assert goal_credit.dtype == torch.bool
            return (0., 0., 0., [])
        monkeypatch.setattr(net, '_ppo_split', capture)
        assert net.update(trace, twin(net), h0) == (0., 0., 0., [])


def test_credit_gradients_leave_manager_and_critic_updates_unchanged_even_when_clipped():
    with credit_flags(batch=4):
        torch.manual_seed(0)
        net = NASimNetDHRL()
        trace, h0 = rollout(net, make_envs(), config.ppo_t)
        other = twin(net)
        s, raw, a_cnt, done = as_arrays(trace)
        old_limit = config.opt_max_norm
        config.opt_max_norm = .1  # force the clipping regime that could leak credit
        try:
            with torch.no_grad():
                v, _, pm_old, pw_old = net._replay_split(s, raw, done, h0)
            vt = torch.clamp(v, 0) + 2.
            for model, use_aux in ((net, False), (other, True)):
                v, vw, pm, pw = model._replay_split(s, raw, done, h0)
                loss, _, _ = model._split_loss(v, vw, pm, pw, pm_old, pw_old, a_cnt, vt, vt, env_only_worker=True)
                aux = model._goal_credit_loss(v, pw, pw_old, vt, a_cnt) * .5 if use_aux else None
                model._update(loss, worker_aux=aux)
            workers = ('worker_gat.', 'worker_norm.', 'action_head.')
            before, after = dict(net.named_parameters()), dict(other.named_parameters())
            changed_worker_grad = False
            for name, param in before.items():
                actual = after[name]
                if name.startswith(workers):
                    if param.grad is not None and actual.grad is not None:
                        changed_worker_grad |= not torch.allclose(param.grad, actual.grad, atol=1e-8)
                else:
                    assert torch.equal(param, actual), name
                    if param.grad is not None:
                        assert torch.equal(param.grad, actual.grad), name
            assert changed_worker_grad, 'the test must actually apply a semantic action update'
            total = sum(float(p.grad.double().square().sum()) for p in other.parameters() if p.grad is not None) ** .5
            assert total <= config.opt_max_norm + 1e-6
        finally:
            config.opt_max_norm = old_limit


def test_real_rollout_credit_update_is_finite_and_replay_keeps_credit():
    with credit_flags(batch=4):
        net = NASimNetDHRL()
        trace, h0 = rollout(net, make_envs(), config.ppo_t)
        credit = [t[1][5].clone() for t in trace]
        loss, entropy, norm, _ = net.update(trace, twin(net), h0)
        assert np.isfinite([loss, entropy, norm]).all()
        assert all(torch.equal(a, t[1][5]) for a, t in zip(credit, trace))


def test_constructor_refuses_legacy_reward_and_credit_together():
    with flags(goal_success=True, beta=.5, credit=.5, true_switch=True, recorded_stop=True):
        with pytest.raises(ValueError, match='cannot also add'):
            NASimNetDHRL()


def test_resume_cannot_silently_change_credit_weight():
    import main
    from types import SimpleNamespace
    with credit_flags():
        args = SimpleNamespace(dhrl_worker_goal_credit=.5, dhrl_goal_success=True,
                               dhrl_replay_true_switch=True, dhrl_replay_recorded_stop=True)
        saved = main.run_config_dict(args, config)
        assert saved['goal_credit_version'] == 1
        with pytest.raises(SystemExit, match='dhrl_worker_goal_credit'):
            main.validate_resume_run_config(saved, SimpleNamespace(**{**vars(args), 'dhrl_worker_goal_credit': .25}), config)


def test_missing_rollout_credit_is_refused_before_optimizer_update():
    with credit_flags(batch=4):
        net = NASimNetDHRL()
        trace, h0 = rollout(net, make_envs(), config.ppo_t)
        broken = [(s, raw[:5], ac, r, sn, d) for s, raw, ac, r, sn, d in trace]
        weights = {k: v.clone() for k, v in net.state_dict().items()}
        with pytest.raises(ValueError, match='Missing recorded novelty'):
            net.update(broken, twin(net), h0)
        assert all(torch.equal(v, net.state_dict()[k]) for k, v in weights.items())


def test_opposing_extra_gradient_cannot_reverse_the_environment_worker_gradient():
    with credit_flags():
        net = NASimNetDHRL()
        actor = net.action_head.bias
        critic = net.value_head[-1].bias
        net._update(actor[0] + critic[0], worker_aux=-10 * actor[0])
        assert actor.grad[0] > 0  # without conflict removal this would be negative
        assert critic.grad[0] > 0
