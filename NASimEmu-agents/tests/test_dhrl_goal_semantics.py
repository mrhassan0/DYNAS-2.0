"""--dhrl_goal_success / --dhrl_worker_goal_reward (NASimNetDHRL, llm_teacher/goal_success.py).

* Flags off: rollout and PPO update are identical to the committed (HEAD) network.
* Success conditions count only new, observable progress.
* A subgoal ends when its condition is met; RECOVER_OR_REPLAN unlocks after a stall.
* PPO replay rebuilds the goal-success state exactly (recurrent replay).
* The manager's subgoal choice and the stop decision get no gradient from the
  worker's goal reward; the worker side does.
* Checkpoints: the training-only worker value head is dropped for evaluation, and
  evaluating a goal-success checkpoint without the flag warns.
"""
import contextlib
import importlib.util
import os
import subprocess

import numpy as np
import torch

from config import config
from llm_teacher.goal_ontology import GOAL_INDEX
from llm_teacher.goal_success import RECOVER_IDX, progress_counts, success_events
from llm_teacher.label_states import _build_dhrl_net
from llm_teacher.potential_functions import compute_all_potentials
from nasimemu.env import NASimEmuEnv
import nasim_problem.nasim_net_base_hrl as hrl

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIO = os.path.join(HERE, "..", "scenarios", "corp_100hosts_dynamic_varA.v2.yaml")
B = 4


def setup_module():
    _build_dhrl_net(SCENARIO, 60)  # initialises config for NASimNetDHRL


@contextlib.contextmanager
def flags(goal_success=False, beta=0.0, batch=None, true_switch=False, recorded_stop=False, credit=0.0):
    old_batch = config.batch
    config.dhrl_goal_success, config.dhrl_worker_goal_reward = goal_success, beta
    config.dhrl_replay_true_switch = true_switch
    config.dhrl_replay_recorded_stop = recorded_stop
    config.dhrl_worker_goal_credit = credit
    if batch:
        config.batch = batch
    try:
        yield
    finally:
        config.batch = old_batch
        del config.dhrl_goal_success, config.dhrl_worker_goal_reward, config.dhrl_replay_true_switch
        del config.dhrl_replay_recorded_stop
        del config.dhrl_worker_goal_credit


def make_envs(n=B, seed=0):
    return [NASimEmuEnv(scenario_name=SCENARIO, step_limit=60, random_init=True,
                        observation_format="graph_v2", seed=seed + i) for i in range(n)]


def twin(net):
    """A second network of the same class with the same weights (like main.py's
    problem.make_net() + clone/copy; deepcopy fails on non-leaf state tensors)."""
    t = type(net)()
    t.load_state_dict(net.state_dict())
    return t


def rollout(net, envs, T, seed=1):
    """main.py's rollout loop on plain envs: returns (trace, hidden_s0)."""
    h0 = type(net)()
    torch.manual_seed(seed)
    np.random.seed(seed)
    s = [e.reset() for e in envs]
    net.reset_state()
    h0.clone_state(net)
    trace = []
    for _ in range(T):
        a, v, pi, raw_a = net(s)
        res = [e.step(x) for e, x in zip(envs, a)]
        s_true = [x[0] for x in res]
        r = np.array([x[1] for x in res], dtype=float)
        d = np.array([x[2] for x in res], dtype=bool)
        if getattr(net, 'worker_goal_credit', 0.0) > 0:
            raw_a = net.record_goal_credit(s_true, raw_a)
        net.reset_state(d)
        trace.append((s, raw_a, [0 if x[1] == -1 else 1 for x in a], r, s_true, d))
        s = [envs[i].reset() if d[i] else s_true[i] for i in range(len(envs))]
    return trace, h0


def as_arrays(trace):
    sx, a, a_cnt, r, sx_, d = zip(*trace)
    s = np.empty((config.ppo_t, config.batch), dtype=object)
    s[:, :] = sx
    a_cnt = torch.tensor(np.concatenate(a_cnt), dtype=torch.bool)
    return s, a, a_cnt, np.vstack(d)


def head_module():
    src = subprocess.run(["git", "show", "HEAD:./nasim_problem/nasim_net_base_hrl.py"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    mod = importlib.util.module_from_spec(importlib.util.spec_from_loader("nasim_problem._hrl_head", loader=None))
    mod.__package__ = "nasim_problem"
    exec(compile(src, "hrl_head", "exec"), mod.__dict__)
    return mod


def test_flags_off_identical_to_head():
    with flags(batch=B):
        torch.manual_seed(0)
        new = hrl.NASimNetDHRL()
        torch.manual_seed(0)
        old = head_module().NASimNetDHRL()
        assert list(new.state_dict()) == list(old.state_dict())
        for k in new.state_dict():
            assert torch.equal(new.state_dict()[k], old.state_dict()[k]), k
        tr_new, h_new = rollout(new, make_envs(), config.ppo_t)
        tr_old, h_old = rollout(old, make_envs(), config.ppo_t)
        for x, y in zip(tr_new, tr_old):
            for i in range(3):
                assert torch.equal(x[1][i], y[1][i])
            assert np.array_equal(x[3], y[3])
        before = {k: v.clone() for k, v in new.state_dict().items()}
        new.update(tr_new, twin(new), h_new)
        old.update(tr_old, twin(old), h_old)
        assert any(not torch.equal(before[k], v) for k, v in new.state_dict().items())  # the update did something
        for k in new.state_dict():
            assert torch.allclose(new.state_dict()[k], old.state_dict()[k], atol=1e-6), k


def test_success_event_rules():
    prev = torch.tensor([[5., 10., 2., 1., 5., 0.3]]).repeat(7, 1)
    cur = prev.clone()
    cur[0, 0] += 1                    # new host discovered
    cur[1, 1] += 3                    # new service/process facts
    cur[2, 2] += 1; cur[2, 3] += 1    # new host straight to root (exploit)
    cur[3, 3] += 1                    # accessed host raised to root
    cur[4, 4] += 1                    # new reachable host
    cur[5, 5] -= 0.1                  # observed detection fell
    ev = success_events(prev, cur)    # row 6: nothing changed
    G = GOAL_INDEX
    expect = {
        0: {"DISCOVER_SUBNET", "RECOVER_OR_REPLAN"},
        1: {"ENUMERATE_HOST", "RECOVER_OR_REPLAN"},
        2: {"GAIN_INITIAL_ACCESS", "CAPTURE_SENSITIVE_HOST", "RECOVER_OR_REPLAN"},
        3: {"ESCALATE_PRIVILEGE", "CAPTURE_SENSITIVE_HOST", "RECOVER_OR_REPLAN"},
        4: {"PIVOT", "RECOVER_OR_REPLAN"},
        5: {"REDUCE_DETECTION", "RECOVER_OR_REPLAN"},
        6: set(),
    }
    for row, names in expect.items():
        assert {n for n, k in G.items() if ev[row, k]} == names, row
    # repeating the same observation never counts
    assert not success_events(cur, cur).any()


def test_counts_agree_with_potential_functions():
    with flags(batch=B):
        net = hrl.NASimNetDHRL()
        trace, _ = rollout(net, make_envs(), 12)
    states = [x for t in trace for x in t[4]]
    _, _, batch, batch_ind, _, _ = hrl.NASimNetDHRL.prepare_batch(states)
    c = progress_counts(batch.x, batch_ind, len(states))
    phi = compute_all_potentials(batch, batch_ind, len(states))
    n_disc, n_user, n_root = c[:, 0], c[:, 2], c[:, 3]
    ok = n_disc > 0
    assert ok.any() and (n_user > 0).any()
    assert torch.allclose(phi["GAIN_INITIAL_ACCESS"][ok], (n_user / n_disc)[ok], atol=1e-6)
    assert torch.allclose(phi["CAPTURE_SENSITIVE_HOST"][ok], (n_root / n_disc)[ok], atol=1e-6)
    assert torch.allclose(1 - phi["REDUCE_DETECTION"][ok], (c[:, 5] / n_disc)[ok], atol=1e-6)


def _host_rows(levels, offset=0):
    """Graph-observation rows of discovered hosts with these observed detection levels."""
    from nasimemu.nasim.envs.host_vector import HostVector
    x = torch.zeros(len(levels), 1 + HostVector._detection_multiplier_idx + 1)
    x[:, 1 + HostVector._discovered_idx] = 1
    x[:, 1 + HostVector._detection_level_idx] = torch.tensor(levels)
    return x


def test_reduce_detection_needs_a_known_host_to_drop():
    from llm_teacher.goal_success import progress_counts as pc
    G = GOAL_INDEX["REDUCE_DETECTION"]
    def counts(levels):
        return pc(_host_rows(levels), torch.zeros(len(levels), dtype=torch.long), 1)
    before = counts([0.5, 0.5])
    assert not success_events(before, counts([0.5, 0.5, 0.0]))[0, G]   # new 0-detection host: no
    assert not success_events(before, counts([0.5, 0.6]))[0, G]        # a level rose: no
    assert success_events(before, counts([0.5, 0.3]))[0, G]            # a known host's level fell: yes
    assert success_events(before, counts([0.5, 0.3, 0.0]))[0, G]       # fell while a host was found: yes


def test_success_ends_subgoal_and_stall_unlocks_recover(monkeypatch):
    with flags(goal_success=True):
        net = hrl.NASimNetDHRL()
    base = torch.tensor([5., 10., 2., 1., 5., 0.3])
    disc = base.clone(); disc[0] += 1
    seq = iter([torch.stack([base, base]), torch.stack([disc, base])] + [torch.stack([disc, base])] * 4)
    monkeypatch.setattr(hrl, "progress_counts", lambda x, bi, n: next(seq))
    net._ensure_subgoal_state(2)
    ok = net._gs_step(None, None, 2)                  # first observation: nothing to compare
    assert not ok.any() and net.gs_stall.tolist() == [0, 0]
    net.current_subgoal_idx = torch.tensor([GOAL_INDEX["DISCOVER_SUBNET"], GOAL_INDEX["ESCALATE_PRIVILEGE"]])
    net.subgoal_steps_remaining = torch.tensor([3, 3])
    net._gs_step(None, None, 2)                       # env 0 discovered a host: its DISCOVER goal ends
    assert net.subgoal_steps_remaining.tolist() == [0, 3]
    assert net.gs_stall.tolist() == [0, 1]
    for _ in range(3):
        ok = net._gs_step(None, None, 2)              # nothing new anywhere
    assert net.gs_stall.tolist() == [3, 4]
    assert ok.tolist() == [False, True]               # goal_horizon = 4 steps without progress
    net.reset_state(np.array([False, True]))
    assert net.gs_has_prev.tolist() == [True, False] and net.gs_stall.tolist() == [3, 0]


def test_recover_masked_until_stalled():
    with flags(goal_success=True):
        net = hrl.NASimNetDHRL()
    net.eval()
    net.record_subgoal_probs = True
    s = [e.reset() for e in make_envs(2)]
    with torch.no_grad():
        net(s)
        assert (net.last_subgoal_probs[:, RECOVER_IDX] == 0).all()
        net.gs_stall = torch.full((2,), 99)
        net(s)                                        # same observation again: still no progress
        assert (net.last_subgoal_probs[:, RECOVER_IDX] > 0).all()


def test_replay_rebuilds_goal_state_and_parts_multiply():
    with flags(goal_success=True, beta=0.5, batch=B):
        torch.manual_seed(0)
        net = hrl.NASimNetDHRL()
        trace, h0 = rollout(net, make_envs(), config.ppo_t)
        stall, prev = net.gs_stall.clone(), net.gs_prev_counts.clone()
        s, a, a_cnt, d = as_arrays(trace)
        with torch.no_grad():
            v1, vw1, pm1, pw1 = net._replay_split(s, a, d, h0)
            assert torch.equal(net.gs_stall, stall) and torch.equal(net.gs_prev_counts, prev)
            v2, vw2, pm2, pw2 = net._replay_split(s, a, d, h0)
            assert all(torch.equal(x, y) for x, y in ((v1, v2), (vw1, vw2), (pm1, pm2), (pw1, pw2)))
            net.clone_state(h0)
            tot = []
            for t in range(config.ppo_t):
                tot.append(net(s[t], force_action=a[t])[2])
                net.reset_state(d[t])
            assert torch.allclose(torch.cat(tot).flatten(), pm1 * pw1, rtol=1e-5, atol=1e-8)


def test_manager_and_stop_gradients_ignore_worker_reward():
    with flags(goal_success=True, beta=0.5, batch=B):
        torch.manual_seed(0)
        net = hrl.NASimNetDHRL()
        trace, h0 = rollout(net, make_envs(), config.ppo_t)
        s, a, a_cnt, d = as_arrays(trace)
        with torch.no_grad():
            _, _, pm_old, pw_old = net._replay_split(s, a, d, h0)
        n = pm_old.numel()
        g = torch.Generator().manual_seed(0)
        vt = torch.randn(n, generator=g)
        vw1 = torch.randn(n, generator=g)
        vw2 = vw1 + 5 * torch.randn(n, generator=g)
        grads = []
        for vw in (vw1, vw2):
            net.zero_grad()
            v, v_w, pm, pw = net._replay_split(s, a, d, h0)
            loss, _, _ = net._split_loss(v, v_w, pm, pw, pm_old, pw_old, a_cnt, vt, vw)
            loss.backward()
            grads.append({k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None})
        manager = ("subgoal_head.", "subgoal_switch.", "termination_head.", "value_head.")
        checked = 0
        for k in grads[0]:
            if k.startswith(manager):
                assert torch.allclose(grads[0][k], grads[1][k], atol=1e-7), k
                checked += 1
        assert checked >= 8
        assert not torch.allclose(grads[0]["worker_value_head.2.weight"], grads[1]["worker_value_head.2.weight"])


def test_checkpoint_roundtrip(tmp_path, capsys):
    path = str(tmp_path / "m.pt")
    with flags(goal_success=True, beta=0.5):
        trained = hrl.NASimNetDHRL()
        trained.save(path)
    with flags():
        plain = hrl.NASimNetDHRL()
        plain.load(path)
    out = capsys.readouterr().out
    assert "ignoring training-only worker_value_head" in out and "WARNING" in out
    with flags(goal_success=True):
        evaluated = hrl.NASimNetDHRL()
        evaluated.load(path)
    out = capsys.readouterr().out
    assert "WARNING" not in out
    for k, v in evaluated.state_dict().items():
        assert torch.equal(v, trained.state_dict()[k]), k


def _rollout_vs_replay(**fl):
    """max |log(pi_rollout / pi_replay)| over a rollout, before any weight update."""
    with flags(batch=B, **fl):
        torch.manual_seed(0)
        net = hrl.NASimNetDHRL()
        h0 = type(net)()
        torch.manual_seed(1)
        np.random.seed(1)
        envs = make_envs()
        s = [e.reset() for e in envs]
        net.reset_state()
        h0.clone_state(net)
        S, A, D, P = [], [], [], []
        for _ in range(2 * config.ppo_t):
            a, v, pi, raw = net(s)
            S.append(s); A.append(raw); P.append(pi.detach().flatten())
            res = [e.step(x) for e, x in zip(envs, a)]
            d = np.array([x[2] for x in res], dtype=bool)
            net.reset_state(d); D.append(d)
            s = [envs[i].reset() if d[i] else res[i][0] for i in range(len(envs))]
        net.clone_state(h0)
        R = []
        with torch.no_grad():
            for t in range(len(S)):
                R.append(net(S[t], force_action=A[t])[2].flatten())
                net.reset_state(D[t])
        return (torch.cat(P) / torch.cat(R)).log().abs().max().item()


def test_replay_matches_rollout_with_true_switch():
    # original replay: held-goal steps are scored as switches
    assert _rollout_vs_replay() > 0.1
    # --dhrl_replay_true_switch: replay reproduces the rollout's probabilities,
    # with and without the goal-semantics flags
    assert _rollout_vs_replay(true_switch=True) < 1e-4
    assert _rollout_vs_replay(true_switch=True, goal_success=True, beta=0.5) < 1e-4
    assert _rollout_vs_replay(true_switch=True, recorded_stop=True, goal_success=True, beta=0.5) < 1e-4


def _stop_then_flip_critic(**fl):
    """Record a step where every environment STOPs (critic forced to V < 0, stop head
    forced high, past the minimum stopping age), then flip the critic to V > 0 as a
    PPO update could and replay that step. Returns (recorded, replayed) terminate
    and the replayed probabilities with the stop-head probabilities."""
    with flags(batch=B, **fl):
        torch.manual_seed(0)
        net = hrl.NASimNetDHRL()
        net.value_head[-1].bias.data.fill_(-100.0)
        net.termination_head[-2].bias.data.fill_(10.0)
        s = [e.reset() for e in make_envs()]
        net.reset_state()
        h = type(net)()
        min_age = int(0.25 * net.ep_limit)
        with torch.no_grad():
            for _ in range(min_age + 1):
                h.clone_state(net)
                _, _, pi, raw = net(s)
            net.value_head[-1].bias.data.fill_(100.0)
            net.clone_state(h)
            _, _, pi_replay, raw_replay = net(s, force_action=raw)
        return raw[1], raw_replay[1], pi_replay.flatten()


def test_recorded_stop_survives_critic_crossing_zero():
    rec, rep, _ = _stop_then_flip_critic()
    assert rec.all() and not rep.any()           # original replay: STOP re-scored as CONTINUE
    rec, rep, pi = _stop_then_flip_critic(true_switch=True, recorded_stop=True)
    assert rec.all() and torch.equal(rec, rep)   # recorded decision kept
    assert (pi > 0.99).all()                     # scored as the (near-certain) stop probability


def _manager_part_at_age0(recorded_stop):
    with flags(batch=B, true_switch=True, recorded_stop=recorded_stop, goal_success=True, beta=0.5):
        torch.manual_seed(0)
        net = hrl.NASimNetDHRL()
        net.termination_head[-2].bias.data.fill_(2.0)      # p_stop around 0.9
        s = [e.reset() for e in make_envs()]
        net.reset_state()
        with torch.no_grad():
            _, _, _, raw = net(s)                         # age 0: stopping impossible
        return raw, net.last_pi_parts[0]


def test_continue_while_stop_impossible_has_probability_one_for_the_stop_part():
    raw, pm_new = _manager_part_at_age0(recorded_stop=True)
    assert not raw[4].any() and not raw[1].any()          # gate closed, nobody stopped
    _, pm_old = _manager_part_at_age0(recorded_stop=False)
    # original scoring multiplies in (1 - p_stop) although stopping was impossible
    ratio = pm_old / pm_new
    assert (ratio < 0.5).all() and (ratio > 0).all()


def test_resume_refuses_changed_semantic_settings():
    import main
    from types import SimpleNamespace
    base = dict(scenario="a", test_scenario="b", net_class="NASimNetDHRL", llm_shaping=False, llm_distill=False,
                force_continue_epochs=0, stop_consistent_v_target=False, terminate_explore_eps=0.0,
                dhrl_goal_success=True, dhrl_worker_goal_reward=0.5, dhrl_replay_true_switch=True,
                dhrl_replay_recorded_stop=True, llm_distill_shuffle_labels=False, llm_distill_dataset="")
    saved = main.run_config_dict(SimpleNamespace(**base), config)
    main.validate_resume_run_config(saved, SimpleNamespace(**base), config)      # same: accepted
    for change in (dict(dhrl_worker_goal_reward=999.0), dict(dhrl_replay_true_switch=False),
                   dict(dhrl_replay_recorded_stop=False), dict(dhrl_goal_success=False)):
        try:
            main.validate_resume_run_config(saved, SimpleNamespace(**{**base, **change}), config)
        except SystemExit:
            continue
        raise AssertionError(f"resume accepted {change}")
    # an older checkpoint without these keys: the features were off, so enabling them is refused
    old = {k: v for k, v in saved.items() if not k.startswith("dhrl_") and k != "goal_success_version"}
    try:
        main.validate_resume_run_config(old, SimpleNamespace(**base), config)
    except SystemExit:
        pass
    else:
        raise AssertionError("resume of a pre-goal-semantics checkpoint with the features on was accepted")


def test_resume_refuses_changed_teacher_dataset(tmp_path):
    import main
    from types import SimpleNamespace
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    for d, text in ((d1, '{"a": 1}\n'), (d2, '{"a": 2}\n')):
        d.mkdir(); (d / "dataset.jsonl").write_text(text)
    common = dict(scenario="a", test_scenario="b", net_class="NASimNetDHRL", llm_shaping=False, llm_distill=True,
                  llm_distill_split="train", llm_distill_warmup_epochs=3, llm_distill_lambda_start=1.0,
                  llm_distill_lambda_rate=8000.0, llm_distill_rl_only_frac=0.1, llm_distill_batch=16,
                  llm_distill_no_balance=None, llm_distill_label_smooth=0.05, llm_distill_rewarm_scale=0.5)
    saved = main.run_config_dict(SimpleNamespace(**common, llm_distill_dataset=str(d1)), config)
    try:
        main.validate_resume_run_config(saved, SimpleNamespace(**common, llm_distill_dataset=str(d2)), config)
    except SystemExit:
        return
    raise AssertionError("resume accepted a different teacher dataset")
