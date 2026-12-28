"""Protocol pairing, input integrity and rejection of incomplete evaluation."""
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[2] / "training-service/td_suite.py"
spec = importlib.util.spec_from_file_location("td_suite", PATH)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def cfg():
    return {"python": "python", "cpus": 1, "batch": 1, "epoch_steps": 10,
            "epochs": 200, "episode_limit": 400, "dataset": "/dataset"}


def without_teacher(cmd):
    result = []
    i = 0
    while i < len(cmd):
        if cmd[i] in ("--llm_distill", "--flat_td_guard", '--llm_distill_no_balance'):
            i += 1
        elif cmd[i] in ("--llm_distill_dataset", "--llm_distill_split", '--llm_distill_warmup_epochs','--llm_distill_batch'):
            i += 2
        else:
            result.append(cmd[i]); i += 1
    return result


@pytest.mark.parametrize("model", list(suite.MODELS))
def test_teacher_only_pair_changes_only_teacher_flags(model):
    control = "goalonly" if model == "pendhrl" else "baseline"
    td = suite.command_for(Path('/suite'), cfg(), {"model": model, "mode": "td", "seed": 1})
    base = suite.command_for(Path('/suite'), cfg(), {"model": model, "mode": control, "seed": 1})
    assert without_teacher(td) == base
    assert "--llm_shaping" not in td
    if model == "pendhrl":
        assert "--dhrl_replay_recorded_stop" in base and "--dhrl_goal_success" in base
        assert '--dhrl_worker_goal_credit' in td and '--dhrl_worker_goal_reward' not in td
    else:
        assert "--stop_consistent_v_target" in base
        assert '--flat_replay_recorded_stop' in base and '--flat_td_guard' in td


@pytest.mark.parametrize('model',list(suite.MODELS))
def test_aligned_context_is_identical_in_td_and_control(model):
    settings = {**cfg(),'observation_context_version':1,'teacher_class_balance':'none','teacher_warmup_epochs':3,'teacher_batch':16}
    control = 'goalonly' if model == 'pendhrl' else 'baseline'
    td = suite.command_for(Path('/suite'),settings,{'model':model,'mode':'td','seed':1})
    base = suite.command_for(Path('/suite'),settings,{'model':model,'mode':control,'seed':1})
    assert without_teacher(td)==base and '--observation_context' in base
    assert '--llm_distill_no_balance' in td


def test_roster_contains_all_required_controls_without_duplicate_runs():
    arms = suite.arms_for(list(suite.MODELS), [1, 2])
    assert len(arms) == 18 and len({a['id'] for a in arms}) == 18
    assert {a['mode'] for a in arms if a['model'] == 'pendhrl'} == {'td', 'baseline', 'goalonly'}


def test_evaluation_requires_exact_seed_list_finite_metrics_and_completion(tmp_path):
    p = tmp_path / 'episodes.jsonl'
    row = {"episode_seed": 100, "done": True, "episode_return": 5., "captured_hosts": 1,
           "episode_length": 10, "reward_per_step": .5}
    p.write_text(json.dumps(row)+'\n')
    assert suite.load_episodes(p, 1, 100) == [row]
    for key, value in [('episode_seed', 101), ('done', False), ('episode_return', float('nan'))]:
        p.write_text(json.dumps({**row, key: value})+'\n')
        with pytest.raises(ValueError):
            suite.load_episodes(p, 1, 100)


def test_state_audit_rejects_truncation_and_alignment_errors(tmp_path):
    state = (np.zeros((1, 3)), np.zeros((2, 0), dtype=int), np.zeros((1, 2)), np.array([1]))
    p = tmp_path / 'dataset_states.pkl'
    p.write_bytes(pickle.dumps(state))
    suite.audit_states(tmp_path, 1)
    with pytest.raises(ValueError, match='count mismatch'):
        suite.audit_states(tmp_path, 2)
    p.write_bytes(p.read_bytes()[:-3])
    with pytest.raises(ValueError, match='Truncated'):
        suite.audit_states(tmp_path, 1)


def test_frozen_source_and_states_are_both_verified(tmp_path):
    p = tmp_path/'source.py'; p.write_text('x=1')
    states = tmp_path/'states.pkl'; states.write_bytes(b'one')
    c = {'source_files': {'source.py': suite.digest(p)}, 'dataset_files': {str(states): suite.digest(states)}}
    suite.verify_inputs(tmp_path, c)
    states.write_bytes(b'two')
    with pytest.raises(ValueError, match='Teacher input changed'):
        suite.verify_inputs(tmp_path, c)


def test_report_preserves_pooled_reward_rate_and_matches_control_seeds(tmp_path):
    arms = suite.arms_for(['gnn'], [1])
    suite.write_json(tmp_path/'manifest.json', {'arms': arms, 'scenarios': ['dynamic'], 'eval_episodes': 2, 'eval_seed_start': 100})
    suite.write_json(tmp_path/'state.json', {'status': 'complete', 'arms': {a['id']: {'status': 'complete'} for a in arms}})
    for arm in arms:
        directory = tmp_path/'arms'/arm['id']/'evaluation'; directory.mkdir(parents=True)
        rows = [{'episode_seed': 100+i, 'done': True, 'episode_return': (4. if i == 0 else 0.) if arm['mode'] == 'td' else 0.,
                 'captured_hosts': 0, 'episode_length': length,
                 'reward_per_step': (4. if i == 0 else 0.) if arm['mode'] == 'td' else 0.}
                for i,length in enumerate([1,9])]
        for ck in ['best', 'final']:
            (directory/f'{ck}-dynamic.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    suite.make_report(tmp_path)
    import csv
    with (tmp_path/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    td = next(r for r in rows if r['mode'] == 'td')
    assert float(td['reward_per_step']) == pytest.approx(.4)
    assert float(td['mean_episode_reward_per_step']) == pytest.approx(2.)
    with (tmp_path/'comparisons.csv').open() as f:
        rates = [r for r in csv.DictReader(f) if r['metric'] == 'reward_per_step']
    assert all(float(r['delta']) == pytest.approx(.4) for r in rates)
    assert 'All-model comparison' in (tmp_path/'report.md').read_text()


def test_monitor_rejects_numerical_failure_but_allows_negative_rewards(tmp_path):
    p = tmp_path/'run.json'
    p.write_text(json.dumps({'loss': 1., 'eval_tst': {'reward_avg_episodes': -300.}})+'\n')
    suite.check_progress(tmp_path)
    p.write_text(json.dumps({'loss': float('nan')})+'\n')
    with pytest.raises(RuntimeError, match='Numerical failure'):
        suite.check_progress(tmp_path)
    # Incomplete final appends should be checked once the record is complete.
    p.write_text('{"loss":')
    suite.check_progress(tmp_path)
