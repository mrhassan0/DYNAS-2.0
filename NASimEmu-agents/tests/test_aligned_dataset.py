"""Observable context parity, durable labels and leakage-free exports."""
import copy
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest
import torch

import main
from config import config
from llm_teacher import aligned_dataset as aligned
from llm_teacher.collect_aligned_states import iter_paired
from llm_teacher.dataset_reader import load_dataset, restore_previous_action
from llm_teacher.split_dataset import _episode_fraction
from llm_teacher.state_summarizer import summarize_state
from nasim_problem import NASimRRL as Problem
from nasimemu.decision_context import DecisionContext, CONTEXT_WIDTH, GLOBAL_FEATURES, HOST_FEATURES, pad_teacher_features
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph

SCENARIO = str(Path(__file__).resolve().parents[2]/'scenarios/corp_100hosts_dynamic.v2.yaml')


@pytest.fixture
def environment():
    e = NASimEmuEnv(SCENARIO, step_limit=40, seed=3817)
    e.reset()
    yield e
    e.close()


def test_context_uses_success_bit_and_resets_without_hidden_reward(environment):
    e = environment; ctx = DecisionContext(e.s_raw, 40)
    addr = tuple(e.host_index[0]); raw = e.s_raw.copy(); raw[-1, 0] = 0
    for i in range(1, 4):
        ctx.advance(raw, (addr, 0), i)
    v = ctx.values(addr)
    assert v[4] == 3/16 and v[5] == 3/16 and v[6] == 3/16
    assert v[7] == pytest.approx(3/40) and v[8] == 0
    raw[-1, 0] = 1; ctx.advance(raw, (addr, 0), 4)
    assert ctx.values(addr)[5] == 0 and ctx.values(addr)[8] == 1
    for i in range(5, 30):
        ctx.advance(raw, (addr, 0), i)
    assert len(ctx.history) == 16 and np.max(ctx.values(addr)) <= 1
    reset = DecisionContext(raw, 40)
    assert reset.values(addr)[3] == 0 and reset.values(addr)[9] == 0


def test_summary_context_matches_encoded_host_features(environment):
    e = environment; ctx = DecisionContext(e.s_raw, 40)
    raw = e.s_raw.copy(); raw[-1, 0] = 0
    addr = tuple(e.host_index[0]); ctx.advance(raw, (addr, 0), 1)
    summary = ctx.add_to_summary(summarize_state(raw, 1, 40))
    assert summary['recent_actions'] == [] and summary['active_goal'] is None
    assert np.allclose(list(summary['decision_context'].values()), ctx.values(None)[:len(GLOBAL_FEATURES)])
    for h in summary['hosts']:
        values = ctx.values(tuple(map(int, h['addr'].split('.'))))
        assert np.allclose([h[k] for k in HOST_FEATURES], values[-len(HOST_FEATURES):])
        assert 'value' not in h


@pytest.mark.parametrize('augment', [False, True])
def test_native_context_graph_and_teacher_graph_have_identical_layout(augment):
    e = NASimEmuEnv(SCENARIO, step_limit=40, seed=2, observation_context=True,
                   augment_with_action=augment, observation_format='graph_v2')
    try:
        graph = e.reset(); base = convert_to_graph(e.s_raw, e.subnet_graph, version=2)
        teacher = e.decision_context.append_graph(base)
        assert np.array_equal(graph[0], pad_teacher_features(teacher[0], graph[0].shape[1], True))
        _, _, _, info = e.step((tuple(e.host_index[0]), 0))
        assert np.allclose(info['s_true'][0][0, -CONTEXT_WIDTH:-CONTEXT_WIDTH+2], [1/40,39/40])
    finally:
        e.close()


def test_legacy_history_is_explicitly_unknown(environment):
    e = environment; ctx = DecisionContext(e.s_raw, 40, step=10, history_available=False)
    s = ctx.add_to_summary(summarize_state(e.s_raw, 10, 40, recent_actions=[{'success': False}]))
    assert s['decision_context']['history_available'] == 0 and not s['recent_actions']
    assert aligned.feasible({'goal':'RECOVER_OR_REPLAN'},s)[0] is False


@pytest.mark.parametrize('name', ['NASimNetDHRL', 'NASimNetGNN_MAct', 'NASimNetInvMAct', 'NASimNetXAttMAct'])
def test_all_models_consume_identical_teacher_and_rollout_context(name, monkeypatch):
    old = dict(vars(config))
    flat = name != 'NASimNetDHRL'; fmt = 'graph_v2' if name in ('NASimNetDHRL','NASimNetGNN_MAct') else 'matrix'
    argv = ['main.py',SCENARIO,'--observation_context','-net_class',name,'-observation_format',fmt,
            '-device','cpu','-batch','1','-cpus','1','-episode_step_limit','40','-use_a_t']
    if flat: argv += ['-augment_with_action','-mp_iterations','2']
    monkeypatch.setattr(sys, 'argv', argv)
    args = main.get_args(Problem.make_config()); config.init(args); Problem.make_config().update_config(config,args)
    config.aux_goal_head = flat
    e = NASimEmuEnv(SCENARIO,step_limit=40,seed=2,observation_context=True,augment_with_action=flat,observation_format=fmt)
    try:
        state = e.reset(); net = Problem.make_net()
        teacher = e.decision_context.append_graph(convert_to_graph(e.s_raw,e.subnet_graph,version=2))
        assert torch.allclose(net([teacher], only_subgoal_logits=True, reset_hidden=True),
                              net([state], only_subgoal_logits=True, reset_hidden=True),atol=1e-6)
        actions, value, pi, raw = net([state])
        assert torch.isfinite(value).all() and torch.isfinite(pi).all()
        net.set_force_continue(True)
        actions, _, _, _ = net([state])
        state, _, done, _ = e.step(actions[0])
        assert not done
        common = e.decision_context.append_graph(convert_to_graph(e.s_raw,e.subnet_graph,version=2))
        restored = restore_previous_action(common, {'observation_context_version':1,
            'observed_previous_action':e.decision_context.last_action},config)
        assert torch.allclose(net([restored],only_subgoal_logits=True,reset_hidden=True),
                              net([state],only_subgoal_logits=True,reset_hidden=True),atol=1e-6)
        monkeypatch.setattr(main.wandb, 'log', lambda *a, **k: None)
        net.reset_state(); net.set_force_continue(True)
        h0 = type(net)(); h0.clone_state(net)
        trace = []
        for _ in range(config.ppo_t):
            actions, _, _, raw = net([state])
            nxt, r, done, info = e.step(actions[0])
            trace.append(([state],raw,[1],np.array([r]),[info['s_true']],np.array([done])))
            net.reset_state(np.array([done])); state = nxt
        target = type(net)(); target.load_state_dict(net.state_dict()); target.clone_state(net)
        loss, entropy, norm, _ = net.update(trace, target, h0)
        assert np.isfinite([loss,entropy,norm]).all()
    finally:
        e.close(); vars(config).clear(); vars(config).update(old)


def candidate(ledger, number, episode, *, base_number=None):
    base = (np.array([[0., float(number if base_number is None else base_number),0.]],dtype=np.float32),
            np.array([[0],[0]]),np.array([[1,0]]),np.array([0]))
    graph = (np.concatenate([base[0],np.full((1,CONTEXT_WIDTH),number/100,dtype=np.float32)],axis=1),*base[1:])
    summary = {'hosts':[{'addr':'1.0','access':'none','reachable':True,'ids_level':0.,'ids_threshold':1.}],
               'subnets':[{'id':'1'}], 'decision_context':dict.fromkeys(GLOBAL_FEATURES,0.),'recent_actions':[]}
    summary['decision_context']['remaining_fraction'] = 1.
    return ledger.add(graph,base,summary,episode,{'collection':{'scenario':'train.yaml','curriculum_stage':'baseline','policy':'gnn'}})


def test_journal_deduplication_resume_and_overlap_removal(tmp_path):
    train = next(f'ep{i}' for i in range(100) if _episode_fraction(f'ep{i}',3817)>=.2)
    test = next(f'ep{i}' for i in range(100) if _episode_fraction(f'ep{i}',3817)<.2)
    ledger = aligned.Ledger(tmp_path/'db.sqlite3')
    key=candidate(ledger,1,train); candidate(ledger,1,train)
    assert ledger.counts()['candidates']==1
    candidate(ledger,2,test,base_number=1)
    assert ledger.remove_overlap()==1
    ledger.mark_cell('done'); ledger.db.close()
    restored=aligned.Ledger(tmp_path/'db.sqlite3')
    assert restored.counts()['candidates']==1 and restored.cell_done('done')
    restored.db.close()


def test_api_failure_does_not_commit_a_label(tmp_path,monkeypatch):
    ledger=aligned.Ledger(tmp_path/'db.sqlite3'); key=candidate(ledger,1,'ep')
    monkeypatch.setattr(aligned,'_label_with_prompt',lambda *a,**k:{'valid':False,'reject_reason':'api_error:offline'})
    with pytest.raises(ConnectionError):ledger.label(key,'qwen','localhost')
    assert ledger.counts()['attempted']==0 and list(ledger.label_order())==[key]
    ledger.db.close()


def test_frozen_export_and_student_contract_validation(tmp_path,monkeypatch):
    ledger=aligned.Ledger(tmp_path/'db.sqlite3')
    for i in range(20):candidate(ledger,i,f'ep{i}')
    monkeypatch.setattr(aligned,'_label_with_prompt',lambda *a,**k:{'model':'test-only-mock','valid':True,
        'parsed_output':{'goal':'ENUMERATE_HOST','confidence':.8},'reject_reason':None})
    for key in ledger.label_order():ledger.label(key,'test-only-mock','unused')
    manifest=ledger.export(tmp_path,20)
    assert (tmp_path/'READY').exists() and manifest['split_counts']['train']>0 and manifest['split_counts']['test']>0
    monkeypatch.setattr(config,'observation_context',True,raising=False)
    assert len(load_dataset(tmp_path))==20
    monkeypatch.setattr(config,'observation_context',False)
    with pytest.raises(ValueError,match='context version'):load_dataset(tmp_path)
    with pytest.raises(ValueError,match='overwrite'):ledger.export(tmp_path,20)
    ledger.db.close()


def test_paired_reader_rejects_truncated_and_misaligned_frames(tmp_path):
    (tmp_path/'dataset.jsonl').write_text('{}\n{}\n')
    (tmp_path/'dataset_states.pkl').write_bytes(pickle.dumps((1,2,3,4)))
    with pytest.raises(ValueError,match='count mismatch'):list(iter_paired(tmp_path))
    (tmp_path/'dataset_states.pkl').write_bytes(pickle.dumps((1,2,3,4))[:-3])
    with pytest.raises(ValueError,match='Truncated'):list(iter_paired(tmp_path))


def test_previous_action_metadata_is_required_to_be_a_valid_observed_target(environment):
    from types import SimpleNamespace
    e=environment; common=e.decision_context.append_graph(convert_to_graph(e.s_raw,e.subnet_graph,version=2)) if hasattr(e,'decision_context') else DecisionContext(e.s_raw,40).append_graph(convert_to_graph(e.s_raw,e.subnet_graph,version=2))
    runtime=SimpleNamespace(augment_with_action=True,node_dim=common[0].shape[1]+len(e.action_list),action_dim=len(e.action_list))
    for previous in ({'action_id':-1,'target':[1,0]},{'action_id':0,'target':[999,999]}):
        with pytest.raises(ValueError):
            restore_previous_action(common,{'observation_context_version':1,'observed_previous_action':previous},runtime)
