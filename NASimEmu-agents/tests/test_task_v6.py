"""Opt-in runtime parity, mixed teacher loss and bounded PPO integration."""
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
import main
from config import config
from nasim_problem import NASimRRL as Problem
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph
from llm_teacher.distillation_loss import goal_distillation_loss
from llm_teacher.goal_success import progress_counts,success_events
from nasimemu.nasim.envs.host_vector import HostVector as H

SCENARIO=str(Path(__file__).resolve().parents[2]/'scenarios/corp_100hosts_dynamic.v2.yaml')


@pytest.mark.parametrize('name',['NASimNetDHRL','NASimNetGNN_MAct','NASimNetInvMAct','NASimNetXAttMAct'])
def test_v6_native_teacher_parity_and_ppo(name,monkeypatch,tmp_path):
    old=dict(vars(config));flat=name!='NASimNetDHRL';fmt='graph_v2' if name in ('NASimNetDHRL','NASimNetGNN_MAct') else 'matrix'
    argv=['main.py',SCENARIO,'--td_decision_v6','--observation_context','-net_class',name,
          '-observation_format',fmt,'-device','cpu','-batch','1','-cpus','1','-episode_step_limit','32','-use_a_t']
    if flat:argv+=['-augment_with_action','-mp_iterations','2']
    else:argv+=['--dhrl_goal_success','--dhrl_replay_true_switch','--dhrl_replay_recorded_stop']
    monkeypatch.setattr(sys,'argv',argv)
    args=main.get_args(Problem.make_config());config.init(args);Problem.make_config().update_config(config,args)
    config.aux_goal_head=flat
    env=NASimEmuEnv(SCENARIO,seed=777,step_limit=32,observation_context=True,td_decision_v6=True,
                    augment_with_action=flat,observation_format=fmt)
    try:
        state=env.reset();net=Problem.make_net()
        teacher=env.decision_context.append_graph(convert_to_graph(env.s_raw,env.subnet_graph,version=2))
        assert torch.allclose(net([teacher],only_subgoal_logits=True,reset_hidden=True),net([state],only_subgoal_logits=True,reset_hidden=True),atol=1e-6)
        logits=net([teacher],only_subgoal_logits=True,reset_hidden=True)
        loss=goal_distillation_loss(logits,torch.tensor([1]),torch.tensor([.8]),teacher_modifiers=torch.tensor([[1.,0.]]))
        net.opt.zero_grad();loss.backward();net.opt.step();assert torch.isfinite(loss)
        if not flat:net.record_subgoal_probs=True
        net.reset_state();net.set_force_continue(True)
        h0=type(net)();h0.clone_state(net);trace=[]
        for _ in range(config.ppo_t):
            actions,_,_,raw=net([state]);nxt,r,done,info=env.step(actions[0])
            if not flat:assert (net.last_subgoal_probs[:,6:]==0).all()
            trace.append(([state],raw,[1],np.array([r]),[info['s_true']],np.array([done])))
            net.reset_state(np.array([done]));state=nxt
        if not done:
            from llm_teacher.dataset_reader import restore_previous_action
            common=env.decision_context.append_graph(convert_to_graph(env.s_raw,env.subnet_graph,version=2))
            restored=restore_previous_action(common,{'observation_context_version':3,
                'observed_previous_action':env.decision_context.context.base.last_action},config)
            assert torch.allclose(net([restored],only_subgoal_logits=True,reset_hidden=True),
                net([state],only_subgoal_logits=True,reset_hidden=True),atol=1e-6)
        target=type(net)();target.load_state_dict(net.state_dict());target.clone_state(net)
        monkeypatch.setattr(main.wandb,'log',lambda *a,**k:None)
        update=net.update(trace,target,h0);assert np.isfinite(update[:3]).all()
        path=tmp_path/'model.pt';net.save(str(path));net.load(str(path))
        config.td_decision_v6=False
        with pytest.raises(ValueError,match='contract mismatch'):net.load(str(path))
    finally:env.close();vars(config).clear();vars(config).update(old)


def test_annotations_are_independent_of_task_softmax():
    logits=torch.zeros(2,8,requires_grad=True)
    goal_distillation_loss(logits,torch.tensor([0,5]),torch.ones(2),teacher_modifiers=torch.tensor([[1.,0.],[0.,1.]])).backward()
    assert logits.grad[0,6]<0 and logits.grad[0,7]>0
    assert logits.grad[1,6]>0 and logits.grad[1,7]<0


def test_unreviewed_annotations_are_masked_without_negative_labels():
    logits=torch.zeros(2,8,requires_grad=True)
    targets=torch.tensor([[1.,0.,1.,1.],[0.,0.,0.,0.]])
    goal_distillation_loss(logits,torch.tensor([0,1]),torch.ones(2),teacher_modifiers=targets).backward()
    assert (logits.grad[1,6:]==0).all()
    assert logits.grad[0,6]<0 and logits.grad[0,7]>0


def test_v6_success_distinguishes_real_subnets_and_os(monkeypatch):
    monkeypatch.setattr(config,'td_decision_v6',True,raising=False)
    # Column meanings in the versioned six-count runtime contract.
    prev=torch.tensor([[2.,5.,1.,0.,1.,0.]])
    same_subnet=prev+torch.tensor([[0.,0.,1.,0.,0.,0.]])
    ev=success_events(prev,same_subnet);assert ev[0,2] and not ev[0,4]
    entered=prev+torch.tensor([[0.,0.,1.,0.,1.,0.]])
    ev=success_events(prev,entered);assert ev[0,4] and not ev[0,2]
    os=prev+torch.tensor([[0.,1.,0.,0.,0.,0.]])
    assert success_events(prev,os)[0,1]
