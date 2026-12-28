"""Independent audit of v6 paired data and replay of fresh validation scans."""
from collections import Counter,defaultdict
import copy,json,pickle,random,re,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_tasks_v6'
sys.path=[p for p in sys.path if Path(p).resolve()!=Path(__file__).resolve().parent]
sys.path[:0]=[str(ROOT/'NASimEmu-agents'),str(ROOT/'src')]
import numpy as np
from llm_teacher import task_contract as c
from llm_teacher import decision_contract as d
from llm_teacher.aligned_dataset import atomic_json,digest,graph_hash
from llm_teacher.collect_aligned_states import SCENARIOS,iter_paired
from llm_teacher.coverage_pilot import guided_action
from llm_teacher.teacher_client import summary_hash
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph
from nasimemu.nasim.envs.host_vector import HostVector as H
from nasimemu.decision_context import GLOBAL_FEATURES,HOST_FEATURES


def main():
    cfg=json.loads((OUT/'job_manifest.json').read_text());m=json.loads((OUT/'dataset_manifest.json').read_text())
    for name,h in cfg['source_files'].items():assert digest(OUT/name)==h
    for name,h in m['files'].items():assert digest(OUT/name)==h
    assert not re.search(r'truncated\s*=\s*[1-9]',(OUT/'qwen-server.log').read_text())
    model=json.loads((OUT/'teacher_model.json').read_text());catalogs={}
    for name in SCENARIOS:
        env=NASimEmuEnv(str(ROOT/'scenarios'/name),seed=610000);width=env.reset().shape[1];catalogs[name]=env.action_list;env.close()
    counts=defaultdict(Counter);mod=defaultdict(Counter);instances=defaultdict(set);bases=defaultdict(set);n=0
    fresh_labels={};seen=set()
    for r,g in iter_paired(OUT):
        s=r['state_summary'];a=r['parsed_output'];assert c.validate(a,s)[0] and r['valid']
        assert r['state_hash']==graph_hash(g) and r['input_hash']==summary_hash(s)
        assert r['state_hash'] not in seen;seen.add(r['state_hash'])
        assert json.loads(r['raw_output'])==a and r['model_digest']==model['digest']
        assert g[0].shape[1]==1+width+24
        assert graph_hash((g[0][:,:1+width],*g[1:]))==r['base_state_hash']
        for h in s['hosts']:
            mask=(g[2]==tuple(map(int,h['addr'].split('.')))).all(axis=1)&(g[0][:,0]==0)
            assert mask.sum()==1;row=g[0][mask][0];hv=H(row[1:1+width])
            assert hv.discovered and row[1+H._detection_threshold_idx]==0 and 'ids_threshold' not in h
            assert float(hv.value)==h['observed_value']
            for k in ('os','services','processes'):assert sorted(name for name,v in getattr(hv,k).items() if v)==h[k]
            for k,kind in zip(d.FEATURES,('Exploit','PrivilegeEscalation')):assert bool(h[k])==d.ready(h,catalogs[r['collection']['scenario']],kind)
            values=[s['decision_context'][k] for k in GLOBAL_FEATURES]+[h[k] for k in HOST_FEATURES+d.base.EXTRA_FEATURES+d.FEATURES]
            assert np.allclose(row[-24:],values,atol=1e-7)
        sp=r['split'];counts[sp][a['goal']]+=1;mod[sp].update({k:int(a[k]) for k in c.MODIFIERS})
        instances[sp].add(r['instance_id']);bases[sp].add(r['base_state_hash']);n+=1
        if r['collection']['policy']=='observed_acquisition':fresh_labels[r['state_hash']]=r
    assert n==m['valid_states'] and not instances['train']&instances['test'] and not bases['train']&bases['test']
    # Replay the acquisition's predetermined observed-action sequence. Check
    # hashes before looking at outcomes; never use outcomes to choose labels.
    evidence=[];pairs=sorted({(r['scenario'],r['seed']) for r in cfg['fresh_validation']})
    for scenario,seed in pairs:
        rng=random.Random(seed);random.seed(seed);np.random.seed(seed)
        env=NASimEmuEnv(str(ROOT/'scenarios'/scenario),seed=seed,step_limit=128,training_mode=True,curriculum_total_epochs=200)
        try:
            env.reset();env.set_epoch(140);env.reset();ctx=c.RuntimeContext(env.s_raw,128,env.action_list);saved=0
            for step in range(128):
                s=ctx.summary();targets=s['candidate_targets']['DISCOVER_SUBNET'];key=None;target=None;teacher_outcome=None
                if targets:
                    target=targets[0];action=(tuple(map(int,target.split('.'))),2)
                    if saved<3:
                        graph=ctx.append_graph(convert_to_graph(env.s_raw,env.subnet_graph,version=2));key=graph_hash(graph);saved+=1
                        db=sqlite3.connect('file:'+str(OUT/'pilot.sqlite3')+'?mode=ro',uri=True)
                        assert db.execute('SELECT count(*) FROM candidates WHERE key=?',(key,)).fetchone()[0]==1,(scenario,seed,step,key)
                        db.close()
                        teacher=fresh_labels.get(key)
                        if teacher and teacher['parsed_output']['goal']=='DISCOVER_SUBNET':
                            # A separate simulator branch executes the exact
                            # teacher-selected scan. Restore RNG before the
                            # unchanged acquisition replay continues.
                            rng_state=np.random.get_state();py_state=random.getstate()
                            branch=copy.deepcopy(env);branch_ctx=copy.deepcopy(ctx)
                            chosen=teacher['parsed_output']['target_host']
                            probe=(tuple(map(int,chosen.split('.'))),2)
                            _,_,branch_done,branch_info=branch.step(probe)
                            branch_ctx.advance(branch_info['s_raw'],probe,step+1)
                            teacher_outcome=bool(d.base.completion(s,branch_ctx.summary(),'DISCOVER_SUBNET',chosen,chosen))
                            branch.close();np.random.set_state(rng_state);random.setstate(py_state)
                else:action=guided_action(env,s,rng)
                if action is None:break
                _,_,done,info=env.step(action)
                if done:break
                ctx.advance(info['s_raw'],action,step+1)
                if key:
                    complete=d.base.completion(s,ctx.summary(),'DISCOVER_SUBNET',target,target)
                    evidence.append({'state_hash':key,'new_subnet_observed':bool(complete),'teacher_primary':fresh_labels.get(key,{}).get('parsed_output',{}).get('goal'),
                        'teacher_target_matches_probe':fresh_labels.get(key,{}).get('parsed_output',{}).get('target_host')==target,
                        'teacher_selected_scan_branch_outcome':teacher_outcome})
                if saved>=3:break
        finally:env.close()
    with (OUT/'fresh_execution_audit.jsonl').open('w') as f:
        for row in evidence:f.write(json.dumps(row)+'\n')
    primary_ok=all(counts[s][g]>0 for s in ('train','test') for g in c.TASKS)
    annotations_ok=all(0<mod[s][k]<sum(counts[s].values()) for s in ('train','test') for k in c.MODIFIERS)
    result={'integrity':'passed','verified_records':n,'primary_coverage_pass':primary_ok,'modifier_positive_and_negative_support':annotations_ok,
        'primary_counts':{s:dict(counts[s]) for s in ('train','test')},'positive_annotations':{s:dict(mod[s]) for s in ('train','test')},
        'fresh_validation_probe_states':len(evidence),'fresh_new_subnet_outcomes':sum(r['new_subnet_observed'] for r in evidence),
        'fresh_teacher_discovery_with_matching_target_and_outcome':sum(r['teacher_primary']=='DISCOVER_SUBNET' and r['teacher_target_matches_probe'] and r['new_subnet_observed'] for r in evidence),
        'teacher_selected_discovery_branch_successes':sum(r['teacher_selected_scan_branch_outcome'] is True for r in evidence),
        'teacher_selected_discovery_branch_attempts':sum(r['teacher_selected_scan_branch_outcome'] is not None for r in evidence),
        'instance_overlap':0,'base_overlap':0,'private_thresholds':0,'teacher_context_truncations':0,
        'full_training_recommended':False,'limitation':'Pilot support is not statistical adequacy or an RL performance result',
        'manifest_sha256':digest(OUT/'dataset_manifest.json')}
    atomic_json(OUT/'independent_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
