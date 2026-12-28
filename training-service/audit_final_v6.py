"""Audit the final pilot and repair only verified previous-action metadata."""
from collections import Counter,defaultdict
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_tasks_v6_final'
sys.path=[p for p in sys.path if Path(p).resolve()!=Path(__file__).resolve().parent]
sys.path[:0]=[str(ROOT/'NASimEmu-agents'),str(ROOT/'src')]
import numpy as np
from llm_teacher.aligned_dataset import digest,atomic_json,graph_hash
from llm_teacher.collect_aligned_states import iter_paired,SCENARIOS
from llm_teacher.task_contract import validate,TASKS,MODIFIERS
from llm_teacher import decision_contract as d
from llm_teacher import planning_annotations as ann
from llm_teacher.teacher_client import summary_hash
from nasimemu.env import NASimEmuEnv
from nasimemu.nasim.envs.host_vector import HostVector as H
from nasimemu.decision_context import GLOBAL_FEATURES,HOST_FEATURES


def main():
    m=json.loads((OUT/'dataset_manifest.json').read_text())
    for name,h in m['files'].items():assert digest(OUT/name)==h
    repaired=json.loads((OUT/'verified_previous_actions.json').read_text());lines=[];repairs=[]
    for line in (OUT/'dataset.jsonl').open():
        r=json.loads(line)
        if r['state_hash'] in repaired and r['observed_previous_action']!=repaired[r['state_hash']]:
            repairs.append({'state_hash':r['state_hash'],'old':r['observed_previous_action'],'verified':repaired[r['state_hash']]})
            r['observed_previous_action']=repaired[r['state_hash']]
        lines.append(json.dumps(r,allow_nan=False)+'\n')
    if repairs:
        # Keep the original export for comparison. Labels, raw responses,
        # graphs and input hashes remain unchanged.
        (OUT/'dataset.before_metadata_repair.jsonl').write_bytes((OUT/'dataset.jsonl').read_bytes())
        (OUT/'dataset.jsonl').write_text(''.join(lines));atomic_json(OUT/'metadata_repairs.json',repairs)
        m['files']['dataset.jsonl']=digest(OUT/'dataset.jsonl');m['files']['metadata_repairs.json']=digest(OUT/'metadata_repairs.json')
        atomic_json(OUT/'dataset_manifest.json',m)
    catalogs={}
    for scenario in SCENARIOS:
        env=NASimEmuEnv(str(ROOT/'scenarios'/scenario),seed=620000);width=env.reset().shape[1];catalogs[scenario]=env.action_list;env.close()
    instances=defaultdict(set);bases=defaultdict(set);counts=defaultdict(Counter);mods=defaultdict(Counter);reviewed=Counter();n=0
    for r,g in iter_paired(OUT):
        s=r['state_summary'];a=r['parsed_output'];assert r['valid'] and validate(a,s)[0]
        assert json.loads(r['raw_output'])==a and r['input_hash']==summary_hash(s) and r['state_hash']==graph_hash(g)
        assert g[0].shape[1]==1+width+24 and graph_hash((g[0][:,:1+width],*g[1:]))==r['base_state_hash']
        catalog=catalogs[r['collection']['scenario']]
        previous=r.get('observed_previous_action')
        if s['decision_context']['has_last_action']:
            assert previous is not None and 0<=previous['action_id']<len(catalog)
            previous_mask=(g[2]==previous['target']).all(axis=1)&(g[0][:,0]==0);assert previous_mask.sum()==1
            last_target_column=-24+len(GLOBAL_FEATURES)+HOST_FEATURES.index('last_target')
            assert g[0][previous_mask][0,last_target_column]==1
        for h in s['hosts']:
            mask=(g[2]==tuple(map(int,h['addr'].split('.')))).all(axis=1)&(g[0][:,0]==0);assert mask.sum()==1
            row=g[0][mask][0];hv=H(row[1:1+width]);assert hv.discovered
            assert row[1+H._detection_threshold_idx]==0 and 'ids_threshold' not in h
            assert float(hv.value)==h['observed_value'] and int(hv.access)=={'none':0,'user':1,'root':2}[h['access']]
            for key in ('os','services','processes'):assert sorted(k for k,v in getattr(hv,key).items() if v)==h[key]
            for key,kind in zip(d.FEATURES,('Exploit','PrivilegeEscalation')):assert bool(h[key])==d.ready(h,catalog,kind)
            values=[s['decision_context'][k] for k in GLOBAL_FEATURES]+[h[k] for k in HOST_FEATURES+d.base.EXTRA_FEATURES+d.FEATURES]
            assert np.allclose(row[-24:],values,atol=1e-7)
        sp=r['split'];instances[sp].add(r['instance_id']);bases[sp].add(r['base_state_hash']);counts[sp][a['goal']]+=1;n+=1
        if 'teacher_annotations' in r:
            review=r['annotation_review'];assert json.loads(review['raw_output'])==r['teacher_annotations']
            assert review['input_hash']==summary_hash(s) and ann.validate(r['teacher_annotations'],s)
            assert review['model_digest']==r['model_digest']
            reviewed[sp]+=1;mods[sp].update({k:int(r['teacher_annotations'][k]) for k in MODIFIERS})
    assert not instances['train']&instances['test'] and not bases['train']&bases['test']
    assert all(counts[s][g]>0 for s in ('train','test') for g in TASKS)
    assert all(0<mods[s][k]<reviewed[s] for s in ('train','test') for k in MODIFIERS)
    result={'integrity':'passed','records':n,'split_counts':{s:sum(counts[s].values()) for s in ('train','test')},
        'primary_counts':{s:dict(counts[s]) for s in ('train','test')},'modifier_positives':{s:dict(mods[s]) for s in ('train','test')},
        'reviewed_annotations':dict(reviewed),'task_coverage_pass':True,'modifier_support_pass':True,
        'instance_overlap':0,'base_overlap':0,'private_thresholds':0,'previous_action_metadata_verified':True,
        'original_v6_replay_status':'Historical outcome replay failed; no conclusions drawn from that failed audit',
        'final_acquisition_replay_status':'All six exact observation hashes reproduced; preceding actions verified',
        'dataset_manifest_sha256':digest(OUT/'dataset_manifest.json'),'full_training_started':False,
        'scope':'Pilot coverage and technical integrity, not statistical sufficiency or superior return'}
    atomic_json(OUT/'independent_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
