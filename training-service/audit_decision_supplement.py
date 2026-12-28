#!/usr/bin/env python3
"""Independent v5 dataset integrity/readiness and support audit; no training."""
import json
import pickle
from pathlib import Path
import re
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_decision_v5_supplement'
sys.path=[p for p in sys.path if Path(p).resolve()!=Path(__file__).resolve().parent]
sys.path[:0]=[str(OUT/'source/NASimEmu-agents'),str(OUT/'source/src')]
import numpy as np
from llm_teacher import decision_contract as d
from llm_teacher.aligned_dataset import atomic_json,digest,graph_hash
from llm_teacher.collect_aligned_states import iter_paired,SCENARIOS
from llm_teacher.decision_supplement import verify,SOURCE
from llm_teacher.teacher_client import summary_hash
from nasimemu.env import NASimEmuEnv
from nasimemu.nasim.envs.host_vector import HostVector as H
from nasimemu.decision_context import GLOBAL_FEATURES,HOST_FEATURES


def main():
    cfg=verify();catalogs={}
    for scenario in SCENARIOS:
        env=NASimEmuEnv(str(ROOT/'scenarios'/scenario),seed=480000);width=env.reset().shape[1]
        catalogs[scenario]=env.action_list;env.close()
    m=json.loads((OUT/'dataset_manifest.json').read_text());model=json.loads((OUT/'teacher_model.json').read_text())
    for name,h in m['files'].items():assert digest(OUT/name)==h
    assert not re.search(r'truncated\s*=\s*[1-9]',(OUT/'qwen-server.log').read_text())
    instances={'train':set(),'test':set()};bases={'train':set(),'test':set()};seen=set();counts=Counter();n=0
    curated=[];excluded=[];curated_counts=Counter()
    for r,g in iter_paired(OUT):
        assert r['valid'] and d.validate(r['parsed_output'],r['state_summary'])[0]
        assert r['state_hash']==graph_hash(g) and r['input_hash']==summary_hash(r['state_summary'])
        assert json.loads(r['raw_output'])==r['parsed_output']
        assert r['model_digest']==model['digest'] and r['model']==cfg['model']
        assert r['state_hash'] not in seen;seen.add(r['state_hash'])
        x=g[0];s=r['state_summary'];assert x.shape[1]==1+width+d.WIDTH
        assert graph_hash((x[:,:1+width],*g[1:]))==r['base_state_hash']
        for h in s['hosts']:
            addr=tuple(map(int,h['addr'].split('.')));mask=(g[2]==addr).all(axis=1)&(x[:,0]==0);assert mask.sum()==1
            row=x[mask][0];hv=H(row[1:1+width]);assert hv.discovered
            assert row[1+H._detection_threshold_idx]==0 and 'ids_threshold' not in h
            assert float(hv.value)==h['observed_value']
            assert int(hv.access)=={'none':0,'user':1,'root':2}[h['access']]
            for key in ('os','services','processes'):assert sorted(k for k,v in getattr(hv,key).items() if v)==h[key]
            for key,kind in zip(d.FEATURES,('Exploit','PrivilegeEscalation')):
                assert bool(h[key])==d.ready(h,catalogs[r['collection']['scenario']],kind)
            values=[s['decision_context'][k] for k in GLOBAL_FEATURES]+[h[k] for k in HOST_FEATURES+d.base.EXTRA_FEATURES+d.FEATURES]
            assert np.allclose(row[-d.WIDTH:],values,atol=1e-7)
        sp=r['split'];instances[sp].add(r['instance_id']);bases[sp].add(r['base_state_hash'])
        counts[sp,r['parsed_output']['goal']]+=1;n+=1
        target=next(h for h in s['hosts'] if h['addr']==r['parsed_output']['target_host'])
        if r['parsed_output']['next_action_type']=='OSScan' and target['os']:
            excluded.append({'record':r,'curation_reason':'OS already observed; repeat OSScan has no new OS fact'})
        else:
            curated.append((r,g));curated_counts[sp,r['parsed_output']['goal']]+=1
    assert not instances['train']&instances['test'] and not bases['train']&bases['test']
    old_bases={json.loads(line)['base_state_hash'] for line in (SOURCE/'dataset.jsonl').open()}
    assert not (bases['train']|bases['test'])&old_bases
    assert n==m['valid'] and not (OUT/'READY').exists()
    dest=OUT/'curated';dest.mkdir(exist_ok=True)
    with (dest/'dataset.jsonl').open('w') as lf,(dest/'dataset_states.pkl').open('wb') as sf:
        for r,g in curated:
            lf.write(json.dumps(r,allow_nan=False)+'\n');pickle.dump(g,sf,protocol=5)
    with (dest/'excluded.jsonl').open('w') as f:
        for e in excluded:f.write(json.dumps(e)+'\n')
    atomic_json(dest/'dataset_manifest.json',{'status':'curated_pilot','observation_context_version':d.CONTEXT_VERSION,
        'context_width':d.WIDTH,'source_manifest_sha256':digest(OUT/'dataset_manifest.json'),
        'valid_states':len(curated),'excluded_non_novel_os_scans':len(excluded),'training_ready':False,
        'primary_counts':{s:{g:curated_counts[s,g] for g in d.GOAL_NAMES} for s in ('train','test')},
        'files':{name:digest(dest/name) for name in ('dataset.jsonl','dataset_states.pkl','excluded.jsonl')}})
    result={'integrity':'passed','verified_valid_states':n,'teacher_student_readiness_parity':True,
        'private_thresholds':0,'instance_overlap':0,'base_overlap':0,'overlap_with_previous_192_labeled_base_states':0,
        'teacher_context_truncations':0,'training_ready':False,'manifest_sha256':digest(OUT/'dataset_manifest.json'),
        'curated_states':len(curated),'excluded_non_novel_os_scans':len(excluded),
        'curated_manifest_sha256':digest(dest/'dataset_manifest.json'),
        'missing_primary_by_split':m['missing_primary_by_split'],
        'primary_classes_overall':sum(any(counts[s,g] for s in ('train','test')) for g in d.GOAL_NAMES),
        'primary_classes_train':sum(counts['train',g]>0 for g in d.GOAL_NAMES),
        'primary_classes_validation':sum(counts['test',g]>0 for g in d.GOAL_NAMES),
        'scaling_gate':'Eight-goal primary support is a separate requirement from structural integrity; no automatic scaling'}
    atomic_json(OUT/'independent_audit.json',result)
    with (OUT/'REPORT.md').open('a') as f:
        f.write('\nIndependent audit: passed all exported graphs, observed prerequisites, raw Qwen provenance, private-threshold exclusion and split/previous-label isolation.\n')
        f.write('\nMissing primary labels by split: '+json.dumps(m['missing_primary_by_split'])+'\n')
        f.write(f'\nQuality curation retained {len(curated)} records and excluded {len(excluded)} proposed OS scans whose OS was already observed. Raw outputs remain unchanged. See curated/dataset_manifest.json; neither export is training-ready.\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
