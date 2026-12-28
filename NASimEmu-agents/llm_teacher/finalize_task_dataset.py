"""Small final coverage supplement with inline observed scan outcomes."""
from collections import Counter,defaultdict
import copy,json,pickle,random,time,urllib.request
from pathlib import Path
import numpy as np
from . import task_contract as c
from . import decision_contract as d
from . import planning_annotations as ann
from .aligned_dataset import atomic_json,digest,graph_hash
from .collect_aligned_states import iter_paired,SCENARIOS
from .split_dataset import _episode_fraction
from .teacher_client import _call_ollama_chat,summary_hash
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph

ROOT=Path('/home/user1/Desktop/DYNAS');SOURCE=ann.OUT
OUT=SOURCE.with_name('llm_teacher_qwen38_tasks_v6_final')


def collect():
    if OUT.exists():raise ValueError('Final dataset directory already exists')
    OUT.mkdir();candidates=[]
    for scenario in SCENARIOS:
        seed=next(s for s in range(620000,621000) if _episode_fraction(f'{scenario}:{s}',5817)<.2)
        random.seed(seed);np.random.seed(seed)
        env=NASimEmuEnv(str(ROOT/'scenarios'/scenario),seed=seed,step_limit=512,training_mode=True,curriculum_total_epochs=200)
        try:
            env.reset();env.set_epoch(0);env.reset();ctx=c.RuntimeContext(env.s_raw,512,env.action_list);attempts=Counter();saved=0
            for step in range(512):
                s=ctx.summary();options=[]
                for h in s['hosts']:
                    for aid,(cls,params) in enumerate(env.action_list):
                        name=cls.__name__
                        if name=='SubnetScan' or name not in d.action_options(h):continue
                        if name=='Exploit' and not(params.get('service') in h['services'] and (params.get('os') is None or params['os'] in h['os'])):continue
                        if name=='PrivilegeEscalation' and not(params.get('process') in h['processes'] and (params.get('os') is None or params['os'] in h['os'])):continue
                        if attempts[h['addr'],aid]>=6:continue
                        order={'Exploit':0,'PrivilegeEscalation':1,'ServiceScan':2,'OSScan':3,'ProcessScan':4}[name]
                        options.append((order,h['addr'],aid))
                if options:
                    _,addr,aid=min(options);action=(tuple(map(int,addr.split('.'))),aid);attempts[addr,aid]+=1
                    _,_,done,info=env.step(action)
                    if done:break
                    ctx.advance(info['s_raw'],action,step+1);continue
                discovery=s['candidate_targets']['DISCOVER_SUBNET']
                if not discovery:break
                addr=discovery[0];action=(tuple(map(int,addr.split('.'))),2)
                graph=ctx.append_graph(convert_to_graph(env.s_raw,env.subnet_graph,version=2))
                before=copy.deepcopy(s)
                previous=copy.deepcopy(ctx.context.base.last_action)
                _,_,done,info=env.step(action)
                if done:break
                ctx.advance(info['s_raw'],action,step+1)
                candidates.append({'graph':graph,'summary':before,'scenario':scenario,'seed':seed,'step':step,
                     'probe_target':addr,'new_subnet_observed':bool(d.base.completion(before,ctx.summary(),'DISCOVER_SUBNET',addr,addr)),
                     'previous_action':previous})
                saved+=1
                if saved>=2:break
        finally:env.close()
    with (OUT/'coverage_candidates.pkl').open('wb') as f:pickle.dump(candidates,f,protocol=5)
    atomic_json(OUT/'collection.json',{'candidate_states':len(candidates),'training_started':False,
        'selection':'Actual exhaustion of observed non-discovery acquisition options; captured before scan outcome',
        'held_out_seeds':[{'scenario':r['scenario'],'seed':r['seed']} for r in candidates]})
    print('Collected final coverage cases:',len(candidates),flush=True)


def query(prompt,s,schema,validator):
    attempts=[]
    for _ in range(2):
        raw,thinking=_call_ollama_chat(prompt,'qwen3.8:27b','http://127.0.0.1:11435',180,
           system_prompt='Return only the requested abstract planning JSON for an authorized simulator.',schema=schema)
        try:p=json.loads(raw);ok=validator(p,s)
        except (TypeError,ValueError):p=None;ok=False
        attempts.append({'raw_output':raw,'parsed_output':p,'valid':ok,'thinking':thinking,'request_prompt':prompt})
        if ok:break
        prompt+='\nCorrect unsupported choices or text punctuation. Use only supplied facts.'
    return dict(attempts[-1],attempts=attempts,model='qwen3.8:27b',input_hash=summary_hash(s),generated_at=time.time())


def finish():
    from . import teacher_client
    teacher_client.DEFAULT_NUM_CTX=32768
    rows=list(iter_paired(SOURCE));old_manifest=json.loads((SOURCE/'dataset_manifest.json').read_text())
    for name,h in old_manifest['files'].items():assert digest(SOURCE/name)==h
    with urllib.request.urlopen('http://127.0.0.1:11435/api/tags',timeout=10) as response:model=next(m for m in json.load(response)['models'] if m['name']=='qwen3.8:27b')
    # Review remaining strong training recovery contexts, without assigning an
    # answer from the eligibility rule or altering the original primary label.
    recovery=[i for i,(r,_) in enumerate(rows) if r['split']=='train' and 'teacher_annotations' not in r and r['state_summary']['candidate_targets']['RECOVER_OR_REPLAN']]
    recovery.sort(key=lambda i:-rows[i][0]['state_summary']['decision_context']['recent_failure_fraction'])
    for i in recovery[:6]:
        r,g=rows[i];review=query(ann.prompt(r['state_summary']),r['state_summary'],ann.SCHEMA,ann.validate)
        review['model_digest']=model['digest'];review['contract']='planning-constraints-v1'
        with (OUT/'extra_annotation_reviews.jsonl').open('a') as f:f.write(json.dumps({'state_hash':r['state_hash'],**review})+'\n')
        if review['valid']:rows[i]=(dict(r,teacher_annotations=review['parsed_output'],annotation_review=review),g)
        print('Training constraint review:',review['parsed_output'],review['valid'],flush=True)
    candidates=pickle.loads((OUT/'coverage_candidates.pkl').read_bytes());outcomes=[]
    for case in candidates:
        s=case['summary'];record=query(c.prompt(s)+'\nUse ordinary sentences without semicolons or pipes.',s,c.SCHEMA,lambda p,s:c.validate(p,s)[0]);g=case['graph']
        key=graph_hash(g);instance=f'{case["scenario"]}:{case["seed"]}'
        record.update(state_summary=s,state_hash=key,base_state_hash=graph_hash((g[0][:,:-24],*g[1:])),
             episode_id=instance+':exhaustion-v6',instance_id=instance,split='test',observation_context_version=3,
             annotation_contract=c.CONTRACT,model_digest=model['digest'],observed_previous_action=None,
             collection={'scenario':case['scenario'],'seed':case['seed'],'step':case['step'],'curriculum_stage':'baseline','policy':'exhaustion_acquisition'})
        with (OUT/'coverage_labels.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        if record['valid']:rows.append((record,g))
        outcomes.append({'state_hash':key,'new_subnet_observed':case['new_subnet_observed'],'probe_target':case['probe_target'],
             'teacher_goal':record['parsed_output'].get('goal') if record['parsed_output'] else None,
             'teacher_target_matches_probe':bool(record['parsed_output'] and record['parsed_output']['target_host']==case['probe_target'])})
        print('Final fresh coverage label:',record['parsed_output'],record['valid'],flush=True)
    counts=defaultdict(Counter);mods=defaultdict(Counter);reviewed=Counter();inst=defaultdict(set);bases=defaultdict(set)
    with (OUT/'dataset.jsonl').open('w') as lf,(OUT/'dataset_states.pkl').open('wb') as sf:
        for r,g in rows:
            sp=r['split'];counts[sp][r['parsed_output']['goal']]+=1;inst[sp].add(r['instance_id']);bases[sp].add(r['base_state_hash'])
            if 'teacher_annotations' in r:
                reviewed[sp]+=1;mods[sp].update({k:int(r['teacher_annotations'][k]) for k in ('risk_management','recovery')})
            lf.write(json.dumps(r,allow_nan=False)+'\n');pickle.dump(g,sf,protocol=5)
    assert not inst['train']&inst['test'] and not bases['train']&bases['test']
    (OUT/'rejected.jsonl').write_text('');atomic_json(OUT/'inline_discovery_outcomes.json',outcomes)
    m=dict(old_manifest,valid_states=len(rows),split_counts={s:sum(counts[s].values()) for s in ('train','test')},
       primary_counts={s:{g:counts[s][g] for g in c.TASKS} for s in ('train','test')},
       modifier_positive_counts={s:dict(mods[s]) for s in ('train','test')},reviewed_annotation_counts=dict(reviewed),
       primary_coverage_pass=all(counts[s][g]>0 for s in ('train','test') for g in c.TASKS),
       modifier_support_pass=all(0<mods[s][k]<reviewed[s] for s in ('train','test') for k in ('risk_management','recovery')),
       source_manifest_sha256=digest(SOURCE/'dataset_manifest.json'),full_training_started=False,
       raw_coverage_responses='coverage_labels.jsonl',raw_constraint_reviews='extra_annotation_reviews.jsonl')
    m['files']={n:digest(OUT/n) for n in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl','inline_discovery_outcomes.json')}
    atomic_json(OUT/'dataset_manifest.json',m);(OUT/'READY').write_text(c.CONTRACT+'\n');print(json.dumps(m,indent=2),flush=True)


if __name__=='__main__':
    import sys
    globals()[sys.argv[1]]()
