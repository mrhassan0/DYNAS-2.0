"""Prepare/label/audit a bounded v5 dataset supplement; never starts training."""
import argparse
from collections import Counter,defaultdict,deque
import copy
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
import time
import urllib.request
import zlib

import numpy as np
from . import decision_contract as d
from . import coverage_contract as base
from .aligned_dataset import atomic_json,digest,graph_hash,check_graph
from .coverage_pilot import db_open
from .teacher_client import _call_ollama_chat,summary_hash
from nasimemu.env import NASimEmuEnv

ROOT=Path('/home/user1/Desktop/DYNAS')
SOURCE=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_coverage_v4_pilot'
OUT=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_decision_v5_supplement'
LIMIT=96


def fair_opportunities(buckets):
    families=defaultdict(deque)
    for (goal,*_),items in sorted(buckets.items()):
        families[goal].append(deque(sorted(items)))
    while families:
        for goal,queues in list(families.items()):
            q=queues.popleft();item=q.popleft()
            if q:queues.append(q)
            if not queues:del families[goal]
            yield item


def prepare():
    if OUT.exists():raise ValueError('Output exists; use label/audit without replacing it')
    original=json.loads((SOURCE/'dataset_manifest.json').read_text())
    for name,h in original['files'].items():assert digest(SOURCE/name)==h
    ro=sqlite3.connect('file:'+str(SOURCE/'pilot.sqlite3')+'?mode=ro',uri=True);ro.row_factory=sqlite3.Row
    catalogs={}
    for name in ('corp_100hosts_dynamic.v2.yaml','corp_100hosts_dynamic_varA.v2.yaml','corp_100hosts_dynamic_varB.v2.yaml'):
        env=NASimEmuEnv(str(ROOT/'scenarios'/name),seed=480000);env.reset()
        catalogs[name]=list(env.action_list);env.close()
    used_bases={r[0] for r in ro.execute('SELECT base_hash FROM candidates WHERE selected=1')}
    OUT.mkdir(parents=True);db=db_open(OUT);buckets=defaultdict(list);opportunities=Counter()
    for row in ro.execute('SELECT * FROM candidates WHERE selected=0 ORDER BY key'):
        if row['base_hash'] in used_bases:continue
        s=json.loads(row['summary']);prov=json.loads(row['provenance']);catalog=catalogs[prov['collection']['scenario']]
        graph=pickle.loads(zlib.decompress(row['graph']));extra=np.zeros((len(graph[0]),len(d.FEATURES)),dtype=np.float32)
        for h in s['hosts']:
            h['known_exploit_ready']=float(d.ready(h,catalog,'Exploit'))
            h['known_privesc_ready']=float(d.ready(h,catalog,'PrivilegeEscalation'))
            addr=tuple(map(int,h['addr'].split('.')));mask=(graph[2]==addr).all(axis=1)&(graph[0][:,0]==0)
            assert mask.sum()==1;extra[mask]=[h[k] for k in d.FEATURES]
        s['ontology_version']=d.CONTRACT;s['candidate_targets']=d.targets(s)
        graph=(np.concatenate([graph[0],extra],axis=1),*graph[1:]);key=graph_hash(graph)
        ready_n=sum(h['known_exploit_ready']+h['known_privesc_ready'] for h in s['hosts'])
        for g,targets in s['candidate_targets'].items():
            if not targets:continue
            opportunities[g]+=1
            score=ready_n
            if g=='RECOVER_OR_REPLAN':score=-s['decision_context']['no_progress_fraction']
            if g=='REDUCE_DETECTION':score=-max(base.exposure(h) for h in s['hosts'])
            buckets[g,row['split'],row['cell']].append((score,key))
        with db:
            db.execute('INSERT OR IGNORE INTO candidates (key,base_hash,instance,episode,split,cell,summary,graph,future,provenance) VALUES (?,?,?,?,?,?,?,?,?,?)',
              (key,row['base_hash'],row['instance'],row['episode'],row['split'],row['cell'],json.dumps(s),zlib.compress(pickle.dumps(graph,protocol=5)),row['future'],row['provenance']))
    selected=set();episodes=Counter();instances=Counter()
    for _,key in fair_opportunities(buckets):
        r=db.execute('SELECT episode,instance FROM candidates WHERE key=?',(key,)).fetchone()
        if key not in selected and episodes[r['episode']]<3 and instances[r['instance']]<8:
            selected.add(key);episodes[r['episode']]+=1;instances[r['instance']]+=1
        if len(selected)>=LIMIT:break
    assert selected
    with db:db.executemany('UPDATE candidates SET selected=1 WHERE key=?',[(k,) for k in sorted(selected)])
    for tree in ('NASimEmu-agents','src'):
        for p in (ROOT/tree).rglob('*.py'):
            if any(t in ('wandb','training_data','__pycache__','tests') for t in p.relative_to(ROOT/tree).parts):continue
            dst=OUT/'source'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    for name in catalogs:
        dst=OUT/'source/scenarios'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/'scenarios'/name,dst)
    cfg={'contract':d.CONTRACT,'maximum_states':LIMIT,'selected':len(selected),'maximum_attempts':2,
      'model':'qwen3.8:27b','host':'http://127.0.0.1:11435','source_manifest_sha256':digest(SOURCE/'dataset_manifest.json'),
      'source_files':{str(p.relative_to(OUT)):digest(p) for p in (OUT/'source').rglob('*') if p.is_file()},
      'opportunities':dict(opportunities),'selection':'Unused observed states, favor fewer ready competing access actions or strong observed stall/exposure; no teacher answer quotas',
      'new_simulator_rollouts':False,'training_started':False,'full_collection_started':False,
      'split':'Inherited canonical instance split across policies; no mixing v4/v5 labels',
      'unique_episodes':len(episodes),'unique_instances':len(instances)}
    atomic_json(OUT/'job_manifest.json',cfg);atomic_json(OUT/'state.json',{'status':'prepared','target':len(selected)})
    print(json.dumps(cfg|{'source_files':'frozen hashes recorded'},indent=2));db.close();ro.close()


def verify():
    cfg=json.loads((OUT/'job_manifest.json').read_text())
    for p,h in cfg['source_files'].items():assert digest(OUT/p)==h
    assert digest(SOURCE/'dataset_manifest.json')==cfg['source_manifest_sha256']
    return cfg


def label():
    cfg=verify();db=db_open(OUT)
    from . import teacher_client
    teacher_client.DEFAULT_NUM_CTX=32768
    with urllib.request.urlopen(cfg['host']+'/api/tags',timeout=10) as resp:tags=json.load(resp)
    model=next(m for m in tags['models'] if m['name']==cfg['model']);atomic_json(OUT/'teacher_model.json',model)
    rows=list(db.execute('SELECT * FROM candidates WHERE selected=1 ORDER BY key'))
    try:
        for row in rows:
            if (OUT/'STOP').exists():raise InterruptedError('Supplement STOP requested')
            if row['label']:continue
            s=json.loads(row['summary']);attempts=[]
            for _ in range(cfg['maximum_attempts']):
                p=d.prompt(s)
                if attempts:p+='\nPrevious response rejected: '+str(attempts[-1]['reject_reason'])+'. Correct the structural error using the same facts.'
                t=time.time();raw,thinking=_call_ollama_chat(p,cfg['model'],cfg['host'],180,system_prompt=base.SYSTEM,schema=d.SCHEMA)
                try:parsed=json.loads(raw);valid,reason=d.validate(parsed,s)
                except (TypeError,ValueError):parsed=None;valid=False;reason='invalid_json_or_fields'
                attempts.append({'request_prompt':p,'raw_output':raw,'thinking':thinking,'parsed_output':parsed,'valid':valid,'reject_reason':reason,'latency_s':time.time()-t})
                if valid:break
            r={**attempts[-1],'attempts':attempts,'state_summary':s,'input_hash':summary_hash(s),'state_hash':row['key'],
               'base_state_hash':row['base_hash'],'episode_id':row['episode'],'instance_id':row['instance'],'split':row['split'],
               'model':cfg['model'],'model_digest':model['digest'],'generated_at':time.time(),'prompt_version':d.CONTRACT,
               'observation_context_version':d.CONTEXT_VERSION,**json.loads(row['provenance'])}
            with db:db.execute('UPDATE candidates SET label=? WHERE key=?',(json.dumps(r,allow_nan=False),row['key']))
            n=db.execute('SELECT count(*) FROM candidates WHERE selected=1 AND label IS NOT NULL').fetchone()[0]
            atomic_json(OUT/'state.json',{'status':'labeling','completed':n,'target':len(rows)})
            print(n,'/',len(rows),parsed.get('goal') if parsed else None,valid,flush=True)
        audit(db)
    except BaseException as e:
        atomic_json(OUT/'state.json',{'status':'failed','error':str(e)});raise
    finally:db.close()


def audit(db=None):
    cfg=verify();owned=db is None
    if owned:db=db_open(OUT)
    rows=list(db.execute('SELECT * FROM candidates WHERE selected=1 ORDER BY key'))
    assert all(r['label'] for r in rows)
    counts=defaultdict(Counter);feasible=defaultdict(Counter);reject=Counter();instances=defaultdict(set);bases=defaultdict(set)
    witnesses=Counter();denoms=Counter();valid_n=0
    with (OUT/'dataset.jsonl').open('w') as lf,(OUT/'dataset_states.pkl').open('wb') as sf,(OUT/'rejected.jsonl').open('w') as rf:
        for row in rows:
            r=json.loads(row['label']);s=r['state_summary'];g=pickle.loads(zlib.decompress(row['graph']));check_graph(g)
            assert graph_hash(g)==r['state_hash'] and summary_hash(s)==r['input_hash']
            assert json.loads(r['raw_output'])==r['parsed_output']
            if not r['valid']:reject[r['reject_reason']]+=1;rf.write(json.dumps(r)+'\n');continue
            assert d.validate(r['parsed_output'],s)[0]
            for h in s['hosts']:
                addr=tuple(map(int,h['addr'].split('.')));mask=(g[2]==addr).all(axis=1)&(g[0][:,0]==0)
                assert mask.sum()==1 and np.array_equal(g[0][mask][0,-2:],[h[k] for k in d.FEATURES])
                assert 'ids_threshold' not in h
            a=r['parsed_output'];split=row['split'];counts[split][a['goal']]+=1;feasible[split].update(a['feasible_goals'])
            instances[split].add(row['instance']);bases[split].add(row['base_hash']);valid_n+=1
            # Old behavioral futures are used only for outcome assessment, not
            # input construction, sample ranking, teacher prompts or labels.
            future=json.loads(row['future']);target=a['target_host'];denoms[a['goal']]+=1
            changed=not next(h for h in s['hosts'] if h['addr']==target)['last_target']
            witnesses[a['goal']]+=any(t['target']==target and t['action_name']==a['next_action_type'] and
                base.completion(s,t['summary'],a['goal'],target,target,changed)
                for t in future[:a['horizon']])
            lf.write(json.dumps(r,allow_nan=False)+'\n');pickle.dump(g,sf,protocol=5)
    assert not instances['train']&instances['test'] and not bases['train']&bases['test']
    summary={'contract':d.CONTRACT,'status':'supplement_complete','attempted':len(rows),'valid':valid_n,'rejections':dict(reject),
        'observation_context_version':d.CONTEXT_VERSION,'context_width':d.WIDTH,'extra_features':list(d.FEATURES),
        'primary_counts':{s:dict(counts[s]) for s in ('train','test')},'feasible_counts':{s:dict(feasible[s]) for s in ('train','test')},
        'missing_primary_by_split':{s:[g for g in d.GOAL_NAMES if not counts[s][g]] for s in ('train','test')},
        'behavioral_selected_action_outcomes':{g:{'witnesses':witnesses[g],'primary_states':denoms[g]} for g in d.GOAL_NAMES},
        'training_ready':False,'training_started':False,'goal_quotas':False,'instance_overlap':0,'base_overlap':0,
        'limitations':['No teacher-conditioned rollouts; subsequent collector behavior is not a success-rate estimate',
                       'v4 and v5 primary labels use different decision units and must not be silently merged',
                       'No inference of superior RL return from dataset coverage'],
        'files':{n:digest(OUT/n) for n in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl')}}
    atomic_json(OUT/'dataset_manifest.json',summary);(OUT/'SUPPLEMENT_COMPLETE').write_text(d.CONTRACT+'\n')
    atomic_json(OUT/'state.json',{'status':'supplement_complete','completed':len(rows),'target':len(rows),'valid':valid_n})
    lines=['# Next-decision Qwen supplement','',f'Accepted {valid_n}/{len(rows)} authentic Qwen decisions. Training remains stopped.','',
       '| Goal | Primary train | Primary validation | Feasible train | Feasible validation | Subsequent selected-action outcome |',
       '|---|---:|---:|---:|---:|---:|']
    for g in d.GOAL_NAMES:lines.append(f'| {g} | {counts["train"][g]} | {counts["test"][g]} | {feasible["train"][g]} | {feasible["test"][g]} | {witnesses[g]}/{denoms[g]} |')
    lines+=['','Readiness cues are common student/teacher features. Instance and base-state overlaps across splits: zero.',
        'Outcomes are observations from the original collector trajectory, not teacher-conditioned execution. Zero witnesses do not prove an action is impossible.',
        'Primary labels describe the next decision. Do not combine unchanged v4 primary labels with this version.',
        'Missing labels remain missing. No full collection or training was started.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2),flush=True)
    if owned:db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','label','audit']);a=p.parse_args()
    globals()[a.command]()
