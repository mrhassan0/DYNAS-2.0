#!/usr/bin/env python3
"""Train-only coverage audit and a bounded, authentic-Qwen supplement.

Keeps the completed dataset immutable. Selection uses observable decision
opportunities, never requested goal labels or environmental test outcomes.
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
# This directory contains the legacy queue.py launcher. Do not let it shadow
# Python's stdlib queue module when torch imports its multiprocessing helpers.
sys.path = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parent]
FROZEN = ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_aligned_v2/source'
sys.path[:0] = [str(FROZEN/'NASimEmu-agents'), str(FROZEN/'src')]

from llm_teacher.aligned_dataset import Ledger, atomic_json, digest
from llm_teacher.goal_ontology import GOAL_NAMES

SOURCE = ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_aligned_v2'
OUTPUT = ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_aligned_v3_reviewed'
AUDIT = ROOT/'training-service/dataset-jobs/aligned-v3-review'


def select_round_robin(candidates, limit, used):
    cells = defaultdict(list)
    for score, row in candidates:
        cells[(row['scenario'], row['stage'], row['policy'])].append((score,row))
    queues = [deque(sorted(cells[k],key=lambda x:(x[0],x[1]['key']))) for k in sorted(cells)]
    result=[]; episodes=Counter()
    while queues and len(result)<limit:
        for q in list(queues):
            while q:
                score,row=q.popleft()
                if row['key'] not in used and episodes[row['episode']]<2:
                    result.append(row['key']);used.add(row['key']);episodes[row['episode']]+=1
                    break
            if not q:queues.remove(q)
            if len(result)>=limit:break
    return result


def prepare():
    AUDIT.mkdir(parents=True,exist_ok=True)
    if (AUDIT/'plan.json').exists():
        return json.loads((AUDIT/'plan.json').read_text())
    original=json.loads((SOURCE/'dataset_manifest.json').read_text())
    for name,h in original['files'].items():
        if digest(SOURCE/name)!=h:raise ValueError(f'Original export changed: {name}')
    db=sqlite3.connect('file:'+str(SOURCE/'journal.sqlite3')+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    counts=Counter(); conditions=defaultdict(Counter); opportunities=Counter()
    explore=[]; pressure=[]; accepted=[]
    for row in db.execute("SELECT key,summary,label,scenario,stage,policy,episode FROM candidates WHERE split='train'"):
        s=json.loads(row['summary']);hosts=s['hosts'];ctx=s['decision_context']
        root=sum(h['access']=='root' for h in hosts)
        users=sum(h['access']=='user' for h in hosts)
        frontier=sum(h['reachable'] and h['access']=='none' for h in hosts)
        ratios=[h['ids_level']/h['ids_threshold'] for h in hosts if (h.get('ids_threshold') or 0)>0]
        opportunities['training_candidates']+=1
        opportunities['detection_pressure']+=bool(ratios and max(ratios)>=.8)
        opportunities['root_foothold_and_frontier']+=bool(root and frontier)
        if row['label']:
            r=json.loads(row['label'])
            if r['valid']:
                g=r['parsed_output']['goal'];counts[g]+=1;conditions[r['decision_bucket']][g]+=1
                accepted.append((row['key'],g,r['decision_bucket']))
        elif ctx['history_available'] and ctx['remaining_fraction']>.1:
            if root and frontier:
                explore.append(((users>0,len(s['subnets']),-root,frontier),row))
            if ratios and max(ratios)>=.8:
                pressure.append(((-max(ratios),users>0,-len(hosts)),row))
    used=set(); exploration=select_round_robin(explore,48,used)
    detection=select_round_robin(pressure,48,used)
    groups={'exploration_frontier':exploration,'detection_decisions':detection}
    # A reproducible audit sample is retained for inspection; no labels changed.
    sampled=sorted(accepted,key=lambda x:hashlib.sha256(x[0].encode()).digest())[:96]
    present=sum(v>0 for v in counts.values());total=sum(counts.values())
    weights={g:(total/(present*counts[g]) if counts[g] else 0.) for g in GOAL_NAMES}
    report={'source_dataset':str(SOURCE),'training_only':True,'training_counts':dict(counts),
        'conditions':{k:dict(v) for k,v in conditions.items()},'opportunities':dict(opportunities),
        'default_inverse_frequency_weights':weights,
        'sample_keys':[k for k,_,_ in sampled],
        'findings':[
            'Detection-pressure states already exist; absent REDUCE labels do not prove missing pressure coverage.',
            'CAPTURE success is any root increase and sensitive identity is hidden from the teacher; it overlaps escalation/access.',
            'DISCOVER counts discovered hosts and PIVOT reachable hosts; exploration overlaps enumeration/access decisions.',
            'A hard single-goal teacher can express detection-aware choices through ordinary access/escalation labels.',
            'Missing goals remain a documented coverage limitation, not a reason to fabricate equal label counts.',
            'Inverse-frequency weighting strongly amplifies ten PIVOT training labels; the fixed new protocol disables that weighting.',
        ]}
    atomic_json(AUDIT/'audit.json',report)
    plan={'source_dataset':str(SOURCE),'source_files':original['files'], 'output':str(OUTPUT),
          'groups':groups,'keys':exploration+detection,'maximum_new_queries':96,
          'selection':'Unused training states only; round robin scenario/stage/policy, at most two per episode per group',
          'goal_quotas':False,'relabel_existing':False,'created_at':time.time()}
    atomic_json(AUDIT/'plan.json',plan)
    ledger=Ledger(AUDIT/'supplement.sqlite3')
    for group,keys in groups.items():
        for key in keys:
            row=db.execute('SELECT * FROM candidates WHERE key=?',(key,)).fetchone()
            assert row['split']=='train' and row['label'] is None
            data=list(row);provenance=json.loads(row['provenance'])
            provenance['supplement_selection']=group
            data[10]=json.dumps(provenance)
            with ledger.db:ledger.db.execute('INSERT OR IGNORE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',data)
    ledger.db.close();db.close()
    print('Prepared train-only supplement:',{k:len(v) for k,v in groups.items()},flush=True)
    return plan


def publish(plan,ledger):
    if OUTPUT.exists():
        if (OUTPUT/'READY').exists():return
        raise ValueError('Partial output already exists; inspect before publishing')
    for name,h in plan['source_files'].items():
        if digest(SOURCE/name)!=h:raise ValueError(f'Original source changed: {name}')
    OUTPUT.mkdir()
    for name in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl'):
        shutil.copyfile(SOURCE/name,OUTPUT/(name+'.tmp'))
    extra=Counter();rejected=0;extra_cells=Counter();extra_buckets=Counter()
    with (OUTPUT/'dataset.jsonl.tmp').open('a') as labels,(OUTPUT/'dataset_states.pkl.tmp').open('ab') as states,(OUTPUT/'rejected.jsonl.tmp').open('a') as rejects:
        for row in ledger.db.execute('SELECT * FROM candidates ORDER BY key'):
            r=json.loads(row['label'])
            if not r['valid']:
                rejects.write(json.dumps(r,allow_nan=False)+'\n');rejected+=1;continue
            assert r['split']=='train'
            labels.write(json.dumps(r,allow_nan=False)+'\n')
            pickle.dump(pickle.loads(zlib.decompress(row['state'])),states,protocol=5)
            extra[r['parsed_output']['goal']]+=1
            extra_cells[(row['scenario'],row['stage'],row['policy'])]+=1
            extra_buckets[row['bucket']]+=1
    for name in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl'):
        (OUTPUT/(name+'.tmp')).replace(OUTPUT/name)
    manifest=json.loads((SOURCE/'dataset_manifest.json').read_text())
    manifest.update(protocol='qwen38-aligned-context-v3-reviewed',created_at=time.time(),
                    source_dataset=str(SOURCE),source_files=plan['source_files'],
                    supplement_plan_sha256=digest(AUDIT/'plan.json'),audit_sha256=digest(AUDIT/'audit.json'),
                    supplement={'attempts':len(plan['keys']),'valid':sum(extra.values()),'rejected':rejected,'goal_counts':dict(extra)},
                    limitation='Missing teacher goal classes are documented; no full eight-goal supervision claim.')
    manifest['split_counts']['train']+=sum(extra.values())
    for g,n in extra.items():manifest['goal_counts']['train'][g]+=n
    cells={(r['scenario'],r['stage'],r['policy']):r['count'] for r in manifest['coverage']}
    for cell,n in extra_cells.items():cells[cell]=cells.get(cell,0)+n
    manifest['coverage']=[{'scenario':k[0],'stage':k[1],'policy':k[2],'count':v} for k,v in sorted(cells.items())]
    for bucket,n in extra_buckets.items():manifest['decision_buckets'][bucket]=manifest['decision_buckets'].get(bucket,0)+n
    manifest['files']={n:digest(OUTPUT/n) for n in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl')}
    # Validate actual files before publishing READY.
    import importlib.util
    spec=importlib.util.spec_from_file_location('td_suite_audit',ROOT/'training-service/td_suite.py')
    suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
    counts=suite.audit_labels(OUTPUT);suite.audit_states(OUTPUT,sum(sum(v.values()) for v in counts.values()))
    assert {s:sum(v.values()) for s,v in counts.items()}==manifest['split_counts']
    # Frozen validation rows retain identical bytes and ordering as the original.
    def validation(path):
        return [line for line in path.open() if json.loads(line)['split']=='test']
    assert validation(OUTPUT/'dataset.jsonl')==validation(SOURCE/'dataset.jsonl')
    atomic_json(OUTPUT/'dataset_manifest.json',manifest)
    (OUTPUT/'READY').write_text(manifest['protocol']+'\n')
    atomic_json(AUDIT/'state.json',{'status':'complete','output':str(OUTPUT),'supplement':manifest['supplement']})
    print('Published reviewed dataset:',OUTPUT,manifest['supplement'],flush=True)


def run():
    plan=prepare();ledger=Ledger(AUDIT/'supplement.sqlite3')
    from llm_teacher import teacher_client
    teacher_client.DEFAULT_NUM_CTX=32768
    try:
        for i,key in enumerate(plan['keys']):
            if (AUDIT/'STOP').exists():raise InterruptedError('Review STOP requested')
            if ledger.db.execute('SELECT label FROM candidates WHERE key=?',(key,)).fetchone()[0] is None:
                ledger.label(key,'qwen3.8:27b','http://127.0.0.1:11435')
            atomic_json(AUDIT/'state.json',{'status':'labeling','completed':i+1,'target':len(plan['keys']),**ledger.counts()})
            if (i+1)%10==0:print('Review progress',i+1,'/',len(plan['keys']),ledger.counts(),flush=True)
        publish(plan,ledger)
    except BaseException as e:
        atomic_json(AUDIT/'state.json',{'status':'failed','error':str(e),**ledger.counts()});raise
    finally:ledger.db.close()


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='prepare':prepare()
    else:run()
