"""Bounded v6 dataset build: explicit Qwen modifiers and fresh validation seeds."""
from collections import Counter,defaultdict
import argparse,json,pickle,random,shutil,time,urllib.request,zlib
from pathlib import Path
import numpy as np
from . import task_contract as c
from . import decision_contract as d
from .aligned_dataset import atomic_json,digest,graph_hash
from .coverage_pilot import db_open,guided_action
from .collect_aligned_states import SCENARIOS,STAGES,iter_paired
from .split_dataset import _episode_fraction
from .teacher_client import _call_ollama_chat,summary_hash
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph

ROOT=Path('/home/user1/Desktop/DYNAS')
OUT=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_tasks_v6'
OLD=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_decision_v5_supplement/curated'


def add(db,g,s,episode,instance,split,provenance):
    key=graph_hash(g);base=(g[0][:,:-24],*g[1:])
    with db:db.execute('INSERT OR IGNORE INTO candidates (key,base_hash,instance,episode,split,cell,summary,graph,future,provenance,selected) VALUES (?,?,?,?,?,?,?,?,?,?,1)',
      (key,graph_hash(base),instance,episode,split,'v6',json.dumps(s),zlib.compress(pickle.dumps(g,protocol=5)),'[]',json.dumps(provenance)))


def prepare():
    if OUT.exists():raise ValueError('Refusing to overwrite existing v6 dataset')
    OUT.mkdir(parents=True);db=db_open(OUT)
    for r,g in iter_paired(OLD):
        s=r['state_summary'];s['ontology_version']=c.CONTRACT;s['candidate_targets']=d.targets(s)
        add(db,g,s,r['episode_id'],r['instance_id'],r['split'],{k:r[k] for k in ('collection','observed_previous_action')})
    fresh=[]
    for scenario in SCENARIOS:
        # Assign validation before any episode outcomes are observed.
        seeds=[seed for seed in range(610000,611000) if _episode_fraction(f'{scenario}:{seed}',5817)<.2][:3]
        for seed in seeds:
            rng=random.Random(seed);random.seed(seed);np.random.seed(seed)
            env=NASimEmuEnv(str(ROOT/'scenarios'/scenario),seed=seed,step_limit=128,training_mode=True,curriculum_total_epochs=200)
            try:
                env.reset();env.set_epoch(140);env.reset()
                ctx=c.RuntimeContext(env.s_raw,128,env.action_list);saved=0
                for step in range(128):
                    s=ctx.summary();discovery=s['candidate_targets']['DISCOVER_SUBNET']
                    if discovery:
                        # Snapshot BEFORE the scan. Outcomes never select the label.
                        target=discovery[0];addr=tuple(map(int,target.split('.')));action=(addr,2)
                        if saved<3:
                            g=ctx.append_graph(convert_to_graph(env.s_raw,env.subnet_graph,version=2))
                            instance=f'{scenario}:{seed}'
                            add(db,g,s,f'{instance}:fresh-v6',instance,'test',{
                                'collection':{'scenario':scenario,'seed':seed,'curriculum_stage':'full_difficulty','policy':'observed_acquisition','step':step},
                                'observed_previous_action':ctx.context.base.last_action})
                            fresh.append({'scenario':scenario,'seed':seed,'step':step,'split':'test'});saved+=1
                    else:action=guided_action(env,s,rng)
                    if action is None:break
                    _,_,done,info=env.step(action)
                    if done:break
                    ctx.advance(info['s_raw'],action,step+1)
                    if saved>=3:break
            finally:env.close()
    # Remove shared initial/base observations across the inherited/fresh splits.
    with db:db.execute("DELETE FROM candidates WHERE split='train' AND base_hash IN (SELECT base_hash FROM candidates WHERE split='test')")
    for tree in ('NASimEmu-agents','src'):
        for p in (ROOT/tree).rglob('*.py'):
            if any(k in ('training_data','wandb','tests','__pycache__') for k in p.relative_to(ROOT/tree).parts):continue
            dest=OUT/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    cfg={'annotation_contract':c.CONTRACT,'source_files':{str(p.relative_to(OUT)):digest(p) for p in (OUT/'source').rglob('*') if p.is_file()},
         'old_source_manifest_sha256':digest(OLD/'dataset_manifest.json'),'fresh_validation':fresh,
         'target':db.execute('SELECT count(*) FROM candidates').fetchone()[0],'model':'qwen3.8:27b','host':'http://127.0.0.1:11435',
         'training_started':False,'full_collection_started':False}
    atomic_json(OUT/'job_manifest.json',cfg);atomic_json(OUT/'state.json',{'status':'prepared','target':cfg['target']})
    print('Prepared',cfg['target'],'states, fresh validation decisions',len(fresh),flush=True);db.close()


def label():
    cfg=json.loads((OUT/'job_manifest.json').read_text())
    for p,h in cfg['source_files'].items():assert digest(OUT/p)==h
    from . import teacher_client
    teacher_client.DEFAULT_NUM_CTX=32768
    with urllib.request.urlopen(cfg['host']+'/api/tags',timeout=10) as response:tags=json.load(response)
    model=next(m for m in tags['models'] if m['name']==cfg['model']);atomic_json(OUT/'teacher_model.json',model)
    db=db_open(OUT)
    try:
        for row in list(db.execute('SELECT * FROM candidates ORDER BY key')):
            if (OUT/'STOP').exists():raise InterruptedError('Dataset STOP requested')
            if row['label']:continue
            s=json.loads(row['summary']);attempts=[]
            for _ in range(2):
                prompt=c.prompt(s)+'\nUse plain sentences without semicolons or pipes in rationale and decision_basis.'
                if attempts:prompt+='\nPrevious rejection: '+str(attempts[-1]['reject_reason'])+'. Correct that structural error without inventing facts.'
                t=time.time();raw,thinking=_call_ollama_chat(prompt,cfg['model'],cfg['host'],180,system_prompt=d.base.SYSTEM,schema=c.SCHEMA)
                try:parsed=json.loads(raw);valid,why=c.validate(parsed,s)
                except (TypeError,ValueError):parsed=None;valid=False;why='malformed_output'
                attempts.append(dict(raw_output=raw,thinking=thinking,parsed_output=parsed,valid=valid,reject_reason=why,request_prompt=prompt,latency_s=time.time()-t))
                if valid:break
            record={**attempts[-1],'attempts':attempts,'model':cfg['model'],'model_digest':model['digest'],
                'state_summary':s,'input_hash':summary_hash(s),'state_hash':row['key'],'base_state_hash':row['base_hash'],
                'episode_id':row['episode'],'instance_id':row['instance'],'split':row['split'],'observation_context_version':3,
                'annotation_contract':c.CONTRACT,'generated_at':time.time(),**json.loads(row['provenance'])}
            with db:db.execute('UPDATE candidates SET label=? WHERE key=?',(json.dumps(record,allow_nan=False),row['key']))
            n=db.execute('SELECT count(*) FROM candidates WHERE label IS NOT NULL').fetchone()[0]
            atomic_json(OUT/'state.json',{'status':'labeling','completed':n,'target':cfg['target']})
            print(n,'/',cfg['target'],parsed.get('goal') if parsed else None,valid,flush=True)
        export(db)
    finally:db.close()


def export(db):
    counts=defaultdict(Counter);mods=defaultdict(Counter);instances=defaultdict(set);bases=defaultdict(set);n=0
    with (OUT/'dataset.jsonl').open('w') as lf,(OUT/'dataset_states.pkl').open('wb') as sf,(OUT/'rejected.jsonl').open('w') as rf:
        for row in db.execute('SELECT * FROM candidates ORDER BY key'):
            assert row['label'];r=json.loads(row['label'])
            if not r['valid']:rf.write(json.dumps(r)+'\n');continue
            assert c.validate(r['parsed_output'],r['state_summary'])[0]
            g=pickle.loads(zlib.decompress(row['graph']));assert graph_hash(g)==r['state_hash']
            sp=r['split'];counts[sp][r['parsed_output']['goal']]+=1
            for k in c.MODIFIERS:mods[sp][k]+=r['parsed_output'][k]
            instances[sp].add(row['instance']);bases[sp].add(row['base_hash']);n+=1
            lf.write(json.dumps(r,allow_nan=False)+'\n');pickle.dump(g,sf,protocol=5)
    assert not instances['train']&instances['test'] and not bases['train']&bases['test']
    m={'status':'complete','annotation_contract':c.CONTRACT,'observation_context_version':3,'context_width':24,
       'valid_states':n,'split_counts':{s:sum(counts[s].values()) for s in ('train','test')},
       'primary_counts':{s:{g:counts[s][g] for g in c.TASKS} for s in ('train','test')},
       'modifier_positive_counts':{s:dict(mods[s]) for s in ('train','test')},
       'primary_coverage_pass':all(counts[s][g]>0 for s in ('train','test') for g in c.TASKS),
       'instance_overlap':0,'base_overlap':0,'training_started':False,
       'limitation':'Bounded pilot. File readiness does not establish statistical adequacy or superior RL return.',
       'files':{k:digest(OUT/k) for k in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl')}}
    atomic_json(OUT/'dataset_manifest.json',m);(OUT/'READY').write_text(c.CONTRACT+'\n')
    atomic_json(OUT/'state.json',{'status':'pilot_complete','completed':db.execute('SELECT count(*) FROM candidates').fetchone()[0],'target':db.execute('SELECT count(*) FROM candidates').fetchone()[0]})
    print(json.dumps(m,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','label']);args=p.parse_args();globals()[args.command]()
