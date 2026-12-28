"""Small independent Qwen review of state-level planning constraints.

Preserves original primary data, records raw annotation provenance, and masks
unreviewed constraints. Never converts eligibility rules into teacher labels.
"""
from collections import Counter,defaultdict,deque
import json,pickle,shutil,time,urllib.request
from pathlib import Path
from .aligned_dataset import atomic_json,digest
from .collect_aligned_states import iter_paired
from .teacher_client import _call_ollama_chat,summary_hash
from .validator import _SHELL_DENYLIST
from .task_dataset import OUT as SOURCE
from .task_contract import CONTRACT,TASKS

OUT=SOURCE.with_name('llm_teacher_qwen38_tasks_v6_reviewed')
SCHEMA={'type':'object','properties':{
    'risk_management':{'type':'boolean'},'recovery':{'type':'boolean'},
    'risk_reason':{'type':'string'},'recovery_reason':{'type':'string'}},
    'required':['risk_management','recovery','risk_reason','recovery_reason'],'additionalProperties':False}


def prompt(s):
    return '''Review state-level planning constraints for an authorized simulator.
Return risk_management and recovery independently of the main task name.
risk_management=true if observed exposure differences or increased monitoring
make risk-aware target/action choice relevant now. It need not change the main
task or prove a counterfactual change of a previously chosen action. False if
unsupported by observed exposure. No private alert thresholds are known.
recovery=true if observed repeated failures or stalled progress justify
reconsidering a failing approach and considering a feasible alternative now,
even when the next objective remains an ordinary task such as enumeration.
Unknown history alone is not evidence of failure. Do not mark true just to
fill a quota. Explain each flag briefly using only supplied observations.
Use plain sentences without semicolons or pipes. No commands or code.
STATE:\n'''+json.dumps(s,separators=(',',':'))


def validate(p,s):
    if not isinstance(p,dict):return False
    for key,goal in [('risk_management','REDUCE_DETECTION'),('recovery','RECOVER_OR_REPLAN')]:
        if type(p.get(key)) is not bool:return False
        if p[key] and not s['candidate_targets'][goal]:return False
    for key in ('risk_reason','recovery_reason'):
        if not isinstance(p.get(key),str) or any(x in p[key].lower() for x in _SHELL_DENYLIST):return False
    return True


def main():
    if OUT.exists():raise ValueError('Review output already exists; refusing overwrite')
    cfg=json.loads((SOURCE/'job_manifest.json').read_text());original=json.loads((SOURCE/'dataset_manifest.json').read_text())
    for name,h in original['files'].items():assert digest(SOURCE/name)==h
    rows=list(iter_paired(SOURCE));groups=defaultdict(list)
    for i,(r,_) in enumerate(rows):
        s=r['state_summary'];groups[r['split'],'anchor'].append(i)
        for g in ('REDUCE_DETECTION','RECOVER_OR_REPLAN'):
            if s['candidate_targets'][g]:groups[r['split'],g].append(i)
    # Four examples per observable condition per split, plus anchors. Counts
    # constrain review situations, never the teacher's boolean answers.
    selected=[]
    for cell,indices in sorted(groups.items()):
        for i in indices:
            if i not in selected:selected.append(i)
            if sum(j in selected for j in indices)>=4:break
    OUT.mkdir();shutil.copyfile(SOURCE/'dataset_manifest.json',OUT/'original_manifest.json')
    from . import teacher_client
    teacher_client.DEFAULT_NUM_CTX=32768
    model=json.loads((SOURCE/'teacher_model.json').read_text());reviews={}
    try:
        for i in selected:
            r,_=rows[i];s=r['state_summary'];attempts=[]
            for _ in range(2):
                p=prompt(s)
                if attempts:p+='\nPrevious output failed structural validation. Use only supported facts and ordinary sentence punctuation.'
                t=time.time();raw,thinking=_call_ollama_chat(p,cfg['model'],cfg['host'],180,system_prompt='Return only the required planning-constraint JSON for this authorized simulator.',schema=SCHEMA)
                try:parsed=json.loads(raw);ok=validate(parsed,s)
                except (TypeError,ValueError):parsed=None;ok=False
                attempts.append({'raw_output':raw,'parsed_output':parsed,'valid':ok,'request_prompt':p,'thinking':thinking,'latency_s':time.time()-t})
                if ok:break
            review={**attempts[-1],'attempts':attempts,'model':cfg['model'],'model_digest':model['digest'],'input_hash':summary_hash(s),'contract':'planning-constraints-v1'}
            reviews[i]=review
            with (OUT/'annotation_reviews.jsonl').open('a') as f:f.write(json.dumps({'state_hash':r['state_hash'],**review})+'\n')
            atomic_json(OUT/'state.json',{'status':'reviewing','completed':len(reviews),'target':len(selected)})
            print('Annotation review',len(reviews),'/',len(selected),parsed,ok,flush=True)
        positives=defaultdict(Counter);reviewed=Counter();counts=defaultdict(Counter)
        with (OUT/'dataset.jsonl').open('w') as lf,(OUT/'dataset_states.pkl').open('wb') as sf:
            for i,(r,g) in enumerate(rows):
                if i in reviews and reviews[i]['valid']:
                    r=dict(r,teacher_annotations=reviews[i]['parsed_output'],annotation_review=reviews[i])
                    reviewed[r['split']]+=1
                    positives[r['split']].update({k:int(r['teacher_annotations'][k]) for k in ('risk_management','recovery')})
                counts[r['split']][r['parsed_output']['goal']]+=1
                lf.write(json.dumps(r,allow_nan=False)+'\n');pickle.dump(g,sf,protocol=5)
        (OUT/'rejected.jsonl').write_text('')
        m=dict(original,modifier_contract='planning-constraints-v1',source_manifest_sha256=digest(SOURCE/'dataset_manifest.json'),
            reviewed_annotation_counts=dict(reviewed),modifier_positive_counts={s:dict(positives[s]) for s in ('train','test')},
            unreviewed_modifier_targets='Masked, never assumed negative',primary_counts={s:dict(counts[s]) for s in ('train','test')},
            modifier_support_pass=all(0<positives[s][k]<reviewed[s] for s in ('train','test') for k in ('risk_management','recovery')))
        m['files']={k:digest(OUT/k) for k in ('dataset.jsonl','dataset_states.pkl','rejected.jsonl','annotation_reviews.jsonl')}
        atomic_json(OUT/'dataset_manifest.json',m);(OUT/'READY').write_text(CONTRACT+'\n')
        atomic_json(OUT/'state.json',{'status':'pilot_complete','completed':len(reviews),'target':len(selected)})
        print(json.dumps(m,indent=2),flush=True)
    except BaseException as e:atomic_json(OUT/'state.json',{'status':'failed','error':str(e)});raise


if __name__=='__main__':main()
