#!/usr/bin/env python3
"""Read-only comparison of stored teacher datasets; never starts training/Qwen."""
from collections import Counter,defaultdict
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'NASimEmu-agents/training_data'
OUT=ROOT/'training-service/dataset-comparison-20261116'
GOALS=['DISCOVER_SUBNET','ENUMERATE_HOST','GAIN_INITIAL_ACCESS','ESCALATE_PRIVILEGE',
       'PIVOT','CAPTURE_SENSITIVE_HOST','REDUCE_DETECTION','RECOVER_OR_REPLAN']


def graph_hash(graph):
    h=hashlib.sha256()
    for i,arr in enumerate(graph):
        a=np.ascontiguousarray(arr,dtype='<f4' if i==0 else '<i8')
        h.update(json.dumps(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def states(path):
    with path.open('rb') as f:
        size=f.seek(0,2);f.seek(0)
        while f.tell()<size:
            try:obj=pickle.load(f)
            except (EOFError,pickle.UnpicklingError) as e:raise ValueError('Truncated state frame') from e
            if isinstance(obj,list):yield from obj
            else:yield obj


def audit(directory):
    c=Counter();issues=Counter();models=Counter();splits=Counter();goals=defaultdict(Counter)
    stage=Counter();scenario=Counter();policies=Counter();goal_episodes=defaultdict(set)
    episodes=defaultdict(set);stored=defaultdict(set);base=defaultdict(set);labelled_hashes=defaultdict(set)
    confidences=[];widths=Counter();target_states=defaultdict(Counter);examples=defaultdict(list)
    feasible_goals=defaultdict(Counter)
    manifest=directory/'dataset_manifest.json'
    contract=json.loads(manifest.read_text()) if manifest.exists() else {}
    sentinel=object()
    with (directory/'dataset.jsonl').open() as f:
        try:
            for index,(line,graph) in enumerate(itertools.zip_longest(f,states(directory/'dataset_states.pkl'),fillvalue=sentinel),1):
                if line is sentinel or graph is sentinel:
                    issues['label_state_count_mismatch']+=1;continue
                c['rows']+=1
                if not line.strip():issues['blank_label_line']+=1;continue
                try:r=json.loads(line)
                except json.JSONDecodeError:issues['malformed_json']+=1;continue
                try:
                    x,edges,nodes,positions=map(np.asarray,graph)
                    if x.ndim!=2 or edges.ndim!=2 or edges.shape[0]!=2 or nodes.shape!=(len(x),2) or positions.shape!=(len(x),):
                        raise ValueError('layout')
                    if any(not np.isfinite(a).all() for a in (x,edges,nodes,positions)):
                        raise ValueError('nonfinite')
                    if edges.size and (edges.min()<0 or edges.max()>=len(x)):raise ValueError('edge')
                except (ValueError,TypeError):issues['invalid_graph']+=1;continue
                widths[int(x.shape[1])]+=1
                if not r.get('valid'):c['rejected']+=1;continue
                c['valid']+=1
                split=r.get('split') or 'unsplit';splits[split]+=1
                model=r.get('model') or 'unknown';models[model]+=1
                g=(r.get('parsed_output') or {}).get('goal');goals[split][g]+=1
                feasible_goals[split].update((r.get('parsed_output') or {}).get('feasible_goals') or [])
                if g not in GOALS:issues['unknown_goal']+=1
                episode=r.get('episode_id')
                if episode is None:issues['missing_episode_id']+=1
                else:episodes[split].add(episode);goal_episodes[g].add(episode)
                summary=r.get('state_summary') or {};hosts=summary.get('hosts') or []
                conf=(r.get('parsed_output') or {}).get('confidence')
                if not isinstance(conf,(int,float)) or not np.isfinite(conf) or not 0<=conf<=1:
                    issues['invalid_confidence']+=1
                else:confidences.append(conf)
                meta=r.get('collection') or {}
                stage[str(meta.get('curriculum_stage','unknown'))]+=1
                scenario[Path(str(meta.get('scenario','unknown'))).name]+=1
                policies[str(meta.get('policy','unknown'))]+=1
                if summary.get('recent_actions'):c['teacher_private_action_history']+=1
                ctx=summary.get('decision_context')
                if ctx:
                    c['compact_context']+=1
                    c['history_available']+=bool(ctx.get('history_available'))
                    c['history_unknown']+=not bool(ctx.get('history_available'))
                    if ctx.get('has_last_action'):
                        c['context_has_last_action']+=1
                        c['previous_action_metadata_available']+=r.get('observed_previous_action') is not None
                elif r.get('observation_context_version'):issues['missing_context_summary']+=1
                positive=any((h.get('ids_level') or 0)>0 for h in hosts)
                threshold=any((h.get('ids_threshold') or 0)>0 for h in hosts)
                c['positive_detection_states']+=positive;c['positive_threshold_states']+=threshold
                c['near_threshold_states']+=any((h.get('ids_threshold') or 0)>0 and (h.get('ids_level') or 0)>=.8*h['ids_threshold'] for h in hosts)
                user=any(h.get('access')=='user' for h in hosts)
                unaccessed=any(h.get('reachable') and h.get('access')=='none' for h in hosts)
                if g=='ESCALATE_PRIVILEGE' and not user:issues['escalate_without_observed_user_access']+=1
                if g=='GAIN_INITIAL_ACCESS' and not unaccessed:issues['gain_without_observed_unaccessed_reachable_host']+=1
                if g=='REDUCE_DETECTION' and not positive:issues['reduce_without_observed_positive_detection']+=1
                target=(r.get('parsed_output') or {}).get('target_host')
                h=next((h for h in hosts if h.get('addr')==target),None) if target else None
                target_states[g][h.get('access') if h else 'unspecified_or_missing']+=1
                if g=='CAPTURE_SENSITIVE_HOST' and h and h.get('access')=='root':
                    issues['capture_target_already_root_proxy_mismatch']+=1
                if len(examples[g])<8 and g in ['DISCOVER_SUBNET','CAPTURE_SENSITIVE_HOST','REDUCE_DETECTION','PIVOT']:
                    examples[g].append({'line':index,'split':split,'goal':g,'target':target,
                        'target_access':h.get('access') if h else None,'known_subnets':len(summary.get('subnets') or []),
                        'users':sum(h.get('access')=='user' for h in hosts),'positive_detection':positive,
                        'recent_actions':len(summary.get('recent_actions') or []),
                        'reason':(r.get('parsed_output') or {}).get('reason_code'),
                        'rationale':(r.get('parsed_output') or {}).get('rationale')})
                actual=graph_hash(graph);stored[split].add(actual);labelled_hashes[actual].add(g)
                if r.get('observation_context_version'):
                    width=contract.get('context_width',13 if r['observation_context_version']==1 else None)
                    if not isinstance(width,int) or width<=0 or width>=x.shape[1]:
                        raise ValueError('Unknown aligned context width')
                    b=(x[:,:-width],edges,nodes,positions)
                    if r.get('state_hash')!=actual:issues['aligned_record_state_hash_mismatch']+=1
                else:b=graph
                bh=graph_hash(b);base[split].add(bh)
                if r.get('base_state_hash') and r['base_state_hash']!=bh:issues['base_hash_mismatch']+=1
        except (ValueError,EOFError,pickle.UnpicklingError) as e:
            issues['state_file_read_error']+=1;issues['read_error_text:'+str(e)]+=1
    c['episode_overlap']=len(episodes['train']&episodes['test'])
    c['stored_graph_overlap']=len(stored['train']&stored['test'])
    c['base_graph_overlap']=len(base['train']&base['test'])
    c['stored_graphs_with_multiple_goal_labels']=sum(len(v)>1 for v in labelled_hashes.values())
    c['train_goal_classes']=sum(goals['train'][g]>0 for g in GOALS)
    c['test_goal_classes']=sum(goals['test'][g]>0 for g in GOALS)
    c['all_goal_classes']=sum(sum(v[g] for v in goals.values())>0 for g in GOALS)
    c['all_feasible_goal_classes']=sum(sum(v[g] for v in feasible_goals.values())>0 for g in GOALS)
    return {'name':directory.name,'counts':dict(c),'issues':dict(issues),'models':dict(models),'split_counts':dict(splits),
        'goals':{s:{g:values[g] for g in GOALS} for s,values in goals.items()},
        'feasible_goal_counts':{s:{g:values[g] for g in GOALS} for s,values in feasible_goals.items()},
        'dataset_status':contract.get('status'),'training_ready_marker':(directory/'READY').exists(),
        'goal_episode_counts':{g:len(goal_episodes[g]) for g in GOALS},
        'stages':dict(stage),'scenarios':dict(scenario),'policies':dict(policies),
        'feature_widths':dict(widths),'target_access_by_goal':{g:dict(v) for g,v in target_states.items()},
        'confidence_mean':float(np.mean(confidences)) if confidences else None,
        'examples':dict(examples),'ready_marker':(directory/'READY').exists(),'has_contract_manifest':manifest.exists()}


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args();OUT=args.output.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    result=[]
    for p in sorted(DATA.glob('*/dataset.jsonl')):
        r=audit(p.parent);result.append(r)
        (OUT/'comparison.json').write_text(json.dumps({'created_at':time.time(),'datasets':result},indent=2)+'\n')
        print(r['name'],'valid',r['counts'].get('valid',0),'classes',r['counts']['all_goal_classes'],
              'train/test',r['split_counts'],'issues',r['issues'],flush=True)
    with (OUT/'goal_counts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['dataset','split','model',*GOALS]);w.writeheader()
        for r in result:
            for s,c in r['goals'].items():w.writerow({'dataset':r['name'],'split':s,'model':','.join(r['models']),**c})
    lines=['# Teacher dataset comparison','',
        'Counts and structural checks do not establish optimal labels or RL performance. Model names are recorded provenance, not independently verified generation logs for older artifacts.','',
        '| Dataset | Recorded teacher | Valid total | Train | Validation | Primary classes overall | Feasible classes overall | Private history | Compact context | Base graph overlap |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in result:
        c=r['counts'];s=r['split_counts']
        lines.append(f"| {r['name']} | {', '.join(r['models'])} | {c.get('valid',0)} | {s.get('train',0)} | {s.get('test',0)} | {c['all_goal_classes']} | {c['all_feasible_goal_classes'] or 'not recorded'} | {c.get('teacher_private_action_history',0)} | {c.get('compact_context',0)} | {c['base_graph_overlap']} |")
    lines+=['','## Training-label counts','','| Dataset | '+' | '.join(GOALS)+' |','|---|'+'---:|'*len(GOALS)]
    for r in result:
        g=r['goals'].get('train',{})
        lines.append('| '+r['name']+' | '+' | '.join(str(g.get(k,0)) for k in GOALS)+' |')
    lines+=['','Raw exports without train/validation assignments are unsplit, not empty. Feasible-set membership is separate from primary-label coverage. Full schema/precondition diagnostics, scenario/stage coverage, and example rationales are in comparison.json. Some diagnostics identify questionable semantics, not conclusively invalid labels.']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')
    print('Saved',OUT,flush=True)


if __name__=='__main__':main()
