"""Bounded, dataset-only Qwen pilot. No optimizer, PPO update, or run queue.

prepare freezes sources; collect uses existing policies; label makes at most
192 state queries (two recorded attempts each); report exports a diagnostic
pilot, deliberately WITHOUT the training READY marker.
"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import pickle
import random
import shutil
import sqlite3
import time
import urllib.request
import zlib

import numpy as np
import torch

from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph
from nasimemu.nasim.envs.host_vector import HostVector
from . import coverage_contract as c
from .aligned_dataset import atomic_json, check_graph, digest, graph_hash
from .collect_aligned_states import SCENARIOS, STAGES, CLASSES, build_collector, discover_checkpoints
from .split_dataset import _episode_fraction
from .teacher_client import _call_ollama_chat, summary_hash

ROOT = Path(__file__).resolve().parents[2]
if ROOT.name == 'source':  # frozen package uses explicit repository path below
    ROOT = None
DEFAULT_ROOT = Path('/home/user1/Desktop/DYNAS')
DEFAULT_OUT = DEFAULT_ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_coverage_v4_pilot'
LIMIT = 240
TARGET = 192


def db_open(out):
    db = sqlite3.connect(out/'pilot.sqlite3'); db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript('''CREATE TABLE IF NOT EXISTS candidates (
        key TEXT PRIMARY KEY, base_hash TEXT, instance TEXT, episode TEXT, split TEXT,
        cell TEXT, summary TEXT, graph BLOB, future TEXT, provenance TEXT,
        selected INTEGER DEFAULT 0, label TEXT);
        CREATE TABLE IF NOT EXISTS cells (cell TEXT PRIMARY KEY);''')
    return db


def verify(out):
    cfg = json.loads((out/'job_manifest.json').read_text())
    for name, expected in cfg['source_files'].items():
        if digest(out/name) != expected:
            raise ValueError('Frozen source changed: '+name)
    for ck in cfg['checkpoints'].values():
        if digest(ck['path']) != ck['sha256']:
            raise ValueError('Collector checkpoint changed')
    return cfg


def prepare(out, root):
    if out.exists():
        verify(out); print('Existing pilot verified; no data overwritten.'); return
    checkpoints = discover_checkpoints(root)
    out.mkdir(parents=True)
    for tree in ('NASimEmu-agents', 'src'):
        for p in (root/tree).rglob('*.py'):
            if any(t in ('wandb', 'training_data', '__pycache__', 'tests') for t in p.relative_to(root/tree).parts):
                continue
            dst = out/'source'/p.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
    for name in SCENARIOS:
        dst = out/'source/scenarios'/name; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/'scenarios'/name, dst)
    cfg = {'contract': c.CONTRACT, 'created_at': time.time(), 'repo': str(root),
           'checkpoints': checkpoints, 'maximum_states': TARGET, 'maximum_attempts_per_state': 2,
           'episodes_per_cell': 2, 'episode_limit': LIMIT, 'model': 'qwen3.8:27b',
           'host': 'http://127.0.0.1:11435', 'source_files': {
               str(p.relative_to(out)): digest(p) for p in (out/'source').rglob('*') if p.is_file()},
           'training_started': False, 'full_collection_started': False,
           'collection': 'Four fixed policies; second episode includes observation-guided acquisition actions; no goal-label quotas',
           'split': 'Canonical scenario+instance seed across policies; 80/20 hash, remove train base observations matching validation',
           'training_compatible': False, 'reason': 'New goal meanings/context require future explicit runtime integration'}
    atomic_json(out/'job_manifest.json', cfg)
    atomic_json(out/'state.json', {'status': 'prepared', 'target': TARGET, 'training_started': False})
    print('Prepared dataset-only pilot:', out, flush=True)


def guided_action(env, summary, rng):
    """Acquisition behavior only. No teacher label is manufactured here."""
    options = []
    for h in summary['hosts']:
        if not h['reachable']:
            continue
        addr = tuple(map(int, h['addr'].split('.')))
        for i, (cls, params) in enumerate(env.action_list):
            name = cls.__name__
            useful = ((name == 'ServiceScan' and not h['service_scan_completed']) or
                      (name == 'OSScan' and not h['os_scan_completed']) or
                      (name == 'SubnetScan' and h['access'] != 'none' and not h['subnet_scan_exhausted']) or
                      (name == 'ProcessScan' and h['access'] != 'none' and not h['process_scan_completed']) or
                      (name == 'Exploit' and h['access'] == 'none' and params.get('service') in h['services'] and
                       (params.get('os') is None or params['os'] in h['os'])) or
                      (name == 'PrivilegeEscalation' and h['access'] == 'user' and params.get('process') in h['processes'] and
                       (params.get('os') is None or params['os'] in h['os'])))
            if useful:
                options.append((addr, i))
    return rng.choice(options) if options else None


def collect(out):
    cfg = verify(out); root = Path(cfg['repo']); db = db_open(out)
    torch.set_num_threads(1)
    try:
        for si, scenario in enumerate(SCENARIOS):
            for ti, stage in enumerate(STAGES):
                for model in CLASSES:
                    cell = ':'.join((scenario, stage, model))
                    if db.execute('SELECT 1 FROM cells WHERE cell=?', (cell,)).fetchone():
                        continue
                    atomic_json(out/'state.json', {'status': 'collecting', 'cell': cell, 'training_started': False})
                    net = build_collector(model, root/'scenarios'/scenario, cfg['checkpoints'][model]['path'], LIMIT)
                    for ep in range(cfg['episodes_per_cell']):
                        if (out/'STOP').exists():
                            raise InterruptedError('Pilot STOP requested')
                        seed = 480000 + si*10000 + ti*100 + ep
                        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); rng = random.Random(seed)
                        instance = f'{scenario}:{seed}'
                        episode = f'{instance}:{stage}:{model}'
                        split = 'test' if _episode_fraction(instance, 5817) < .2 else 'train'
                        env = NASimEmuEnv(str(root/'scenarios'/scenario), step_limit=LIMIT,
                              observation_format='graph_v2' if model in ('pendhrl', 'gnn') else 'matrix',
                              augment_with_action=model != 'pendhrl', seed=seed,
                              training_mode=True, curriculum_total_epochs=200)
                        samples = []; trajectory = []; counts = Counter()
                        try:
                            env.reset(); env.set_epoch(STAGES[stage]); state = env.reset()
                            assert env.get_curriculum_info()['name'] == stage
                            ctx = c.CoverageContext(env.s_raw, LIMIT)
                            s = ctx.summary()
                            net.reset_state(); net.set_force_continue(bool(ep))
                            for step in range(LIMIT):
                                if (out/'STOP').exists():
                                    raise InterruptedError('Pilot STOP requested')
                                eligible = tuple(g for g in c.GOAL_NAMES if s['candidate_targets'][g])
                                if eligible and counts[eligible] < 4 and (step % 4 == 0 or counts[eligible] == 0):
                                    base = convert_to_graph(c.sanitize(env.s_raw), env.subnet_graph, version=2)
                                    graph = ctx.append_graph(base); check_graph(graph)
                                    samples.append((step, s, graph, graph_hash(base), ctx.base.last_action))
                                    counts[eligible] += 1
                                with torch.no_grad():
                                    actions, _, _, _ = net([state])
                                action = actions[0]; intervention = False
                                if ep and (step % 3 == 0 or int(action[1]) == -1):
                                    alternative = guided_action(env, s, rng)
                                    if alternative is not None:
                                        action = alternative; intervention = True
                                aid = int(action[1]); addr = tuple(map(int, action[0]))
                                name = env.action_list[aid][0].__name__ if aid >= 0 else 'STOP'
                                state, _, done, info = env.step(action)
                                if done:
                                    break  # wrapper has already reset; never join episode histories
                                if np.any(np.asarray(info['s_raw'])[:-1, HostVector._detection_threshold_idx]):
                                    raise ValueError('Fresh simulator leaked a private detection threshold')
                                ctx.advance(info['s_raw'], action, name, step+1)
                                s = ctx.summary()
                                trajectory.append({'step': step+1, 'summary': s, 'target': f'{addr[0]}.{addr[1]}',
                                                   'action_id': aid, 'action_name': name, 'intervention': intervention,
                                                   'success': bool(np.asarray(info['s_raw'])[-1, 0])})
                            with db:
                                for step, s, graph, base_hash, previous in samples:
                                    future = [t for t in trajectory if step < t['step'] <= step+8]
                                    prov = {'collection': {'scenario': scenario, 'curriculum_stage': stage, 'policy': model,
                                            'seed': seed, 'episode': ep, 'force_continue': bool(ep),
                                            'acquisition_interventions': bool(ep), **cfg['checkpoints'][model]},
                                            'observed_previous_action': previous, 'history_provenance': 'Actual observation success bit'}
                                    db.execute('INSERT OR IGNORE INTO candidates (key,base_hash,instance,episode,split,cell,summary,graph,future,provenance) VALUES (?,?,?,?,?,?,?,?,?,?)',
                                         (graph_hash(graph), base_hash, instance, episode, split, cell, json.dumps(s),
                                          zlib.compress(pickle.dumps(graph, protocol=5), 3), json.dumps(future), json.dumps(prov)))
                        finally:
                            env.close()
                    with db:
                        db.execute('INSERT INTO cells VALUES (?)', (cell,))
                    print('Collected', cell, 'candidates', db.execute('SELECT count(*) FROM candidates').fetchone()[0], flush=True)
        with db:
            dropped = db.execute("DELETE FROM candidates WHERE split='train' AND base_hash IN (SELECT base_hash FROM candidates WHERE split='test')").rowcount
        select(db, out, dropped)
    finally:
        db.close()


def select(db, out, dropped):
    """Balance observable opportunities and acquisition cells, not teacher answers."""
    rows = list(db.execute('SELECT key,episode,instance,split,cell,summary FROM candidates'))
    buckets = defaultdict(list)
    opportunities = Counter()
    for r in rows:
        s = json.loads(r['summary'])
        for goal, targets in s['candidate_targets'].items():
            if targets:
                opportunities[goal] += 1
                buckets[(goal, r['split'], r['cell'])].append(r)
    queues = [deque(sorted(v, key=lambda r: hashlib.sha256(r['key'].encode()).digest())) for _, v in sorted(buckets.items())]
    selected = set(); per_episode = Counter(); per_instance = Counter()
    while queues and len(selected) < TARGET:
        for q in list(queues):
            while q:
                r = q.popleft()
                if r['key'] not in selected and per_episode[r['episode']] < 6 and per_instance[r['instance']] < 16:
                    selected.add(r['key']); per_episode[r['episode']] += 1; per_instance[r['instance']] += 1
                    break
            if not q:
                queues.remove(q)
            if len(selected) >= TARGET:
                break
    if not selected:
        raise ValueError('No eligible pilot states')
    with db:
        db.execute('UPDATE candidates SET selected=0')
        db.executemany('UPDATE candidates SET selected=1 WHERE key=?', [(k,) for k in sorted(selected)])
    atomic_json(out/'selection.json', {'selected': len(selected), 'candidate_states': len(rows),
                'removed_cross_split_base_duplicates': dropped, 'opportunity_counts': dict(opportunities),
                'unique_episodes': len(per_episode), 'unique_instances': len(per_instance),
                'goal_quotas': False, 'selection': 'Round robin observed opportunity/split/policy/scenario/stage; no teacher answers used'})
    atomic_json(out/'state.json', {'status': 'collected', 'target': len(selected), 'training_started': False})
    print('Selected', len(selected), 'states; opportunities:', dict(opportunities), flush=True)


def label(out):
    cfg = verify(out); db = db_open(out)
    from . import teacher_client
    teacher_client.DEFAULT_NUM_CTX = 32768
    with urllib.request.urlopen(cfg['host']+'/api/tags', timeout=10) as response:
        tags = json.load(response)
    model = next(m for m in tags['models'] if m['name'] == cfg['model'])
    atomic_json(out/'teacher_model.json', model)
    rows = list(db.execute('SELECT * FROM candidates WHERE selected=1 ORDER BY key'))
    started = time.time()
    try:
        for i, row in enumerate(rows):
            if (out/'STOP').exists():
                raise InterruptedError('Pilot STOP requested')
            if row['label'] is not None:
                continue
            s = json.loads(row['summary']); attempts = []
            for attempt in range(cfg['maximum_attempts_per_state']):
                t0 = time.time()
                request_prompt = c.prompt(s)
                if attempts:
                    request_prompt += '\nYour previous response failed validation: '+str(attempts[-1]['reject_reason'])+'. Correct that structural error without changing the supplied facts.'
                raw, thinking = _call_ollama_chat(request_prompt, cfg['model'], cfg['host'], 180,
                                                  system_prompt=c.SYSTEM, schema=c.SCHEMA)
                try:
                    parsed = json.loads(raw); valid, reason = c.validate(parsed, s)
                except (json.JSONDecodeError, TypeError):
                    parsed = None; valid = False; reason = 'invalid_json'
                attempts.append({'raw_output': raw, 'thinking': thinking, 'parsed_output': parsed,
                                 'valid': valid, 'reject_reason': reason, 'latency_s': time.time()-t0,
                                 'request_prompt': request_prompt})
                if valid:
                    break
            record = {'model': cfg['model'], 'model_digest': model['digest'], 'prompt_version': c.CONTRACT,
                      'output_schema_version': c.CONTRACT, 'observation_context_version': c.CONTEXT_VERSION,
                      'input_hash': summary_hash(s), 'state_summary': s, 'state_hash': row['key'],
                      'base_state_hash': row['base_hash'], 'episode_id': row['episode'], 'instance_id': row['instance'],
                      'split': row['split'], 'generated_at': time.time(), **json.loads(row['provenance']),
                      **attempts[-1], 'attempts': attempts}
            with db:
                db.execute('UPDATE candidates SET label=? WHERE key=?', (json.dumps(record, allow_nan=False), row['key']))
            done = db.execute('SELECT count(*) FROM candidates WHERE selected=1 AND label IS NOT NULL').fetchone()[0]
            atomic_json(out/'state.json', {'status': 'labeling', 'completed': done, 'target': len(rows),
                         'elapsed_s': time.time()-started, 'training_started': False})
            print(f'Qwen pilot {done}/{len(rows)} goal={parsed.get("goal") if parsed else None} valid={valid}', flush=True)
        report(out, db)
    finally:
        db.close()


def report(out, db=None):
    owned = db is None
    if owned:
        db = db_open(out)
    rows = list(db.execute('SELECT * FROM candidates WHERE selected=1 ORDER BY key'))
    if any(r['label'] is None for r in rows):
        raise ValueError('Pilot labeling is incomplete')
    counts = defaultdict(Counter); feasible = defaultdict(Counter); episodes = defaultdict(set)
    eligible = defaultdict(Counter); witnessed = Counter(); witness_denominator = Counter(); rejected = Counter()
    instances = defaultdict(set); bases = defaultdict(set); valid_n = 0
    with (out/'dataset.jsonl.tmp').open('w') as lf, (out/'dataset_states.pkl.tmp').open('wb') as sf, (out/'rejected.jsonl.tmp').open('w') as rf, (out/'execution_audit.jsonl').open('w') as wf:
        for row in rows:
            r = json.loads(row['label']); split = row['split']; s = r['state_summary']
            for g, targets in s['candidate_targets'].items():
                eligible[split][g] += bool(targets)
            if not r['valid']:
                rf.write(json.dumps(r)+'\n'); rejected[r['reject_reason']] += 1; continue
            valid, reason = c.validate(r['parsed_output'], s)
            if not valid:
                raise ValueError('Stored label failed revalidation: '+str(reason))
            graph = pickle.loads(zlib.decompress(row['graph'])); check_graph(graph)
            counts[split][r['parsed_output']['goal']] += 1; valid_n += 1
            for g in r['parsed_output']['feasible_goals']:
                feasible[split][g] += 1; episodes[g].add(row['episode'])
            instances[split].add(row['instance']); bases[split].add(row['base_hash'])
            future = json.loads(row['future']); outcomes = {}
            for g, targets in s['candidate_targets'].items():
                if not targets:
                    continue
                witness_denominator[g] += 1
                matches = []
                for target in targets:
                    for j, transition in enumerate(future):
                        first = future[0]
                        prev = r.get('observed_previous_action')
                        changed = bool(prev is not None and (first['target'] != '.'.join(map(str, prev['target'])) or first['action_id'] != prev['action_id']))
                        if c.completion(s, transition['summary'], g, target, first['target'], changed):
                            matches.append({'target': target, 'steps': j+1}); break
                outcomes[g] = matches
                witnessed[g] += bool(matches)
            wf.write(json.dumps({'state_hash': row['key'], 'observed_future_steps': len(future),
                     'behavioral_outcomes': outcomes, 'teacher_chosen_horizon': r['parsed_output']['horizon'],
                     'limitation': 'Observed behavior after state; not a teacher-conditioned rollout or success guarantee'})+'\n')
            lf.write(json.dumps(r, allow_nan=False)+'\n'); pickle.dump(graph, sf, protocol=5)
    if instances['train'] & instances['test'] or bases['train'] & bases['test']:
        raise ValueError('Cross-split instance/base-observation overlap')
    for name in ('dataset.jsonl', 'dataset_states.pkl', 'rejected.jsonl'):
        (out/(name+'.tmp')).replace(out/name)
    result = {'contract': c.CONTRACT, 'status': 'pilot_complete', 'training_ready': False,
        'observation_context_version': c.CONTEXT_VERSION, 'context_width': c.WIDTH,
        'extra_context_features': list(c.EXTRA_FEATURES), 'attempted_states': len(rows), 'valid_states': valid_n,
        'rejections': dict(rejected), 'primary_counts': {s: dict(counts[s]) for s in ('train', 'test')},
        'feasible_counts': {s: dict(feasible[s]) for s in ('train', 'test')},
        'observable_opportunity_counts': {s: dict(eligible[s]) for s in ('train', 'test')},
        'behavioral_execution_witnesses': {g: {'positive': witnessed[g], 'eligible_states': witness_denominator[g]} for g in c.GOAL_NAMES},
        'feasible_unique_episodes': {g: len(episodes[g]) for g in c.GOAL_NAMES},
        'instance_overlap': 0, 'base_observation_overlap': 0, 'goal_quotas': False,
        'missing_primary_goals': [g for g in c.GOAL_NAMES if not sum(counts[s][g] for s in counts)],
        'missing_feasible_goals': [g for g in c.GOAL_NAMES if not sum(feasible[s][g] for s in feasible)],
        'limitations': ['Diagnostic pilot, not a full training dataset', 'Structural eligibility is not proven attainability',
                       'Future behavior is not teacher-conditioned; witnesses do not establish causality',
                       'Current runtime still implements the old goal completion/context contract',
                       'Pilot validation is for dataset diagnostics, not untouched final model evaluation'],
        'files': {n: digest(out/n) for n in ('dataset.jsonl', 'dataset_states.pkl', 'rejected.jsonl', 'execution_audit.jsonl')}}
    atomic_json(out/'dataset_manifest.json', result)
    (out/'PILOT_COMPLETE').write_text(c.CONTRACT+'\n')
    atomic_json(out/'state.json', {'status': 'pilot_complete', 'completed': len(rows), 'target': len(rows), 'valid': valid_n, 'training_started': False})
    lines = ['# Qwen observable-goal pilot', '', f'Valid states: {valid_n}/{len(rows)}. Diagnostic only; no training READY marker.', '',
             '| Goal | Primary train | Primary validation | Feasible train | Feasible validation | Behavior witnesses / eligible |',
             '|---|---:|---:|---:|---:|---:|']
    for g in c.GOAL_NAMES:
        lines.append(f'| {g} | {counts["train"][g]} | {counts["test"][g]} | {feasible["train"][g]} | {feasible["test"][g]} | {witnessed[g]}/{witness_denominator[g]} |')
    lines += ['', 'No cross-split scenario-instance or base-observation overlap. Thresholds are excluded.', '',
              'Feasible labels are Qwen-authored alternatives, not additional primary examples. Behavioral witnesses use subsequent collector actions, not teacher-conditioned execution. Missing primary goals remain missing; no equal-frequency or guaranteed-return claim.', '',
              'Before full collection: review low-support/absent primary goals, execution witnesses, and rejected outputs. Runtime integration of this version is separate future work.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result, indent=2), flush=True)
    if owned:
        db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'collect', 'label', 'report'])
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--repo', type=Path, default=DEFAULT_ROOT)
    a = p.parse_args(); out = a.output.resolve()
    if a.command == 'prepare':
        prepare(out, a.repo.resolve())
    else:
        globals()[a.command](out)


if __name__ == '__main__':
    main()
