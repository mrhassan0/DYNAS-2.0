#!/usr/bin/env python3
"""Refuse production startup unless every frozen preflight arm completed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def verify(production,preflight):
    cfg=json.loads((production/'manifest.json').read_text())
    smoke=json.loads((preflight/'manifest.json').read_text())
    state=json.loads((preflight/'state.json').read_text())
    if state['status']!='complete' or len(smoke['arms'])!=9 or any(a['status']!='complete' for a in state['arms'].values()):
        raise ValueError('All nine preflight arms must complete training and evaluation before production')
    if cfg['arms']!=smoke['arms'] or cfg['source_files']!=smoke['source_files'] or cfg['dataset_files']!=smoke['dataset_files']:
        raise ValueError('Production source, dataset or arm roster differs from the tested preflight')
    for key in ('protocol','observation_context_version','teacher_class_balance'):
        if cfg[key]!=smoke[key]:raise ValueError(f'Untested protocol setting: {key}')
    for rel,h in cfg['source_files'].items():
        if digest(production/rel)!=h:raise ValueError(f'Production source changed: {rel}')
    for path,h in cfg['dataset_files'].items():
        if digest(Path(path))!=h:raise ValueError(f'Dataset changed: {path}')
    episodes=0;files=0
    for arm in smoke['arms']:
        record=state['arms'][arm['id']]
        for tag,checkpoint in record['checkpoints'].items():
            if digest(preflight/checkpoint['path'])!=checkpoint['sha256']:
                raise ValueError('Preflight checkpoint changed')
            for scenario in smoke['scenarios']:
                path=preflight/'arms'/arm['id']/'evaluation'/f'{tag}-{scenario}.jsonl'
                rows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
                if [r['episode_seed'] for r in rows]!=list(range(smoke['eval_seed_start'],smoke['eval_seed_start']+smoke['eval_episodes'])):
                    raise ValueError('Preflight evaluation seed/count mismatch')
                for r in rows:
                    if not r['done'] or any(not math.isfinite(r[k]) for k in ('episode_return','episode_length','captured_hosts','reward_per_step')):
                        raise ValueError('Invalid preflight episode metrics')
                meta=json.loads(path.with_suffix('.meta.json').read_text())
                if meta['teacher_at_inference'] or meta['checkpoint_sha256']!=checkpoint['sha256']:
                    raise ValueError('Preflight evaluator provenance mismatch')
                files+=1;episodes+=len(rows)
    receipt={'verified_at':time.time(),'preflight':str(preflight),'preflight_manifest_sha256':digest(preflight/'manifest.json'),
             'production_manifest_sha256':digest(production/'manifest.json'),
             'complete_arms':9,'evaluation_files':files,'evaluation_episodes':episodes,
             'used_preflight_returns_to_select_method':False}
    (production/'preflight_verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(f'Preflight verified: 9 arms, {files} evaluation files, {episodes} episodes; source/data/roster match production.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('production',type=Path);p.add_argument('preflight',type=Path)
    a=p.parse_args();verify(a.production.resolve(),a.preflight.resolve())
