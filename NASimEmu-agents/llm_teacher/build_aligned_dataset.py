"""Prepare/run a resumable Qwen-only dataset job, independently of RL training.

Run from NASimEmu-agents with ../src on PYTHONPATH. A prepared job freezes its
source. Use that frozen package for the multi-hour run, as printed by prepare.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import urllib.request

from .aligned_dataset import ALIGNED_INSTRUCTIONS, Ledger, PROTOCOL, atomic_json, digest
from .collect_aligned_states import CLASSES, SCENARIOS, STAGES, collect_cell, discover_checkpoints, import_existing


def prepare(args):
    root = args.repo.resolve(); out = args.output.resolve()
    if out.exists():
        raise ValueError(f'Output exists: {out}; resume the frozen job instead of replacing it')
    checkpoints = discover_checkpoints(root)
    source_inputs = {}
    for p in sorted((root/'NASimEmu-agents/training_data/llm_state_pool').glob('*/dataset*')):
        if p.name in ('dataset.jsonl', 'dataset_states.pkl'):
            source_inputs[str(p)] = digest(p)
    if not source_inputs:
        raise ValueError('No reusable state pool found')
    out.mkdir(parents=True)
    for tree in ('NASimEmu-agents', 'src'):
        for p in (root/tree).rglob('*.py'):
            if any(s in ('wandb', 'training_data', '__pycache__', 'tests') for s in p.relative_to(root/tree).parts):
                continue
            dest = out/'source'/p.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    for name in SCENARIOS:
        dest = out/'source/scenarios'/name
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(root/'scenarios'/name, dest)
    source = {str(p.relative_to(out)): digest(p) for p in (out/'source').rglob('*') if p.is_file()}
    cfg = {'protocol': PROTOCOL, 'repo': str(root), 'created_at': time.time(),
           'target_valid': args.target, 'episodes_per_cell': args.episodes_per_cell,
           'episode_limit': 400, 'import_limit': 12000, 'model': 'qwen3.8:27b',
           'host': 'http://127.0.0.1:11435', 'num_ctx': 32768, 'max_collection_rounds': 3,
           'checkpoints': checkpoints, 'source_files': source, 'source_inputs': source_inputs,
           'prompt_sha256': __import__('hashlib').sha256(ALIGNED_INSTRUCTIONS.encode()).hexdigest(),
           'scenarios': list(SCENARIOS), 'stages': list(STAGES),
           'sampling': 'Round robin over scenario, stage, behavior policy and decision condition; no goal quotas',
           'split': 'Episode hash 80/20; train observations matching validation base graphs are removed before labeling',
           'training_started': False,
           'dependencies': {n: importlib.metadata.version(n) for n in ('torch','numpy','gym','torch-geometric')}}
    atomic_json(out/'job_manifest.json', cfg)
    atomic_json(out/'state.json', {'status': 'prepared', 'target_valid': args.target})
    print(f'Prepared {out}; target={args.target} accepted Qwen labels; no PPO training.')
    print(f'Run frozen package with PYTHONPATH={out}/source/NASimEmu-agents:{out}/source/src')


def verify(out, cfg):
    for path, expected in cfg['source_files'].items():
        if digest(out/path) != expected:
            raise ValueError(f'Frozen source changed: {path}')
    for path, expected in cfg['source_inputs'].items():
        if digest(path) != expected:
            raise ValueError(f'Reusable state-pool input changed: {path}')
    for ck in cfg['checkpoints'].values():
        if digest(ck['path']) != ck['sha256']:
            raise ValueError(f'Collector checkpoint changed: {ck["path"]}')
    for name in ('dataset.jsonl', 'dataset_states.pkl'):
        if (out/'READY').exists():
            manifest = json.loads((out/'dataset_manifest.json').read_text())
            if digest(out/name) != manifest['files'][name]:
                raise ValueError(f'Frozen dataset changed: {name}')


def preflight(cfg):
    with urllib.request.urlopen(cfg['host']+'/api/tags', timeout=10) as r:
        tags = json.load(r)
    model = next((m for m in tags.get('models', []) if m.get('name') == cfg['model']), None)
    if model is None:
        raise ValueError(f'Installed model {cfg["model"]} unavailable; no download or substitute is performed')
    return {k: model.get(k) for k in ('name', 'digest', 'size', 'details')}


def run(out):
    out = out.resolve(); cfg = json.loads((out/'job_manifest.json').read_text())
    verify(out, cfg)
    if (out/'READY').exists():
        print('Frozen dataset already complete; verified without relabeling.'); return
    if (out/'STOP').exists():
        raise InterruptedError('Dataset STOP marker is present')
    import fcntl
    lock = (out/'.dataset.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    import torch
    torch.set_num_threads(1)
    from . import teacher_client
    teacher_client.DEFAULT_NUM_CTX = cfg['num_ctx']
    model = preflight(cfg)
    previous_model = out/'teacher_model.json'
    if previous_model.exists() and json.loads(previous_model.read_text()).get('digest') != model.get('digest'):
        raise ValueError('Qwen model digest changed while resuming this job')
    atomic_json(previous_model, model)
    ledger = Ledger(out/'journal.sqlite3')
    def status(name, **extra):
        atomic_json(out/'state.json', {'status': name, 'updated_at': time.time(),
                    **ledger.counts(), 'target_valid': cfg['target_valid'], **extra})
    try:
        if not ledger.cell_done('__pool_sealed__'):
            status('collecting')
            import_existing(ledger, Path(cfg['repo']), cfg['import_limit'])
            i = 0; removed = 0
            # Extra collection is governed by unlabeled pool size, never returns
            # or desired goal counts. Complete all cells in each round.
            for collection_round in range(cfg['max_collection_rounds']):
                for scenario in cfg['scenarios']:
                    for stage in cfg['stages']:
                        for name in list(CLASSES) + ['random']:
                            status('collecting', current_cell=f'{scenario}:{stage}:{name}', collection_round=collection_round)
                            collect_cell(ledger, out/'source', name, scenario, stage,
                                cfg['checkpoints'].get(name), cfg['episodes_per_cell'],
                                cfg['episode_limit'], i, out/'STOP', collection_round)
                            i += 1
                removed += ledger.remove_overlap()
                has_next_round = bool(ledger.db.execute('SELECT 1 FROM completed_cells WHERE cell LIKE ? LIMIT 1', (f'%:round{collection_round+1}',)).fetchone())
                if ledger.counts()['candidates'] >= 1.5 * cfg['target_valid'] and not has_next_round:
                    break
            ledger.mark_cell('__pool_sealed__')
            atomic_json(out/'pool_audit.json', {'removed_train_overlap': removed, **ledger.counts()})
            print(f'[aligned] Pool sealed; removed {removed} train graphs overlapping validation.', flush=True)
        count = ledger.counts()
        if count['candidates'] < cfg['target_valid']:
            raise ValueError(f'Only {count["candidates"]} candidate states for {cfg["target_valid"]} valid labels')
        status('labeling'); started = time.monotonic(); initial = count['attempted']
        for key in ledger.label_order():
            if (out/'STOP').exists():
                raise InterruptedError('Dataset STOP requested')
            if ledger.counts()['valid'] >= cfg['target_valid']:
                break
            ledger.label(key, cfg['model'], cfg['host'])
            count = ledger.counts(); new = count['attempted'] - initial
            if new % 25 == 0 or new == 1:
                rate = new / max(1., time.monotonic()-started) * 3600
                status('labeling', attempts_per_hour=rate)
                print(f'[aligned] {count}; attempts/hour={rate:.1f}', flush=True)
                if shutil.disk_usage(out).free < 2*1024**3:
                    raise RuntimeError('Less than 2 GiB free disk; stopped with resumable journal intact')
            if count['attempted'] >= 100 and count['valid'] / count['attempted'] < .5:
                raise RuntimeError('More than half of Qwen labels rejected; inspect journal before spending the remaining budget')
        # Require actual state coverage for each network/scenario/stage.
        for scenario in cfg['scenarios']:
            for stage in cfg['stages']:
                for name in CLASSES:
                    n = ledger.db.execute('SELECT count(*) FROM candidates WHERE scenario=? AND stage=? AND policy=? AND valid=1', (scenario,stage,name)).fetchone()[0]
                    if n == 0:
                        raise ValueError(f'No valid labels for {scenario}/{stage}/{name}; dataset not ready')
        status('exporting')
        result = ledger.export(out, cfg['target_valid'])
        status('complete', split_counts=result['split_counts'])
        print('[aligned] COMPLETE; paired files frozen and READY written.', flush=True)
    except BaseException as e:
        status('stopped' if isinstance(e, (InterruptedError, KeyboardInterrupt, SystemExit)) else 'failed', error=str(e))
        raise
    finally:
        ledger.db.close(); lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('output', type=Path)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument('--target', type=int, default=12000)
    p.add_argument('--episodes-per-cell', type=int, default=10)
    p = sub.add_parser('run'); p.add_argument('output', type=Path)
    p = sub.add_parser('status'); p.add_argument('output', type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.command == 'prepare':
        if args.target <= 0 or args.episodes_per_cell <= 0:
            parser.error('Positive target and episode budget required')
        prepare(args)
    elif args.command == 'run':
        run(args.output)
    else:
        print((args.output/'state.json').read_text())


if __name__ == '__main__':
    main()
