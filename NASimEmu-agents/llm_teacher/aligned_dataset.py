"""Transactional state pool and frozen exports for an input-aligned teacher.

The SQLite journal is authoritative while collecting/labeling. Standard paired
files are exported only after labeling, with READY written last. No old dataset
is appended to, relabeled in place, or silently substituted for Qwen outputs.
"""
from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import pickle
import sqlite3
import time
import zlib

import numpy as np

from nasimemu.decision_context import CONTEXT_VERSION, CONTEXT_WIDTH, GLOBAL_FEATURES, HOST_FEATURES
from .goal_ontology import GOAL_NAMES
from .prompt_templates import build_user_prompt
from .split_dataset import _episode_fraction
from .teacher_client import _label_with_prompt, summary_hash

PROTOCOL = 'qwen38-aligned-context-v2'
PROMPT_VERSION = 'aligned-context-v2'
ALIGNED_INSTRUCTIONS = '''
Choose the next feasible goal to improve environmental return, accounting for
action cost, remaining time, uncertainty, and detection. The decision_context
and per-host recent_* fields are observable features also supplied to students.
Fractions involving recent actions divide counts by 16. no_progress_fraction
divides steps without new observed discovery, access, or enumeration by the
episode step limit. If history_available is zero, history is unknown, not proof
that there were no failures. You receive no additional action history.
RECOVER_OR_REPLAN requires evidence of repeated failures or stalled observable
progress, and means choosing a feasible alternative, not repeating a failed
action or quitting automatically. ESCALATE_PRIVILEGE requires observed user
access; GAIN_INITIAL_ACCESS requires a reachable host without access. Prefer
useful novel progress over repeatedly inspecting already-known facts.
Consider REDUCE_DETECTION when observed detection pressure makes a less risky
action or target preferable; detection being enabled alone is insufficient.
Do not invent a wait action, hidden sensitive-host identity, or hidden topology.
The goal frequencies need not be equal. Never choose a goal to meet a quota.
Targets and horizon must be defensible from the supplied observations. Shorten
the suggested horizon when the situation is uncertain or little time remains.
'''


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    temp.replace(path)


def graph_hash(graph):
    h = hashlib.sha256()
    for i, arr in enumerate(graph):
        a = np.ascontiguousarray(arr, dtype='<f4' if i == 0 else '<i8')
        h.update(json.dumps(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def check_graph(graph):
    if len(graph) != 4:
        raise ValueError('Expected graph_v2 observation')
    x, edges, nodes, positions = map(np.asarray, graph)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Empty/non-finite graph features')
    if edges.ndim != 2 or edges.shape[0] != 2 or nodes.shape != (len(x), 2) or positions.shape != (len(x),):
        raise ValueError('Invalid graph layout')
    if not np.isfinite(nodes).all() or not np.isfinite(positions).all() or not np.isfinite(edges).all():
        raise ValueError('Non-finite graph indices')
    if edges.size and (edges.min() < 0 or edges.max() >= len(x)):
        raise ValueError('Out-of-range graph edge')


def decision_bucket(summary):
    c = summary['decision_context']
    hosts = summary['hosts']
    if any((h.get('ids_threshold') or 0) > 0 and (h.get('ids_level') or 0) >= .7 * h['ids_threshold'] for h in hosts):
        return 'detection_pressure'
    if c['consecutive_failure_fraction'] >= 3/16 or c['same_target_failure_fraction'] >= 3/16:
        return 'repeated_failures'
    if c['history_available'] and c['no_progress_fraction'] >= .05:
        return 'stalled_progress'
    if any(h['access'] == 'user' for h in hosts):
        return 'user_access'
    if c['elapsed_fraction'] >= .75:
        return 'late_episode'
    if c['elapsed_fraction'] == 0:
        return 'episode_start'
    if any(h['reachable'] and h['access'] == 'none' for h in hosts):
        return 'reachable_frontier'
    return 'other_progress'


def feasible(parsed, summary):
    goal = parsed['goal']; hosts = summary['hosts']; c = summary['decision_context']
    if goal == 'ESCALATE_PRIVILEGE' and not any(h['access'] == 'user' for h in hosts):
        return False, 'no_observed_user_access'
    if goal == 'GAIN_INITIAL_ACCESS' and not any(h['reachable'] and h['access'] == 'none' for h in hosts):
        return False, 'no_reachable_host_without_access'
    if goal == 'REDUCE_DETECTION' and not any((h.get('ids_level') or 0) > 0 for h in hosts):
        return False, 'no_observed_detection_pressure'
    if goal == 'RECOVER_OR_REPLAN' and (not c['history_available'] or not
            (c['recent_failure_fraction'] >= 2/16 or c['no_progress_fraction'] >= .01)):
        return False, 'no_observed_failure_or_stall_evidence'
    return True, None


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(str(path), timeout=60)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS candidates (
                key TEXT PRIMARY KEY, base_hash TEXT NOT NULL, episode TEXT NOT NULL,
                split TEXT NOT NULL, scenario TEXT NOT NULL, stage TEXT NOT NULL,
                policy TEXT NOT NULL, bucket TEXT NOT NULL, summary TEXT NOT NULL,
                state BLOB NOT NULL, provenance TEXT NOT NULL, label TEXT, valid INTEGER);
            CREATE INDEX IF NOT EXISTS base_hash_idx ON candidates(base_hash, split);
            CREATE INDEX IF NOT EXISTS valid_idx ON candidates(valid);
            CREATE TABLE IF NOT EXISTS completed_cells (cell TEXT PRIMARY KEY);
        ''')

    def add(self, graph, base, summary, episode, provenance, seed=3817):
        check_graph(graph)
        if not episode:
            raise ValueError('An episode identity is required')
        key = graph_hash(graph)
        split = 'test' if _episode_fraction(episode, seed) < .2 else 'train'
        meta = provenance['collection']
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)',
                (key, graph_hash(base), episode, split, Path(meta['scenario']).name,
                 meta['curriculum_stage'], meta['policy'], decision_bucket(summary),
                 json.dumps(summary, allow_nan=False), zlib.compress(pickle.dumps(graph, protocol=5), 3),
                 json.dumps(provenance, allow_nan=False)))
        return key

    def mark_cell(self, cell):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO completed_cells VALUES (?)', (cell,))

    def cell_done(self, cell):
        return bool(self.db.execute('SELECT 1 FROM completed_cells WHERE cell=?', (cell,)).fetchone())

    def remove_overlap(self):
        """Keep validation episodes intact; drop their matching train graphs."""
        with self.db:
            n = self.db.execute("DELETE FROM candidates WHERE split='train' AND base_hash IN (SELECT base_hash FROM candidates WHERE split='test')").rowcount
        return n

    def label_order(self, seed=3817):
        cells = defaultdict(list)
        for row in self.db.execute('SELECT key,scenario,stage,policy,bucket FROM candidates WHERE label IS NULL'):
            cells[tuple(row[k] for k in ('scenario', 'stage', 'policy', 'bucket'))].append(row['key'])
        queues = [deque(sorted(cells[cell], key=lambda k: hashlib.sha256(f'{seed}:{k}'.encode()).digest())) for cell in sorted(cells)]
        while queues:
            for q in list(queues):
                yield q.popleft()
                if not q:
                    queues.remove(q)

    def counts(self):
        return {'candidates': self.db.execute('SELECT count(*) FROM candidates').fetchone()[0],
                'attempted': self.db.execute('SELECT count(*) FROM candidates WHERE valid IS NOT NULL').fetchone()[0],
                'valid': self.db.execute('SELECT count(*) FROM candidates WHERE valid=1').fetchone()[0]}

    def label(self, key, model, host, timeout_s=180):
        row = self.db.execute('SELECT * FROM candidates WHERE key=?', (key,)).fetchone()
        summary = json.loads(row['summary'])
        prompt = build_user_prompt(summary) + '\n' + ALIGNED_INSTRUCTIONS
        record = _label_with_prompt(prompt, summary, model, host, timeout_s)
        if not record['valid'] and str(record.get('reject_reason', '')).startswith('api_error:'):
            raise ConnectionError(record['reject_reason'])
        if record['valid']:
            record['valid'], record['reject_reason'] = feasible(record['parsed_output'], summary)
        record.update(json.loads(row['provenance']))
        record.update(prompt_version=PROMPT_VERSION, observation_context_version=CONTEXT_VERSION,
                      state_hash=key, base_state_hash=row['base_hash'], episode_id=row['episode'],
                      split=row['split'], decision_bucket=row['bucket'], input_hash=summary_hash(summary))
        with self.db:
            self.db.execute('UPDATE candidates SET label=?,valid=? WHERE key=?', (json.dumps(record, allow_nan=False), int(record['valid']), key))
        return record

    def export(self, output, target):
        output = Path(output)
        if (output/'READY').exists():
            raise ValueError('Refusing to overwrite a frozen dataset')
        counts = self.counts()
        if counts['valid'] < target:
            raise ValueError(f'Only {counts["valid"]}/{target} valid labels; dataset not ready')
        goals = Counter(); cells = Counter(); splits = Counter(); buckets = Counter()
        episodes = defaultdict(set); bases = defaultdict(set)
        labels = output/'dataset.jsonl.tmp'; states = output/'dataset_states.pkl.tmp'
        with labels.open('w') as lf, states.open('wb') as sf, (output/'rejected.jsonl.tmp').open('w') as rejected:
            for row in self.db.execute('SELECT * FROM candidates WHERE label IS NOT NULL ORDER BY key'):
                r = json.loads(row['label'])
                if not r['valid']:
                    rejected.write(json.dumps(r, allow_nan=False)+'\n'); continue
                graph = pickle.loads(zlib.decompress(row['state'])); check_graph(graph)
                lf.write(json.dumps(r, allow_nan=False)+'\n'); pickle.dump(graph, sf, protocol=5)
                goals[(row['split'], r['parsed_output']['goal'])] += 1
                splits[row['split']] += 1; buckets[row['bucket']] += 1
                cells[(row['scenario'], row['stage'], row['policy'])] += 1
                episodes[row['split']].add(row['episode']); bases[row['split']].add(row['base_hash'])
            for f in (lf, sf, rejected):
                f.flush(); os.fsync(f.fileno())
        if not splits['train'] or not splits['test'] or episodes['train'] & episodes['test'] or bases['train'] & bases['test']:
            raise ValueError('Dataset split is empty or contains episode/base-state overlap')
        labels.replace(output/'dataset.jsonl'); states.replace(output/'dataset_states.pkl')
        (output/'rejected.jsonl.tmp').replace(output/'rejected.jsonl')
        manifest = {
            'protocol': PROTOCOL, 'status': 'complete', 'created_at': time.time(),
            'observation_context_version': CONTEXT_VERSION, 'context_width': CONTEXT_WIDTH,
            'context_features': list(GLOBAL_FEATURES + HOST_FEATURES),
            'teacher_history': 'Only compact features encoded in student observations; no hidden action sequence',
            'split_counts': dict(splits), 'decision_buckets': dict(buckets),
            'goal_counts': {s: {g: goals[s, g] for g in GOAL_NAMES} for s in ('train', 'test')},
            'coverage': [{'scenario': c[0], 'stage': c[1], 'policy': c[2], 'count': n} for c,n in sorted(cells.items())],
            'files': {n: digest(output/n) for n in ('dataset.jsonl', 'dataset_states.pkl', 'rejected.jsonl')},
            'goal_quotas': False, 'guarantees_better_return': False,
        }
        atomic_json(output/'dataset_manifest.json', manifest)
        (output/'READY').write_text(PROTOCOL+'\n')
        return manifest
