"""Collect observable decisions from frozen policies; never calls PPO/update."""
from collections import Counter
import itertools
import hashlib
import heapq
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch

from config import config
from nasimemu.decision_context import DecisionContext
from nasimemu.env import NASimEmuEnv
from nasimemu.env_utils import convert_to_graph
from nasimemu.nasim.envs.host_vector import HostVector
from .aligned_dataset import decision_bucket, digest, graph_hash
from .label_states import _build_dhrl_net
from .state_summarizer import summarize_state

SCENARIOS = ('corp_100hosts_dynamic.v2.yaml', 'corp_100hosts_dynamic_varA.v2.yaml', 'corp_100hosts_dynamic_varB.v2.yaml')
STAGES = {'baseline': 0, 'medium_difficulty': 70, 'full_difficulty': 140}
CLASSES = {'pendhrl': 'NASimNetDHRL', 'gnn': 'NASimNetGNN_MAct',
           'invariant': 'NASimNetInvMAct', 'attention': 'NASimNetXAttMAct'}


def iter_paired(directory):
    """Stream old list-frame and per-state-frame files with strict alignment."""
    directory = Path(directory)
    def states():
        with (directory/'dataset_states.pkl').open('rb') as f:
            size = f.seek(0, 2); f.seek(0)
            while f.tell() < size:
                try:
                    obj = pickle.load(f)
                except (EOFError, pickle.UnpicklingError) as exc:
                    raise ValueError(f'Truncated state frame in {directory}') from exc
                if isinstance(obj, list):
                    yield from obj
                else:
                    yield obj
    sentinel = object()
    with (directory/'dataset.jsonl').open() as f:
        for line, state in itertools.zip_longest(f, states(), fillvalue=sentinel):
            if line is sentinel or state is sentinel:
                raise ValueError(f'Label/state count mismatch in {directory}')
            if not line.strip():
                raise ValueError(f'Blank label line in {directory}')
            yield json.loads(line), state


def import_existing(ledger, root, max_records=12000):
    # This initializes HostVector's schema for the shared action/feature space.
    env = NASimEmuEnv(str(root/'scenarios'/SCENARIOS[0]), seed=3817)
    base_width = env.reset().shape[1]; env.close()
    sources = sorted((root/'NASimEmu-agents/training_data/llm_state_pool').glob('*/dataset.jsonl'))
    per_source = max_records // max(1, len(sources))
    for labels in sources:
        directory = labels.parent; cell = 'import:'+directory.name
        if ledger.cell_done(cell):
            continue
        source_digest = digest(labels)
        # Hash-reservoir sampling avoids retaining only a shard's first episodes.
        # Exhausting the stream also verifies label/state alignment throughout.
        reservoir = []
        for index, (record, graph) in enumerate(iter_paired(directory)):
            meta = record.get('collection') or {}
            if Path(str(meta.get('scenario', ''))).name not in SCENARIOS or meta.get('curriculum_stage') not in STAGES:
                continue
            rank = int.from_bytes(hashlib.sha256(f'{directory.name}:{index}:3817'.encode()).digest(), 'big')
            item = (-rank, index, record, graph)
            if len(reservoir) < per_source:
                heapq.heappush(reservoir, item)
            elif rank < -reservoir[0][0]:
                heapq.heapreplace(reservoir, item)
        kept = 0
        for _, _, record, graph in sorted(reservoir, reverse=True):
            meta = record['collection']
            x = np.asarray(graph[0]); hosts = x[x[:, 0] == 0, 1:]
            if hosts.shape[1] != base_width:
                raise ValueError(f'Old pool host width {hosts.shape[1]} != current schema {base_width}')
            raw = np.concatenate([hosts, np.zeros((1, base_width), dtype=np.float32)])
            step = int((record.get('state_summary') or {}).get('step', 0))
            context = DecisionContext(raw, 400, step=step, history_available=False)
            summary = context.add_to_summary(summarize_state(raw, step, 400))
            provenance = {'collection': dict(meta, policy='legacy_pool', source_policy=meta.get('policy')),
                          'trigger': record.get('trigger'), 'source_shard': directory.name,
                          'history_provenance': 'Unavailable: old reward-sign success flags are not reused',
                          'observed_previous_action': None,
                          'source_dataset_sha256': source_digest}
            ledger.add(context.append_graph(graph), graph, summary, 'legacy:'+str(record['episode_id']), provenance)
            kept += 1
        ledger.mark_cell(cell)
        print(f'[aligned-pool] imported {directory.name}: {kept} states (history marked unavailable)', flush=True)


def discover_checkpoints(root):
    """Choose by completed training step, never by held-out test outcomes."""
    found = {}
    for p in sorted((root/'NASimEmu-agents/wandb').glob('offline-run-*/files/model_best.pt')):
        obj = torch.load(p, map_location='cpu', weights_only=False)
        state = obj.get('state_dict', obj)
        if obj.get('observation_context_version'):
            continue
        if 'goal_bank' in state:
            name = 'pendhrl'
        elif any(k.startswith('gnn.') for k in state):
            name = 'gnn'
        elif any(k.startswith('xatt.') for k in state):
            name = 'attention'
        elif 'inner.0.weight' in state:
            name = 'invariant'
        else:
            continue
        training = obj.get('training_state') or {}
        # Prefer a fully trained plain PendHRL collector when available.
        plain_pend = name == 'pendhrl' and not (training.get('run_config') or {}).get('llm_distill')
        rank = (int(plain_pend), int(training.get('step') or 0), p.parent.parent.name)
        if name not in found or rank > found[name][0]:
            found[name] = (rank, p)
    if set(found) != set(CLASSES):
        raise ValueError(f'Missing collector checkpoint architectures: {set(CLASSES)-set(found)}')
    return {k: {'path': str(v[1].resolve()), 'sha256': digest(v[1])} for k,v in found.items()}


def build_collector(model, scenario, checkpoint, episode_limit):
    _build_dhrl_net(str(scenario), episode_limit)
    config.observation_context = False
    config.aux_goal_head = False
    config.flat_replay_recorded_stop = False
    config.dhrl_goal_success = False
    config.dhrl_worker_goal_reward = 0.
    config.dhrl_worker_goal_credit = 0.
    config.dhrl_replay_true_switch = False
    config.dhrl_replay_recorded_stop = False
    config.mp_iterations = 3 if model == 'pendhrl' else 2
    probe = NASimEmuEnv(str(scenario), seed=3817, augment_with_action=model != 'pendhrl')
    config.node_dim = probe.reset().shape[1] + 1; probe.close()
    from nasim_problem import nasim_config
    net = getattr(nasim_config, CLASSES[model])()
    net.load(checkpoint)
    net.train()
    return net


def collect_cell(ledger, root, model, scenario, stage, checkpoint, episodes=10, episode_limit=400, cell_index=0, stop=None, collection_round=0):
    cell = f'{scenario}:{stage}:{model}:round{collection_round}'
    if ledger.cell_done(cell):
        return
    net = None if model == 'random' else build_collector(model, root/'scenarios'/scenario, checkpoint['path'], episode_limit)
    for episode in range(episodes):
        if stop and stop.exists():
            raise InterruptedError('Dataset STOP requested')
        seed = 200000 + cell_index*1000 + episode
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        env = NASimEmuEnv(str(root/'scenarios'/scenario), step_limit=episode_limit,
                          observation_format='graph_v2' if model in ('pendhrl', 'gnn', 'random') else 'matrix',
                          augment_with_action=model not in ('pendhrl', 'random'), seed=seed,
                          training_mode=True, curriculum_total_epochs=200)
        try:
            env.reset(); env.set_epoch(STAGES[stage]); state = env.reset()
            actual = env.get_curriculum_info()
            if not actual or actual['name'] != stage:
                raise ValueError(f'Collector curriculum mismatch: {actual}, expected {stage}')
            context = DecisionContext(env.s_raw, episode_limit)
            force_continue = bool(episode % 2)
            if net is not None:
                net.reset_state(); net.set_force_continue(force_continue)
            per_bucket = Counter()
            previous_bucket = None
            for step in range(episode_limit):
                graph = convert_to_graph(env.s_raw, env.subnet_graph, version=2)
                summary = context.add_to_summary(summarize_state(env.s_raw, step, episode_limit))
                bucket = decision_bucket(summary)
                if per_bucket[bucket] < 12 and (step % 8 == 0 or bucket != previous_bucket):
                    provenance = {'collection': {'scenario': scenario, 'curriculum_stage': stage,
                                  'policy': model, 'seed': seed, 'episode': episode,
                                  'collection_round': collection_round,
                                  'checkpoint': checkpoint['path'] if checkpoint else None,
                                  'checkpoint_sha256': checkpoint['sha256'] if checkpoint else None,
                                  'force_continue': force_continue},
                                  'trigger': bucket, 'history_provenance': 'Observed action-result success bit; no reward-sign inference'}
                    provenance['observed_previous_action'] = context.last_action
                    ledger.add(context.append_graph(graph), graph, summary, f'fresh:{scenario}:{stage}:{model}:{seed}', provenance)
                    per_bucket[bucket] += 1
                previous_bucket = bucket
                if net is None:
                    hosts = [HostVector(row) for row in env.s_raw[:-1]]
                    visible = [h.address for h in hosts if bool(h.discovered) and bool(h.reachable)]
                    if not visible:
                        break
                    action = (tuple(random.choice(visible)), random.randrange(len(env.action_list)))
                else:
                    with torch.no_grad():
                        actions, _, _, _ = net([state])
                    action = actions[0]
                state, reward, done, info = env.step(action)
                if done:
                    break  # env already reset; never join histories across episodes
                context.advance(info['s_raw'], action, step+1)
                if stop and stop.exists():
                    raise InterruptedError('Dataset STOP requested')
        finally:
            env.close()
    ledger.mark_cell(cell)
    print(f'[aligned-pool] collected {cell}: {episodes} episodes; totals {ledger.counts()}', flush=True)
