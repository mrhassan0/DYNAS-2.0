#!/usr/bin/env python3
"""Independently verify exported pilot cue parity and canonical split isolation."""
import json
import importlib.util
from collections import Counter
from pathlib import Path
import pickle
import re
import shutil
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_coverage_v4_pilot'
sys.path = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parent]
sys.path[:0] = [str(OUT/'source/NASimEmu-agents'), str(OUT/'source/src')]

import numpy as np
from llm_teacher import coverage_contract as c
from llm_teacher.aligned_dataset import atomic_json, digest, graph_hash
from llm_teacher.collect_aligned_states import iter_paired, SCENARIOS
from llm_teacher.coverage_pilot import verify
from llm_teacher.teacher_client import summary_hash
from nasimemu.decision_context import GLOBAL_FEATURES, HOST_FEATURES
from nasimemu.env import NASimEmuEnv
from nasimemu.nasim.envs.host_vector import HostVector


def main():
    cfg = verify(OUT)
    probe = NASimEmuEnv(str(Path(cfg['repo'])/'scenarios'/SCENARIOS[0]), seed=480000)
    width = probe.reset().shape[1]; probe.close()
    manifest = json.loads((OUT/'dataset_manifest.json').read_text())
    teacher = json.loads((OUT/'teacher_model.json').read_text())
    server_log = (OUT/'qwen-server.log').read_text()
    assert not re.search(r'truncated\s*=\s*[1-9]', server_log), 'Teacher context truncation detected'
    # Keep the acquisition/prompt freeze immutable. Use the separately tested
    # strict audit reference, where access loss cannot count as new progress.
    reference_path = ROOT/'NASimEmu-agents/llm_teacher/coverage_contract.py'
    spec = importlib.util.spec_from_file_location('llm_teacher.coverage_contract_verified', reference_path)
    reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)
    shutil.copy2(reference_path, OUT/'execution_reference.py')
    for name, expected in manifest['files'].items():
        assert digest(OUT/name) == expected, name
    episodes = {'train': set(), 'test': set()}; instances = {'train': set(), 'test': set()}
    bases = {'train': set(), 'test': set()}; hashes = set(); count = 0
    witnessed = Counter(); denominators = Counter(); chosen_witnesses = Counter(); chosen_denominators = Counter()
    db = sqlite3.connect('file:'+str(OUT/'pilot.sqlite3')+'?mode=ro', uri=True)
    execution_rows = []
    target_rows = []
    for record, graph in iter_paired(OUT):
        s = record['state_summary']; x, _, nodes, _ = graph
        assert record['valid'] and c.validate(record['parsed_output'], s)[0]
        assert record['model'] == cfg['model'] and record['model_digest'] == teacher['digest']
        assert json.loads(record['raw_output']) == record['parsed_output']
        assert reference.validate(record['parsed_output'], s)[0]
        assert reference.prompt(s) == c.prompt(s), 'Audit reference must not alter the frozen teacher prompt'
        assert record['input_hash'] == summary_hash(s)
        assert record['state_hash'] == graph_hash(graph)
        assert record['state_hash'] not in hashes
        hashes.add(record['state_hash'])
        assert x.shape[1] == 1+width+c.WIDTH
        base = (x[:, :1+width], *graph[1:])
        assert record['base_state_hash'] == graph_hash(base)
        assert not s['recent_actions']
        for h in s['hosts']:
            addr = tuple(map(int, h['addr'].split('.')))
            match = (nodes == addr).all(axis=1) & (x[:, 0] == 0)
            assert match.sum() == 1
            row = x[match][0]; hv = HostVector(row[1:1+width])
            assert hv.discovered
            assert hv.vector[hv._detection_threshold_idx] == 0 and 'ids_threshold' not in h
            assert float(hv.value) == h['observed_value']
            assert float(hv.vector[hv._detection_level_idx]) == h['ids_level']
            assert float(hv.vector[hv._detection_multiplier_idx]) == h['observed_monitoring_multiplier']
            assert bool(hv.reachable) == h['reachable']
            assert int(hv.access) == {'none':0,'user':1,'root':2}[h['access']]
            for key in ('os', 'services', 'processes'):
                assert sorted(k for k,v in getattr(hv,key).items() if v) == h[key]
            context = [s['decision_context'][k] for k in GLOBAL_FEATURES]+[h[k] for k in HOST_FEATURES]+[h[k] for k in c.EXTRA_FEATURES]
            assert np.allclose(row[-c.WIDTH:], context, atol=1e-7)
        split = record['split']; episodes[split].add(record['episode_id'])
        instances[split].add(record['instance_id']); bases[split].add(record['base_state_hash'])
        assert Path(record['collection']['scenario']).name in SCENARIOS
        assert 480000 <= record['collection']['seed'] < 501000
        future = json.loads(db.execute('SELECT future FROM candidates WHERE key=?', (record['state_hash'],)).fetchone()[0])
        outcomes = {}; chosen = record['parsed_output']; chosen_denominators[chosen['goal']] += 1
        chosen_completed = False
        for g, targets in s['candidate_targets'].items():
            if not targets:
                continue
            denominators[g] += 1; matches = []
            for target in targets:
                for j, transition in enumerate(future):
                    first = future[0]; previous = record.get('observed_previous_action')
                    changed = bool(previous is not None and (first['target'] != '.'.join(map(str, previous['target'])) or first['action_id'] != previous['action_id']))
                    if reference.completion(s, transition['summary'], g, target, first['target'], changed):
                        matches.append({'target':target, 'steps':j+1})
                        if g == chosen['goal'] and target == chosen['target_host'] and j+1 <= chosen['horizon']:
                            # Require action on the selected target as well as
                            # an outcome inside its chosen horizon.
                            chosen_completed |= any(t['target'] == target for t in future[:j+1])
                        break
            outcomes[g] = matches; witnessed[g] += bool(matches)
        chosen_witnesses[chosen['goal']] += chosen_completed
        target_rows.append((record['state_hash'], record['split'], c.GOAL_NAMES.index(chosen['goal']),
                            [g in chosen['feasible_goals'] for g in c.GOAL_NAMES],
                            chosen['target_host'], chosen['horizon'], chosen['confidence']))
        execution_rows.append({'state_hash':record['state_hash'], 'behavioral_outcomes':outcomes,
                               'selected_target_outcome_within_chosen_horizon':chosen_completed,
                               'limitation':'Behavioral observations only, not teacher-conditioned success or causal attribution'})
        count += 1
    assert episodes['train'] and episodes['test']
    assert not episodes['train'] & episodes['test']
    assert not instances['train'] & instances['test']
    assert not bases['train'] & bases['test']
    assert count == manifest['valid_states']
    assert not (OUT/'READY').exists()
    db.close()
    with (OUT/'execution_audit_verified.jsonl').open('w') as f:
        for row in execution_rows:
            f.write(json.dumps(row)+'\n')
    np.savez_compressed(OUT/'teacher_targets.npz',
        state_hash=np.asarray([r[0] for r in target_rows]),
        split=np.asarray([r[1] for r in target_rows]),
        primary_goal_index=np.asarray([r[2] for r in target_rows], dtype=np.int64),
        feasible_goal_indicator=np.asarray([r[3] for r in target_rows], dtype=np.bool_),
        target_host=np.asarray([r[4] for r in target_rows]),
        horizon=np.asarray([r[5] for r in target_rows], dtype=np.int64),
        primary_confidence=np.asarray([r[6] for r in target_rows], dtype=np.float32),
        goal_names=np.asarray(c.GOAL_NAMES))
    atomic_json(OUT/'teacher_targets_contract.json', {
        'row_order':'Exact same order as dataset.jsonl and dataset_states.pkl',
        'feasible_goal_indicator':'Boolean membership in the Qwen-authored list; not normalized probabilities',
        'zero_membership':'Not listed by Qwen; does not independently prove infeasibility',
        'primary_confidence':'Applies only to the primary choice, not all feasible alternatives',
        'training_ready':False,
        'required_future_work':'An explicit compatible loss/runtime integration; existing CE reader uses only primary goals',
        'file_sha256':digest(OUT/'teacher_targets.npz')})
    execution = {g:{'behavioral_positive':witnessed[g], 'eligible_states':denominators[g],
                     'selected_target_outcome_in_horizon':chosen_witnesses[g], 'primary_states':chosen_denominators[g]}
                 for g in c.GOAL_NAMES}
    atomic_json(OUT/'verified_execution_summary.json', {'goals':execution, 'reference_sha256':digest(reference_path),
               'note':'Strict reference counts only increasing access as progress. Acquisition/prompt freeze unchanged.'})
    verdict = {
        'input_and_split_integrity':'passed', 'training_ready':False,
        'eight_primary_goals_in_both_splits':all(manifest['primary_counts'][s].get(g,0)>0 for s in ('train','test') for g in c.GOAL_NAMES),
        'eight_feasible_goals_in_both_splits':all(manifest['feasible_counts'][s].get(g,0)>0 for s in ('train','test') for g in c.GOAL_NAMES),
        'missing_primary_by_split':{s:[g for g in c.GOAL_NAMES if not manifest['primary_counts'][s].get(g,0)] for s in ('train','test')},
        'missing_feasible_by_split':{s:[g for g in c.GOAL_NAMES if not manifest['feasible_counts'][s].get(g,0)] for s in ('train','test')},
        'next_dataset_step':'Resolve remaining primary-choice overlap/rarity before scaling single-label collection; alternatively explicitly design feasible-set supervision using the preserved Qwen annotations.',
        'restriction':'Feasible annotations are not extra primary labels; no synthetic relabeling or equal-frequency quotas',
        'runtime_work':'New context and success rules are dataset-only; matched runtime integration remains future work'}
    atomic_json(OUT/'coverage_verdict.json', verdict)
    result = {'status':'passed', 'verified_valid_states':count,
              'teacher_student_cue_parity':'all exported host/global/extra fields checked',
              'private_thresholds':0, 'episode_overlap':0, 'scenario_instance_overlap':0,
              'teacher_context_truncations':0, 'qwen_model_digest':teacher['digest'],
              'base_observation_overlap':0, 'training_ready':False,
              'execution_reference_sha256':digest(reference_path),
              'verified_execution_file_sha256':digest(OUT/'execution_audit_verified.jsonl'),
              'verified_execution_summary_sha256':digest(OUT/'verified_execution_summary.json'),
              'teacher_targets_sha256':digest(OUT/'teacher_targets.npz'),
              'coverage_verdict_sha256':digest(OUT/'coverage_verdict.json'),
              'dataset_manifest_sha256':digest(OUT/'dataset_manifest.json')}
    atomic_json(OUT/'independent_audit.json', result)
    report_path = OUT/'REPORT.md'; marker = '\n## Independently verified behavioral outcomes\n'
    text = report_path.read_text().split(marker)[0]
    text += marker+'\nThese strict counts supersede the preliminary behavior-witness column above. Access loss is not progress. Selected-target outcomes also require an action on that target and completion within Qwen\'s horizon. They remain observations of collector behavior, not teacher-conditioned success rates.\n\n'
    text += '| Goal | Strict behavior witnesses / eligible | Selected-target outcomes / primary states |\n|---|---:|---:|\n'
    for g, v in execution.items():
        text += f'| {g} | {v["behavioral_positive"]}/{v["eligible_states"]} | {v["selected_target_outcome_in_horizon"]}/{v["primary_states"]} |\n'
    text += '\n## Dataset verdict\n\nInput alignment and split isolation pass. This is a diagnostic pilot, not a training-ready replacement.\n\n'
    for s in ('train','test'):
        text += f'Missing primary labels in {s}: '+', '.join(verdict['missing_primary_by_split'][s])+'.\n\n'
    text += verdict['next_dataset_step']+' Feasible annotations must not be counted as primary training examples. More samples with the same primary-choice behavior will not automatically close these gaps.\n'
    report_path.write_text(text)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
