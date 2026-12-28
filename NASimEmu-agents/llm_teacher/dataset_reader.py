"""Reads back a dataset written by dataset_writer.py, keeping only
`valid=True` records (Sec 15.7 -- rejected records stay on disk for audit but
must never be trained against)."""
import json
import os

from .goal_ontology import GOAL_INDEX
from .dataset_writer import DATASET_JSONL_NAME, DATASET_STATES_NAME, load_states


def restore_previous_action(graph, record, runtime):
    """Restore flat rollout action columns before trailing context features.

    The shared graph stores the common observation; the exact previous action
    is recorded separately. PendHRL, which does not request action augmentation,
    consumes the common graph directly. Legacy unknown history stays explicit.
    """
    if not record.get('observation_context_version') or not getattr(runtime, 'augment_with_action', False):
        return graph
    import numpy as np
    from nasimemu.decision_context import runtime_context_width, pad_teacher_features
    CONTEXT_WIDTH=runtime_context_width()
    width = runtime.node_dim
    x = np.asarray(graph[0])
    if width - x.shape[1] != runtime.action_dim:
        raise ValueError('Aligned teacher graph/action feature dimensions do not match the student')
    x = pad_teacher_features(x, width, True)
    previous = record.get('observed_previous_action')
    if previous is not None:
        action_id = previous['action_id']
        if not isinstance(action_id, int) or not 0 <= action_id < runtime.action_dim:
            raise ValueError('Invalid recorded previous-action identifier')
        matches = (np.asarray(graph[2]) == np.asarray(previous['target'])).all(axis=1) & (x[:, 0] == 0)
        if matches.sum() != 1:
            raise ValueError('Recorded previous-action target missing from student graph')
        x[matches, width - CONTEXT_WIDTH - runtime.action_dim + action_id] = 1.
    return (x, *graph[1:])


def load_dataset(dataset_dir, split=None):
    """
    Returns a list of dicts: {"s_true": <graph observation>, "goal_idx": int,
    "confidence": float, "goal_name": str}, one per valid record.

    split: None (all valid records, default -- unchanged behavior) or
    "train"/"test" to filter by the field llm_teacher/split_dataset.py stamps
    onto every record. Requesting a split on a dataset that was never run
    through split_dataset.py raises, rather than silently returning an
    unsplit set that looks split (Sec 15.8: never let train/test evidence be
    ambiguous about whether a real split happened).
    """
    jsonl_path = os.path.join(dataset_dir, DATASET_JSONL_NAME)
    states_path = os.path.join(dataset_dir, DATASET_STATES_NAME)
    if not os.path.exists(jsonl_path) or not os.path.exists(states_path):
        raise FileNotFoundError(
            f"No LLM-teacher dataset found under {dataset_dir} "
            f"(expected {DATASET_JSONL_NAME} + {DATASET_STATES_NAME}). "
            f"Run llm_teacher/label_states.py first."
        )
    manifest_path = os.path.join(dataset_dir, 'dataset_manifest.json')
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        if manifest.get('observation_context_version') and (manifest.get('status') != 'complete' or not os.path.exists(os.path.join(dataset_dir, 'READY'))):
            raise ValueError('Aligned teacher dataset has not completed its frozen export')

    states = load_states(states_path)

    records = []
    with open(jsonl_path) as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("valid"):
                continue
            if split is not None:
                if "split" not in rec:
                    raise ValueError(
                        f"{jsonl_path} has no 'split' field -- run "
                        f"`python -m llm_teacher.split_dataset` before requesting split={split!r}."
                    )
                if rec["split"] != split:
                    continue
            parsed = rec["parsed_output"]
            if getattr(__import__('config').config,'td_decision_v6',False):
                from .task_contract import CONTRACT,validate
                if manifest.get('annotation_contract')!=CONTRACT or not validate(parsed,rec['state_summary'])[0]:
                    raise ValueError('Dataset does not implement the six-task/two-annotation contract')
            contract = rec.get('observation_context_version', 0)
            if contract and not os.path.exists(manifest_path):
                raise ValueError('Aligned teacher dataset is missing its frozen manifest')
            from config import config
            from nasimemu.decision_context import runtime_context_version
            expected = runtime_context_version() if getattr(config, 'observation_context', False) else 0
            if contract != expected:
                raise ValueError(f'Teacher context version {contract} does not match student context version {expected}; use the matching --observation_context setting and dataset')
            goal_name = parsed["goal"]
            records.append({
                "s_true": restore_previous_action(states[idx], rec, config),
                "goal_idx": GOAL_INDEX[goal_name],
                "goal_name": goal_name,
                "confidence": float(parsed.get("confidence", 1.0)),
                **({'modifiers':([float(rec.get('teacher_annotations',{}).get(k,False)) for k in ('risk_management','recovery')]+[float('teacher_annotations' in rec)]*2)
                    if manifest.get('modifier_contract')=='planning-constraints-v1' else [float(parsed['risk_management']),float(parsed['recovery'])]}
                    if getattr(config,'td_decision_v6',False) else {}),
            })
    return records
