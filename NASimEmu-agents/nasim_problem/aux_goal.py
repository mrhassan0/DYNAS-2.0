"""Auxiliary teacher-goal head support for the flat (non-hierarchical) baselines.

The flat nets (Invariant, Attention) have no goal slots, so with --llm_distill
they get an extra 8-way head on their pooled graph-level features that
predicts the LLM teacher's goal label. The head never selects actions; its
gradient only shapes the shared encoder. Net.load() drops its weights when a
checkpoint is loaded into a model built without it (plain evaluation).
With --llm_shaping, the goal this head predicts for a state stands in for
Pen-DHRL's active subgoal when choosing the shaping potential (main.py).

Teacher-dataset states are stored as graph_v2 tuples
(node_feats, edge_index, node_index, pos_index) without -augment_with_action.
graph_v2 is built from the matrix observation as
node_feats = [node_type | host_row] for the host rows (same order as the
matrix) followed by the subnet nodes (env_utils.convert_to_graph), so the
matrix observation the flat nets consume is recovered exactly, except for the
trailing action-result row, which their prepare_batch() discards anyway.
"""
from types import SimpleNamespace

import numpy as np
import torch


def flat_replay_action(force_action):
    """Decode recorded decisions; legacy action tensors pass through."""
    from config import config
    if getattr(config, 'flat_replay_recorded_stop', False) and force_action is not None:
        if not isinstance(force_action, tuple) or len(force_action) != 2:
            raise ValueError("Flat PPO replay requires recorded action and stop tensors")
        return force_action
    return force_action, None


def flat_termination(net, value, forced_stop):
    if forced_stop is not None:
        return forced_stop.to(value.device).bool().view(-1, 1)
    terminate = (value.detach() <= 0.).view(-1, 1)
    if net.force_continue:
        return torch.zeros_like(terminate)
    no_term = getattr(net, 'no_terminate_mask', None)
    if no_term is not None and len(no_term) == len(terminate):
        terminate &= ~torch.as_tensor(no_term, dtype=torch.bool, device=value.device).view(-1, 1)
    return terminate


def flat_raw_action(action, terminate):
    from config import config
    return (action.detach(), terminate.detach()) if getattr(config, 'flat_replay_recorded_stop', False) else action.detach()


def flat_cat_actions(actions):
    from config import config
    if getattr(config, 'flat_replay_recorded_stop', False):
        return tuple(torch.cat([a[k] for a in actions]) for k in (0, 1))
    return torch.cat(actions)


def matrix_potential_inputs(s_batch, device):
    """(batch, batch_ind, num_graphs) for llm_teacher.potential_functions from
    matrix observations (Invariant / Attention with --llm_shaping).

    The potentials read the graph_v2 layout: column 0 is the node type
    (0 = host) and HostVector fields start at column 1. A matrix observation
    holds the same host rows (plus the trailing action-result row), so drop
    that row and prepend a zero type column. Subnet nodes, which only graph_v2
    has, are masked out of every potential anyway, so both layouts give the
    same values."""
    xs = [torch.as_tensor(np.asarray(s, dtype=np.float32)[:-1]) for s in s_batch]
    x = torch.cat([torch.cat([torch.zeros(len(t), 1), t], dim=1) for t in xs]).to(device)
    batch_ind = torch.cat([torch.full((len(t),), i, dtype=torch.long) for i, t in enumerate(xs)]).to(device)
    return SimpleNamespace(x=x), batch_ind, len(xs)


def graph_obs_to_matrix(s, width):
    """graph_v2 tuple -> matrix observation of `width` columns (host rows +
    one placeholder result row). Missing trailing columns (the last-action
    one-hot of -augment_with_action) are zero, i.e. "no previous action"."""
    node_feats = np.asarray(s[0], dtype=np.float32)
    hosts = node_feats[node_feats[:, 0] == 0, 1:]          # host nodes, drop the node-type flag
    if hosts.shape[1] < width:
        from config import config
        from nasimemu.decision_context import pad_teacher_features
        hosts = pad_teacher_features(hosts, width, getattr(config, 'observation_context', False))
    elif hosts.shape[1] > width:
        raise ValueError(f"teacher state has {hosts.shape[1]} host features, model expects {width}")
    return np.concatenate([hosts, np.zeros((1, width), dtype=np.float32)])  # + placeholder result row


def teacher_batch_to_matrix(s_batch, width):
    """Convert a teacher batch for a matrix-observation net; matrix inputs pass through."""
    return [graph_obs_to_matrix(s, width) if isinstance(s, (tuple, list)) else s for s in s_batch]
