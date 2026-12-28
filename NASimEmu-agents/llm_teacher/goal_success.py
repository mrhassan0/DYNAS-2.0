"""
Observable success conditions for the 8 semantic goals (goal_ontology.GOAL_NAMES),
used by NASimNetDHRL with --dhrl_goal_success / --dhrl_worker_goal_reward.

A goal succeeds on a transition s -> s' when the agent's OWN observation shows new
progress of that kind. Every condition is a strict increase of a per-graph count, so
repeating a scan or re-achieving something already done earns nothing. Only fields
the network already reads are used (same "+1 column offset" convention as
potential_functions.py / NASimNetDHRL._aggregate_ids_features); no hidden state
(true host value, true IDS level) is touched.

  DISCOVER_SUBNET        more hosts discovered
  ENUMERATE_HOST         more service/process facts known (number of set bits)
  GAIN_INITIAL_ACCESS    more hosts with user-or-root access
  ESCALATE_PRIVILEGE     more root hosts while the user-or-root count is unchanged
                         (an already-accessed host was raised to root)
  PIVOT                  more hosts flagged reachable
  CAPTURE_SENSITIVE_HOST more root hosts (any route; the observation does not show
                         which hosts are sensitive, matching potential_functions.py)
  REDUCE_DETECTION       the TOTAL observed detection level over discovered hosts fell.
                         A newly discovered host only adds to the total, so this fires
                         only when a known host's observed level dropped (a mean would
                         also drop when a 0-detection host is discovered). The observed
                         level only refreshes when an action on a host succeeds, so this
                         is rarely observable.
  RECOVER_OR_REPLAN      any of the progress events above. NASimNetDHRL only allows
                         this goal after a stall (no progress for goal_horizon steps),
                         so it means "get unstuck: make progress of any kind".
"""

import torch
from torch_scatter import scatter

from nasimemu.nasim.envs.host_vector import HostVector
from .goal_ontology import GOAL_INDEX, GOAL_NAMES

# Bump whenever a success rule changes; checkpoints record it and resume refuses a mismatch.
# 1 = first version (mean detection), 2 = total observed detection (2026-11-15).
GOAL_SUCCESS_VERSION = 2
GOAL_CREDIT_VERSION = 1
N_COUNTS = 6  # discovered, info bits, user-or-root, root, reachable, total observed detection
RECOVER_IDX = GOAL_INDEX["RECOVER_OR_REPLAN"]


def _col(x, idx):
    return x[:, 1 + idx]


def progress_counts(batch_x, batch_ind, num_graphs):
    """Per-graph progress counts [num_graphs, N_COUNTS] of a graph observation batch
    (batch.x / batch_ind exactly as NASimNetDHRL.prepare_batch builds them)."""
    x = batch_x
    from config import config
    if getattr(config,'td_decision_v6',False):
        result=[]
        for i in range(num_graphs):
            h=x[(batch_ind==i)&(x[:,0]==0)]
            subnet=h[:,1+HostVector._subnet_address_idx:1+HostVector._host_address_idx].argmax(dim=1)
            access=h[:,1+HostVector._access_idx]
            priority=h[:,1+HostVector._value_idx]>0
            info=(h[:,1+HostVector._os_start_idx:1+HostVector._process_start_idx+HostVector.num_processes]>0).sum()
            result.append(torch.stack([subnet.unique().numel()*x.new_ones(()),info,
                (access>=1).sum(),((access>=2)&~priority).sum(),
                subnet[access>=1].unique().numel()*x.new_ones(()),((access>=2)&priority).sum()]))
        return torch.stack(result).float()
    host = (x[:, 0] == 0).float()
    discovered = (_col(x, HostVector._discovered_idx) > 0).float() * host
    access = _col(x, HostVector._access_idx)
    lo = 1 + HostVector._service_start_idx
    hi = 1 + HostVector._process_start_idx + HostVector.num_processes
    info_bits = (x[:, lo:hi] > 0).float().sum(dim=1) * host
    user_or_root = (access >= 1).float() * host
    root = (access >= 2).float() * host
    reachable = (_col(x, HostVector._reachable_idx) > 0).float() * host
    detection = _col(x, HostVector._detection_level_idx) * discovered

    def tot(v):
        return scatter(v, batch_ind, dim=0, dim_size=num_graphs, reduce="sum")

    return torch.stack([tot(discovered), tot(info_bits), tot(user_or_root), tot(root), tot(reachable),
                        tot(detection)], dim=1)


def success_events(prev, cur):
    """Bool [num_graphs, 8] (GOAL_NAMES order): which goals the transition prev -> cur achieved."""
    d = cur - prev
    from config import config
    if getattr(config,'td_decision_v6',False):
        gain=d[:,2]>.5;entered=d[:,4]>.5
        pivot=gain&entered&(prev[:,4]>.5)
        events=torch.stack([d[:,0]>.5,d[:,1]>.5,gain&~pivot,(d[:,3]>.5)&~gain,
                            pivot,(d[:,5]>.5)&~gain],dim=1)
        return torch.cat([events,torch.zeros_like(events[:,:1]),events.any(dim=1,keepdim=True)],dim=1)
    disc = d[:, 0] > 0.5
    enum = d[:, 1] > 0.5
    gain = d[:, 2] > 0.5
    root_up = d[:, 3] > 0.5
    pivot = d[:, 4] > 0.5
    reduce_det = d[:, 5] < -1e-6
    progress = disc | enum | gain | root_up | pivot | reduce_det
    ev = {
        "DISCOVER_SUBNET": disc,
        "ENUMERATE_HOST": enum,
        "GAIN_INITIAL_ACCESS": gain,
        "ESCALATE_PRIVILEGE": root_up & ~gain,
        "PIVOT": pivot,
        "CAPTURE_SENSITIVE_HOST": root_up,
        "REDUCE_DETECTION": reduce_det,
        "RECOVER_OR_REPLAN": progress,
    }
    return torch.stack([ev[name] for name in GOAL_NAMES], dim=1)


def novel_credit_events(prev, cur, highwater, detection_paid):
    """Training credit only: reacquisition/observation oscillations cannot pay again.

    The five count-based criteria must exceed this episode's previous maxima.
    Detection reduction can receive credit at most once per episode. This does
    not change ordinary goal completion or what the agent observes.
    """
    ev = success_events(prev, cur)
    fresh = cur[:, :5] > highwater + 0.5
    events = {
        "DISCOVER_SUBNET": ev[:, 0] & fresh[:, 0],
        "ENUMERATE_HOST": ev[:, 1] & fresh[:, 1],
        "GAIN_INITIAL_ACCESS": ev[:, 2] & fresh[:, 2],
        "ESCALATE_PRIVILEGE": ev[:, 3] & fresh[:, 3],
        "PIVOT": ev[:, 4] & fresh[:, 4],
        "CAPTURE_SENSITIVE_HOST": ev[:, 5] & fresh[:, 3],
        "REDUCE_DETECTION": ev[:, 6] & ~detection_paid,
    }
    events["RECOVER_OR_REPLAN"] = torch.stack(list(events.values()), dim=1).any(dim=1)
    return (torch.stack([events[name] for name in GOAL_NAMES], dim=1),
            torch.maximum(highwater, cur[:, :5]), detection_paid | ev[:, 6])
