from numba import jit
import torch, numpy as np
import torch_geometric

def segmented_sample(probs, splits):
    probs_split = torch.split(probs, splits)
    samples = [torch.multinomial(x, 1) for x in probs_split]
    
    return torch.cat(samples)

def flatten(t):
    return [item for sublist in t for item in sublist]

# @jit(nopython=True)
# @torch.jit.script
def compute_v_target_stop_consistent(r, v_next_all, d, gamma, ppo_t, batch):
    """Value target for nets whose stop rule is "terminate when V(s) <= 0"
    (--stop_consistent_v_target; the flat GNN / Invariant / Attention baselines).

    compute_v_target(..., clip_to_zero=True) bootstraps every step on
    max(0, sampled return of the rest of the segment), i.e. it assumes the agent
    stops at the next state whenever the *sampled* future turned out negative.
    The agent's real rule stops only when its *estimate* V(s') <= 0, so in states
    whose V hovers just above 0 it keeps paying action costs that the clamped
    target never charges for, and V stays positive (measured on GNN-TD:
    0 < V <= 2 on ~half of all continue steps, realized return -33).

    Here the future is cut exactly where the agent itself would stop:
        G_t = r_t + gamma * (1 - d_t) * [V_tgt(s_{t+1}) > 0] * G_{t+1}
    with the segment-end bootstrap max(0, V_tgt(s_T)) as before. On-policy this
    is the plain n-step return of the threshold policy; on forced-continue steps
    (force_continue, --terminate_explore_eps) it still evaluates the stop rule.

    r, d: (ppo_t, batch) arrays; v_next_all: (ppo_t, batch) tensor of target-net
    values of the true next state of each step (v_next_all[-1] is the usual v_).
    """
    d = torch.tensor(d, dtype=torch.float32, device=v_next_all.device)
    r = torch.tensor(r, dtype=torch.float32, device=v_next_all.device)
    v_next_all = v_next_all.detach().view(ppo_t, batch)

    v_target = torch.zeros(ppo_t, batch, device=v_next_all.device)
    for t in reversed(range(int(ppo_t))):
        if t == ppo_t - 1:
            future = torch.clamp(v_next_all[t], 0., None)
        else:
            future = (v_next_all[t] > 0.).float() * v_target[t + 1]
        v_target[t] = r[t] + (1 - d[t]) * gamma * future

    return v_target

def compute_v_target(r, v_, d, gamma, ppo_t, batch, clip_to_zero):
    d = torch.tensor(d, dtype=torch.float32, device=v_.device)
    r = torch.tensor(r, dtype=torch.float32, device=v_.device)

    v_target = torch.zeros(ppo_t, batch, device=v_.device)

    if clip_to_zero:
        for t_reversed in range(int(ppo_t)):
            t = ppo_t - 1 - t_reversed

            if t == ppo_t - 1:
                v_target[t] = r[t] + (1 - d[t]) * gamma * torch.clamp(v_, 0., None)

            else:
                v_target[t] = r[t] + (1 - d[t]) * gamma * torch.clamp(v_target[t+1], 0., None)

    else:
        for t_reversed in range(int(ppo_t)):
            t = ppo_t - 1 - t_reversed

            if t == ppo_t - 1:
                v_target[t] = r[t] + (1 - d[t]) * gamma * v_

            else:
                v_target[t] = r[t] + (1 - d[t]) * gamma * v_target[t+1]

    return v_target
