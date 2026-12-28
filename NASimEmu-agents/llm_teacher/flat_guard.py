"""Bound auxiliary goal learning without replacing a flat policy architecture.

The bounds apply to the supplied recent rollout observations, not every possible
state or future return. This is not primitive-action distillation from Qwen.
"""
import copy
import math

import torch

FLAT_GUARD_VERSION = 1


def policy_drift(reference, candidate):
    v0, p0, group0 = reference
    v1, p1, group1 = candidate
    if p0.shape != p1.shape or v0.shape != v1.shape or not torch.equal(group0, group1):
        raise ValueError("Policy layout changed during an auxiliary update")
    if not all(torch.isfinite(t).all() for t in (v0, p0, v1, p1)):
        return None
    # Subnet actions in GNN have zero mass and contribute exactly zero.
    terms = torch.where(p0 > 0, p0 * (p0.clamp_min(1e-30).log() - p1.clamp_min(1e-30).log()), torch.zeros_like(p0))
    kl = torch.zeros(v0.numel(), device=v0.device).scatter_add_(0, group0, terms)
    return {"policy_kl": float(kl.max().clamp_min(0)),
            "value_drift": float(((v1 - v0).abs() / v0.abs().clamp_min(1)).max()),
            "stop_flips": int(((v0 <= 0) != (v1 <= 0)).sum())}


def guarded_distill_step(net, loss_fn, rollout_states, *, max_kl=.01, max_value_drift=.02, backtracks=3, max_norm=3.):
    """One candidate teacher step, bounded line search, or head-only fallback.

    Rollback restores Adam moments and step counters as well as model weights.
    An accepted reduced step keeps the candidate optimizer moments, as in a
    backtracked optimizer step. The head-only fallback has no actor/critic grads.
    """
    if not rollout_states:
        raise ValueError("A protected teacher update requires current rollout states")
    if not (math.isfinite(max_kl) and math.isfinite(max_value_drift) and max_kl >= 0 and max_value_drift >= 0 and 0 <= backtracks <= 10):
        raise ValueError("Invalid auxiliary update bounds")
    if not hasattr(net, 'goal_head'):
        raise ValueError("The flat teacher goal head is required")
    with torch.no_grad():
        reference = tuple(t.detach().clone() for t in net(rollout_states, only_policy_stats=True))
    if not all(torch.isfinite(t).all() for t in reference[:2]):
        raise FloatingPointError("Non-finite reference policy or value before teacher update")
    model_before = copy.deepcopy(net.state_dict())
    optimizer_before = copy.deepcopy(net.opt.state_dict())
    requires = {name: p.requires_grad for name, p in net.named_parameters()}

    def restore():
        net.load_state_dict(model_before)
        # Adam may reuse loaded state tensors. Keep the rollback snapshot
        # independent even if a subsequent head-only update itself fails.
        net.opt.load_state_dict(copy.deepcopy(optimizer_before))
        net.opt.zero_grad(set_to_none=True)

    try:
        net.opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite teacher loss")
        before_loss = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm, error_if_nonfinite=True)
        net.opt.step()
        proposed = copy.deepcopy(net.state_dict())
        rejected = 0
        for k in range(backtracks + 1):
            scale = 2. ** -k
            if k:
                with torch.no_grad():
                    net.load_state_dict({name: (proposed[name] if name.startswith('goal_head.') else
                                              model_before[name] + scale * (proposed[name] - model_before[name]))
                                         if torch.is_floating_point(model_before[name]) else model_before[name]
                                         for name in model_before})
            with torch.no_grad():
                drift = policy_drift(reference, net(rollout_states, only_policy_stats=True))
                after_loss = float(loss_fn())
            if (drift is not None and drift['stop_flips'] == 0 and drift['policy_kl'] <= max_kl
                    and drift['value_drift'] <= max_value_drift and math.isfinite(after_loss)
                    and after_loss <= before_loss + 1e-6):
                return {**drift, "loss": after_loss, "scale": scale, "head_only": False, "rejected": rejected}
            rejected += 1
        # Rejected encoder candidates must not leave their Adam history behind.
        restore()
        for name, p in net.named_parameters():
            p.requires_grad_(requires[name] and name.startswith('goal_head.'))
        loss = loss_fn()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite head-only teacher loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.goal_head.parameters(), max_norm, error_if_nonfinite=True)
        net.opt.step()
        with torch.no_grad():
            drift = policy_drift(reference, net(rollout_states, only_policy_stats=True))
            after_loss = float(loss_fn())
        if not math.isfinite(after_loss):
            raise FloatingPointError("Non-finite teacher head after fallback step")
        if drift is None or drift['policy_kl'] > 1e-6 or drift['value_drift'] != 0 or drift['stop_flips']:
            raise RuntimeError("Head-only fallback unexpectedly changed acting or stopping")
        return {**drift, "loss": after_loss, "scale": 0., "head_only": True, "rejected": rejected}
    except BaseException:
        restore()
        raise
    finally:
        for name, p in net.named_parameters():
            p.requires_grad_(requires[name])
        net.opt.zero_grad(set_to_none=True)
