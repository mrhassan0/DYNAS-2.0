"""--stop_consistent_v_target (net_utils.compute_v_target_stop_consistent)."""
import numpy as np
import torch

from nasim_problem.net_utils import compute_v_target, compute_v_target_stop_consistent

G = 0.99


def _ref_old(r, v_, d):
    """Independent re-implementation of the original clip_to_zero target."""
    T, B = r.shape
    out = np.zeros((T, B))
    for b in range(B):
        nxt = max(0., v_[b])
        for t in reversed(range(T)):
            out[t, b] = r[t, b] + (1 - d[t, b]) * G * (nxt if t == T - 1 else max(0., out[t + 1, b]))
            nxt = None
    return out


def test_original_target_unchanged():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(8, 5)); d = rng.random((8, 5)) < 0.1; v_ = rng.normal(size=5)
    got = compute_v_target(r, torch.tensor(v_, dtype=torch.float32), d, G, 8, 5, True).numpy()
    assert np.allclose(got, _ref_old(r, v_, d.astype(float)), atol=1e-5)


def test_agent_keeps_going_charges_whole_segment():
    # Agent's own value says "continue" everywhere: target is the plain n-step
    # return, so a run of small costs is charged in full (the old target forgives it).
    T, B = 8, 1
    r = np.full((T, B), -0.4); d = np.zeros((T, B))
    v_next = torch.full((T, B), 0.6)
    new = compute_v_target_stop_consistent(r, v_next.flatten(), d, G, T, B).numpy()[:, 0]
    expect = np.zeros(T); acc = 0.6
    for t in reversed(range(T)):
        acc = -0.4 + G * acc; expect[t] = acc
    assert np.allclose(new, expect, atol=1e-5)
    old = compute_v_target(r, v_next[-1].flatten(), d, G, T, B, True).numpy()[:, 0]
    assert new[0] < old[0] < 0          # both negative, new charges every step
    assert np.isclose(old[0], -0.4)     # old: "would stop right after this step"


def test_cut_where_own_value_says_stop():
    T, B = 4, 1
    r = np.array([[1.], [2.], [3.], [4.]]); d = np.zeros((T, B))
    v_next = torch.tensor([[5.], [-1.], [5.], [7.]])   # would stop at s_2
    got = compute_v_target_stop_consistent(r, v_next.flatten(), d, G, T, B).numpy()[:, 0]
    g3 = 4 + G * 7; g2 = 3 + G * g3; g1 = 2 + G * 0.; g0 = 1 + G * g1
    assert np.allclose(got, [g0, g1, g2, g3], atol=1e-5)


def test_negative_segment_end_bootstrap_clamped_and_done_cuts():
    T, B = 3, 2
    r = np.array([[1., 1.], [1., 1.], [1., 1.]])
    d = np.array([[0., 0.], [1., 0.], [0., 0.]])
    v_next = torch.tensor([[9., 9.], [9., 9.], [-3., -3.]])
    got = compute_v_target_stop_consistent(r, v_next.flatten(), d, G, T, B).numpy()
    assert np.allclose(got[2], [1., 1.])                 # max(0, -3) = 0
    assert np.allclose(got[1, 0], 1.)                    # done: no future
    assert np.allclose(got[0, 0], 1 + G * 1.)
    assert np.allclose(got[1, 1], 1 + G * 1.)


def test_equals_old_target_when_nothing_is_clamped():
    rng = np.random.default_rng(1)
    T, B = 8, 6
    r = rng.uniform(0.1, 2., size=(T, B)); d = rng.random((T, B)) < 0.1
    v_next = torch.tensor(rng.uniform(0.5, 3., size=(T, B)), dtype=torch.float32)
    new = compute_v_target_stop_consistent(r, v_next.flatten(), d, G, T, B).numpy()
    old = compute_v_target(r, v_next[-1], d, G, T, B, True).numpy()
    assert np.allclose(new, old, atol=1e-5)
