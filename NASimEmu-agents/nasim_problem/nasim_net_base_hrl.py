#DHRL MODEL NEW
"""
python main.py \
../scenarios/corp_100hosts_dynamic.v2.yaml:../scenarios/corp_100hosts_dynamic_varA.v2.yaml:../scenarios/corp_100hosts_dynamic_varB.v2.yaml \
--test_scenario ../scenarios/corp_100hosts_dynamic.v2.yaml \
-device cpu -cpus 16 \
-epoch 100 -max_epochs 200 \
--no_debug \
-net_class NASimNetDHRL \
-force_continue_epochs 0 \
-use_a_t \
-episode_step_limit 400 \
-observation_format graph_v2 \
-lr 0.0007 \
-alpha_h 0.02 \
--sched_lr_rate 10000 \
--sched_lr_factor 0.8 \
--sched_lr_min 0.0003 \
--sched_alpha_h_rate 15000 \
--sched_alpha_h_factor 0.5 \
--sched_alpha_h_min 0.005
"""

import numpy as np
import torch
import torch.nn as nn
import torch_geometric
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv
from torch_scatter import scatter

from config import config
from graph_nns import (
    MultiMessagePassingWithGlobalNodeAndLastGRUGlobal,
    positional_encoding,
)
from net import Net
from nasimemu.nasim.envs.host_vector import HostVector
from rl import ppo
from .net_utils import compute_v_target, segmented_sample
from llm_teacher.goal_ontology import GOAL_NAMES, GOAL_ONTOLOGY_VERSION
from llm_teacher.goal_success import progress_counts, success_events, novel_credit_events, RECOVER_IDX

import wandb


def wandb_log_safe(data: dict, **kwargs):
    run = getattr(wandb, "run", None)
    if run is not None:
        try:
            wandb.log(data, **kwargs)
        except Exception:
            pass


class NASimNetDHRL(Net):
    """
    Deep hierarchical graph policy inspired by the stronger GNN-LSTM and FeudalGTM
    agents. A manager GNN with recurrent global context selects persistent subgoals,
    while a goal-conditioned worker performs node-level actions.
    """

    # goal_bank's num_subgoals slots are bound to llm_teacher.goal_ontology's
    # named GOAL_NAMES (index k <-> GOAL_NAMES[k]) -- stamped into every
    # checkpoint by Net.save/load so a checkpoint trained against one ontology
    # version can't be silently loaded as if it meant another.
    ONTOLOGY_VERSION = GOAL_ONTOLOGY_VERSION

    def __init__(self):
        super().__init__()

        obs_dim = config.node_dim + config.pos_enc_dim
        self.goal_dim = getattr(config, "dhrl_goal_dim", 128)
        self.num_subgoals = getattr(config, "dhrl_num_subgoals", 8)
        self.goal_horizon = getattr(config, "dhrl_goal_horizon", 4)

        # High-level encoder (manager)
        self.embed_node = nn.Sequential(nn.Linear(obs_dim, config.emb_dim), nn.LeakyReLU())
        self.manager_gnn = MultiMessagePassingWithGlobalNodeAndLastGRUGlobal(config.mp_iterations)
        self.manager_norm = nn.LayerNorm(config.emb_dim)

        # Subgoal selection / persistence
        self.subgoal_head = nn.Sequential(
            nn.Linear(config.emb_dim, 128), nn.LeakyReLU(), nn.Linear(128, self.num_subgoals)
        )
        self.subgoal_switch = nn.Sequential(
            nn.Linear(config.emb_dim, 64), nn.LeakyReLU(), nn.Linear(64, 1), nn.Sigmoid()
        )
        self.goal_bank = nn.Parameter(torch.randn(self.num_subgoals, self.goal_dim) * 0.1)
        self.goal_refine = nn.Sequential(
            nn.Linear(self.goal_dim + config.emb_dim, self.goal_dim), nn.LeakyReLU()
        )

        # Worker conditioned on subgoal-aware context
        self.worker_gat = GATConv(
            config.emb_dim + self.goal_dim, config.emb_dim, heads=2, concat=False
        )
        self.worker_norm = nn.LayerNorm(config.emb_dim)
        self.action_head = nn.Linear(config.emb_dim, config.action_dim)

        # Value / termination heads
        self.value_head = nn.Sequential(
            nn.Linear(config.emb_dim + self.goal_dim + 1, config.emb_dim),
            nn.LeakyReLU(),
            nn.Linear(config.emb_dim, 1),
        )
        self.termination_head = nn.Sequential(
            nn.Linear(config.emb_dim + self.goal_dim + 1, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        nn.init.constant_(self.termination_head[-2].bias, -1.0)

        # IDS-aware context to bias towards stealthier plans
        self.ids_projection = nn.Sequential(
            nn.Linear(3, 64), nn.LeakyReLU(), nn.Linear(64, config.emb_dim)
        )

        # Goal semantics (llm_teacher/goal_success.py). Both default to off, and
        # with both off nothing below changes the forward pass or the update.
        #   --dhrl_goal_success: a subgoal also ends when its observable success
        #     condition is met (besides the horizon / switch head), and
        #     RECOVER_OR_REPLAN may only be chosen after goal_horizon steps
        #     without progress of any kind.
        #   --dhrl_worker_goal_reward beta: separate learning signals. The worker
        #     (node-action choice) is trained on env reward + beta * [its active
        #     goal succeeded]; the manager (subgoal choice) and the stop decision
        #     stay on env reward only. The worker gets its own value head, created
        #     last so every other layer is initialised exactly as without it.
        self.goal_success = bool(getattr(config, "dhrl_goal_success", False))
        self.worker_goal_reward = float(getattr(config, "dhrl_worker_goal_reward", 0.0) or 0.0)
        self.worker_goal_credit = float(getattr(config, "dhrl_worker_goal_credit", 0.0) or 0.0)
        self.split_worker = self.worker_goal_reward > 0 or self.worker_goal_credit > 0
        # --dhrl_replay_true_switch: PPO replay re-scores the rollout's actual
        # hold/switch decision. Without it (the original code), replay marks
        # every step as a switch, scoring held-goal steps as switch_p * p(goal)
        # instead of 1 - switch_p.
        self.replay_true_switch = bool(getattr(config, "dhrl_replay_true_switch", False))
        # --dhrl_replay_recorded_stop (requires --dhrl_replay_true_switch): the
        # rollout records whether stopping was possible (age >= 25% of the step
        # limit and V <= 0) and PPO replay re-scores the recorded stop decision
        # under that recorded gate. Without it, replay re-applies the gate with
        # the CURRENT critic, so a recorded STOP turns into CONTINUE once V
        # crosses 0. It also scores a CONTINUE taken while stopping was not
        # possible as probability 1 (not 1 - p_stop), matching the gated policy.
        self.replay_recorded_stop = bool(getattr(config, "dhrl_replay_recorded_stop", False))
        if self.worker_goal_credit:
            if not 0 < self.worker_goal_credit <= 1:
                raise ValueError("Worker goal credit must be finite and in (0,1]")
            if not (self.goal_success and self.replay_true_switch and self.replay_recorded_stop):
                raise ValueError("Worker goal credit requires goal success and both replay fixes")
            if self.worker_goal_reward:
                raise ValueError("Actor goal credit cannot also add a worker reward bonus")
        if self.worker_goal_reward > 0:
            self.worker_value_head = nn.Sequential(
                nn.Linear(config.emb_dim + self.goal_dim + 1, config.emb_dim),
                nn.LeakyReLU(),
                nn.Linear(config.emb_dim, 1),
            )
        self.last_v_w = None
        self.last_pi_parts = None

        self.opt = torch.optim.AdamW(
            self.parameters(), lr=config.opt_lr, weight_decay=config.opt_l2
        )
        self.to(config.device)

        # Persistent hierarchical state
        self.current_subgoal_idx = None
        self.current_goal_vec = None
        self.subgoal_steps_remaining = None
        self.batch_ind = None
        self.force_continue = False
        self.ep_t = None
        self.ep_limit = getattr(config, "step_limit", getattr(config, "episode_step_limit", 400))
        # --dhrl_goal_success state: last observation's progress counts, whether
        # there is a previous observation in this episode, steps without progress
        self.gs_prev_counts = None
        self.gs_has_prev = None
        self.gs_stall = None
        self.gc_highwater = None
        self.gc_detection_paid = None
        self.gc_has_prev = None

        # Post-hoc inference-time component interventions (docs/eval_revision_plan.tex,
        # Step 3). All default to False/off: an untouched checkpoint's forward pass
        # is bit-identical to before these existed. Each flips exactly one
        # mechanism at the precise point in forward() where it actually takes
        # effect, following the same pattern as the pre-existing force_continue
        # above (added for Step 5's "no learned stopping" condition, reused as-is
        # here) -- deliberately not implemented as external monkey-patching of
        # forward()'s local tensors/submodules, which would be fragile against
        # this file's own internal layout (e.g. exactly where in a concatenated
        # tensor the goal vector's columns start).
        self.disable_ids_branch = False        # ids_bias forced to 0 (post-projection)
        self.disable_recurrent_memory = False  # manager_gnn.hidden cleared every forward(), not just per-episode
        self.disable_goal_persistence = False  # subgoal_steps_remaining forced to 0 every forward() -> H=1
        self.disable_goal_conditioning = False # goal_per_node (worker input only) forced to 0

        # Follow-up A (does the IDS signal drive goal choice?): restrict which
        # subgoals the manager may pick at inference time. None = all eight (the
        # trained behaviour). A tuple of indices masks every other goal's logit
        # to -inf before the softmax, so `(k,)` forces goal k and omitting one
        # index blocks that goal. `record_subgoal_probs` keeps the manager's
        # goal distribution from the last forward() for per-step tracing; both
        # default to no-ops.
        self.allowed_goals = None
        self.record_subgoal_probs = False
        self.last_subgoal_probs = None

    @staticmethod
    def prepare_batch(s_batch):
        node_feats, edge_index, node_index, pos_index = zip(*s_batch)
        node_feats = [torch.tensor(x, dtype=torch.float32, device=config.device) for x in node_feats]
        edge_index = [torch.tensor(x, dtype=torch.int64, device=config.device) for x in edge_index]
        data = [Data(x=node_feats[i], edge_index=edge_index[i]) for i in range(len(s_batch))]
        data_lens = [x.num_nodes for x in data]
        batch = Batch.from_data_list(data)
        batch_ind = batch.batch.to(config.device)
        node_index = np.concatenate(node_index)
        pos_index = torch.tensor(np.concatenate(pos_index)).to(config.device)
        return data, data_lens, batch, batch_ind, node_index, pos_index

    def _aggregate_ids_features(self, batch, batch_ind):
        # Mimic FeudalGTM's IDS biasing to encourage stealthy sequences.
        device = batch.x.device
        num_graphs = batch.num_graphs if hasattr(batch, "num_graphs") else None
        if num_graphs is None or num_graphs == 0:
            num_graphs = int(batch_ind.max().item()) + 1 if batch_ind.numel() > 0 else 0

        if num_graphs == 0:
            return torch.zeros(0, 3, device=device)

        detection_level_idx = getattr(HostVector, "_detection_level_idx", None)
        detection_multiplier_idx = getattr(HostVector, "_detection_multiplier_idx", None)
        if detection_multiplier_idx is None or detection_level_idx is None:
            return torch.zeros(num_graphs, 3, device=device)

        host_mask = batch.x[:, 0] == 0
        if not host_mask.any():
            return torch.zeros(num_graphs, 3, device=device)

        detection_slice = slice(1 + detection_level_idx, 1 + detection_multiplier_idx + 1)
        host_detection = batch.x[host_mask, detection_slice]
        host_batches = batch_ind[host_mask]

        detection_sum = scatter(host_detection, host_batches, dim=0, dim_size=num_graphs)
        counts = (
            scatter(
                torch.ones(host_batches.shape[0], dtype=torch.float32, device=device),
                host_batches,
                dim=0,
                dim_size=num_graphs,
            )
            .unsqueeze(1)
            .clamp_min(1.0)
        )
        return detection_sum / counts

    def _ensure_subgoal_state(self, batch_size):
        if (
            self.current_subgoal_idx is None
            or self.current_subgoal_idx.numel() != batch_size
            or self.subgoal_steps_remaining is None
            or self.subgoal_steps_remaining.numel() != batch_size
            or self.current_goal_vec is None
            or self.current_goal_vec.size(0) != batch_size
        ):
            self.current_subgoal_idx = torch.zeros(
                batch_size, dtype=torch.long, device=config.device
            )
            self.subgoal_steps_remaining = torch.zeros(
                batch_size, dtype=torch.long, device=config.device
            )
            self.current_goal_vec = torch.zeros(
                batch_size, self.goal_dim, dtype=torch.float32, device=config.device
            )

    # ---- --dhrl_goal_success state helpers ----
    def _gs_snapshot(self):
        return tuple(None if t is None else t.clone() for t in (
            self.gs_prev_counts, self.gs_has_prev, self.gs_stall,
            self.gc_highwater, self.gc_detection_paid, self.gc_has_prev))

    def _gs_restore(self, snap):
        (self.gs_prev_counts, self.gs_has_prev, self.gs_stall,
         self.gc_highwater, self.gc_detection_paid, self.gc_has_prev) = snap

    def _gs_step(self, x_raw, batch_ind, batch_size):
        """Advance the goal-success state with this observation. Ends the current
        subgoal if the last transition achieved it, and returns a bool [batch]
        mask of environments where RECOVER_OR_REPLAN may be chosen (stalled)."""
        counts = progress_counts(x_raw, batch_ind, batch_size)
        if self.gs_prev_counts is None or self.gs_prev_counts.size(0) != batch_size:
            self.gs_prev_counts = counts.clone()
            self.gs_has_prev = torch.zeros(batch_size, dtype=torch.bool, device=config.device)
            self.gs_stall = torch.zeros(batch_size, dtype=torch.long, device=config.device)
        has = self.gs_has_prev
        ev = success_events(self.gs_prev_counts, counts) & has.unsqueeze(1)
        progress = ev[:, RECOVER_IDX]
        self.gs_stall = torch.where(progress, torch.zeros_like(self.gs_stall), self.gs_stall + has.long())
        achieved = ev.gather(1, self.current_subgoal_idx.view(-1, 1)).squeeze(1)
        self.subgoal_steps_remaining = torch.where(
            achieved, torch.zeros_like(self.subgoal_steps_remaining), self.subgoal_steps_remaining
        )
        self.gs_prev_counts = counts
        self.gs_has_prev = torch.ones_like(has)
        return self.gs_stall >= self.goal_horizon

    def _progress_counts_of(self, s_list):
        _, _, batch, batch_ind, _, _ = self.prepare_batch(s_list)
        return progress_counts(batch.x, batch_ind, len(s_list))

    @torch.no_grad()
    def record_goal_credit(self, s_true, raw_actions):
        """Call once after env.step and BEFORE reset_state(done), never in replay.

        Save credit in the recorded transition; PPO never recomputes novelty
        from a replayed or reset episode. STOP actions cannot earn credit.
        """
        if self.worker_goal_credit <= 0:
            return raw_actions
        if len(raw_actions) != 5:
            raise ValueError("Goal credit requires recorded switch and stop-gate decisions")
        prev = self.gs_prev_counts
        cur = self._progress_counts_of(s_true)
        if prev is None or prev.shape != cur.shape:
            raise ValueError("Goal credit must be recorded immediately after the rollout forward")
        if self.gc_has_prev is None or self.gc_has_prev.numel() != len(s_true):
            self.gc_has_prev = torch.zeros(len(s_true), dtype=torch.bool, device=cur.device)
            self.gc_highwater = prev[:, :5].clone()
            self.gc_detection_paid = torch.zeros_like(self.gc_has_prev)
        self.gc_highwater = torch.where(self.gc_has_prev[:, None], self.gc_highwater, prev[:, :5])
        events, self.gc_highwater, self.gc_detection_paid = novel_credit_events(
            prev, cur, self.gc_highwater, self.gc_detection_paid)
        self.gc_has_prev.fill_(True)
        credit = events.gather(1, raw_actions[2].long().view(-1, 1)).flatten()
        credit &= ~raw_actions[1].bool().flatten()
        return (*raw_actions, credit.detach())

    def forward(self, s_batch, only_v=False, force_action=None, reset_hidden=False, only_subgoal_logits=False):
        data, data_lens, batch, batch_ind, node_index, pos_index = self.prepare_batch(s_batch)
        x = batch.x
        batch_size = len(data_lens)
        ids_summary = self._aggregate_ids_features(batch, batch_ind)

        # Support PPO replay by preserving/restoring state on demand
        if reset_hidden:
            saved_gs = self._gs_snapshot()
            saved_state = (
                None if self.current_subgoal_idx is None else self.current_subgoal_idx.clone(),
                None
                if self.subgoal_steps_remaining is None
                else self.subgoal_steps_remaining.clone(),
                None if self.current_goal_vec is None else self.current_goal_vec.clone(),
                self.batch_ind.clone() if self.batch_ind is not None else None,
                None if self.ep_t is None else self.ep_t.clone(),
                None if self.manager_gnn.hidden is None else self.manager_gnn.hidden.clone(),
            )
            self.reset_state()

        # Positional encoding + embedding
        pos_enc = positional_encoding(pos_index, config.pos_enc_dim)
        x = torch.cat([x, pos_enc], dim=1)
        x = self.embed_node(x)

        # Step 3 "no recurrent memory": clear the GRU state *every* forward
        # call (not just at episode start via reset_state()), so the manager
        # message-passing below runs stateless -- MultiMessagePassingWithGlobalNodeAndLastGRUGlobal.forward()
        # (graph_nns.py) lazily reinitializes hidden to zeros on the next
        # call whenever it is None, the same path a fresh episode uses.
        if self.disable_recurrent_memory:
            self.manager_gnn.hidden = None

        # Manager message passing with recurrent global state
        x_mgr, x_global = self.manager_gnn(
            x, None, batch.edge_attr, batch.edge_index, batch_ind, batch.num_graphs, data_lens
        )
        x_global = self.manager_norm(x_global)
        ids_bias = self.ids_projection(ids_summary)
        if self.disable_ids_branch:
            ids_bias = torch.zeros_like(ids_bias)
        x_global = x_global + ids_bias

        self._ensure_subgoal_state(batch_size)
        self.batch_ind = batch_ind
        recover_ok = self._gs_step(batch.x, batch_ind, batch_size) if self.goal_success else None

        if self.ep_t is None or self.ep_t.numel() != batch_size:
            self.ep_t = torch.zeros(batch_size, device=config.device, dtype=torch.long)
        tfrac = (self.ep_t.float() / float(self.ep_limit)).clamp(0.0, 1.0).unsqueeze(1)
        self.ep_t = self.ep_t + 1

        forced_action = None
        forced_terminate = None
        forced_subgoal = None
        forced_switch = None
        forced_gate = None
        if force_action is not None:
            if isinstance(force_action, (tuple, list)):
                if len(force_action) > 0:
                    forced_action = force_action[0]
                if len(force_action) > 1:
                    forced_terminate = force_action[1]
                if len(force_action) > 2:
                    forced_subgoal = force_action[2]
                if len(force_action) > 3:
                    forced_switch = force_action[3]
                if len(force_action) > 4:
                    forced_gate = force_action[4]
            else:
                forced_action = force_action

        # Subgoal sampling & persistence
        subgoal_logits = self.subgoal_head(x_global)

        # Exposes the named-semantic-goal logits (llm_teacher/goal_ontology.py
        # GOAL_NAMES[k] <-> subgoal_logits[:, k]) for the LLM-distillation loss
        # (llm_teacher/distillation_loss.py) without running the sampling/
        # worker/value machinery below at all -- mirrors the existing only_v
        # early-return. Only ever called with reset_hidden=True from outside
        # the PPO rollout (main.py's warm-start/joint-distillation steps), so
        # it never perturbs the recurrent hidden state of an in-progress
        # rollout: reset_hidden's save/restore already reallocates persistent
        # state to this call's batch size and restores the caller's original
        # state afterwards, regardless of whether the two batch sizes match.
        if only_subgoal_logits:
            if reset_hidden:
                (
                    self.current_subgoal_idx,
                    self.subgoal_steps_remaining,
                    self.current_goal_vec,
                    self.batch_ind,
                    self.ep_t,
                    self.manager_gnn.hidden,
                ) = saved_state
                self._gs_restore(saved_gs)
            return subgoal_logits

        if self.allowed_goals is not None:
            goal_mask = torch.full_like(subgoal_logits, float("-inf"))
            goal_mask[:, list(self.allowed_goals)] = 0.0
            subgoal_logits = subgoal_logits + goal_mask
        if getattr(config,'td_decision_v6',False):
            subgoal_logits=subgoal_logits.clone()
            subgoal_logits[:,6:]=float('-inf')
        if recover_ok is not None:
            # --dhrl_goal_success: RECOVER_OR_REPLAN only after a stall (unless a
            # caller forces it as the single allowed goal)
            block = ~recover_ok
            if self.allowed_goals is not None and tuple(self.allowed_goals) == (RECOVER_IDX,):
                block = torch.zeros_like(block)
            if block.any():
                subgoal_logits = subgoal_logits.clone()
                subgoal_logits[block, RECOVER_IDX] = float("-inf")
        subgoal_probs = torch.softmax(subgoal_logits, dim=-1)
        if self.record_subgoal_probs:
            self.last_subgoal_probs = subgoal_probs.detach().clone()
        switch_probs = self.subgoal_switch(x_global).clamp(1e-6, 1 - 1e-6)

        # Step 3 "no goal persistence": force the persistence counter to have
        # already expired before every decision (equivalent to an
        # inference-time horizon of H=1), so need_new_subgoal below is True
        # every step and the manager must resample a subgoal every step
        # rather than holding one across self.goal_horizon steps.
        if self.disable_goal_persistence and self.subgoal_steps_remaining is not None:
            self.subgoal_steps_remaining = torch.zeros_like(self.subgoal_steps_remaining)

        need_new_subgoal = self.subgoal_steps_remaining <= 0
        selected_subgoals = self.current_subgoal_idx.clone()

        if forced_subgoal is not None:
            selected_subgoals = forced_subgoal.to(config.device).long()
            if getattr(config,'td_decision_v6',False) and (selected_subgoals>=6).any():
                raise ValueError('v6 replay cannot use annotation logits as manager goals')
            if self.replay_true_switch and forced_switch is not None:
                # replay the recorded decision; need_new_subgoal is rebuilt
                # exactly because the persistence counter follows it
                switch_mask = torch.logical_or(forced_switch.to(config.device).bool().flatten(), need_new_subgoal)
                policy_switch_mask = torch.logical_and(switch_mask, ~need_new_subgoal)
            else:
                switch_mask = torch.ones_like(selected_subgoals, dtype=torch.bool, device=config.device)
                policy_switch_mask = switch_mask
        else:
            if self.training:
                sampled_switch = torch.distributions.Bernoulli(probs=switch_probs).sample().bool()
            else:
                sampled_switch = switch_probs.flatten() > 0.5
            switch_mask = torch.logical_or(need_new_subgoal, sampled_switch.flatten())
            policy_switch_mask = torch.logical_and(switch_mask, ~need_new_subgoal)
            sample_mask = torch.logical_or(switch_mask, need_new_subgoal)
            if sample_mask.any():
                if self.training:
                    subgoal_dist = torch.distributions.Categorical(subgoal_probs[sample_mask])
                    new_samples = subgoal_dist.sample()
                else:
                    new_samples = torch.argmax(subgoal_probs[sample_mask], dim=-1)
                selected_subgoals[sample_mask] = new_samples

        goal_vectors = self.goal_bank[selected_subgoals]
        goal_vectors = self.goal_refine(torch.cat([goal_vectors, x_global], dim=1))

        goal_vectors_detached = goal_vectors.detach().clone()
        self.current_goal_vec = goal_vectors_detached
        self.current_subgoal_idx = selected_subgoals.detach().clone()

        subgoal_prob_selected = torch.gather(
            subgoal_probs, 1, selected_subgoals.unsqueeze(1)
        ).clamp_min(1e-9)
        subgoal_factor = torch.ones(batch_size, 1, device=config.device)
        continue_mask = ~switch_mask
        subgoal_factor[policy_switch_mask] = (
            switch_probs[policy_switch_mask] * subgoal_prob_selected[policy_switch_mask]
        ).clamp_min(1e-3)
        subgoal_factor[continue_mask] = (1 - switch_probs[continue_mask]).clamp_min(1e-3)
        subgoal_factor[need_new_subgoal] = subgoal_prob_selected[need_new_subgoal].clamp_min(1e-3)

        decayed_steps = torch.clamp_min(self.subgoal_steps_remaining - 1, 0)
        reset_steps = torch.full_like(decayed_steps, self.goal_horizon)
        next_steps = torch.where(switch_mask, reset_steps, decayed_steps)
        self.subgoal_steps_remaining = next_steps

        goal_per_node = goal_vectors[batch_ind]
        if self.disable_goal_conditioning:
            # Deliberately only the worker's copy (goal_per_node), matching
            # the plan's "replace the goal vector supplied to the worker" --
            # value_context below keeps its own goal_vectors term untouched,
            # so this intervention doesn't also change the value/termination
            # head's inputs.
            goal_per_node = torch.zeros_like(goal_per_node)

        # Worker: goal-conditioned graph policy
        worker_input = torch.cat([x_mgr, goal_per_node], dim=1)
        worker_features = self.worker_gat(worker_input, batch.edge_index)
        worker_features = self.worker_norm(worker_features)
        action_logits = self.action_head(worker_features)

        # Value and termination on global goal-aware context
        value_context = torch.cat([x_global, goal_vectors, tfrac], dim=1)
        value = self.value_head(value_context)

        # Stronger time pressure to align shorter episodes with higher value
        time_penalty = (
            0.05 * tfrac
            + 0.03 * (tfrac > 0.5).float()
            + 0.02 * (tfrac > 0.75).float()
        )
        value = value - time_penalty
        if self.worker_goal_reward > 0:
            self.last_v_w = self.worker_value_head(value_context) - time_penalty
        elif self.worker_goal_credit > 0:
            self.last_v_w = value  # all returns and critics remain environmental
        if only_v:
            if reset_hidden:
                (
                    self.current_subgoal_idx,
                    self.subgoal_steps_remaining,
                    self.current_goal_vec,
                    self.batch_ind,
                    self.ep_t,
                    self.manager_gnn.hidden,
                ) = saved_state
                self._gs_restore(saved_gs)
            return value

        # Mask subnet nodes and graphs with no valid hosts
        subnet_mask = batch.x[:, 0] == 1
        valid_counts = torch.bincount(batch_ind, (~subnet_mask).long(), minlength=batch_size)
        invalid_graphs = valid_counts == 0
        invalid_node_mask = invalid_graphs[batch_ind]
        action_logits[subnet_mask & ~invalid_node_mask] = -float("inf")
        action_logits[invalid_node_mask] = 0.0

        action_probs = torch_geometric.utils.softmax(
            action_logits.flatten(), torch.repeat_interleave(batch_ind, config.action_dim)
        )
        data_lens_a = [n_nodes * config.action_dim for n_nodes in data_lens]

        if forced_action is not None:
            action_selected = forced_action
        else:
            action_selected = segmented_sample(action_probs, data_lens_a)

        cum_lens = np.cumsum([0] + data_lens_a[:-1])
        a_index = torch.tensor(cum_lens, device=config.device) + action_selected
        a_prob = action_probs[a_index].view(-1, 1)

        n_index = a_index.cpu().numpy() // config.action_dim
        targets = node_index[n_index].reshape(-1, 2)
        a_id = (action_selected % config.action_dim).cpu().numpy()

        termination_probs = self.termination_head(value_context).clamp(1e-6, 1 - 1e-6)
        if forced_terminate is not None:
            terminate = forced_terminate.bool().to(config.device).flatten()
        else:
            if self.training:
                terminate = torch.bernoulli(termination_probs).bool().flatten()
            else:
                terminate = (termination_probs > 0.2).flatten()

        # Gate termination with progress and value to reduce random ends
        min_steps = int(0.25 * self.ep_limit)
        too_early = self.ep_t.flatten() < min_steps
        low_value = value.detach().flatten() <= 0.0
        if self.replay_recorded_stop and forced_terminate is not None and forced_gate is not None:
            # PPO replay: the recorded decision under the recorded gate
            stop_gate = forced_gate.bool().to(config.device).flatten()
        else:
            stop_gate = (~too_early) & low_value
            if self.replay_recorded_stop and self.force_continue:
                stop_gate = torch.zeros_like(stop_gate)
            terminate = terminate & stop_gate

        if invalid_graphs.any():
            termination_probs = termination_probs.clone()
            termination_probs[invalid_graphs] = 1.0
            terminate = terminate.clone()
            terminate[invalid_graphs] = True

        if self.force_continue:
            terminate = torch.zeros_like(terminate, dtype=torch.bool, device=config.device)
            continue_probs = (1 - termination_probs).clamp(1e-6, 1.0)
        else:
            a_id[terminate.cpu().numpy()] = -1
            continue_probs = (1 - termination_probs).clamp(1e-6, 1.0)
        if self.replay_recorded_stop:
            # a CONTINUE taken while stopping was impossible has probability 1
            continue_probs = torch.where(stop_gate.view(-1, 1), continue_probs, torch.ones_like(continue_probs))

        if self.subgoal_steps_remaining is not None:
            self.subgoal_steps_remaining[terminate] = 0

        total_prob = torch.empty_like(a_prob)
        cont_mask = ~terminate
        total_prob[cont_mask] = (
            a_prob[cont_mask] * continue_probs[cont_mask] * subgoal_factor[cont_mask]
        )
        total_prob[terminate] = termination_probs[terminate].clamp_min(1e-6)
        if invalid_graphs.any():
            total_prob[invalid_graphs] = 1.0
        if self.split_worker:
            # total_prob = pi_m * pi_w: manager part (subgoal choice + stop
            # decision) and worker part (node action, continue steps only)
            pi_m = torch.ones_like(a_prob)
            pi_w = torch.ones_like(a_prob)
            pi_m[cont_mask] = continue_probs[cont_mask] * subgoal_factor[cont_mask]
            pi_m[terminate] = termination_probs[terminate].clamp_min(1e-6)
            pi_w[cont_mask] = a_prob[cont_mask]
            if invalid_graphs.any():
                pi_m[invalid_graphs] = 1.0
                pi_w[invalid_graphs] = 1.0
            self.last_pi_parts = (pi_m, pi_w)

        raw_actions = (action_selected.detach(), terminate.detach(), selected_subgoals.detach())
        if self.replay_true_switch:
            raw_actions = raw_actions + (switch_mask.detach(),)
            if self.replay_recorded_stop:
                raw_actions = raw_actions + (stop_gate.detach(),)

        wandb_log_safe(
            {
                "value_mean": value.mean().item(),
                "subgoal_switch": switch_mask.float().mean().item(),
                "termination_mean": terminate.float().mean().item(),
            },
            commit=False,
        )

        if reset_hidden:
            (
                self.current_subgoal_idx,
                self.subgoal_steps_remaining,
                self.current_goal_vec,
                self.batch_ind,
                self.ep_t,
                self.manager_gnn.hidden,
            ) = saved_state
            self._gs_restore(saved_gs)

        return list(zip(targets, a_id)), value, total_prob, raw_actions

    def set_force_continue(self, force):
        self.force_continue = force

    def set_allowed_goals(self, allowed=None):
        """Follow-up A: restrict the manager to these goal indices (None restores all)."""
        if allowed is not None:
            allowed = tuple(int(k) for k in allowed)
            if not allowed or any(k < 0 or k >= self.num_subgoals for k in allowed):
                raise ValueError(f"allowed goals must be a non-empty subset of range({self.num_subgoals}): {allowed}")
        self.allowed_goals = allowed

    def set_component_interventions(self, disable_ids_branch=False, disable_recurrent_memory=False,
                                     disable_goal_persistence=False, disable_goal_conditioning=False):
        """Step 3 post-hoc inference-time interventions (docs/eval_revision_plan.tex).
        One call point for all four flags added in __init__, so a caller
        restoring the "full checkpoint" reference condition can do so in one
        line rather than resetting each flag individually and risking
        leaving one on by accident between conditions."""
        self.disable_ids_branch = disable_ids_branch
        self.disable_recurrent_memory = disable_recurrent_memory
        self.disable_goal_persistence = disable_goal_persistence
        self.disable_goal_conditioning = disable_goal_conditioning

    def reset_state(self, batch_mask=None):
        if batch_mask is None:
            self.current_subgoal_idx = None
            self.subgoal_steps_remaining = None
            self.current_goal_vec = None
            self.batch_ind = None
            # Bug found via docs/eval_revision_plan.tex Step 1 determinism
            # testing: this full-reset branch cleared everything the masked
            # (batch_mask is not None) branch below clears -- current
            # subgoal, goal vector, GRU hidden state -- except self.ep_t.
            # forward() re-initializes ep_t lazily only when it is None or
            # the wrong batch size ("if self.ep_t is None or
            # self.ep_t.numel() != batch_size"), so a stale ep_t from a
            # previous episode silently carried into the next one whenever
            # code calls reset_state() with no argument to start a new
            # episode on a reused net object -- exactly what every episode
            # loop in this repo does (nasim_debug.py's own per-step
            # `net.reset_state(d_)` uses the masked branch and was correct;
            # experiments/evaluate_llm_selector.py and experiments/
            # eval_harness.py both call the unmasked form between episodes
            # and were not). Effect: `too_early = self.ep_t.flatten() <
            # min_steps` (this file, forward()) stopped gating termination
            # from the second episode onward on a reused net, so identical
            # seeds could produce different episodes purely from leftover
            # progress-counter state, not from any real environment or
            # policy randomness.
            self.ep_t = None
            self.gs_prev_counts = None
            self.gs_has_prev = None
            self.gs_stall = None
            self.gc_highwater = None
            self.gc_detection_paid = None
            self.gc_has_prev = None
            self.manager_gnn.reset_state(batch_mask)
        else:
            if not isinstance(batch_mask, torch.Tensor):
                batch_mask = torch.tensor(batch_mask, dtype=torch.bool, device=config.device)
            if self.ep_t is not None and batch_mask.numel() > 0:
                mask = batch_mask.to(config.device)
                if self.ep_t.numel() < mask.numel():
                    pad = torch.zeros(mask.numel() - self.ep_t.numel(), device=config.device, dtype=self.ep_t.dtype)
                    self.ep_t = torch.cat([self.ep_t, pad], dim=0)
                self.ep_t[mask] = 0
            if self.current_subgoal_idx is not None and batch_mask.numel() > 0:
                mask = batch_mask.to(config.device)
                self.current_subgoal_idx[mask] = 0
                if self.subgoal_steps_remaining is not None:
                    self.subgoal_steps_remaining[mask] = 0
                if self.current_goal_vec is not None:
                    self.current_goal_vec[mask] = 0
            if self.gs_has_prev is not None and batch_mask.numel() == self.gs_has_prev.numel():
                mask = batch_mask.to(config.device)
                self.gs_has_prev[mask] = False
                self.gs_stall[mask] = 0
            if self.gc_has_prev is not None and batch_mask.numel() == self.gc_has_prev.numel():
                mask = batch_mask.to(config.device)
                self.gc_has_prev[mask] = False
                self.gc_detection_paid[mask] = False
                self.gc_highwater[mask] = 0
            self.manager_gnn.reset_state(batch_mask)

    def clone_state(self, other):
        self.manager_gnn.clone_state(other.manager_gnn)
        self.current_subgoal_idx = (
            None if other.current_subgoal_idx is None else other.current_subgoal_idx.clone().detach()
        )
        self.subgoal_steps_remaining = (
            None
            if other.subgoal_steps_remaining is None
            else other.subgoal_steps_remaining.clone().detach()
        )
        self.current_goal_vec = (
            None if other.current_goal_vec is None else other.current_goal_vec.clone().detach()
        )
        self.batch_ind = None if other.batch_ind is None else other.batch_ind.clone().detach()
        self.ep_t = None if other.ep_t is None else other.ep_t.clone().detach()
        self._gs_restore(other._gs_snapshot())

    def update(self, trace, target_net=None, hidden_s0=None):
        """
        PPO update treated as recurrent because the manager GNN holds temporal state.
        """
        sx, a, a_cnt, r, sx_, d = zip(*trace)

        s = np.empty((config.ppo_t, config.batch), dtype=object)
        s[:, :] = sx

        s_ = np.empty((config.ppo_t, config.batch), dtype=object)
        s_[:, :] = sx_

        r = np.vstack(r)
        d = np.vstack(d)

        if target_net is None:
            target_net = self

        if hidden_s0 is None:
            raise ValueError("NASimNetDHRL.update requires hidden_s0 for recurrent PPO replay")

        with torch.no_grad():
            target_net.clone_state(hidden_s0)
            for t in range(config.ppo_t):
                target_net(s[t], force_action=a[t])
                target_net.reset_state(d[t])
            v_ = target_net(s_[-1], only_v=True).detach().flatten()

        v_target = compute_v_target(r, v_, d, config.gamma, config.ppo_t, config.batch, config.use_a_t)
        v_target = v_target.flatten()
        a_cnt = torch.tensor(np.concatenate(a_cnt), dtype=torch.bool, device=self.device)

        wandb_log_safe({"v_value": v_.mean().item(), "v_target": v_target.mean().item()}, commit=False)

        if self.worker_goal_credit > 0:
            if any(len(raw) != 6 for raw in a):
                raise ValueError("Missing recorded novelty credit; call record_goal_credit before resetting done environments")
            credit = torch.cat([raw[5].flatten() for raw in a]).bool()
            credit &= a_cnt
            self.last_goal_success_rate = float(credit.float().mean())
            return self._ppo_split(s, a, a_cnt, d, v_target, v_target, hidden_s0, goal_credit=credit)

        if self.worker_goal_reward > 0:
            # Worker reward stream: env reward + beta * [the step's active goal
            # succeeded], judged on (s, s_true) of the same transition.
            succ = np.zeros_like(r, dtype=np.float64)
            with torch.no_grad():
                for t in range(config.ppo_t):
                    ev = success_events(self._progress_counts_of(list(s[t])), self._progress_counts_of(list(s_[t])))
                    g = a[t][2].to(ev.device).view(-1, 1).long()
                    succ[t] = ev.gather(1, g).squeeze(1).float().cpu().numpy()
            r_w = r + self.worker_goal_reward * succ
            v_w_ = target_net.last_v_w.detach().flatten()
            v_target_w = compute_v_target(r_w, v_w_, d, config.gamma, config.ppo_t, config.batch, config.use_a_t).flatten()
            self.last_goal_success_rate = float(succ.mean())
            wandb_log_safe({"goal_success_rate": self.last_goal_success_rate}, commit=False)
            return self._ppo_split(s, a, a_cnt, d, v_target, v_target_w, hidden_s0)

        return ppo(
            s,
            a,
            a_cnt,
            d,
            v_target,
            self,
            config.gamma,
            config.alpha_v,
            config.alpha_h,
            config.ppo_k,
            config.ppo_eps,
            config.use_a_t,
            config.v_range,
            True,
            hidden_s0,
            False,
        )

    def _replay_split(self, s, raw_a, done, hidden_s0):
        """rl._replay_lstm, also collecting the worker value and the manager /
        worker probability parts (--dhrl_worker_goal_reward)."""
        self.clone_state(hidden_s0)
        v, v_w, pi_m, pi_w = [], [], [], []
        for t in range(len(s)):
            _, v_t, _, _ = self(s[t], force_action=raw_a[t])
            self.reset_state(done[t])
            v.append(v_t)
            v_w.append(self.last_v_w)
            pi_m.append(self.last_pi_parts[0])
            pi_w.append(self.last_pi_parts[1])
        return tuple(torch.cat(x).flatten() for x in (v, v_w, pi_m, pi_w))

    @staticmethod
    def _split_loss(v, v_w, pm, pw, pm_old, pw_old, a_cnt, v_target, v_target_w, env_only_worker=False):
        """One PPO loss with the manager part (pm) on the env-reward advantage
        and the worker part (pw) on the env + goal-success advantage; value,
        clipping and entropy terms as in rl.ppo. Returns (loss, entropy, rho)."""
        ppo_eps, alpha_v, alpha_h = config.ppo_eps, config.alpha_v, config.alpha_h
        if config.v_range is not None:
            v_target_c, v_target_w_c = v_target.clamp(*config.v_range), v_target_w.clamp(*config.v_range)
        else:
            v_target_c, v_target_w_c = v_target, v_target_w
        if config.use_a_t:
            v_adv, v_w_adv = torch.clamp(v, 0., None), torch.clamp(v_w, 0., None)
            loss_v = (v_target_c - v)[a_cnt] ** 2
            loss_v_w = (v_target_w_c - v_w)[a_cnt] ** 2
        else:
            v_adv, v_w_adv = v, v_w
            loss_v = (v_target_c - v) ** 2
            loss_v_w = (v_target_w_c - v_w) ** 2
        adv_m = (v_target - v_adv).detach()
        adv_w = (v_target_w - v_w_adv).detach()
        rho_m, rho_w = pm / pm_old, pw / pw_old

        def clipped(rho, adv):
            return -torch.minimum(rho * adv, torch.clamp(rho, 1 - ppo_eps, 1 + ppo_eps) * adv)

        loss_pi = torch.mean(clipped(rho_m, adv_m) + clipped(rho_w, adv_w))
        log_pi = torch.log(pm * pw + 1e-10)
        loss_h = alpha_h * torch.mean(log_pi.detach() * log_pi)
        entropy = -torch.mean(log_pi)
        lv = (torch.mean(loss_v) if loss_v.numel() > 0 else v.sum() * 0.0) \
            + (0.0 if env_only_worker else (torch.mean(loss_v_w) if loss_v_w.numel() > 0 else v_w.sum() * 0.0))
        return loss_pi + alpha_v * lv + loss_h, entropy, (rho_m * rho_w).mean()

    @staticmethod
    def _goal_credit_loss(v, pw, pw_old, v_target, credit):
        """Extra actor credit cannot turn nonpositive ENV advantage positive.

        No bonus enters rewards, bootstrap values, manager advantages or the
        termination critic. A sampled positive advantage is evidence, not a
        guarantee that an action is beneficial under the true value function.
        """
        baseline = torch.clamp(v, 0., None) if config.use_a_t else v
        adv = (v_target - baseline).detach()
        positive = torch.where(credit.bool() & (adv > 0), adv, torch.zeros_like(adv))
        rho = pw / pw_old
        return -torch.minimum(rho * positive, torch.clamp(rho, 1 - config.ppo_eps, 1 + config.ppo_eps) * positive).mean()

    def _ppo_split(self, s, raw_a, a_cnt, done, v_target, v_target_w, hidden_s0, goal_credit=None):
        """rl.ppo (lstm replay) with the split loss of _split_loss."""
        _, _, pm_old, pw_old = self._replay_split(s, raw_a, done, hidden_s0)
        pm_old, pw_old = pm_old.detach(), pw_old.detach()
        loss_avg, entropy_avg, norm_avg, pi_deviations = [], [], [], []
        for _ in range(config.ppo_k):
            v, v_w, pm, pw = self._replay_split(s, raw_a, done, hidden_s0)
            loss, entropy, rho = self._split_loss(v, v_w, pm, pw, pm_old, pw_old, a_cnt, v_target, v_target_w,
                                                  env_only_worker=goal_credit is not None)
            aux = None if goal_credit is None else self.worker_goal_credit * self._goal_credit_loss(v, pw, pw_old, v_target, goal_credit)
            if goal_credit is not None:
                env_baseline = torch.clamp(v.detach(), 0., None) if config.use_a_t else v.detach()
                self.last_goal_credit_rate = float((goal_credit & (v_target > env_baseline)).float().mean())
            norm = self._update(loss, worker_aux=aux)
            loss_avg.append(loss.item())
            entropy_avg.append(entropy.item())
            norm_avg.append(norm.item())
            pi_deviations.append(rho)
        return np.mean(loss_avg), np.mean(entropy_avg), np.mean(norm_avg), [x.item() for x in pi_deviations]

    def _update(self, loss, worker_aux=None):
        self.opt.zero_grad(set_to_none=True)
        worker_params = list(self.worker_gat.parameters()) + list(self.worker_norm.parameters()) + list(self.action_head.parameters())
        aux_grads = None
        if worker_aux is not None and worker_aux.requires_grad:
            # Differentiate ONLY w.r.t. action layers. Do not send semantic
            # credit through the manager encoder, goal bank or stop/value path.
            aux_grads = torch.autograd.grad(worker_aux, worker_params, retain_graph=True, allow_unused=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), config.opt_max_norm, error_if_nonfinite=True)
        if aux_grads is not None:
            # Positive sample advantages can still produce conflicting summed
            # gradients through a shared action network. Remove the component
            # of the extra gradient opposing the environmental worker gradient.
            if any(g is not None and not torch.isfinite(g).all() for g in aux_grads):
                raise FloatingPointError("Non-finite semantic worker gradient")
            base_sq = sum(float(p.grad.detach().double().square().sum()) for p in worker_params if p.grad is not None)
            dot = sum(float((g.detach().double() * p.grad.detach().double()).sum())
                      for p, g in zip(worker_params, aux_grads) if g is not None and p.grad is not None)
            if dot < 0 and base_sq > 0:
                aux_grads = tuple((torch.zeros_like(p) if g is None else g.detach()) - (dot / base_sq) * p.grad.detach()
                                  if p.grad is not None else g for p, g in zip(worker_params, aux_grads))
            worker_ids = {id(p) for p in worker_params}
            other_sq = sum(float(p.grad.detach().double().square().sum()) for p in self.parameters()
                           if id(p) not in worker_ids and p.grad is not None)
            # Preserve the already clipped environmental gradients outside the
            # worker, including the stop critic. Fit worker changes inside the
            # remaining global norm budget rather than rescaling other groups.
            budget = max(config.opt_max_norm ** 2 - other_sq, 0.) ** 0.5
            for p, g in zip(worker_params, aux_grads):
                if g is not None:
                    if not torch.isfinite(g).all():
                        raise FloatingPointError("Non-finite semantic worker gradient")
                    p.grad = g.detach().clone() if p.grad is None else p.grad + g.detach()
            torch.nn.utils.clip_grad_norm_(worker_params, budget, error_if_nonfinite=True)
        self.opt.step()
        wandb_log_safe({"grad_norm": grad_norm.item()}, commit=False)
        return grad_norm


# Alias for backward compatibility with any prior references
SimpleHRL = NASimNetDHRL
