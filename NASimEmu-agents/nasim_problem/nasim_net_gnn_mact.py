from nasimemu.nasim.envs.host_vector import HostVector

import torch, numpy as np
import torch_geometric

from numba import jit

from torch.nn import *
from torch_geometric.data import Data, Batch

from rl import a2c, ppo
from config import config
from net import Net

from graph_nns import *
from .net_utils import *

import wandb

class NASimNetGNN_MAct(Net):
    def __init__(self):
        super().__init__()

        self.embed_node = Sequential( Linear(config.node_dim + config.pos_enc_dim, config.emb_dim), LeakyReLU() )
        self.gnn = MultiMessagePassingWithGlobalNode(config.mp_iterations)

        # self.node_select = Sequential(Linear(config.emb_dim, config.emb_dim), LeakyReLU(), Linear(config.emb_dim, 5)) # node features -> node probability for all 5 actions
        # self.action_select = Sequential(Linear(config.emb_dim * 2, config.emb_dim), LeakyReLU(), Linear(config.emb_dim, 5))  # global features -> 5 actions
        # self.value_function = Sequential(Linear(config.emb_dim * 2, config.emb_dim), LeakyReLU(), Linear(config.emb_dim, 1)) # global features -> state value

        # self.node_select = Linear(config.emb_dim, 1) # node features -> node probability
        self.action_select = Linear(config.emb_dim, config.action_dim)  # node features -> actions

        self.value_function = Linear(config.emb_dim, 1) # global features -> state value

        # Auxiliary teacher-goal head (only with --llm_distill): predicts the
        # LLM teacher's 8-way goal label from the pooled graph features. It
        # never selects actions -- its gradient only shapes the shared encoder
        # (embed_node + gnn). Created before the optimizer so AdamW sees it.
        # Net.load() drops its weights when a checkpoint is loaded without it
        # (e.g. plain evaluation), since acting does not need it.
        if getattr(config, 'aux_goal_head', False):
            from llm_teacher.goal_ontology import GOAL_NAMES
            self.goal_head = Linear(config.emb_dim, len(GOAL_NAMES))

        self.opt = torch.optim.AdamW(self.parameters(), lr=config.opt_lr, weight_decay=config.opt_l2)
        # self.opt = torch.optim.RAdam(self.parameters(), lr=config.opt_lr, weight_decay=config.opt_l2)
        self.to(self.device)

        self.force_continue = False

    @staticmethod
    def prepare_batch(s_batch):
        node_feats, edge_index, node_index, pos_index = zip(*s_batch)

        node_feats = [torch.tensor(x, dtype=torch.float32, device=config.device) for x in node_feats]
        # edge_attr  = [torch.tensor(x, dtype=torch.float32, device=config.device) for x in edge_attr]
        edge_index = [torch.tensor(x, dtype=torch.int64, device=config.device) for x in edge_index]

        # create batch
        data = [Data(x=node_feats[i], edge_index=edge_index[i]) for i in range( len(s_batch) )]
        data_lens = [x.num_nodes for x in data]
        batch = Batch.from_data_list(data)
        batch_ind = batch.batch.to(config.device) # graph indices in the batch

        #TODO node index requires concat
        node_index = np.concatenate(node_index)
        pos_index = torch.tensor(np.concatenate(pos_index)).to(config.device)

        return data, data_lens, batch, batch_ind, node_index, pos_index

    def forward(self, s_batch, only_v=False, complete=False, force_action=None, only_subgoal_logits=False, reset_hidden=False, only_policy_stats=False):
        # reset_hidden is accepted for interface parity with NASimNetDHRL's
        # distillation call; this network is not recurrent, so there is no
        # rollout state to save or restore.
        from .aux_goal import flat_replay_action
        force_action, forced_stop = flat_replay_action(force_action)
        data, data_lens, batch, batch_ind, node_index, pos_index = self.prepare_batch(s_batch)
        x = batch.x

        # Teacher-dataset states were stored without -augment_with_action's
        # last-action one-hot (18 columns appended after the host features,
        # all zero at episode start). Pad them with zeros -- the env's own
        # "no previous action" encoding -- so they match config.node_dim.
        if only_subgoal_logits and x.shape[1] < config.node_dim:
            if getattr(config, 'observation_context', False):
                from nasimemu.decision_context import runtime_context_width
                CONTEXT_WIDTH=runtime_context_width()
                x = torch.cat([x[:, :-CONTEXT_WIDTH], x.new_zeros(len(x), config.node_dim - x.shape[1]), x[:, -CONTEXT_WIDTH:]], dim=1)
            else:
                x = torch.nn.functional.pad(x, (0, config.node_dim - x.shape[1]))

        # process state
        pos_enc = positional_encoding(pos_index, dim=config.pos_enc_dim)
        x = torch.cat([x, pos_enc], dim=1)    # add positional encoding

        x = self.embed_node(x)
        xg_init = None # TODO
        x, x_pooled = self.gnn(x, xg_init, batch.edge_attr, batch.edge_index, batch_ind, batch.num_graphs, data_lens)

        if only_subgoal_logits:
            if not hasattr(self, 'goal_head'):
                raise RuntimeError("NASimNetGNN_MAct was built without goal_head (config.aux_goal_head is off)")
            return self.goal_head(x_pooled)

        # decode value
        value = self.value_function(x_pooled)

        if only_v:
            return value

        if only_policy_stats:
            logits = self.action_select(x)
            logits = logits.masked_fill((batch.x[:, 0] == 1).unsqueeze(1), -float("inf"))
            group = torch.repeat_interleave(batch_ind, config.action_dim)
            probs = torch_geometric.utils.softmax(logits.flatten(), group)
            return value.flatten(), probs, group

        def sample_action(x):
            out_action = self.action_select(x)

            subnet_nodes = batch.x[:, 0] == 1
            out_action[subnet_nodes] = -np.inf # subnet nodes cannot be selected

            action_softmax = torch_geometric.utils.softmax(out_action.flatten(), torch.repeat_interleave(batch_ind, config.action_dim))

            data_lens_a = (np.array(data_lens) * config.action_dim).tolist()

            if force_action is not None:
                action_selected = force_action
            else:
                action_selected = segmented_sample(action_softmax, data_lens_a)

            data_starts = np.concatenate( ([0], data_lens_a[:-1]) )
            data_starts = torch.tensor(data_starts, device=self.device, dtype=torch.int64)
            a_index = torch.cumsum(data_starts, 0) + action_selected
            a_prob = action_softmax[a_index].view(-1, 1)

            return a_prob, a_index, action_selected

        # return complete probs for debug
        # if complete:
        #     # node probs
        #     node_activation = self.node_select(x)
        #     subnet_nodes = batch.x[:, 0] == 1
        #     node_activation[subnet_nodes] = -np.inf # subnet nodes cannot be selected
        #     node_softmax = torch_geometric.utils.softmax(node_activation.flatten(), batch_ind)

        #     # action probs
        #     out_action = self.action_select(x)
        #     action_softmax = torch.softmax(out_action, dim=1)

        #     return node_softmax, action_softmax, value, q_val

        # select an action & node
        a_prob, a_index, action_selected = sample_action(x)

        a_id = (action_selected % config.action_dim).clone().cpu().numpy()
        # n_id = (action_selected // config.action_dim).clone().cpu().numpy() # node index within one graph in the batch
        # targets = np.array([HostVector(data[bid].x[n_id[bid], 1:]).address for bid in range(len(s_batch))]).reshape(-1, 2) # 1: because the first index is subnet/host type (added in env_utils.convert_to_graph())

        n_index = a_index.cpu().numpy() // config.action_dim # global node index for the whole batch
        targets = node_index[n_index].reshape(-1, 2)                  # ^^ ought to be the same
        # assert np.all(targets_2 == targets)

        # total probability of the action is the product of probabilites of selecting a node and a particular action on this node
        tot_prob = a_prob # * n_prob
        env_actions = a_id

        from .aux_goal import flat_termination
        terminate = flat_termination(self, value, forced_stop)
        if terminate.any():
            env_actions[terminate.flatten().cpu().numpy()] = -1
            tot_prob[terminate] = .5 # don't update probabilities when terminated (also, don't put 0. there, when it goes through torch.log, it throws nan errors)

        # targets = node_index[n_index.cpu()].reshape(-1, 2)
        actions = list(zip(targets, env_actions))
        from .aux_goal import flat_raw_action
        raw_actions = flat_raw_action(action_selected, terminate)

        return actions, value, tot_prob, raw_actions

    # def update(self, trace, target_net=None):
    def update(self, trace, target_net=None, hidden_s0=None):
        sx, a, a_cnt, r, sx_, d = zip(*trace)

        s = np.empty((config.ppo_t, config.batch), dtype=object)
        s[:,:] = sx

        s_ = np.empty((config.ppo_t, config.batch), dtype=object)
        s_[:,:] = sx_

        r = np.vstack(r)
        d = np.vstack(d)

        from .aux_goal import flat_cat_actions
        a = flat_cat_actions(a)

        if target_net is None:
            target_net = self

        # be carefull here: d_true will not work with PPO (as currently implemented)
        # the true next state is given only here as s_, but inside the sequence itself, we use 
        # plain next state - this is OK if all d_true == d, but wrong otherwise

        v_ = target_net(s_[-1], only_v=True)
        v_ = v_.detach().flatten()    

        if getattr(config, 'stop_consistent_v_target', False) and config.use_a_t:
            # --stop_consistent_v_target: cut the future where this net's own
            # stop rule (V <= 0) would end the episode (see net_utils).
            with torch.no_grad():
                v_next_all = target_net(np.concatenate(s_), only_v=True).flatten()
            v_target = compute_v_target_stop_consistent(r, v_next_all, d, config.gamma, config.ppo_t, config.batch)
        else:
            v_target = compute_v_target(r, v_, d, config.gamma, config.ppo_t, config.batch, config.use_a_t)

        # print(d)
        # print(r)
        # print("q_", q_)
        # print("q_target", q_target)
        # exit()

        s = np.concatenate(s)
        v_target = v_target.flatten()
        a_cnt = torch.tensor(np.concatenate(a_cnt), dtype=torch.bool, device=self.device)

        # print(f"\nv={v_.mean():.2f}, v_t={v_target.mean():.2f} / q={q_.mean():.2f}, q_t={q_target.mean():.2f}")
        wandb.log(dict(v=v_.mean(), v_t=v_target.mean()), commit=False)

        return ppo(s, a, a_cnt, d, v_target, self, config.gamma, config.alpha_v, self.alpha_h, config.ppo_k, config.ppo_eps, config.use_a_t, config.v_range)

    def _update(self, loss):
        self.opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters(), config.opt_max_norm) # clip the gradient norm
        self.opt.step()

        return norm        

    # the net will be forced not to issue TerminalAction
    def set_force_continue(self, force):
        self.force_continue = force
