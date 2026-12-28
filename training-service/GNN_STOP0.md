GNN-TD stopping experiment

Launch once existing Attention training has finished:

    bash training-service/train-gnn-stop0.sh

Prepared only; not launched while the shared training lock is held.
Fresh training is required. Architecture and all other GNN-TD training flags stay unchanged, including --terminate_explore_eps 0.05. PendHRL-specific shaping is still omitted because the flat model does not support it. This isolates the force-continue flag rather than making all PendHRL settings identical.

At epoch 10 (train_step 1000), inspect the per-run JSON records under gnn-stop0/<timestamp>/runs. Compare eval_trn and eval_tst episode length, captured hosts, and episode return across recent epochs. Length near one step together with negligible captured hosts indicates immediate-stop collapse; do not count this as improved efficiency. Stop a clearly collapsed run before spending the remaining budget. This checkpoint is a manual review; the launcher does not automatically stop at epoch 10.

If viable, finish the original 200-epoch schedule and evaluate the best and final checkpoints. Compare against DYNAS GNN on the same seeds, IDS regime and scenarios, reporting episode return, reward per step, captures and length together. Only after it beats DYNAS GNN should the matching no-teacher run be considered. This initial comparison alone cannot attribute a gain to the teacher.
