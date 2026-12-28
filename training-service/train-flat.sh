#!/bin/bash
# Flat DYNAS baseline + qwen3.8:27b teacher on the SAME capped dataset as Pen-DHRL-TD run
# gj2hxu9j (llm_teacher_qwen38_hist_capped, 4,713 train records).
#   $1 = net class, $2 = observation format, $3 = label
#   ~/dynas_td_qwen_capped_flat.sh NASimNetGNN_MAct  graph_v2 gnn
#   ~/dynas_td_qwen_capped_flat.sh NASimNetInvMAct   matrix   inv
#   ~/dynas_td_qwen_capped_flat.sh NASimNetXAttMAct  matrix   att
# Training: curriculum ON with IDS ON (baseline -> medium -> full, from the repo's scenario YAMLs).
# Testing: IDS ON (evaluation uses the final curriculum stage), 5 scenarios x {model_best, model}.
# Flat nets have no goal slots: the teacher trains an auxiliary 8-way goal head on the pooled
# graph-level features (never selects actions); same warm start, loss, class weights, smoothing,
# lambda schedule and stage re-warm as Pen-DHRL-TD. No reward shaping (needs an active goal).
# Flags = gj2hxu9j's, with -net_class $1 + the baselines' -mp_iterations 2 -augment_with_action,
# without --llm_shaping, and -force_continue_epochs 100 (NASimEmu's setting for the flat baselines:
# their termination rule is value <= 0, and with 0 they collapse to stopping at step 1).
# Invariant/Attention need -observation_format matrix (they crash on graph_v2).
# Code change: ~/dynas_flat_distill.patch.
# SMOKE=1 runs the identical pipeline at tiny scale (16 envs, 4 x 30 steps, termination allowed
# from epoch 3), writing everything to $SMOKE_DIR instead of the repo / home directory.
set -uo pipefail
cd /home/user1/Desktop/DYNAS/NASimEmu-agents
source ../venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
NETCLASS=${1:?net class}; OBS=${2:?observation format}; TAG=${3:?label}
SC=../scenarios
POOL=$SC/corp_100hosts_dynamic.v2.yaml:$SC/corp_100hosts_dynamic_varA.v2.yaml:$SC/corp_100hosts_dynamic_varB.v2.yaml
QWEN=training_data/llm_teacher_qwen38_hist_capped
NET="-net_class $NETCLASS -mp_iterations 2 -augment_with_action"
LABEL=td_qwen38_hist_capped_${TAG}
if [ "${SMOKE:-0}" = 1 ]; then
  OUT=${SMOKE_DIR:?SMOKE_DIR required}/$TAG; mkdir -p $OUT
  export WANDB_DIR=$OUT NASIMEMU_RUN_LOG_DIR=$OUT/runs NASIMEMU_LATEST_DIR=$OUT/latest NASIMEMU_TRAIN_LOCK_PATH=$OUT/.lock
  WB=$OUT/wandb; RESULTS=$OUT/results.txt; LOG=$OUT/script.log
  TRAIN="-cpus 8 -batch 16 -epoch 30 -max_epochs 4 -force_continue_epochs 2 --llm_distill_warmup_epochs 1"
else
  WB=wandb; RESULTS=/home/user1/dynas_td_qwen_capped_${TAG}_results.txt; LOG=/home/user1/dynas_td_qwen_capped_${TAG}.log
  TRAIN="-cpus 16 -batch 128 -epoch 100 -max_epochs 200 -force_continue_epochs 100"
fi

for S in corp_100hosts_dynamic corp_100hosts_dynamic_bridge corp_100hosts_dynamic_varA corp_100hosts_dynamic_varB corp_100hosts_dynamic_test; do
  sed -n '/^curriculum:/,/^  enabled/p' $SC/$S.v2.yaml | grep -q "^  enabled: true" || { echo "!!! curriculum not enabled in $SC/$S.v2.yaml"; exit 1; }
done

evaluate() {  # run_dir
  for CK in model_best.pt model.pt; do
    echo "### [$LABEL] testing $1/files/$CK on all 5 scenarios, IDS ON ($(date))"
    for S in corp_100hosts_dynamic corp_100hosts_dynamic_bridge corp_100hosts_dynamic_varA corp_100hosts_dynamic_varB corp_100hosts_dynamic_test; do
      echo "== $S"
      python main.py $SC/$S.v2.yaml --test_scenario $SC/$S.v2.yaml --eval --eval_split test \
        -load_model "$1/files/$CK" -device cpu -cpus 16 -batch 16 -seed 1000000 \
        $NET -use_a_t -episode_step_limit 400 -observation_format $OBS \
        2>&1 | grep -E "^[{ ]*(.eval_tst.|.reward_avg|.eplen_avg|.captured_avg)|Traceback|Error" | sed "s/np.float64(\([^)]*\))/\1/g"
    done
  done
}

# RESUME_FROM=<run>/files/model.pt continues an interrupted run from its embedded trainer state
# (step, optimizer, target net, lr, alpha_h, best value, RNG); the warm start is skipped.
RES=""
[ -n "${RESUME_FROM:-}" ] && RES="-load_model $RESUME_FROM --resume"

BEFORE=$(ls -d $WB/offline-run-*/ 2>/dev/null | sort)
echo "### [$LABEL] training $NETCLASS ($OBS), dataset=$QWEN, curriculum + IDS on, smoke=${SMOKE:-0}, resume_from=${RESUME_FROM:-none} ($(date))"
python main.py $POOL --test_scenario $SC/corp_100hosts_dynamic.v2.yaml \
  -device cpu $TRAIN $RES --no_debug \
  $NET -use_a_t \
  -episode_step_limit 400 -observation_format $OBS \
  -lr 0.0007 -alpha_h 0.02 \
  --sched_lr_rate 10000 --sched_lr_factor 0.8 --sched_lr_min 0.0003 \
  --sched_alpha_h_rate 15000 --sched_alpha_h_factor 0.5 --sched_alpha_h_min 0.005 \
  -seed 1 -save_best_metric reward_avg_episodes \
  --llm_distill --llm_distill_dataset $QWEN --llm_distill_split train --terminate_explore_eps 0.05
rc=$?
RUN=$(comm -13 <(echo "$BEFORE") <(ls -d $WB/offline-run-*/ 2>/dev/null | sort) | head -1); RUN=${RUN%/}
echo "### [$LABEL] training exit=$rc run_dir=$RUN ($(date))"
# A resumed run writes model_best.pt only if it beats the best from before the interruption;
# otherwise the best checkpoint is still the one in the interrupted run's directory.
if [ -n "${RESUME_FROM:-}" ] && [ -n "$RUN" ] && [ ! -f "$RUN/files/model_best.pt" ]; then
  cp "$(dirname "$RESUME_FROM")/model_best.pt" "$RUN/files/model_best.pt" && \
    echo "### [$LABEL] no new best after resume; using model_best.pt from $(dirname "$RESUME_FROM")"
fi
if [ $rc -eq 0 ] && [ -n "$RUN" ]; then
  EV=$(mktemp)
  evaluate "$RUN" | tee $EV
  python3 - $EV "$RUN" "$NETCLASS" > $RESULTS <<'EOF'
import re, sys
lines = open(sys.argv[1]).read().splitlines()
print(f"{sys.argv[3]} + qwen3.8 teacher, capped dataset, curriculum + IDS ON in training, IDS ON testing. Run: {sys.argv[2]}")
print("Test: 5 scenarios, -batch 16 -seed 1000000\n")
ck = None; rows = {}
for l in lines:
    m = re.search(r"testing .*/files/(\S+) on", l)
    if m: ck = m.group(1); rows[ck] = []; continue
    m = re.match(r"== (\S+)", l)
    if m: rows[ck].append([m.group(1).replace("corp_100hosts_", ""), None, None, None, None]); continue
    for k, i in (("reward_avg_episodes", 1), ("captured_avg", 2), ("eplen_avg", 3), ("reward_avg", 4)):
        m = re.search(rf"'{k}': ([-\d.eE]+)", l)
        if m and rows.get(ck): rows[ck][-1][i] = float(m.group(1))
for ck, rs in rows.items():
    print(f"{ck}\n  {'scenario':18s} {'reward/step':>11s} {'return':>8s} {'captured':>9s} {'ep.length':>10s}")
    for r in rs:
        f = lambda v, p: f"{v:.{p}f}" if v is not None else "n/a"
        print(f"  {r[0]:18s} {f(r[4],2):>11s} {f(r[1],2):>8s} {f(r[2],2):>9s} {f(r[3],1):>10s}")
    ok = [r for r in rs if None not in r]
    if len(ok) == len(rs) and rs:
        n = len(rs)
        print(f"  {'mean of ' + str(n):18s} {sum(r[4] for r in rs)/n:11.2f} {sum(r[1] for r in rs)/n:8.2f} {sum(r[2] for r in rs)/n:9.2f} {sum(r[3] for r in rs)/n:10.1f}")
    print()
EOF
  rm -f $EV
  [ -f "$LOG" ] && grep -h "\[save_best\]" <(tr '\r' '\n' < $LOG) | tail -1 >> $RESULTS
fi
echo "### DONE ($(date))"
