#!/bin/bash
# Flat DYNAS baseline + qwen3.8 teacher, v2: Pen-DHRL-TD's settings (run gj2hxu9j,
# ~/dynas_td_qwen_capped.sh) plus what the flat nets need.
#   $1 = net class, $2 = observation format, $3 = label
#   train-flat-v2.sh NASimNetGNN_MAct graph_v2 gnn
#   train-flat-v2.sh NASimNetInvMAct  matrix   inv
#   train-flat-v2.sh NASimNetXAttMAct matrix   att
#
# Same as Pen-DHRL-TD: Dynamic+VarA+VarB training pool, Dynamic as the test scenario during
#   training, curriculum + IDS from the scenario YAMLs, lr 7e-4 / alpha_h 0.02 with the same decay
#   flags, 200 x 100 steps, 128 envs, seed 1, stopping allowed from epoch 0, best checkpoint by
#   Dynamic return, qwen capped teacher (distillation: same warm start, lambda schedule, stage
#   re-warm, RL-only last 10%) and --llm_shaping.
# Flat-net additions: -mp_iterations 2 -augment_with_action (DYNAS baseline architecture),
#   --stop_consistent_v_target (late-stopping fix), --terminate_explore_eps 0.05; the shaping
#   goal is the teacher head's prediction (flat nets have no subgoal of their own).
# Collapse fallback: if Dynamic eval episodes last <= 2 steps for 10 epochs in a row within the
#   first 40 epochs, the run is killed and restarted fresh with -force_continue_epochs 20.
# Rerunning the same command resumes an interrupted run from its newest checkpoint (state file).
# Testing: IDS ON (evaluation uses the final curriculum stage), 5 scenarios x {model_best, model}.
# SMOKE=1 SMOKE_DIR=... runs the same pipeline at tiny scale, writing everything to $SMOKE_DIR.
set -uo pipefail
cd /home/user1/Desktop/DYNAS/NASimEmu-agents
source ../venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
NETCLASS=${1:?net class}; OBS=${2:?observation format}; TAG=${3:?label}
SC=../scenarios
POOL=$SC/corp_100hosts_dynamic.v2.yaml:$SC/corp_100hosts_dynamic_varA.v2.yaml:$SC/corp_100hosts_dynamic_varB.v2.yaml
QWEN=training_data/llm_teacher_qwen38_hist_capped
NET="-net_class $NETCLASS -mp_iterations 2 -augment_with_action"
LABEL=td_v2_${TAG}
SCENS="corp_100hosts_dynamic corp_100hosts_dynamic_bridge corp_100hosts_dynamic_varA corp_100hosts_dynamic_varB corp_100hosts_dynamic_test"
if [ "${SMOKE:-0}" = 1 ]; then
  OUT=${SMOKE_DIR:?SMOKE_DIR required}/$TAG; mkdir -p $OUT
  export WANDB_DIR=$OUT NASIMEMU_RUN_LOG_DIR=$OUT/runs NASIMEMU_LATEST_DIR=$OUT/latest NASIMEMU_TRAIN_LOCK_PATH=$OUT/.lock
  WB=$OUT/wandb; RESULTS=$OUT/results.txt; LOG=$OUT/script.log; STATE=$OUT/state
  TRAIN="-cpus 8 -batch 16 -epoch 30 -max_epochs 4 --llm_distill_warmup_epochs 1"
  CHECK_N=2; CHECK_WITHIN=4; EVAL_CPUS=8
  SCENS="corp_100hosts_dynamic"
else
  WB=wandb; RESULTS=$HOME/dynas_td_v2_${TAG}_results.txt; LOG=$HOME/dynas_td_v2_${TAG}.log; STATE=$HOME/dynas_td_v2_${TAG}.state
  TRAIN="-cpus 16 -batch 128 -epoch 100 -max_epochs 200"
  CHECK_N=10; CHECK_WITHIN=40; EVAL_CPUS=16
fi
LATEST=${NASIMEMU_LATEST_DIR:-training_data/latest}/latest.json
echo "[$LABEL] log: $LOG" >&2
exec >>"$LOG" 2>&1

for S in $SCENS corp_100hosts_dynamic_varA corp_100hosts_dynamic_varB; do
  sed -n '/^curriculum:/,/^  enabled/p' $SC/$S.v2.yaml | grep -q "^  enabled: true" || { echo "!!! curriculum not enabled in $SC/$S.v2.yaml"; exit 1; }
done

# ---- run state (lets a rerun of the same command resume) ----
FC=0; RUNS=""; COLLAPSED_RUNS=""; TRAINED=0; DONE=0
[ -f "$STATE" ] && source "$STATE"
save_state() {
  printf 'FC=%s\nRUNS="%s"\nCOLLAPSED_RUNS="%s"\nTRAINED=%s\nDONE=%s\n' "$FC" "$RUNS" "$COLLAPSED_RUNS" "$TRAINED" "$DONE" > "$STATE"
}
if [ "$DONE" = 1 ]; then echo "### [$LABEL] already finished (state $STATE); nothing to do ($(date))"; exit 0; fi

collapse_check() {  # exit 0 = collapsed: Dynamic eval episodes <= 2 steps for CHECK_N epochs in a row
  python3 - "$LATEST" $CHECK_N $CHECK_WITHIN <<'EOF'
import json, sys
path, n, within = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
try:
    rows = [json.loads(l) for l in open(path) if l.strip()]
except Exception:
    sys.exit(1)
run = 0
for r in rows[:within]:
    x = (r.get('eval_tst') or {}).get('eplen_avg')
    run = run + 1 if (x is not None and x <= 2) else 0
    if run >= n:
        sys.exit(0)
sys.exit(1)
EOF
}

train() {  # $1 = -force_continue_epochs, $2 = resume args (may be empty); returns 3 on collapse
  local fc=$1 res=$2 before run="" pid
  before=$(ls -d $WB/offline-run-*/ 2>/dev/null | sort)
  echo "### [$LABEL] training $NETCLASS ($OBS), force_continue=$fc, resume=${res:-none}, smoke=${SMOKE:-0} ($(date))"
  python main.py $POOL --test_scenario $SC/corp_100hosts_dynamic.v2.yaml \
    -device cpu $TRAIN -force_continue_epochs $fc $res --no_debug \
    $NET -use_a_t \
    -episode_step_limit 400 -observation_format $OBS \
    -lr 0.0007 -alpha_h 0.02 \
    --sched_lr_rate 10000 --sched_lr_factor 0.8 --sched_lr_min 0.0003 \
    --sched_alpha_h_rate 15000 --sched_alpha_h_factor 0.5 --sched_alpha_h_min 0.005 \
    -seed 1 -save_best_metric reward_avg_episodes \
    --llm_distill --llm_distill_dataset $QWEN --llm_distill_split train --llm_shaping \
    --stop_consistent_v_target --terminate_explore_eps 0.05 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    if [ -z "$run" ]; then
      run=$(comm -13 <(echo "$before") <(ls -d $WB/offline-run-*/ 2>/dev/null | sort) | head -1); run=${run%/}
      if [ -n "$run" ]; then RUNS="${RUNS:+$RUNS }$run"; save_state; echo "### [$LABEL] run dir $run"; fi
    fi
    if [ -z "$res" ] && [ "$fc" = 0 ] && collapse_check; then
      echo "### [$LABEL] COLLAPSE: Dynamic eval episodes <= 2 steps for $CHECK_N epochs in a row; stopping this run ($(date))"
      # stop the env worker processes too (SubprocVecEnv children), then the trainer
      pkill -TERM -P $pid 2>/dev/null; kill $pid 2>/dev/null; wait $pid
      return 3
    fi
  done
  wait $pid
}

evaluate() {  # run_dir
  for CK in model_best.pt model.pt; do
    echo "### [$LABEL] testing $1/files/$CK on $(echo $SCENS | wc -w) scenario(s), IDS ON ($(date))"
    for S in $SCENS; do
      echo "== $S"
      python main.py $SC/$S.v2.yaml --test_scenario $SC/$S.v2.yaml --eval --eval_split test \
        -load_model "$1/files/$CK" -device cpu -cpus $EVAL_CPUS -batch 16 -seed 1000000 \
        $NET -use_a_t -episode_step_limit 400 -observation_format $OBS \
        2>&1 | grep -E "^[{ ]*(.eval_tst.|.reward_avg|.eplen_avg|.captured_avg)|Traceback|Error" | sed "s/np.float64(\([^)]*\))/\1/g"
    done
  done
}

# ---- training (fresh, resumed, or collapse fallback) ----
if [ "$TRAINED" != 1 ]; then
  RES=""
  LAST=${RUNS##* }
  if [ -n "${RESUME_FROM:-}" ]; then RES="-load_model $RESUME_FROM --resume"
  elif [ -n "$LAST" ] && [ -f "$LAST/files/model.pt" ]; then RES="-load_model $LAST/files/model.pt --resume"
  fi
  train $FC "$RES"; rc=$?
  if [ $rc = 3 ]; then
    COLLAPSED_RUNS="${COLLAPSED_RUNS:+$COLLAPSED_RUNS }${RUNS##* }"; RUNS=""; FC=20; save_state
    echo "### [$LABEL] restarting fresh with -force_continue_epochs $FC ($(date))"
    train $FC ""; rc=$?
  fi
  echo "### [$LABEL] training exit=$rc runs=[$RUNS] ($(date))"
  [ $rc = 0 ] || exit $rc
  TRAINED=1; save_state
fi

# ---- checkpoints: a resumed segment writes model_best.pt only when it beats the earlier best,
# so the newest model_best.pt over all segments is the run's best ----
FINAL=${RUNS##* }
BEST=""
for R in $RUNS; do [ -f "$R/files/model_best.pt" ] && BEST="$R/files/model_best.pt"; done
if [ -n "$BEST" ] && [ "$BEST" != "$FINAL/files/model_best.pt" ]; then
  cp "$BEST" "$FINAL/files/model_best.pt" && echo "### [$LABEL] using model_best.pt from $(dirname "$BEST")"
fi

# ---- test ----
EV=$(mktemp)
evaluate "$FINAL" | tee $EV
python3 - $EV "$FINAL" "$NETCLASS" "$FC" > $RESULTS <<'EOF'
import re, sys
lines = open(sys.argv[1]).read().splitlines()
print(f"{sys.argv[3]} + qwen3.8 teacher (distillation + shaping), v2 = Pen-DHRL-TD settings + "
      f"--stop_consistent_v_target, --terminate_explore_eps 0.05, force_continue {sys.argv[4]}; "
      f"curriculum + IDS ON in training, IDS ON testing. Run: {sys.argv[2]}")
print("Test: -batch 16 -seed 1000000\n")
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
grep -h "\[save_best\]" <(tr '\r' '\n' < $LOG) | tail -1 >> $RESULTS
DONE=1; save_state
echo "### [$LABEL] DONE, results in $RESULTS ($(date))"
