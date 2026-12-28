#!/bin/bash
# Pen-DHRL arms for the TD comparison, protocol p2 (2026-11-15). Every arm uses the base settings of
# Pen-DHRL-TD gj2hxu9j (Dynamic+VarA+VarB pool, curriculum + IDS from the YAMLs, lr / alpha_h schedules,
# seed 1, 200 x 100 steps, 128 envs, best checkpoint by Dynamic return, 5-scenario IDS-on test) plus
# both PPO replay fixes:
#   --dhrl_replay_true_switch    replay re-scores the manager's actual hold/switch decision
#   --dhrl_replay_recorded_stop  replay re-scores the recorded stop decision under the recorded gate
# MODE=td        + qwen3.8 capped teacher (distillation, same schedule as gj2hxu9j, no --llm_shaping)
#                + goal mechanism: --dhrl_goal_success --dhrl_worker_goal_reward 0.5
# MODE=base      plain Pen-DHRL: no teacher, no goal mechanism
# MODE=goalonly  td without the teacher (goal mechanism kept): td vs goalonly = teacher only
# MODE=shuffled  td with shuffled teacher labels (--llm_distill_shuffle_labels; cannot resume)
# Files: ~/dynas_pen_p2_<mode>.{log,state} and ~/dynas_pen_p2_<mode>_results.txt
# Rerunning the same command resumes from the newest segment; each resumed segment's run directory is
# tracked, the best checkpoint is taken over all segments, and the run is only marked done when every
# evaluation exited cleanly with complete, finite metrics.
# SMOKE=1 SMOKE_DIR=... (optional SMOKE_TRAIN / SMOKE_EVAL_CPUS / SMOKE_SCENS) runs at tiny scale.
set -uo pipefail
cd /home/user1/Desktop/DYNAS/NASimEmu-agents || exit 1
source ../venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
SC=../scenarios
POOL=$SC/corp_100hosts_dynamic.v2.yaml:$SC/corp_100hosts_dynamic_varA.v2.yaml:$SC/corp_100hosts_dynamic_varB.v2.yaml
QWEN=training_data/llm_teacher_qwen38_hist_capped
FIX="--dhrl_replay_true_switch --dhrl_replay_recorded_stop"
TEACH="--llm_distill --llm_distill_dataset $QWEN --llm_distill_split train"
GOAL="--dhrl_goal_success --dhrl_worker_goal_reward 0.5"; EVALGOAL="--dhrl_goal_success"
EXTRA=""; WARM="--llm_distill_warmup_epochs 1"
MODE=${MODE:-td}
case "$MODE" in
  td)       ;;
  base)     TEACH=""; GOAL=""; EVALGOAL=""; WARM="" ;;
  goalonly) TEACH=""; WARM="" ;;
  shuffled) EXTRA="--llm_distill_shuffle_labels" ;;
  *) echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
TAG=p2_$MODE
SCENS="corp_100hosts_dynamic corp_100hosts_dynamic_bridge corp_100hosts_dynamic_varA corp_100hosts_dynamic_varB corp_100hosts_dynamic_test"
if [ "${SMOKE:-0}" = 1 ]; then
  OUT=${SMOKE_DIR:?SMOKE_DIR required}/$TAG; mkdir -p $OUT
  export WANDB_DIR=$OUT NASIMEMU_RUN_LOG_DIR=$OUT/runs NASIMEMU_LATEST_DIR=$OUT/latest NASIMEMU_TRAIN_LOCK_PATH=$OUT/.lock
  WB=$OUT/wandb; LOG=$OUT/script.log; STATE=$OUT/state; RESULTS=$OUT/results.txt
  TRAIN=${SMOKE_TRAIN:-"-cpus 8 -batch 16 -epoch 30 -max_epochs 4 $WARM"}; EVAL_CPUS=${SMOKE_EVAL_CPUS:-8}
  SCENS=${SMOKE_SCENS:-corp_100hosts_dynamic_varA}
else
  WB=wandb; LOG=$HOME/dynas_pen_$TAG.log; STATE=$HOME/dynas_pen_$TAG.state; RESULTS=$HOME/dynas_pen_${TAG}_results.txt
  TRAIN="-cpus 16 -batch 128 -epoch 100 -max_epochs 200"; EVAL_CPUS=16
fi
echo "[$TAG] log: $LOG" >&2
exec >>"$LOG" 2>&1

RUNS=""; TRAINED=0; DONE=0
[ -f "$STATE" ] && source "$STATE"
save_state() { printf 'RUNS="%s"\nTRAINED=%s\nDONE=%s\n' "$RUNS" "$TRAINED" "$DONE" > "$STATE"; }
if [ "$DONE" = 1 ]; then echo "### [$TAG] already finished ($(date))"; exit 0; fi

# ---- training: a fresh run, or a resumed segment of the newest one ----
if [ "$TRAINED" != 1 ]; then
  LAST=${RUNS##* }; RES=""
  if [ -n "$LAST" ] && [ -f "$LAST/files/model.pt" ]; then
    [ -n "$EXTRA" ] && { echo "### [$TAG] the shuffled-label control cannot resume; remove $STATE to restart"; exit 1; }
    RES="-load_model $LAST/files/model.pt --resume"
  fi
  before=$(ls -d $WB/offline-run-*/ 2>/dev/null | sort)
  echo "### [$TAG] training, mode=$MODE, resume=${RES:-none} ($(date))"
  python main.py $POOL --test_scenario $SC/corp_100hosts_dynamic.v2.yaml \
    -device cpu $TRAIN --no_debug \
    -net_class NASimNetDHRL -force_continue_epochs 0 -use_a_t \
    -episode_step_limit 400 -observation_format graph_v2 \
    -lr 0.0007 -alpha_h 0.02 \
    --sched_lr_rate 10000 --sched_lr_factor 0.8 --sched_lr_min 0.0003 \
    --sched_alpha_h_rate 15000 --sched_alpha_h_factor 0.5 --sched_alpha_h_min 0.005 \
    -seed 1 -save_best_metric reward_avg_episodes \
    $TEACH $EXTRA $GOAL $FIX $RES &
  pid=$!; seg=""
  while kill -0 $pid 2>/dev/null; do
    sleep 30
    if [ -z "$seg" ]; then   # this segment's own run directory (a resume writes a new one)
      seg=$(comm -13 <(echo "$before") <(ls -d $WB/offline-run-*/ 2>/dev/null | sort) | head -1); seg=${seg%/}
      [ -n "$seg" ] && { RUNS="${RUNS:+$RUNS }$seg"; save_state; echo "### [$TAG] segment run dir $seg"; }
    fi
  done
  wait $pid; rc=$?
  if [ -z "$seg" ]; then
    seg=$(comm -13 <(echo "$before") <(ls -d $WB/offline-run-*/ 2>/dev/null | sort) | head -1); seg=${seg%/}
    [ -n "$seg" ] && { RUNS="${RUNS:+$RUNS }$seg"; save_state; }
  fi
  echo "### [$TAG] training exit=$rc segments=[$RUNS] ($(date))"
  [ $rc = 0 ] || exit $rc
  [ -n "$seg" ] && [ -f "$seg/files/model.pt" ] || { echo "### [$TAG] training produced no checkpoint in this segment"; exit 1; }
  TRAINED=1; save_state
fi

# ---- checkpoints: final = newest segment; best = newest model_best.pt over all segments (a resumed
# segment only writes model_best.pt when it beats the restored best value) ----
FINAL=${RUNS##* }; BEST=""
for R in $RUNS; do [ -f "$R/files/model_best.pt" ] && BEST="$R/files/model_best.pt"; done
[ -n "$BEST" ] || { echo "### [$TAG] no model_best.pt in any segment"; exit 1; }
if [ "$BEST" != "$FINAL/files/model_best.pt" ]; then
  cp "$BEST" "$FINAL/files/model_best.pt" && echo "### [$TAG] using model_best.pt from $(dirname "$BEST")"
fi

# ---- test: every evaluator must exit 0 and report all four metrics ----
EV=$(mktemp); OK=1
for CK in model_best.pt model.pt; do
  echo "### [$TAG] testing $FINAL/files/$CK, IDS on ($(date))" | tee -a $EV
  for S in $SCENS; do
    echo "== $S" | tee -a $EV
    out=$(python main.py $SC/$S.v2.yaml --test_scenario $SC/$S.v2.yaml --eval --eval_split test \
      -load_model "$FINAL/files/$CK" -device cpu -cpus $EVAL_CPUS -batch 16 -seed 1000000 \
      -net_class NASimNetDHRL -use_a_t -episode_step_limit 400 -observation_format graph_v2 \
      $EVALGOAL 2>&1); erc=$?
    echo "$out" | grep -E "^[{ ]*(.eval_tst.|.reward_avg|.eplen_avg|.captured_avg)|Traceback|Error|WARNING" \
      | sed "s/np.float64(\([^)]*\))/\1/g" | tee -a $EV
    [ $erc = 0 ] || { echo "### [$TAG] evaluator FAILED (exit $erc) on $CK / $S"; OK=0; }
  done
done
python3 - $EV "$FINAL" "$TAG" "$TEACH $EXTRA $GOAL $FIX" "$EVALGOAL" "$(echo $SCENS | wc -w)" > $RESULTS.tmp <<'EOF'
import math, re, sys
lines = open(sys.argv[1]).read().splitlines()
n_scen = int(sys.argv[6])
print(f"Pen-DHRL {sys.argv[3]}: gj2hxu9j's base settings + [{' '.join(sys.argv[4].split())}]. Run: {sys.argv[2]}\n"
      f"Test: IDS on, -batch 16 -seed 1000000 {sys.argv[5]}\n")
ck = None; rows = {}
for l in lines:
    m = re.search(r"testing .*/files/(\S+), IDS", l)
    if m: ck = m.group(1); rows[ck] = []; continue
    m = re.match(r"== (\S+)", l)
    if m: rows[ck].append([m.group(1).replace("corp_100hosts_", ""), None, None, None, None]); continue
    for k, i in (("reward_avg_episodes", 1), ("captured_avg", 2), ("eplen_avg", 3), ("reward_avg", 4)):
        m = re.search(rf"'{k}': ([-\d.eE]+)", l)
        if m and rows.get(ck): rows[ck][-1][i] = float(m.group(1))
complete = len(rows) == 2 and all(len(rs) == n_scen and all(v is not None and math.isfinite(v) for r in rs for v in r[1:])
                                  for rs in rows.values())
for ck, rs in rows.items():
    print(f"{ck}\n  {'scenario':18s} {'reward/step':>11s} {'return':>8s} {'captured':>9s} {'ep.length':>10s}")
    f = lambda v, p: f"{v:.{p}f}" if v is not None else "n/a"
    for r in rs:
        print(f"  {r[0]:18s} {f(r[4],2):>11s} {f(r[1],2):>8s} {f(r[2],2):>9s} {f(r[3],1):>10s}")
    print()
sys.exit(0 if complete else 3)
EOF
prc=$?
rm -f $EV
if [ $OK = 1 ] && [ $prc = 0 ]; then
  mv $RESULTS.tmp $RESULTS; DONE=1; save_state
  echo "### [$TAG] DONE, results in $RESULTS ($(date))"
else
  echo "### [$TAG] evaluation INCOMPLETE (evaluators ok=$OK, metrics check=$prc); partial table in $RESULTS.tmp; not marked done"
  exit 1
fi
