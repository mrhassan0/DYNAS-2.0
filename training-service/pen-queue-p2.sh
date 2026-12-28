#!/bin/bash
# Protocol p2 (2026-11-15): Pen-DHRL arms with both replay fixes, one after the other (~24 h each).
#   1. MODE=td        qwen3.8 teacher + goal mechanism
#   2. MODE=base      plain Pen-DHRL (no teacher, no goal mechanism)
#   3. MODE=goalonly  goal mechanism without the teacher (td vs goalonly = teacher only)
# Arms: training-service/pen-arm-p2.sh. Supersedes ~/dynas_B_queue.sh and ~/dynas_B_queue2.sh (their TD run pw1gkgpu lacked the stop-replay fix).
# Rerunning resumes the unfinished arm and skips finished ones; a failed arm stops the queue.
# Log: ~/dynas_C_queue.log
exec >>"$HOME/dynas_C_queue.log" 2>&1
for MODE in td base goalonly; do
  echo "### queue: MODE=$MODE start ($(date))"
  MODE=$MODE bash /home/user1/Desktop/DYNAS/training-service/pen-arm-p2.sh; rc=$?
  echo "### queue: MODE=$MODE exit=$rc ($(date))"
  [ $rc = 0 ] || { echo "### queue: stopping after failure"; exit $rc; }
done
echo "### queue: DONE ($(date))"
