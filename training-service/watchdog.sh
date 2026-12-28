#!/bin/bash
# Cron watchdog for the DYNAS training queue. Runs from user1's crontab (every 5 min and at
# boot) through the system cron daemon, so it works with NO ONE logged in and even when user1's
# systemd user manager has been stopped (e.g. by a logout).
#  - finished (state.json index >= 3)  -> nothing to do
#  - queue.py already running          -> nothing to do (queue.py also holds an exclusive lock)
#  - user manager up                   -> start the dynas-flat-queue.service
#  - user manager down                 -> start queue.py directly (detached)
# queue.py always resumes the interrupted model from its newest checkpoint.
# DRY=1 only reports what it would do.
BASE=/home/user1/Desktop/DYNAS/training-service
[ -f "$BASE/STOPPED" ] && exit 0
LOG=/home/user1/dynas_td_flat_queue.log
export XDG_RUNTIME_DIR=/run/user/1001 PATH=/usr/local/bin:/usr/bin:/bin

if /usr/bin/python3 -c "import json,sys; sys.exit(0 if json.load(open('$BASE/state.json')).get('index',0) >= 3 else 1)" 2>/dev/null; then
  [ "${DRY:-0}" = 1 ] && echo "DRY: queue finished, nothing to do"; exit 0
fi
if pgrep -u user1 -f "training-service/queue.py" > /dev/null; then
  [ "${DRY:-0}" = 1 ] && echo "DRY: queue already running, nothing to do"; exit 0
fi
if [ -S "$XDG_RUNTIME_DIR/bus" ] && systemctl --user is-enabled dynas-flat-queue > /dev/null 2>&1; then
  [ "${DRY:-0}" = 1 ] && { echo "DRY: would start dynas-flat-queue.service"; exit 0; }
  echo "### watchdog $(date): queue not running -> starting dynas-flat-queue.service" >> $LOG
  systemctl --user start dynas-flat-queue >> $LOG 2>&1 && exit 0
fi
[ "${DRY:-0}" = 1 ] && { echo "DRY: user manager unavailable, would start queue.py directly"; exit 0; }
echo "### watchdog $(date): queue not running and user manager unavailable -> starting queue.py directly" >> $LOG
cd /home/user1/Desktop/DYNAS && setsid nohup /usr/bin/python3 $BASE/queue.py >> $LOG 2>&1 < /dev/null &
