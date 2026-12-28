#!/bin/bash
# Moves the DYNAS training queue from the per-user service (stopped by logouts) to a system
# service run by systemd as user1: independent of any login, restarted after any kill or crash,
# started at boot. The queue resumes from the newest checkpoint (losing at most the current epoch).
# Run once:  sudo bash /home/user1/Desktop/DYNAS/training-service/install-system-service.sh
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Please run with sudo:  sudo bash $0"; exit 1; }
BASE=/home/user1/Desktop/DYNAS/training-service
DST=/etc/systemd/system/dynas-flat-queue.service

install -m 644 -o root -g root "$BASE/dynas-flat-queue-system.service" "$DST"
echo "1/4 installed $DST"

# The old per-user service would compete for the queue: stop and disable it.
sudo -u user1 XDG_RUNTIME_DIR=/run/user/1001 systemctl --user disable --now dynas-flat-queue.service 2>/dev/null || true
echo "2/4 per-user service stopped and disabled; waiting for the queue to release its lock..."
for i in $(seq 1 60); do
  flock -n "$BASE/queue.lock" true && break
  sleep 2
done
if ! flock -n "$BASE/queue.lock" true; then
  echo "!!! queue.lock is still held after 2 minutes; nothing started. Check: pgrep -af training-service/queue.py"
  exit 1
fi

systemctl daemon-reload
systemctl enable --now dynas-flat-queue.service
echo "3/4 system service enabled and started"
sleep 5
systemctl --no-pager status dynas-flat-queue.service | head -8
echo "4/4 done. Progress:  tail -f /home/user1/dynas_td_flat_queue.log"
