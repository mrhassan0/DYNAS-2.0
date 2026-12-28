#!/usr/bin/env python3
"""Read-only Qwen pilot progress and measured labeling ETA; never starts jobs."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys
import time
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parents[1]/'NASimEmu-agents/training_data/llm_teacher_qwen38_coverage_v4_pilot'


def duration(value):
    if value is None:
        return 'pending'
    value = max(0, int(value)); hours, rem = divmod(value, 3600); minutes, seconds = divmod(rem, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def show():
    now = time.time()
    print(datetime.fromtimestamp(now, ZoneInfo('Asia/Dhaka')).strftime('%Y-%m-%d %H:%M:%S Dhaka'))
    state = json.loads((OUT/'state.json').read_text())
    print('Phase:', state['status'], '| DATASET ONLY; training stays stopped')
    if state.get('cell'):
        print('Collection cell:', state['cell'])
    if not (OUT/'pilot.sqlite3').exists():
        return
    with sqlite3.connect('file:'+str(OUT/'pilot.sqlite3')+'?mode=ro', uri=True) as db:
        cells = db.execute('SELECT count(*) FROM cells').fetchone()[0]
        candidates = db.execute('SELECT count(*) FROM candidates').fetchone()[0]
        target = db.execute('SELECT count(*) FROM candidates WHERE selected=1').fetchone()[0]
        records = [json.loads(r[0]) for r in db.execute('SELECT label FROM candidates WHERE selected=1 AND label IS NOT NULL')]
    job=json.loads((OUT/'job_manifest.json').read_text())
    if job.get('annotation_contract')=='six-tasks-two-annotations-v6':
        print(f'Prepared states: {candidates:,} | Fresh validation decisions: {len(job["fresh_validation"])}')
    elif job.get('new_simulator_rollouts') is False:
        print(f'Reused observable candidates: {candidates:,} | No new rollouts')
    else:
        print(f'Collection: {cells}/36 cells | Candidate states: {candidates:,}')
    print(f'Qwen decisions: {len(records)}/{target or "pending selection"} | Accepted: {sum(r["valid"] for r in records)}')
    print('Primary labels:', dict(Counter(r['parsed_output']['goal'] for r in records if r['valid'])))
    if job.get('annotation_contract')=='six-tasks-two-annotations-v6':
        print('Positive Qwen annotations:',{k:sum(bool(r['parsed_output'][k]) for r in records if r['valid']) for k in ('risk_management','recovery')})
    ordered = sorted(records, key=lambda r:r['generated_at'])[-50:]
    if state['status'] == 'labeling' and ordered and now-ordered[-1]['generated_at'] > 180:
        print('No decision for over three minutes; ETA suspended. Inspect labeling.log and dataset service.')
    elif state['status'] == 'labeling' and len(ordered) >= 3:
        span = ordered[-1]['generated_at']-ordered[0]['generated_at']
        rate = (len(ordered)-1)/span if span > 0 else 0
        eta = (target-len(records))/rate if rate else None
        print('Measured rate:', round(rate*3600), 'decisions/hour | Remaining:', duration(eta))
        if eta is not None:
            print('Estimated finish:', datetime.fromtimestamp(now+eta, ZoneInfo('Asia/Dhaka')).strftime('%H:%M:%S Dhaka'))
        print('Last decision age:', duration(now-ordered[-1]['generated_at']))
    elif state['status'] in ('pilot_complete','supplement_complete'):
        print('Pilot complete. No full collection or training was launched.')
    else:
        print('Labeling ETA: pending measured throughput')


def main():
    global OUT
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--live', action='store_true')
    p.add_argument('--dataset',type=Path,default=OUT)
    p.add_argument('--interval', type=float, default=2.); a = p.parse_args()
    OUT=a.dataset.resolve()
    if a.interval < 1:
        p.error('interval must be at least one second')
    try:
        while True:
            if a.live and sys.stdout.isatty():
                print('\033[2J\033[H', end='')
            show()
            if not a.live:
                break
            print(flush=True); time.sleep(a.interval)
    except KeyboardInterrupt:
        print('\nMonitor closed; dataset job unchanged.')


if __name__ == '__main__':
    main()
