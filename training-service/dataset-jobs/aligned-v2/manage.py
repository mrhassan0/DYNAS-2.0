#!/usr/bin/env python3
"""Manage this dataset job only; no PPO trainer/queue is started or stopped."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sqlite3
import sys
import time
import urllib.request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_aligned_v2'
LOGS = Path(__file__).resolve().parent
SERVER = 'dynas-qwen-aligned-v2-server.service'
WORKER = 'dynas-qwen-aligned-v2-dataset.service'


def active(unit):
    return subprocess.run(['systemctl','--user','is-active','--quiet',unit],capture_output=True).returncode == 0


def timing(records, target, now=None):
    """Use recent accepted throughput, including the time spent on rejections."""
    now = time.time() if now is None else now
    ordered = sorted((r for r in records if r[1] is not None and math.isfinite(r[1])),key=lambda r:r[1])
    recent = ordered[-200:]
    accepted = sum(bool(r[0]) for r in records)
    span = recent[-1][1]-recent[0][1] if len(recent)>1 else 0
    rate = sum(bool(r[0]) for r in recent[1:])/span*3600 if span>0 else 0
    return {'rate':rate,'sample':len(recent),'accepted':accepted,
            'remaining':max(0,target-accepted)/rate*3600 if rate else None,
            'elapsed':max(0,now-ordered[0][1]) if ordered else None,
            'last_age':max(0,now-ordered[-1][1]) if ordered else None}


def duration(seconds):
    if seconds is None: return 'pending'
    seconds = max(0,int(seconds)); hours,seconds = divmod(seconds,3600)
    minutes,seconds = divmod(seconds,60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def status():
    state=json.loads((OUT/'state.json').read_text())
    running=active(WORKER); ready=(OUT/'READY').exists(); now=time.time()
    print('Phase:',state['status'],'| Qwen dataset only; no PPO training')
    if (OUT/'journal.sqlite3').exists():
        with sqlite3.connect('file:'+str(OUT/'journal.sqlite3')+'?mode=ro',uri=True) as db:
            candidates=dict(db.execute('SELECT policy,count(*) FROM candidates GROUP BY policy'))
            records=db.execute("SELECT valid,json_extract(label,'$.generated_at'),json_extract(label,'$.parsed_output.goal') FROM candidates WHERE valid IS NOT NULL").fetchall()
        metrics=timing(records,state['target_valid'],now)
        accepted=metrics['accepted']; target=state['target_valid']; rejected=len(records)-accepted
        print(f'Accepted: {accepted:,} / {target:,} ({100*accepted/max(1,target):.2f}%) | Rejected: {rejected:,} | Attempts: {len(records):,}')
        print('Labeling elapsed (wall time):',duration(metrics['elapsed']))
        if ready:
            print('Remaining: complete; dataset export is READY')
        elif accepted>=target:
            print('Remaining: label target reached; waiting for final validation/export')
        elif running and state['status']=='labeling' and metrics['remaining'] is not None:
            note='early estimate' if metrics['sample']<200 else 'recent estimate'
            print(f'Rate: {metrics["rate"]:,.0f} accepted/hour | Last {metrics["sample"]} attempts; {note}')
            print('Estimated remaining (hh:mm:ss):',duration(metrics['remaining']))
            finish=datetime.fromtimestamp(now+metrics['remaining'],ZoneInfo('Asia/Dhaka'))
            print('Estimated finish (Dhaka, +06):',finish.strftime('%a %d %b %Y %H:%M'))
        else:
            print('ETA: pending collection/running labels; no finish time projected while stopped')
        print('Time since last label:',duration(metrics['last_age']))
        print('Candidate states:',sum(candidates.values()),'| By behavior policy:',candidates)
        print('Accepted goals:',dict(Counter(r[2] for r in records if r[0])))
    if state.get('current_cell'):print('Current collection cell:',state['current_cell'])
    print('Dataset READY:',ready,'| Worker active:',running,'| Teacher server active:',active(SERVER))


def live(interval=2., refreshes=None):
    """Refresh directly in a terminal; append updates when output is captured."""
    frame=0
    try:
        while True:
            started=time.monotonic()
            buffer=io.StringIO()
            with redirect_stdout(buffer):
                status()
            stamp=datetime.now(ZoneInfo('Asia/Dhaka')).strftime('%Y-%m-%d %H:%M:%S')
            if sys.stdout.isatty():
                print('\033[2J\033[H',end='')
            print(f'Live Qwen progress | {stamp} Dhaka | Refresh {frame+1} | Every {interval:g}s',flush=True)
            print(buffer.getvalue(),end='',flush=True)
            print('Ctrl+C closes this monitor; dataset creation continues.',flush=True)
            frame+=1
            if (OUT/'READY').exists() or (refreshes is not None and frame>=refreshes):
                break
            time.sleep(max(0,interval-(time.monotonic()-started)))
    except KeyboardInterrupt:
        print('\nMonitor closed; dataset worker left running.',flush=True)


def start_unit(unit, properties, environment, command):
    subprocess.run(['systemctl','--user','reset-failed',unit],capture_output=True)
    state = subprocess.run(['systemctl','--user','show',unit,'--property=LoadState','--value'],capture_output=True,text=True).stdout.strip()
    if state == 'loaded':
        subprocess.run(['systemctl','--user','start',unit],check=True)
        return
    argv = ['systemd-run','--user','--unit='+unit,'--property=WorkingDirectory='+str(ROOT)]
    argv += ['--property='+p for p in properties]
    argv += ['--setenv='+k+'='+v for k,v in environment.items()]
    subprocess.run(argv+command,check=True)


def start():
    if (OUT/'READY').exists():
        print('Dataset already complete; no labeling or training started.'); return
    if (OUT/'STOP').exists():
        raise SystemExit('Dataset STOP marker present; remove it only when explicitly resuming this dataset job.')
    if active(WORKER):
        print('Dataset worker already active; left running.'); return
    start_unit(SERVER,
        ['StandardOutput=append:'+str(LOGS/'ollama.log'),'StandardError=append:'+str(LOGS/'ollama.log')],
        {'OLLAMA_HOST':'127.0.0.1:11435','OLLAMA_MODELS':str(Path.home()/'.ollama/models'),
         'OLLAMA_FLASH_ATTENTION':'1','OLLAMA_KV_CACHE_TYPE':'q8_0',
         'OLLAMA_NUM_PARALLEL':'1','OLLAMA_MAX_LOADED_MODELS':'1'},
        [str(Path.home()/'.local/ollama/bin/ollama'),'serve'])
    for attempt in range(40):
        try:
            with urllib.request.urlopen('http://127.0.0.1:11435/api/tags',timeout=2) as response:
                json.load(response)
            break
        except OSError:
            if attempt == 39: raise
            time.sleep(.25)
    start_unit(WORKER,
        ['Type=exec','Nice=10','StandardOutput=append:'+str(LOGS/'worker.log'),
         'StandardError=append:'+str(LOGS/'worker.log'),
         'ExecStopPost=/usr/bin/systemctl --user stop '+SERVER],
        {'PYTHONPATH':os.pathsep.join([str(OUT/'source/NASimEmu-agents'),str(OUT/'source/src')]),
         'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'MPLCONFIGDIR':'/tmp/dynas-aligned-job-mpl'},
        [str(ROOT/'venv/bin/python'),'-u','-m','llm_teacher.build_aligned_dataset','run',str(OUT)])
    print('Dataset collection/labeling started. PPO training remains stopped.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['start','status','live','stop'])
    parser.add_argument('--interval',type=float,default=2.,help='Live refresh interval in seconds (at least 1).')
    parser.add_argument('--refreshes',type=int,help='Stop monitoring after this many refreshes; worker continues.')
    args=parser.parse_args()
    if not math.isfinite(args.interval) or args.interval<1 or (args.refreshes is not None and args.refreshes<1):
        parser.error('Interval must be finite and at least 1 second; refresh count must be positive.')
    if args.command == 'start': start()
    elif args.command == 'live': live(args.interval,args.refreshes)
    elif args.command == 'stop':
        (OUT/'STOP').write_text('Dataset job explicitly stopped.\n')
        subprocess.run(['systemctl','--user','stop',WORKER],check=True)
    else:
        status()


if __name__=='__main__': main()
