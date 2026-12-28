#!/usr/bin/env python3
"""Read-only, self-refreshing progress for a frozen TD comparison suite."""
import argparse
from datetime import datetime,timedelta
import json
from pathlib import Path
import re
import sys
import time
from zoneinfo import ZoneInfo


def records(directory):
    rows={}
    for path in directory.glob('*.json'):
        for line in path.read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if 'train_step' in r:rows[r['train_step']]=r
    return sorted(rows.values(),key=lambda r:r['train_step'])


def rollout_step(log,total,recorded):
    """tqdm advances between the less frequent completed-epoch JSON records."""
    if not log.exists():return recorded
    with log.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-65536))
        tail=f.read().decode('utf-8',errors='replace')
    matches=re.findall(r'\|\s*(\d+)/(\d+)\s*\[',tail)
    steps=[int(step) for step,limit in matches if int(limit)==total and recorded<=int(step)<=total]
    return steps[-1] if steps else recorded


def show(out):
    cfg=json.loads((out/'manifest.json').read_text());state=json.loads((out/'state.json').read_text())
    now=datetime.now(ZoneInfo('Asia/Dhaka'))
    print('TD matched comparison |',now.strftime('%Y-%m-%d %H:%M:%S Dhaka'))
    print('Protocol:',cfg['protocol'],'| Status:',state['status'],'| Dataset:',Path(cfg['dataset']).name)
    print('Teacher class weighting:',cfg.get('teacher_class_balance','legacy'))
    print(f'{"Arm":30s} {"Phase":14s} {"Epoch":12s} {"Outer step":12s}')
    complete=0
    for arm in cfg['arms']:
        a=state['arms'][arm['id']];rows=records(out/'arms'/arm['id']/'runs')
        step=rows[-1]['train_step'] if rows else 0
        if a['status']=='training':
            step=rollout_step(out/'arms'/arm['id']/'training.log',cfg['epochs']*cfg['epoch_steps'],step)
        complete+=a['status']=='complete'
        print(f'{arm["id"]:30s} {a["status"]:14s} {step//cfg["epoch_steps"]:3d}/{cfg["epochs"]:<8d} {step:6d}/{cfg["epochs"]*cfg["epoch_steps"]:<6d}')
        if arm['id']==state.get('current_arm') and a['status']=='training':
            window=rows[-6:]
            if len(window)>1:
                dt=window[-1]['timestamp']-window[0]['timestamp'];ds=window[-1]['train_step']-window[0]['train_step']
                if dt>0 and ds>0:
                    remaining=max(0,cfg['epochs']*cfg['epoch_steps']-step)*dt/ds
                    finish=now+timedelta(seconds=remaining)
                    print(f'  Current-arm training ETA: {remaining/3600:.1f} h; {finish:%d %b %H:%M} Dhaka. Final evaluation is additional.')
            else:print('  Current-arm ETA: waiting for two epoch logs; initialization/warmup may still be running.')
            if rows:
                r=rows[-1]
                print('  Latest loss:',r['loss'],'| Dynamic return:',r.get('eval_tst',{}).get('reward_avg_episodes'))
                if r.get('goal_hist'):print('  Last-epoch goal selections:',r['goal_hist'])
                if 'flat_td_encoder_accept_rate' in r:print('  Teacher encoder acceptance:',r['flat_td_encoder_accept_rate'])
    print(f'Completed training/evaluation arms: {complete}/{len(cfg["arms"])}')
    if state.get('error'):print('ERROR:',state['error'])
    print('Incremental results:',out/'report.md')
    print('Ctrl+C closes monitoring; the suite continues.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--once',action='store_true');p.add_argument('--interval',type=float,default=5.)
    a=p.parse_args()
    if a.interval<1:p.error('Refresh interval must be at least one second')
    try:
        while True:
            if sys.stdout.isatty():print('\033[2J\033[H',end='')
            show(a.output.resolve());sys.stdout.flush()
            if a.once:break
            time.sleep(a.interval)
    except KeyboardInterrupt:print('\nMonitor closed; suite left running.')


if __name__=='__main__':main()
