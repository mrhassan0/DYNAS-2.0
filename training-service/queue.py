#!/usr/bin/env python3
import fcntl, json, os, pathlib, shutil, subprocess, time
ROOT = pathlib.Path('/home/user1/Desktop/DYNAS')
BASE = ROOT / 'training-service'
if (BASE / 'STOPPED').exists():
    print('Training queue stopped by user; remove training-service/STOPPED to allow restarting.', flush=True)
    raise SystemExit(0)
RUNS = ROOT / 'NASimEmu-agents/wandb'
STATE = BASE / 'state.json'
lock = open(BASE / 'queue.lock', 'w')
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    # Another queue instance (systemd service or cron watchdog) is already running:
    # exit cleanly so neither supervisor treats this as a failure and retries.
    print(f"queue already running elsewhere, not starting a second copy, {time.ctime()}", flush=True)
    raise SystemExit(0)
state = json.loads(STATE.read_text()) if STATE.exists() else {'index': 0, 'checkpoint': str(RUNS / 'offline-run-20261110_052927-wpc9izrl/files/model.pt')}
def save():
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)
def checkpoints():
    return list(RUNS.glob('offline-run-*/files/model.pt'))
models = [('NASimNetGNN_MAct', 'graph_v2', 'gnn'), ('NASimNetInvMAct', 'matrix', 'inv'), ('NASimNetXAttMAct', 'matrix', 'att')]
while state['index'] < len(models):
    net, obs, tag = models[state['index']]
    # Recover the newest checkpoint belonging to the previous attempt only.
    if 'before' in state:
        candidates = [p for p in checkpoints() if str(p) not in state['before']]
        if candidates:
            newest = max(candidates, key=lambda p: p.stat().st_mtime)
            previous = state.get('checkpoint')
            if previous and not newest.with_name('model_best.pt').exists():
                best = pathlib.Path(previous).with_name('model_best.pt')
                if best.exists():
                    shutil.copy2(best, newest.with_name('model_best.pt'))
            state['checkpoint'] = str(newest)
    state['before'] = [str(p) for p in checkpoints()]
    save()
    env = os.environ.copy()
    if state.get('checkpoint'):
        env['RESUME_FROM'] = state['checkpoint']
    else:
        env.pop('RESUME_FROM', None)
    print(f"Starting {tag}, checkpoint={state.get('checkpoint')}, {time.ctime()}", flush=True)
    results = pathlib.Path(f'/home/user1/dynas_td_qwen_capped_{tag}_results.txt')
    started = time.time()
    with open(f'/home/user1/dynas_td_qwen_capped_{tag}.log', 'a') as log:
        rc = subprocess.call(['/bin/bash', str(BASE / 'train-flat.sh'), net, obs, tag], stdout=log, stderr=subprocess.STDOUT, env=env)
    valid = False
    if results.exists() and results.stat().st_mtime >= started:
        content = results.read_text()
        rows = [line for line in content.splitlines() if line.strip().startswith('dynamic')]
        valid = len(rows) == 10 and 'n/a' not in content
    if rc or not valid:
        raise SystemExit(f'{tag} interrupted or evaluation incomplete (exit {rc}); service will retry from checkpoint')
    state = {'index': state['index'] + 1}
    save()
    print(f'Completed {tag}, {time.ctime()}', flush=True)
print('ALL DONE', flush=True)
