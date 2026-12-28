"""Explicit selection revision: retain completed decisions, fairly rotate goals/cells.

Rotating observable opportunity families avoids exhausting the budget in the
first alphabetic cell groups. No teacher class counts determine selection.
"""
from collections import Counter,defaultdict,deque
import hashlib
import json
from pathlib import Path
import sqlite3
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_decision_v5_supplement'


def main():
    db=sqlite3.connect(OUT/'pilot.sqlite3');db.row_factory=sqlite3.Row
    before=[r['key'] for r in db.execute('SELECT key FROM candidates WHERE selected=1')]
    selected=set();episodes=Counter();instances=Counter();cells=defaultdict(lambda:defaultdict(list))
    for r in db.execute('SELECT * FROM candidates ORDER BY key'):
        if r['label'] is not None:
            selected.add(r['key']);episodes[r['episode']]+=1;instances[r['instance']]+=1
            continue
        s=json.loads(r['summary']);ready=sum(h['known_exploit_ready']+h['known_privesc_ready'] for h in s['hosts'])
        for g,targets in s['candidate_targets'].items():
            if not targets:continue
            score=ready
            if g=='RECOVER_OR_REPLAN':score=-s['decision_context']['no_progress_fraction']
            if g=='REDUCE_DETECTION':score=-max(h['ids_level']*max(1,h['observed_monitoring_multiplier']) for h in s['hosts'])
            cells[g][r['split'],r['cell']].append((score,r['key'],r['episode'],r['instance']))
    groups={g:deque(deque(sorted(items)) for _,items in sorted(bycell.items())) for g,bycell in sorted(cells.items())}
    while groups and len(selected)<96:
        for g,queues in list(groups.items()):
            added=False
            for _ in range(len(queues)):
                q=queues.popleft()
                while q:
                    _,key,episode,instance=q.popleft()
                    if key not in selected and episodes[episode]<4 and instances[instance]<10:
                        selected.add(key);episodes[episode]+=1;instances[instance]+=1;added=True;break
                if q:queues.append(q)
                if added:break
            if not queues:del groups[g]
            if len(selected)>=96:break
    assert len(selected)==96
    with db:
        db.execute('UPDATE candidates SET selected=0')
        db.executemany('UPDATE candidates SET selected=1 WHERE key=?',[(k,) for k in sorted(selected)])
    opportunities=Counter()
    for r in db.execute('SELECT summary FROM candidates WHERE selected=1'):
        s=json.loads(r['summary']);opportunities.update(g for g,t in s['candidate_targets'].items() if t)
    revision={'created_at':time.time(),'completed_decisions_preserved':db.execute('SELECT count(*) FROM candidates WHERE label IS NOT NULL').fetchone()[0],
        'previous_keys':before,'revised_keys':sorted(selected),'observable_opportunities':dict(opportunities),
        'method':'Rotate opportunity families, then acquisition cells; use no teacher answer counts',
        'maximum_states':96,'interruption':'One in-flight request may have been interrupted; completed responses remain immutable',
        'revision_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'selection_revision.json').write_text(json.dumps(revision,indent=2)+'\n')
    print(json.dumps({k:v for k,v in revision.items() if not k.endswith('keys')},indent=2));db.close()


if __name__=='__main__':main()
