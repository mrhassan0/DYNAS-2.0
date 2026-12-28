"""Six primary tasks plus two independent Qwen annotations (opt-in v6)."""
import copy
from . import decision_contract as decision
from . import coverage_contract as base
TASKS=decision.GOAL_NAMES[:6]
MODIFIERS=('risk_management','recovery')
CONTRACT='six-tasks-two-annotations-v6'
SCHEMA=copy.deepcopy(decision.SCHEMA)
SCHEMA['properties']['goal']['enum']=TASKS
for k in MODIFIERS:
    SCHEMA['properties'][k]={'type':'boolean'}
    SCHEMA['required'].append(k)


def prompt(s):
    return decision.prompt(s)+'''
V6 OVERRIDES THE EIGHT-WAY PRIMARY RULE ABOVE: choose the primary goal only
from the FIRST SIX task types. REDUCE_DETECTION and RECOVER_OR_REPLAN are not
primary choices. Separately return risk_management and recovery as booleans.
risk_management=true means exposure actually changes the preferred next
action/target; recovery=true means switching away from a failing/stalled
approach is part of this decision. False means not supported for this choice,
not that the scenario has no IDS/failures. Both can coexist with any task.
Do not derive booleans merely from structural eligibility or fill quotas.
feasible_goals may still include the two legacy modifier names as alternatives.
These are Qwen judgments, not fabricated probabilities. Do not choose DISCOVER
just because it is scarce. Prioritize topology information if an unexhausted
scan is the best next decision under the actual observed situation.
'''


def validate(p,s):
    if p.get('goal') not in TASKS:return False,'primary_must_be_one_of_six_tasks'
    ok,why=decision.validate(p,s)
    if not ok:return ok,why
    for k in MODIFIERS:
        if type(p.get(k)) is not bool:return False,'missing_boolean:'+k
    if p['risk_management'] and p['target_host'] not in s['candidate_targets']['REDUCE_DETECTION']:
        return False,'unsupported_risk_tradeoff'
    if p['recovery'] and p['target_host'] not in s['candidate_targets']['RECOVER_OR_REPLAN']:
        return False,'unsupported_recovery_switch'
    return True,None


class RuntimeContext:
    """Exact v5 24-feature layout, also used by v6 annotation datasets."""
    def __init__(self,raw,limit,catalog,step=0):
        self.context=base.CoverageContext(raw,limit)
        self.context.base.step=step
        self.catalog=catalog

    def advance(self,raw,action,step):
        aid=int(action[1]);name=self.catalog[aid][0].__name__ if aid>=0 else 'STOP'
        self.context.advance(raw,action,name,step)

    def summary(self):
        s=self.context.summary()
        for h in s['hosts']:
            h['known_exploit_ready']=float(decision.ready(h,self.catalog,'Exploit'))
            h['known_privesc_ready']=float(decision.ready(h,self.catalog,'PrivilegeEscalation'))
        s['candidate_targets']=decision.targets(s);s['ontology_version']=CONTRACT
        return s

    def append_graph(self,graph):
        import numpy as np
        g=self.context.append_graph(graph);s=self.summary();hs={tuple(map(int,h['addr'].split('.'))):h for h in s['hosts']}
        extra=np.zeros((len(g[0]),2),dtype=np.float32)
        for i,(row,addr) in enumerate(zip(g[0],g[2])):
            if row[0]==0:extra[i]=[hs[tuple(map(int,addr))][k] for k in decision.FEATURES]
        return (np.concatenate([g[0],extra],axis=1),*g[1:])

    def append_matrix(self,obs):
        import numpy as np
        from nasimemu.nasim.envs.host_vector import HostVector
        s=self.summary();hs={tuple(map(int,h['addr'].split('.'))):h for h in s['hosts']}
        extras=[]
        for row in np.asarray(obs)[:-1]:
            addr=tuple(HostVector(row).address);h=hs[addr]
            extras.append(np.concatenate([self.context.base.values(addr),self.context.extra(addr),[h[k] for k in decision.FEATURES]]))
        extras.append(np.zeros(decision.WIDTH))
        return np.concatenate([obs,np.asarray(extras,dtype=np.float32)],axis=1)
