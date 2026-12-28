"""Dataset-only v5: the primary label explains the next observable decision."""
import copy
from . import coverage_contract as base
from .goal_ontology import GOAL_NAMES

CONTRACT = 'observable-next-decision-v5'
CONTEXT_VERSION = 3
FEATURES = ('known_exploit_ready', 'known_privesc_ready')
WIDTH = base.WIDTH + len(FEATURES)
ACTIONS = ('ServiceScan','OSScan','ProcessScan','SubnetScan','Exploit','PrivilegeEscalation')
SCHEMA = copy.deepcopy(base.SCHEMA)
SCHEMA['properties']['next_action_type'] = {'type':'string','enum':list(ACTIONS)}
SCHEMA['properties']['decision_basis'] = {'type':'string'}
SCHEMA['required'] += ['next_action_type','decision_basis']


def ready(h, catalog, kind):
    for cls, params in catalog:
        if cls.__name__ != kind:
            continue
        field, known = ('service','services') if kind == 'Exploit' else ('process','processes')
        if params.get(field) in h[known] and (params.get('os') is None or params['os'] in h['os']):
            return True
    return False


def targets(s):
    out = base.candidate_targets(s)
    by_addr = {h['addr']:h for h in s['hosts']}
    out['ENUMERATE_HOST'] = [a for a in out['ENUMERATE_HOST'] if any(
        k in action_options(by_addr[a]) for k in ('ServiceScan','OSScan','ProcessScan'))]
    for g in ('GAIN_INITIAL_ACCESS','PIVOT'):
        out[g] = [a for a in out[g] if by_addr[a]['known_exploit_ready']]
    for g in ('ESCALATE_PRIVILEGE','CAPTURE_SENSITIVE_HOST'):
        out[g] = [a for a in out[g] if by_addr[a]['known_privesc_ready']]
    # Recovery is an observable change of target; do not give the teacher an
    # unencoded exact action history to infer a change of action on one host.
    progress = set().union(*(set(out[g]) for g in GOAL_NAMES[:6]))
    out['RECOVER_OR_REPLAN'] = [a for a in out['RECOVER_OR_REPLAN'] if a in progress and not by_addr[a]['last_target']]
    possible = [h for h in s['hosts'] if h['addr'] in progress]
    high = max(map(base.exposure,possible),default=0.)
    out['REDUCE_DETECTION'] = [h['addr'] for h in possible if high-base.exposure(h)>=base.EXPOSURE_GAP]
    return out


def action_options(h):
    out = []
    if h['reachable']:
        if not h['service_scan_completed']:out.append('ServiceScan')
        if not h['os_scan_completed'] and not h['os']:out.append('OSScan')
        if h['access']!='none' and not h['process_scan_completed']:out.append('ProcessScan')
        if h['access']=='none' and h['known_exploit_ready']:out.append('Exploit')
    if h['access']!='none' and not h['subnet_scan_exhausted']:out.append('SubnetScan')
    if h['access']=='user' and h['known_privesc_ready']:out.append('PrivilegeEscalation')
    return out


def prompt(s):
    return base.prompt(s).replace(base.CONTRACT,CONTRACT) + '''
PRIMARY-CHOICE UNIT: explain the NEXT decision, not the eventual end objective.
Before a known exploit is available, choosing a scan for missing prerequisites
is ENUMERATE_HOST, even if eventual access is valuable. Before a known privilege
escalation is available, scanning for its prerequisite is ENUMERATE_HOST, even
on a priority host. Access/escalation primary labels require their readiness
flag. DISCOVER_SUBNET is an actual non-exhausted SubnetScan when information
about further subnet structure is the reason for the next decision; do not
claim new topology is guaranteed. REDUCE_DETECTION is primary when an exposure
tradeoff changes the preferred progress target; identify that tradeoff in the
rationale, rather than merely mentioning detection. RECOVER_OR_REPLAN is
primary when observed failures/stall are the reason to abandon the last target
for another feasible approach. Risk and recovery can also be feasible
alternatives rather than the strongest primary reason. There is no mandatory
priority order among these reasons. Do not fill coverage gaps or quotas.
Add next_action_type (one of the six abstract simulator action types) and
decision_basis (brief reason for THIS next decision). No commands or payloads.
The readiness flags are computed from observed services/processes/OS and the
fixed public action catalog, and are encoded in the common student graph.
Choose horizon=1 for an atomic next-step scan/exploit/escalation decision;
discovery and recovery may need up to eight steps, within remaining time.
'''


def validate(p,s):
    ok,reason=base.validate(p,s)
    if not ok:return ok,reason
    h=next(h for h in s['hosts'] if h['addr']==p['target_host'])
    action=p.get('next_action_type');g=p['goal']
    if action not in action_options(h):return False,'action_not_observably_ready'
    allowed={
        'DISCOVER_SUBNET':('SubnetScan',),
        'ENUMERATE_HOST':('ServiceScan','OSScan','ProcessScan'),
        'GAIN_INITIAL_ACCESS':('Exploit',),'PIVOT':('Exploit',),
        'ESCALATE_PRIVILEGE':('PrivilegeEscalation',),
        'CAPTURE_SENSITIVE_HOST':('PrivilegeEscalation',),
        'REDUCE_DETECTION':ACTIONS,'RECOVER_OR_REPLAN':ACTIONS}
    if action not in allowed[g]:return False,'action_goal_mismatch'
    if not isinstance(p.get('decision_basis'),str) or not p['decision_basis'].strip():return False,'missing_decision_basis'
    # Validate this free-text field with the existing executable-text guard.
    guard=dict(p,rationale=p['rationale']+' '+p['decision_basis'])
    return base.validate(guard,s)
