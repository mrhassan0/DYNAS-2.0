from llm_teacher import decision_contract as d

def host(addr='1.0',**kw):
    h=dict(addr=addr,access='none',reachable=True,os=[],services=[],processes=[],ids_level=0.,
           observed_monitoring_multiplier=1.,**dict.fromkeys(d.base.EXTRA_FEATURES,0.))
    h.update(kw);return h


def summary(hosts):
    return dict(hosts=hosts,subnets=[{'id':s} for s in {h['addr'].split('.')[0] for h in hosts}],step=8,
                decision_context=dict(history_available=1.,elapsed_fraction=8/240,no_progress_fraction=0.,consecutive_failure_fraction=0.))


def answer(g,target):
    return dict(goal=g,target_host=target,target_subnet=target.split('.')[0],horizon=1,confidence=.8,
                reason_code='next_decision',rationale='Make observable progress.',feasible_goals=[g])


def state(hosts):
    for h in hosts:
        h.setdefault('known_exploit_ready',0.)
        h.setdefault('known_privesc_ready',0.)
        h.setdefault('last_target',0.)
    s=summary(hosts);s['candidate_targets']=d.targets(s)
    return s


def test_access_requires_known_prerequisite_and_scan_is_separate_primary():
    s=state([host()])
    assert not s['candidate_targets']['GAIN_INITIAL_ACCESS']
    a=answer('ENUMERATE_HOST','1.0')|{'next_action_type':'ServiceScan','decision_basis':'Unknown service prerequisites'}
    assert d.validate(a,s)[0]
    s['hosts'][0]['known_exploit_ready']=1;s['candidate_targets']=d.targets(s)
    assert s['candidate_targets']['GAIN_INITIAL_ACCESS']==['1.0']


def test_priority_value_does_not_make_unknown_escalation_ready():
    s=state([host(access='user',observed_priority=1)])
    assert not s['candidate_targets']['CAPTURE_SENSITIVE_HOST']
    s['hosts'][0]['known_privesc_ready']=1;s['candidate_targets']=d.targets(s)
    assert s['candidate_targets']['CAPTURE_SENSITIVE_HOST']==['1.0']


def test_recovery_uses_common_observable_target_switch():
    s=state([host(last_target=1),host('1.1')])
    s['decision_context']['consecutive_failure_fraction']=3/16
    s['candidate_targets']=d.targets(s)
    assert s['candidate_targets']['RECOVER_OR_REPLAN']==['1.1']


def test_goal_and_abstract_action_must_agree():
    s=state([host(known_exploit_ready=1)])
    a=answer('GAIN_INITIAL_ACCESS','1.0')|{'next_action_type':'ServiceScan','decision_basis':'Access now'}
    assert not d.validate(a,s)[0]


def test_catalog_readiness_uses_only_observed_os_service_process():
    exploit=type('Exploit',(),{});privesc=type('PrivilegeEscalation',(),{})
    catalog=[(exploit,{'service':'ssh','os':'linux'}),(privesc,{'process':'sudo','os':'linux'})]
    h=host(services=['ssh'],processes=['sudo'])
    assert not d.ready(h,catalog,'Exploit')
    h['os']=['linux']
    assert d.ready(h,catalog,'Exploit') and d.ready(h,catalog,'PrivilegeEscalation')


def test_bounded_selection_does_not_starve_last_opportunity_families():
    from itertools import islice
    from llm_teacher.decision_supplement import fair_opportunities
    buckets={(g,str(cell)):[(0,f'{g}:{cell}:{i}') for i in range(20)] for g in d.GOAL_NAMES for cell in range(30)}
    first=list(islice(fair_opportunities(buckets),8))
    assert {key.split(':')[0] for _,key in first}==set(d.GOAL_NAMES)


def test_os_already_observed_is_not_a_novel_next_scan():
    s=state([host(os=['linux'])])
    a=answer('ENUMERATE_HOST','1.0')|{'next_action_type':'OSScan','decision_basis':'Learn OS'}
    assert not d.validate(a,s)[0]
