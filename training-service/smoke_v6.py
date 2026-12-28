"""Eight bounded CLI checks: four models x matched teacher/no-teacher arms.

Always one epoch, two PPO updates, batch two, max sixteen episode steps and
two evaluation episodes. Never starts or enables the full training service.
"""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'training-service/td-runs/v6-smoke'
DATA=ROOT/'NASimEmu-agents/training_data/llm_teacher_qwen38_tasks_v6_reviewed'
MODELS={'pendhrl':('NASimNetDHRL','graph_v2'),'gnn':('NASimNetGNN_MAct','graph_v2'),
        'invariant':('NASimNetInvMAct','matrix'),'attention':('NASimNetXAttMAct','matrix')}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    global DATA,OUT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DATA);p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--td-only',action='store_true');args=p.parse_args();DATA=args.dataset.resolve();OUT=args.output.resolve()
    assert (DATA/'READY').exists()
    if OUT.exists():raise ValueError('Refusing to overwrite prior smoke evidence')
    OUT.mkdir(parents=True)
    for tree in ('NASimEmu-agents','src'):
        for p in (ROOT/tree).rglob('*.py'):
            if any(k in ('training_data','wandb','tests','__pycache__') for k in p.relative_to(ROOT/tree).parts):continue
            dest=OUT/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    sources={str(p.relative_to(OUT)):sha(p) for p in (OUT/'source').rglob('*.py')}
    m={'kind':'bounded_smoke','created_at':time.time(),'source_files':sources,
       'dataset_manifest_sha256':sha(DATA/'dataset_manifest.json'),'full_training_started':False,'arms':[]}
    (OUT/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    for model,(net,fmt) in MODELS.items():
        for teacher in ((True,) if args.td_only else (False,True)):
            arm=OUT/(model+('-td' if teacher else '-control'));arm.mkdir()
            env=os.environ.copy();env.update(PYTHONPATH=os.pathsep.join([str(OUT/'source/NASimEmu-agents'),str(OUT/'source/src')]),
                OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR='/tmp/dynas-v6-smoke-mpl',
                WANDB_MODE='offline',WANDB_SILENT='true',WANDB_DIR=str(arm),
                NASIMEMU_RUN_LOG_DIR=str(arm/'run-logs'),NASIMEMU_LATEST_DIR=str(arm/'latest'))
            cmd=[str(ROOT/'venv/bin/python'),'-u',str(OUT/'source/NASimEmu-agents/main.py'),
                str(ROOT/'scenarios/corp_100hosts_dynamic.v2.yaml'),'-device','cpu','-cpus','1','-batch','2',
                '-epoch','2','-max_epochs','1','--no_debug','-net_class',net,'-observation_format',fmt,
                '-force_continue_epochs','0','-use_a_t','-episode_step_limit','16','-seed','1',
                '-lr','0.0007','-alpha_h','0.02','--td_decision_v6','--observation_context',
                '--eval_problems','2','--eval_batch','2']
            if model=='pendhrl':cmd+=['--dhrl_goal_success','--dhrl_replay_true_switch','--dhrl_replay_recorded_stop']
            else:cmd+=['-mp_iterations','2','-augment_with_action','--flat_replay_recorded_stop','--stop_consistent_v_target','--terminate_explore_eps','0.05']
            if teacher:
                cmd+=['--llm_distill','--llm_distill_dataset',str(DATA),'--llm_distill_split','train',
                    '--llm_distill_no_balance','--llm_distill_warmup_epochs','1','--llm_distill_batch','8']
                if model!='pendhrl':cmd+=['--flat_td_guard']
            (arm/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
            print('Starting bounded check:',arm.name,flush=True)
            with (arm/'run.log').open('w') as log:
                result=subprocess.run(cmd,cwd=arm,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            checkpoints=list(arm.rglob('model.pt'))
            evidence={'arm':arm.name,'returncode':result.returncode,'checkpoints':[str(p.relative_to(OUT)) for p in checkpoints]}
            m['arms'].append(evidence);(OUT/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
            if result.returncode or not checkpoints:raise RuntimeError(f'{arm.name} failed; inspect {arm}/run.log')
            print('Passed:',arm.name,flush=True)
    for p,h in sources.items():assert sha(OUT/p)==h
    m['status']='passed';(OUT/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    print('All eight CLI smoke checks passed. Full training remains stopped.',flush=True)


if __name__=='__main__':main()
