"""New recovery scheduler/provenance checks only; no real model or update.

Fresh children run the actual E-only generator with explicit synthetic ports.
Those ports call the real fresh-only dataset router, but simulate all field,
AD and optimizer-return events. Generation receipts stay in memory.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_recovery_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require

OUT=ROOT/'logs/c010_CE64_E_recovery_isolation_CPU_r2_20261026'


def child(folder,preloaded=False):
    import types
    from utils import c010_ce64_recovery_ports_v1 as ports
    p=R.build();root=Path(folder);root.mkdir(exist_ok=False);calls=[];routes=[];saved={}
    if preloaded:sys.modules['datasets']=types.ModuleType('datasets')
    class SyntheticPorts:
        def __init__(self,p,token,root,check,event,family):
            require(family=='E','No synthetic C constructor');calls.append(family)
            self.traces=[];self.quality_cases=[];self.step=32
        def begin(self,ledger):
            from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
            require('datasets' not in sys.modules,'Fresh at actual generator begin boundary')
            route_dataset_leaves();routes.append(1);self.ledger=ledger
        def snapshot(self,step):
            require(step==self.step,'Simulated absolute step')
            return dict(step=step,head_sha256=p['start_snapshots']['E']['head_sha256'] if step==32 else 'f'*64,Adam_empty=False)
        def pair(self,t,ledger):
            for _ in range(3200):ledger.field()
            if t['kind']=='endpoint_update':
                ledger.before_AD()
                for _ in range(1600):ledger.field()
                ledger.after_AD();self.traces.append(dict(step=t['step']))
            return dict(synthetic_value=0.),dict(synthetic_gradient=True)
        def original_graphs(self,t):
            require(t['kind']=='original_monitor','No original C training graph')
            for _ in range(8):self.ledger.field()
            return dict(synthetic_value=0.),None
        def update(self,gradient,updated):self.step+=1;updated();return 0.
        def quality_capture(self,t,snapshot):
            for _ in range(1600):self.ledger.field()
            self.quality_cases.append(dict(identity=t['case']['identity'],synthetic=True))
        def parents_unchanged(self):return True
        def close(self,state):state.update(gradient_traces=self.traces,quality_cases=self.quality_cases,ES_training_label_reads=36)
    token=dict(nonce='CPU_SYNTHETIC_NOT_REAL_E64',output_dir=str(root),worker_deadline=time.monotonic()+30)
    with patch.object(ports,'RealPorts',SyntheticPorts),patch.object(ports,'ORIGIN','CPU_SIMULATED_SCHEDULER_ONLY'),\
        patch.object(ports,'bounded_json',lambda path,value:saved.__setitem__(Path(path).name,value)):
        if preloaded:
            try:ports.generate(p,token,root,lambda:None)
            except ValueError as exc:
                require('fresh process' in str(exc) and not calls and not routes and not list(root.iterdir()),'Reject stale namespace before ports/output')
                print(json.dumps(dict(status='PRELOADED_NAMESPACE_REJECTED_BEFORE_PORTS',pid=__import__('os').getpid(),actual_model_calls=0)),flush=True);return
            raise AssertionError('Stale namespace accepted')
        ports.generate(p,token,root,lambda:None)
    w=saved['generation_result_v1.json']
    require(calls==['E'] and routes==[1] and w['E_parent_restore_calls']==1
        and (w['fields'],w['AD_completed'],w['updates'])==(192032,32,32)
        and w['absolute_steps']==dict(C=64,E=64) and w['origin']=='CPU_SIMULATED_SCHEDULER_ONLY',
        'One E-only restore, exact synthetic schedule')
    require(w['branches']['C']==R.verify_carried_C(p) and not (root/'C').exists(),'Old C stays at its original path')
    import torch
    require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'No model/trainer/CUDA')
    print(json.dumps(dict(status='FRESH_E_SCHEDULER_CPU_SIMULATION_PASS',pid=__import__('os').getpid(),
        constructed_families=calls,dataset_routes=len(routes),synthetic_fields=w['fields'],synthetic_AD_events=32,
        synthetic_update_events=32,actual_model_calls=0,actual_AD=0,actual_optimizer_steps=0,new_sampling=0,
        development_label_parses=0,carried_C_unchanged=True)),flush=True)


def main():
    start=time.monotonic();require(not OUT.exists(),'Exclusive new process isolation verification')
    p=R.build();C=R.verify_carried_C(p)
    old=R.B.load(R.STOPPED/'enabled_protocol_v2.json')
    expected=[t for t in old['tasks'] if t['family']=='E']
    for i,(a,b) in enumerate(zip(p['tasks'],expected)):
        require(a['index']==i and a['original_task_index']==b['index']
            and {k:v for k,v in a.items() if k not in ('index','original_task_index')}=={k:v for k,v in b.items() if k!='index'},
            'Only event task index changed; source, seed, step, fields and cases identical')
    require(len(p['tasks'])==len(expected)==90 and not any(p[k] for k in R.FLAGS),'Disabled E-only schedule')
    old_score=(ROOT/'utils/c010_ce64_score_v2.py').read_text('utf8')
    new_score=(ROOT/'utils/c010_ce64_recovery_score_v1.py').read_text('utf8')
    marker='    # Entire32-capture barrier before the first development label.'
    region=lambda s:s[s.index(marker):s.index('    result=dict(')]
    require(region(old_score)==region(new_score),'Original raw barrier, formulas, costs and gates unchanged')
    rejections=[]
    try:R.admit(p,None)
    except ValueError as exc:
        require('disabled before' in str(exc),'Disabled before scope read');rejections.append('disabled_before_scope')
    else:raise AssertionError('Default admission accepted')
    enabled=copy.deepcopy(p)
    for k in R.FLAGS:enabled[k]=True
    try:R.admit(enabled,file_binding(R.STOPPED/'single_start_scope_v1.json'))
    except ValueError:rejections.append('old_consumed_paired_scope')
    else:raise AssertionError('Old scope accepted for new recovery')
    ledger=R.Ledger(p,lambda:None,lambda row:None);ledger.fields=192032;ledger.active=dict(field_cap=300000)
    try:ledger.field()
    except ValueError:rejections.append('new_E_field_overrun')
    else:raise AssertionError('192032 cap missing')
    try:R.Ledger(p,lambda:None,lambda row:None).begin(dict(family='C'))
    except ValueError:rejections.append('new_C_task')
    else:raise AssertionError('C task accepted')
    bad=copy.deepcopy(C);bad['snapshots'][-1]['step']=32
    try:R.validate_C_metadata(bad,R.read(p['carried_C']['accepted_audit_binding']['path']),R.read(p['carried_C']['worker_binding']['path']))
    except ValueError:rejections.append('non_C64_carried_metadata')
    else:raise AssertionError('C32 relabeled C64')
    bad_audit=copy.deepcopy(R.read(p['carried_C']['accepted_audit_binding']['path']))
    bad_audit['bindings'][0]['sha256']='0'*64
    try:R.verify_audit_chain(bad_audit)
    except ValueError:rejections.append('changed_original_C_audit_chain')
    else:raise AssertionError('Unbound original C audit accepted')
    OUT.mkdir(exist_ok=False)
    bindings=[file_binding(ROOT/x) for x in R.FILES]+[file_binding(Path(__file__))]+[v for k,v in p['carried_C'].items() if k.endswith('_binding')]
    bounded_json(OUT/'fixture_plan_v1.json',dict(status='NEW_E_RECOVERY_CONTROL_FLOW_ONLY_NO_TRAINING',bindings=bindings,
        separate_fresh_children=2,preloaded_namespace_negative_child=1,synthetic_ports=True,real_parent_loads=0,
        scoring_formula_unchanged=True,new_scope_created=False,execution_enabled=False,CPU_seconds=90))
    children=[]
    for name,preload in (('fresh_1',False),('fresh_2',False),('preloaded',True)):
        command=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child',str(OUT/name)]
        if preload:command.append('--preloaded')
        proc=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding='utf8',timeout=25,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        require(proc.returncode==0,'New isolation child failed: '+proc.stderr[-2000:])
        row=json.loads(proc.stdout.strip().splitlines()[-1]);children.append(row)
    require(len({r['pid'] for r in children})==3,'Distinct fresh OS processes')
    # New scorer must refuse forged new/old provenance before constructing a
    # label reader. Only stage liveness is substituted in these negative inputs.
    from utils import c010_ce64_recovery_score_v1 as score
    class SyntheticDeadIdentity:
        def __init__(self,**kw):pass
        def alive(self):return False
    for mode in ('old_combined_counters_as_new','changed_C_origin','old_nonce_reused','two_E_restores'):
        root=OUT/mode;root.mkdir();nonce='CPU_NEGATIVE_PROVENANCE'
        worker=dict(failure=None,fields=192032,AD_completed=32,updates=32,pending_AD=None,pending_update=None,
            absolute_steps=dict(C=64,E=64),development_label_reads=0,protocol_sha256=R.digest(p),attempt_nonce=nonce,
            schema='c010_CE64_E_only_recovery_worker_v1',origin='prospective_E_only_recovery_with_readonly_old_C',
            branches=dict(C=C,E={}),carried_C_branch_binding=p['carried_C']['branch_binding'],E_parent_restore_calls=1,
            new_worker_identity=dict(pid=999999,created=0),combined_completed_work=p['combined_completed_target'],
            prior_completed_work=dict(fields=51488,AD=32,updates=32,attempt_nonce=p['carried_C']['original_attempt_nonce']))
        if mode=='old_combined_counters_as_new':worker.update(fields=243520,AD_completed=64,updates=64)
        elif mode=='changed_C_origin':worker['branches']['C']={}
        elif mode=='old_nonce_reused':nonce=worker['attempt_nonce']=p['carried_C']['original_attempt_nonce']
        else:worker['E_parent_restore_calls']=2
        bounded_json(root/'generation_result_v1.json',worker)
        bounded_json(root/'worker_owner_receipt_v1.json',dict(return_code=0,failure=None,kernel_job_remaining=[],child=worker['new_worker_identity']))
        try:
            with patch.object(score,'Identity',SyntheticDeadIdentity):score.score(p,dict(nonce=nonce),root,lambda:None)
        except ValueError as exc:
            require(str(exc) in ('Complete shared continuation counters','Separate old C origin and exactly one fresh new E worker; no relabeled combined counters'),'Exact provenance barrier rejection')
            rejections.append(mode)
        else:raise AssertionError('Malformed recovery provenance accepted')
        require(not (root/'all32_prelabel_barrier_v1.json').exists() and not list(root.glob('label_*.json')),'No labels after failed provenance')
    for b in bindings:require(file_binding(b['path'])==b,'All existing and new source bytes retained')
    require(time.monotonic()-start<90 and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'Bounded CPU only')
    result=dict(status='NEW_E_RECOVERY_FRESH_PROCESS_SCHEDULER_AND_PROVENANCE_CPU_PASS_NOT_GPU_OR_QUALITY',
        fresh_process_children=children,rejected_cases=rejections,identical_original_E_schedule=True,
        original_scoring_math_and_barrier_unchanged=True,carried_C_not_copied_or_recomputed=True,
        actual_model_calls=0,actual_AD=0,actual_optimizer_steps=0,new_sampling=0,development_label_parses=0,
        real_parent_loads='NOT_EVALUATED',real_E_updates='NOT_EVALUATED',paired_quality='NOT_EVALUATED',
        CPU_seconds=time.monotonic()-start,scope_created=False,execution_enabled=False,queued_actions=[],
        bindings=[file_binding(Path(__file__)),file_binding(OUT/'fixture_plan_v1.json')])
    bounded_json(OUT/'result_v1.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('bindings','fresh_process_children')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--child',type=Path);parser.add_argument('--preloaded',action='store_true');args=parser.parse_args()
    if args.child:child(args.child,args.preloaded)
    else:main()
