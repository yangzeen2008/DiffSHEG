"""New x2 boundary/provenance checks only; no new learning or GPU work.

Integer fixtures model task counters. The one numerical helper check reads
already-saved old U observations, never relabels them as an x2 learned result.
"""
import argparse
import ast
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_x2_learning_contract_v1 as C
from utils import c010_x2_quality_contract_v1 as Q
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command


def main():
    start=time.monotonic();p=C.load();q=Q.load();C.sources(p);Q.sources(q)
    out=C.DEFAULT.parent/'offline_control_checks_v1';out.mkdir(exist_ok=False);tests=[]
    def budget():require(time.monotonic()-start<180,'New boundary/reader CPU budget')
    def passed(name,**extra):budget();tests.append(dict(name=name,passed=True,**extra))
    def reject(fn):
        try:fn()
        except (ValueError,KeyError):return
        raise AssertionError('Expected x2 contract rejection')

    for script,reason in (('assets/run_c010_x2_learning_v1.py','X2 learning disabled before token/output/data/model/optimizer'),
        ('assets/run_c010_x2_quality_v1.py','X2 quality disabled before token/output/model/labels')):
        denied=out/(Path(script).stem+'_must_not_exist')
        result=subprocess.run(python_command(ROOT/script,['--run','--out',str(denied)],venv_root=ROOT/'.venv'),cwd=ROOT,capture_output=True,text=True,timeout=25,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        require(result.returncode!=0 and reason in result.stderr and not denied.exists(),'Actual new CLI stays off before attempt')
    enabled=copy.deepcopy(p)
    for key in C.FLAGS:enabled[key]=True
    oldscope=ROOT/'logs/c010_split_learning_real_20261025T084954Z/single_attempt_scope_v1.json'
    reject(lambda:C.admit(enabled,file_binding(oldscope)))
    for label in ('dose','schedule','limits'):
        path=out/(label+'_invalid_protocol.json');bad=copy.deepcopy(p);bad['protocol_file']=str(path)
        if label=='dose':bad['design']['optimizer']['LR_fixed_for_each_scheme'][C.SCHEMES[0]]*=2
        elif label=='schedule':bad['tasks'][4]['source_index']=3
        else:bad['limits']['worker_seconds']+=1
        bounded_json(path,bad);reject(lambda path=path:C.load(path))
    passed('disabled_public_CLIs_old_scope_and_design_dose_schedule_limit_replacements_rejected')

    class IntegerPorts:
        origin='synthetic_fixture'
        def __init__(self,name,weak=None,fault_W=False,bad_U=False):
            self.folder=out/name;self.folder.mkdir();self.weak=weak;self.fault_W=fault_W;self.bad_U=bad_U;self.initialized=[]
        def initialize(self,s):
            if s==C.SCHEMES[1] and self.fault_W:raise ValueError('modeled second-loader runtime failure')
            self.scheme=s;self.initialized.append(s);(self.folder/s).mkdir()
        def snapshot(self,step):return dict(scheme=self.scheme,step=step,integer_fixture_only=True)
        def graphs(self,t,tick,before):
            for _ in range(8):tick()
            if t['kind']=='update':before()
            loss=100.-.02*t['step']
            if t['scheme']==self.weak and t['kind']=='monitor' and t['step']==32 and t['source_index']==0:loss=100.
            if self.bad_U and t['scheme']==C.SCHEMES[0] and t['step']==32 and t['source_index']==0:loss=float('nan')
            return dict(final_loss=loss),{} if t['kind']=='update' else None
        def apply(self,t,g,committed):committed()
        def close(self,state):
            state['optimizer_step_outcome_unknown']=False;state['optimizer_instances']=len(self.initialized)
            state['parents_verified_schemes']=list(self.initialized);self.state=state
            # NaN faults stay in memory; their error metadata is tested below.
            if not self.bad_U:bounded_json(self.folder/'modeled_controller_result_v1.json',state)

    weak=IntegerPorts('U_stop',weak=C.SCHEMES[0]);u=C.drive(p,weak,budget);view=C.classify(p,u)
    require(view['kind']=='U_OPERATION_STOP' and u['failure'] is None and u['fields']==384 and u['updates']==u['VJPs']==32
        and len(u['tasks'])==48 and len(u['snapshots'])==33 and len(u['monitors'])==16
        and weak.initialized==[C.SCHEMES[0]] and not (weak.folder/C.SCHEMES[1]).exists()
        and u['controlled_stop']['failed_sources']==[0] and not view['quality_eligible'],'All four U final monitors, then stop before W constructor')
    passed('U_operation_failure_at_task48_saves33_snapshots_without_any_W_initialization',modeled_fields_not_actual_forwards=384)
    wports=IntegerPorts('W_stop',weak=C.SCHEMES[1]);w=C.drive(p,wports,budget);view=C.classify(p,w)
    require(view['kind']=='PAIR_OPERATION_STOP' and w['fields']==736 and w['updates']==64 and len(w['snapshots'])==66
        and wports.initialized==list(C.SCHEMES) and not view['quality_eligible'],'W stop is complete artifacts but no optimization success')
    goodports=IntegerPorts('pair_pass');good=C.drive(p,goodports,budget);goodview=C.classify(p,good)
    require(goodview['quality_eligible'] and good['fields']==736 and good['updates']==64 and len(good['tasks'])==92
        and len(good['operation_checks'])==8,'Only the full exact operation-pass branch is eligible in the rule layer')
    passed('U_pass_enables_W_and_W_failure_or_pair_pass_remain_distinct',positive_records_are_integer_fixtures=True)

    published=[]
    for state in (u,w,good):
        kind=state['terminal_kind'];partial=kind=='U_OPERATION_STOP'
        reader=dict(status='X2_U_OPERATION_STOP_ARTIFACT_READBACK_PASS_NOT_PAIR_OR_QUALITY' if partial else 'NEW_V_ADAM_AND_PAIR_ARTIFACT_READBACK_PASS_NOT_QUALITY',
            snapshots=33 if partial else 66,observation_sets=64 if partial else 96,terminal_kind=kind)
        reject(lambda state=state,reader=reader:C.publication(p,state,reader))
        modeled=copy.deepcopy(state);modeled['origin']='prospective_learning'  # Test mapping only, never an actual provenance record.
        filename,header=C.publication(p,modeled,reader)
        require((filename=='completion_v1.json')==(kind=='PAIR_OPTIMIZATION_PASS') and header['quality_eligible']==(kind=='PAIR_OPTIMIZATION_PASS'),'Stop never selects completion publication')
        published.append(dict(modeled_kind=kind,selected_filename=filename,real_publication=False))
        bad=copy.deepcopy(reader);bad['observation_sets']=96 if partial else 64
        reject(lambda modeled=modeled,bad=bad:C.publication(p,modeled,bad))
    bounded_json(out/'modeled_publication_choices_v1.json',dict(origin='synthetic_fixture',choices=published,actual_completion_receipts_created=0))
    passed('publication_requires_correct_terminal_reader_and_rejects_synthetic_completion')

    for name,options in (('runtime_failure',dict(fault_W=True)),('invalid_loss',dict(bad_U=True))):
        ports=IntegerPorts(name,**options);reject(lambda ports=ports:C.drive(p,ports,budget))
        require(ports.state['terminal_kind']=='RUNTIME_FAILURE' and ports.state['failure'] is not None
            and ports.state['updates']==32 and ports.state['pending_update'] is None and ports.state['controlled_stop'] is None,'Runtime failure is not a controlled operation stop')
        reject(lambda ports=ports:C.classify(p,ports.state))
    a=100.;threshold=1e-5+1e-4*a;center=a-threshold
    for final,expected in ((math.nextafter(center,a),False),(math.nextafter(center,-math.inf),True)):
        trial=copy.deepcopy(u)
        for r in trial['monitors']:
            if r['scheme']==C.SCHEMES[0] and r['step']==32:r['values']['final_loss']=final
        require(all(r['passed']==expected for r in C.operation_checks(trial,C.SCHEMES[0])),'Original strict threshold retained at adjacent floats')
    for change in ('pending','unknown','wrong_counter','relabel','duplicate_monitor'):
        bad=copy.deepcopy(u)
        if change=='pending':bad['pending_update']=1
        elif change=='unknown':bad['optimizer_step_outcome_unknown']=True
        elif change=='wrong_counter':bad['fields']=736
        elif change=='relabel':bad['terminal_kind']='PAIR_OPTIMIZATION_PASS'
        else:bad['monitors'].append(copy.deepcopy(bad['monitors'][-1]))
        reject(lambda bad=bad:C.classify(p,bad))
    passed('runtime_faults_pending_counts_relabelled_stops_and_float_boundary_errors_fail_closed')

    stop=out/'modeled_U_operation_stop_v1.json'
    bounded_json(stop,dict(schema='c010_x2_learning_operation_stop_v1',status='X2_U_OPERATION_STOP_NOT_PAIR_OR_QUALITY',origin='synthetic_fixture',fields=384,updates=32))
    denied=out/'quality_bound_from_stop_must_not_exist.json'
    reject(lambda:Q.bind_learning(q,file_binding(stop),denied));require(not denied.exists(),'Stop rejected before endpoints or labels')
    folder=out/'synthetic_full_pair';folder.mkdir()
    bounded_json(folder/'worker_result_v1.json',good)
    for name in ('CPU_readback_v1.json','lifecycle_v1.json'):bounded_json(folder/name,dict(origin='synthetic_fixture'))
    complete=folder/'completion_v1.json'
    bounded_json(complete,dict(schema='c010_x2_learning_completion_v1',status='X2_FIXED_PAIR_COMPLETE_OPTIMIZATION_PASS_NOT_QUALITY',quality_eligible=True,
        terminal_kind='PAIR_OPTIMIZATION_PASS',controlled_stop=None,resources_closed=True,fields=736,VJPs=64,updates=64,origin='synthetic_fixture',
        bindings=[file_binding(folder/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')]))
    reject(lambda:Q.bind_learning(q,file_binding(complete),denied));require(not denied.exists(),'Fixture full pair cannot authenticate real quality')
    passed('new_quality_binder_rejects_controlled_stop_and_synthetic_full_pair_before_weight_or_label_access')

    def function(file,name):
        return next(n for n in ast.parse((ROOT/file).read_text('utf-8')).body if isinstance(n,ast.FunctionDef) and n.name==name)
    for name in ('worker','stage'):
        require(ast.dump(function('assets/run_c010_split_learning_v2.py',name))==ast.dump(function('assets/run_c010_x2_learning_v1.py',name)),'Original worker/owner resource logic reused')
    for name in ('evaluate','case_check','index_check'):
        require(ast.dump(function('utils/c010_split_quality_contract_v1.py',name))==ast.dump(function('utils/c010_x2_quality_contract_v1.py',name)),'Original metric/gate/capture barrier unchanged')
    require(p['design']['optimizer']['LR_fixed_for_each_scheme'][C.SCHEMES[0]]==2*C.OLD.load()['design']['optimizer']['LR_fixed_for_each_scheme'][C.SCHEMES[0]],'Exact frozen x2 dose')
    passed('unchanged_worker_resources_and_quality_rules_reused_without_rerunning_old_suites')

    os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    import torch
    from unittest.mock import patch
    from utils.c010_x2_learning_readback_v1 import audit_U_observations
    oldroot=ROOT/'logs/c010_split_learning_real_20261025T084954Z';oldp=C.OLD.load(oldroot/'enabled_protocol_v1.json');oldw=C.read(oldroot/'actual_run/worker_result_v1.json')
    reject(lambda:C.classify(p,oldw))
    before=file_binding(oldroot/'actual_run/worker_result_v1.json')
    def forbidden(*a,**kw):raise AssertionError('No new neural forward, AD or optimizer in observation-only audit')
    with patch.object(torch.nn.Module,'_call_impl',forbidden),patch.object(torch.autograd,'grad',forbidden),patch.object(torch.optim.Optimizer,'__init__',forbidden):
        observation=audit_U_observations(oldp,oldroot/'actual_run',oldw,budget)
    require(observation['observation_sets']==64 and file_binding(before['path'])==before and not torch.cuda.is_initialized(),'New partial numerical reader checks old64 sets without relabelling a new run')
    passed('new_U_only_observation_reader_checks_saved_old64_sets_no_new_Adam_or_parent_run',actual_x2_artifacts_verified=False,original_failed_worker_not_relabelled=True)
    C.sources(p);Q.sources(q);budget()
    require(not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules),'No parent/model/bank imports')
    report=dict(schema='c010_x2_control_offline_checks_v1',status='X2_NEW_CONTROL_AND_LINEAGE_OFFLINE_PASS_REAL_LEARNING_DISABLED',passed=len(tests),tests=tests,
        integer_fixtures_are_not_neural_AD_or_optimizer_calls=True,modeled_publication_choices_not_provenance=True,
        real_old_U_observation_sets_read=64,old_Adam_recurrence_tests_rerun=False,old_loader_GPU_tests_rerun=False,old_quality_tests_rerun=False,
        actual_new_neural_forwards=0,actual_new_AD=0,actual_new_optimizer_instances=0,actual_new_training_updates=0,actual_new_sampling=0,actual_new_label_payload_reads=0,
        actual_x2_GPU_learning_validated=False,actual_x2_artifact_readback_validated=False,actual_positive_quality_binding_validated=False,
        execution_enabled=False,training_authorized=False,new_start_scope_created=False,quality_evaluated=False,
        elapsed_seconds=time.monotonic()-start,learning_protocol_binding=file_binding(C.DEFAULT),quality_protocol_binding=file_binding(Q.DEFAULT),queued_actions=[])
    bounded_json(out/'offline_result_v1.json',report);print(dict(status=report['status'],passed=report['passed'],new_updates=0,elapsed_seconds=report['elapsed_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True);parser.parse_args();main()
