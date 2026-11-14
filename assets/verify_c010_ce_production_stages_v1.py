"""New production-body connection tests with explicit metadata ports only.

No model/torch/numpy, actual optimizer, data bank, real labels or raw motion.
The fake backend aggregates simulated ledger counts; it does not repeat old
field/AD/process tests or execute 153824 model calls.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import json
import shutil
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha
from utils.c010_original_endpoint_driver import RECIPES,C,E,require,tasks
from utils.c010_es_owned_process import bounded_json,file_binding
from utils.c010_ce_production_stages import (ProductionPorts,_worker_stage,_scorer_stage,_seal)
from assets.c010_ce_production_runtime_v1 import worker as real_worker,scorer as real_scorer


class Clock:
    def __init__(self):self.now=100.
    def __call__(self):return self.now
    def check(self):self.now+=.0001


class FakeInputs:
    def __init__(self,plan,*,check_budget,read_receipt):
        self.plan=plan;self.check=check_budget;self.read_receipt=read_receipt;self.payload_reads=0
    def conditions(self,row,*,device):
        require(device=='metadata_only','No model device in metadata fixture')
        seed=row.get('noise_seed',row.get('noise_seeds',[None])[0])
        if getattr(self,'wrong_dev_lookup',False) and row.get('noise_seeds'):seed=row['noise_seeds'][0]
        identity={k:copy.deepcopy(row[k]) for k in ('clip','source_speaker_id','window_indices')};identity['seed']=seed
        return dict(only_condition_lookup=seed),identity
    def _label(self,row,identity):
        lookup=row.get('noise_seed',row.get('noise_seeds',[None])[0])
        if 'noise_seeds' in row:require(identity['seed'] in row['noise_seeds'],'Selected development seed')
        else:require(identity['seed']==lookup,'Label lookup seed distinct from ES pair seed')
        self.payload_reads+=1
        return dict(identity=identity,synthetic_label_sentinel=True)
    def development_label(self,identity):
        row=next(r for r in self.plan['data']['development'] if r['clip']==identity['clip'])
        result=self._label(row,identity);self.read_receipt(dict(role='synthetic_development',identity=identity));return result


class FakeBackend:
    def __init__(self,ports,plan,executor,sources,inputs,callbacks):
        self.ports,self.plan,self.e,self.inputs,self.cb=ports,plan,executor,inputs,callbacks
        self.close_count=0;self.optimizer=SimpleNamespace(state={});self.recipe=None
    def perform(self,t,l):
        self.ports.seen.append(t.index)
        if t.kind in ('reset','snapshot'):
            if t.kind=='reset':self.recipe=t.recipe;self.optimizer=SimpleNamespace(state={},tag=t.recipe)
            if self.ports.fault=='snapshot_fail' and t.kind=='reset':raise ValueError('Injected snapshot failure')
            self.cb['snapshot'](t.recipe,t.step,dict(synthetic_head=t.step),t.kind);return
        if t.kind=='restore_endpoint':self.recipe=t.recipe;return
        if t.kind=='development':self.cb['capture'](self.e,t,l)
        else:
            if t.kind.startswith('endpoint_'):
                l.active_calls=3199 if self.ports.fault=='early_ES_label' else 3200
                row=self.plan['data']['train'][t.source_index]
                identity={k:row[k] for k in ('clip','source_speaker_id','window_indices')};identity['seed']=row['noise_seed']
                self.inputs._label(row,identity)
            if t.kind.endswith('_update'):
                # Metadata accounting only. No torch/autograd/optimizer.step.
                l.active_calls=t.field_cap;l.total+=t.field_cap
                l.before_update()
                if self.ports.fault=='pending_step' and t.recipe==C:raise ValueError('Injected unresolved simulated attempt')
                l.updated()
                if self.ports.fault=='post_step' and t.recipe==C:raise ValueError('Injected after successful simulated update')
            if t.kind.endswith('_monitor'):
                m=copy.deepcopy(self.ports.monitor_by_task[t.index]);values=m['values']
                receipt=(dict(objective='unchanged_full_original_nine_terms',graphs=8) if t.kind=='original_monitor'
                         else dict(labels_read_after_both_returns=True))
                self.cb['readout'](t,values,receipt)
        if not t.kind.endswith('_update'):
            l.active_calls=t.field_cap;l.total+=t.field_cap
        l.event(dict(event='SIMULATED_AGGREGATE_NOT_MODEL_CALLS',task=t.index,fields=t.field_cap))
    def close(self,reason):
        self.close_count+=1;self.cb['close_owned'](reason)


class FixturePorts(ProductionPorts):
    origin='synthetic_fixture'
    def __init__(self,seed,clock,fault=None):
        self.seed=seed;self.clock=clock;self.fault=fault;self.seen=[];self.backend_object=None;self.last_inputs=None
        self.monitor_by_task={r['task_index']:r for r in seed['runtime']['monitors']}
        self.release_count=0;self.input_creations=0;self.label_reads=0;self.join_count=0;self.executor_loads=0;self.score_calls=0
    def verify_sources(self,plan,check):check()
    def startup(self,plan,root,check):check()
    def join_sources(self,plan,check):
        self.join_count+=1
        if self.fault=='join_fail':raise ValueError('Injected original-source mismatch')
        return tuple(range(4)),dict(materialized_selected_original_rows=16,label_payloads_read=4,origin='synthetic_fixture')
    def load_executor(self,plan,check):
        self.executor_loads+=1
        if self.fault=='loader_fail':raise ValueError('Injected loader failure before backend')
        return SimpleNamespace(device='metadata_only')
    def inputs(self,plan,check,read_receipt,ledger=None):
        self.input_creations+=1
        result=super().inputs(plan,check,read_receipt,ledger)
        result.wrong_dev_lookup=self.fault=='wrong_dev_lookup';self.last_inputs=result;return result
    def backend(self,plan,executor,sources,inputs,**callbacks):
        self.backend_object=FakeBackend(self,plan,executor,sources,inputs,callbacks);return self.backend_object
    def snapshot(self,executor,backend,state,path):
        Path(path).write_text(json.dumps(dict(origin='synthetic_fixture',state=state)),encoding='utf8')
        return dict(head_sha256='a'*64,parent_model_sha256=self.seed['runtime']['initializations'][C]['parent_model_sha256'],
            adam_state_empty=True,zero_last_affine=True,trainable_parameters=34392,optimizer_instance=backend.recipe)
    def capture(self,executor,task,ledger,features,identity,**kw):
        assert set(features)=={'only_condition_lookup'} and features['only_condition_lookup']==task.seeds[0]
        out=Path(kw['output_dir']);out.mkdir(parents=True,exist_ok=False)
        path=out/'metadata_placeholder.txt';path.write_text('SYNTHETIC PLACEHOLDER: NO RAW MOTION',encoding='utf8')
        if self.fault=='capture_reads_label':self.last_inputs.payload_reads+=1
        return dict(schema='c010_ce_endpoint_capture_v1',origin='prospective_capture',protocol_sha256=protocol_sha(ledger.plan),
            attempt_nonce=kw['attempt_nonce'],recipe=task.recipe,identity=copy.deepcopy(identity),task_index=task.index,
            status='COMPLETE_CAPTURE_NOT_QUALITY_PASS',endpoint_update=8,actual_fields=1600,
            labels_read_by_capture=0,optimizer_updates_by_capture=0,arrays_binding=file_binding(path),
            synthetic_fixture_outer_origin='synthetic_fixture',placeholder_not_raw_motion=True)
    def parents_unchanged(self,executor,plan):return True
    def peaks(self):return dict(GPU_allocated_bytes=0,GPU_reserved_bytes=0)
    def release(self,executor):self.release_count+=1
    def score(self,manifests,*,load_labels,check_budget,**kwargs):
        self.score_calls+=1
        for manifest in manifests:check_budget();load_labels(copy.deepcopy(manifest['identity']))
        result=copy.deepcopy(self.seed['recipes'])
        if self.fault=='CPU_missing_case':result[E].pop()
        if self.fault=='CPU_duplicate_case':result[E][-1]=copy.deepcopy(result[E][0])
        if self.fault=='CPU_bad_paired_noise':result[E][0]['candidate']['noise_sha256']='d'*64
        if self.fault=='CPU_timeout':self.clock.now+=601.
        self.label_reads=self.last_inputs.payload_reads
        return result


def token(plan,folder,clock):
    return dict(protocol_sha256=protocol_sha(plan),origin='synthetic_fixture',nonce='a'*48,output_dir=str(folder.resolve()),
                start=clock(),worker_deadline=clock()+plan['limits']['worker_seconds'],limits=copy.deepcopy(plan['limits']))


def clone_worker(source,dest,plan,tok,change=None):
    dest.mkdir();worker=json.loads((source/'production_worker_v1.json').read_text('utf8'))
    index=json.loads((source/'production_captures_v1.json').read_text('utf8'))
    def relocate(value):
        if isinstance(value,dict):return {k:relocate(v) for k,v in value.items()}
        if isinstance(value,list):return [relocate(v) for v in value]
        if isinstance(value,str) and value.startswith(str(source.resolve())):return str(dest.resolve())+value[len(str(source.resolve())):]
        return value
    for case in index['cases']:
        src=Path(case['arrays_binding']['path']);target=dest/src.relative_to(source.resolve())
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,target)
    worker,index=relocate(worker),relocate(index)
    if change:change(worker,index)
    bounded_json(dest/'production_worker_v1.json',worker);bounded_json(dest/'production_captures_v1.json',index)
    _seal(dest,plan,tok,'worker',dict(worker=dest/'production_worker_v1.json',captures=dest/'production_captures_v1.json'))


def main(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);plan=load_contract();tests=[]
    seedpath=ROOT/'logs/c010_ce_contract_checks_20261025/attempt1/synthetic_CE_evidence_v1.json'
    old=json.loads((ROOT/'logs/c010_ce_contract_20261025/final_handoff_v1.json').read_text('utf8'))
    sb=next(b for b in old['artifacts'] if Path(b['path']).resolve()==seedpath.resolve());assert file_binding(seedpath)==sb
    seed=json.loads(seedpath.read_text('utf8'));assert seed['origin']=='synthetic_fixture'
    def passed(name,**kw):tests.append(dict(name=name,passed=True,**kw))
    for name,fn in (('worker',real_worker),('scorer',real_scorer)):
        try:fn(out/'DO_NOT_READ_TOKEN',None)
        except ValueError as exc:assert 'execution-disabled' in str(exc)
        else:raise AssertionError('Real entry enabled')
        assert not (out/'DO_NOT_READ_TOKEN').exists();passed(name+'_production_entry_stops_before_token_or_data_read')
    clock=Clock();real_scope=out/'blocked_real_core';real_scope.mkdir();tok=token(plan,real_scope,clock);tok['origin']='prospective_run'
    try:_worker_stage(plan,tok,ProductionPorts(),check=clock.check,cancelled=lambda:False,clock=clock)
    except ValueError as exc:assert 'execution-disabled' in str(exc)
    else:raise AssertionError('Real core ran')
    assert not list(real_scope.iterdir());passed('default_real_ports_blocked_before_core_output_or_cleanup_imports')
    # Default real-loader adapters are inspected through fake callees, not by
    # loading/recovering real inputs. These exercise the actual adapter methods.
    with patch('utils.c010_es_bound_inputs.load_original_parents',return_value='loader_sentinel') as loader:
        assert ProductionPorts().load_executor(plan,lambda:None)=='loader_sentinel'
        view=loader.call_args[0][0]
        assert view==dict(common=dict(parent=plan['parent']),source_bindings=plan['source_bindings'])
    passed('real_loader_receives_flat_CE_parent_as_explicit_legacy_config_view_only')
    candidate=dict(training_source_metadata=copy.deepcopy(plan['data']['train']))
    with patch('utils.c010_es_bound_inputs.checked_bytes',return_value=json.dumps(candidate).encode()) as read, \
         patch('utils.c010_original_source_adapter.load_joined_training',return_value=('sources_sentinel','join_sentinel')) as join:
        assert ProductionPorts().join_sources(plan,lambda:None)==('sources_sentinel','join_sentinel')
        assert join.call_args[0][0]==candidate and read.call_args[0][0]==plan['original_candidate_binding']
    passed('real_join_adapter_bound_candidate_exact_training_source_role_without_payload')
    with patch('utils.c010_es_bound_inputs.BoundInputs',FakeInputs):
        normal=out/'normal';normal.mkdir();clock=Clock();tok=token(plan,normal,clock);ports=FixturePorts(seed,clock)
        result=_worker_stage(plan,tok,ports,check=clock.check,cancelled=lambda:False,clock=clock)
        assert result['field_ledger_total']==153824 and result['actual_model_calls']==result['actual_optimizer_updates']==0
        assert result['optimizer_updates']==dict.fromkeys(RECIPES,8) and result['update_attempts']==dict.fromkeys(RECIPES,8)
        assert len(ports.seen)==96 and ports.backend_object.close_count==ports.release_count==1
        assert len(result['monitors'])==40 and result['capture_cases']==32 and result['original_join_label_reads']==4
        assert len(result['ES_label_receipts'])==28 and all(r['fields_at_read']==3200 for r in result['ES_label_receipts'])
        assert max(t['completed_elapsed'] for t in result['tasks'])<result['elapsed_from_owner']<1.
        passed('same_worker_body_96_tasks_40_monitors_32_captures_28_lazy_label_trace',simulated_fields=153824,actual_model_calls=0)
        assert {s['step'] for s in result['snapshots']}=={0,4,8}
        assert len(result['initializations'])==2 and result['initializations'][C]['optimizer_instance']!=result['initializations'][E]['optimizer_instance']
        passed('both_separate_Adam_initializations_six_fixed_snapshots_and_one_cleanup')
        metrics=_scorer_stage(plan,tok,ports,check=clock.check,clock=clock)
        assert metrics['CPU_label_reads']==32 and ports.label_reads==32 and ports.score_calls==1
        assert metrics['recipes']==seed['recipes'] and metrics['actual_model_calls']==metrics['actual_optimizer_updates']==0
        assert json.loads((normal/'scorer_production_seal_v1.json').read_text('utf8'))['status']=='COMPLETE'
        passed('same_CPU_body_complete_manifest_preflight_32_label_callbacks_metrics_and_seal')
        for fault in ('join_fail','loader_fail','snapshot_fail','post_step','pending_step','capture_reads_label','wrong_dev_lookup','early_ES_label'):
            folder=out/fault;folder.mkdir();clk=Clock();t=token(plan,folder,clk);fp=FixturePorts(seed,clk,fault)
            try:_worker_stage(plan,t,fp,check=clk.check,cancelled=lambda:False,clock=clk)
            except ValueError as exc:error=str(exc)
            else:raise AssertionError(fault)
            r=json.loads((folder/'production_worker_v1.json').read_text('utf8'))
            assert r['status']=='WORKER_COMPONENTS_STOP' and r['failure'] and fp.release_count==1
            assert not (folder/'production_captures_v1.json').exists()
            if fp.backend_object is not None:assert fp.backend_object.close_count==1
            if fault=='join_fail':assert fp.executor_loads==0 and fp.input_creations==0
            if fault=='post_step':assert r['optimizer_updates'][C]==r['update_attempts'][C]==1 and r['pending_optimizer_update'] is None
            if fault=='pending_step':assert r['optimizer_updates'][C]==0 and r['update_attempts'][C]==1 and r['pending_optimizer_update'] is not None
            assert json.loads((folder/'worker_production_seal_v1.json').read_text('utf8'))['status']=='STOP'
            passed('worker_body_preserves_and_stops_'+fault,error=error)
        # CPU body preflight failures must occur before inputs/label callbacks.
        for name,change in (
            ('bad_last_nonce',lambda w,i:i['cases'][-1].__setitem__('attempt_nonce','b'*48)),
            ('missing_capture',lambda w,i:i['cases'].pop()),
            ('unfinished_worker',lambda w,i:w.__setitem__('status','WORKER_COMPONENTS_STOP')),
            ('wrong_field_total',lambda w,i:w.__setitem__('field_ledger_total',192000))):
            folder=out/('CPU_'+name);clk=Clock();t=token(plan,folder,clk);clone_worker(normal,folder,plan,t,change)
            fp=FixturePorts(seed,clk)
            try:_scorer_stage(plan,t,fp,check=clk.check,clock=clk)
            except ValueError as exc:error=str(exc)
            else:raise AssertionError(name)
            assert fp.input_creations==fp.score_calls==fp.label_reads==0
            assert not (folder/'production_metrics_v1.json').exists()
            passed('CPU_preflight_before_any_label_'+name,error=error)
        for fault in ('CPU_missing_case','CPU_duplicate_case','CPU_bad_paired_noise','CPU_timeout'):
            folder=out/fault;clk=Clock();t=token(plan,folder,clk);clone_worker(normal,folder,plan,t)
            fp=FixturePorts(seed,clk,fault)
            try:_scorer_stage(plan,t,fp,check=clk.check,clock=clk)
            except ValueError as exc:error=str(exc)
            else:raise AssertionError(fault)
            assert not (folder/'production_metrics_v1.json').exists()
            assert json.loads((folder/'scorer_production_seal_v1.json').read_text('utf8'))['status']=='STOP'
            passed('CPU_metric_and_budget_stop_'+fault,error=error)
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    report=dict(schema='c010_ce_production_connection_review_v1',status='PRODUCTION_BODY_CONNECTION_FIXTURES_PASS_REAL_EXECUTION_DISABLED',
        passed=len(tests),tests=tests,protocol_sha256=protocol_sha(plan),synthetic_seed_binding=sb,
        actual_model_calls=0,actual_autodiff_calls=0,actual_optimizer_instances=0,actual_optimizer_updates=0,
        real_checkpoint_or_bank_reads=0,real_labels_or_motion_arrays_read=0,new_child_processes=0,
        raw_array_metric_math_or_real_capture_executed=False,real_port_callees_injected_not_run=True,
        simulated_field_counts_are_aggregate_metadata_not_model_calls=True,old_suites_rerun=False,
        production_owner_and_prospective_evaluator_not_admitted=True,execution_enabled=False,training_authorized=False,
        code_bindings=[file_binding(ROOT/f) for f in ('utils/c010_ce_production_stages.py','assets/c010_ce_production_runtime_v1.py','assets/verify_c010_ce_production_stages_v1.py')])
    bounded_json(out/'offline_review_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','passed','actual_model_calls','actual_optimizer_updates')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
