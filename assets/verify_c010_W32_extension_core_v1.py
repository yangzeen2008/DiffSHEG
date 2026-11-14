"""New restoration/absolute-step rules only; real candidate never updated."""
import argparse
import copy
import math
from pathlib import Path
import sys
import threading
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W32_extension_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require


def checks(out):
    start=time.monotonic();out=Path(out).resolve();out.mkdir(exist_ok=False);p=C.load();results=[]
    def budget():require(time.monotonic()-start<60,'New CPU component check budget')
    def reject(name,fn):
        budget()
        try:fn()
        except (ValueError,KeyError):results.append(dict(name=name,rejected=True));return
        raise ValueError('Unexpected acceptance: '+name)
    reject('disabled_before_any_restore_or_optimizer',lambda:C.admit(p,None))
    enabled=copy.deepcopy(p);enabled.update({k:True for k in C.FLAGS});ep=out/'enabled_negative_fixture_protocol.json';enabled['protocol_file']=str(ep);bounded_json(ep,enabled)
    old=C.read(Path(p['source_protocol_binding']['path']).parent/'actual_run/owner_token_v1.json')
    reject('old_consumed_scope_not_new512_scope',lambda:C.admit(enabled,old['launch_scope']))
    import numpy as np
    import torch
    from utils import c010_W32_Adam_restore_v1 as R
    from utils import c010_W544_quality_identity_v1 as Q
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    source_proof=R.inspect_actual_source(p)
    require(source_proof['parameter_sha256']==p['source_endpoint']['new_parameter_sha256'],'Read actual W32 state without constructing optimizer')
    results.append(dict(name='actual_W32_small_checkpoint_parameters_moments_validated_read_only',passed=True))
    with patch.object(R.torch,'load',side_effect=AssertionError('Must never read checkpoint')):
        reject('prospective_restore_rejected_before_checkpoint_read',lambda:R.W32Adam(None,origin='prospective_learning',check=budget,p=p,scope=None))
    actual=torch.load(p['source_endpoint']['binding']['path'],map_location='cpu',weights_only=True)
    group=copy.deepcopy(actual['optimizer']['param_groups']);del actual
    lineage=dict(scheme=C.W,fixture_origin='synthetic_fixture');rate=p['design']['learning_rate']
    bundle=dict(schema='c010_new_V_Adam_snapshot_v1',origin='synthetic_fixture',scheme=C.W,step=32,lineage=lineage,new_parameters={},optimizer=dict(state={},param_groups=group))
    for k,(name,shape) in enumerate(zip(R.NAMES,R.SHAPES)):
        x=torch.arange(math.prod(shape),dtype=torch.float32).reshape(shape)
        bundle['new_parameters'][name]=.01*torch.sin(x*.03+k)
        bundle['optimizer']['state'][k]=dict(step=torch.tensor(32.),exp_avg=.03*torch.cos(x*.02+k),exp_avg_sq=.05+.01*torch.sin(x*.01).abs())
    original_hash=_tree_hash(bundle)
    class Component:
        origin='synthetic_fixture'
        def __init__(self):self.params=tuple(torch.nn.Parameter(torch.zeros(s)) for s in R.SHAPES);self._session=None;self._mutex=threading.Lock()
        def adapter_parameters(self):return self.params
        def _guard_fixed(self,**kw):pass
    component=Component();stepper=R.W32Adam(component,origin='synthetic_fixture',check=budget,fixture_bundle=bundle,fixture_lineage=lineage,fixture_rate=rate)
    require(stepper.step==32 and all(float(v['step'])==32 for v in stepper.optimizer.state.values()),'Restored own Adam bias-correction counter')
    results.append(dict(name='synthetic_full_parameter_and_moment_restore_exact',passed=True))
    snapdir=out/'synthetic_snapshots';snapdir.mkdir();row32=stepper.save(snapdir);C.snapshot_identity(row32,32,'synthetic_fixture')
    task=dict(kind='update',absolute_step=33,relative_step=1,index=4);ticket=stepper.ticket(task);raw=[]
    for k,shape in enumerate(R.SHAPES):raw.append(torch.sin(torch.arange(math.prod(shape),dtype=torch.float32).reshape(shape)*.013+k))
    norm=math.sqrt(math.fsum(float((g.double()*g.double()).sum()) for g in raw));scale=min(1.,.5/(norm+1e-6));committed=[]
    stepper.apply(ticket,dict(gradients=raw,graphs=8,field_calls=8,vjp_calls=1),lambda:committed.append(stepper.step))
    require(committed==[33] and stepper.step==33,'One fixture step33, never fresh step1')
    max_error=0.;wrong_separation=0.
    for i,name in enumerate(R.NAMES):
        old=bundle['new_parameters'][name].numpy().astype(np.float64);prior=bundle['optimizer']['state'][i];g=raw[i].numpy().astype(np.float64)*scale
        m=.9*prior['exp_avg'].numpy().astype(np.float64)+.1*g;v=.999*prior['exp_avg_sq'].numpy().astype(np.float64)+.001*g*g
        expected=old-rate*(m/(1-.9**33))/(np.sqrt(v/(1-.999**33))+1e-8)
        wrong=old-rate*(m/(1-.9))/(np.sqrt(v/(1-.999))+1e-8)
        got=component.params[i].detach().numpy().astype(np.float64);err=float(np.max(np.abs(got-expected)));max_error=max(max_error,err);wrong_separation=max(wrong_separation,float(np.max(np.abs(got-wrong))))
        require(np.allclose(got,expected,rtol=1e-6,atol=1e-9),'Independent NumPy absolute33 Adam formula')
    require(wrong_separation>100*max_error and _tree_hash(bundle)==original_hash,'Fresh bias correction would differ; source not mutated')
    row33=stepper.save(snapdir);C.snapshot_identity(row33,33,'synthetic_fixture');saved=torch.load(row33['binding']['path'],map_location='cpu',weights_only=True)
    require(saved['absolute_step']==33 and saved['relative_step']==1 and 'step' not in saved and saved['schema']=='c010_W32_extension_Adam_snapshot_v1','Dedicated saved continuation identity')
    results.append(dict(name='one_synthetic_step33_matches_independent_Adam_not_step1',passed=True,max_absolute_error=max_error,wrong_bias_correction_separation=wrong_separation))
    for name,mutate in (
        ('U_state_rejected',lambda x:x.__setitem__('scheme','fresh_unwhitened')),
        ('zero_step_restart_rejected',lambda x:x.__setitem__('step',0)),
        ('missing_moment_rejected',lambda x:x['optimizer']['state'].pop(1)),
        ('changed_rate_rejected',lambda x:x['optimizer']['param_groups'][0].__setitem__('lr',rate*2)),
        ('wrong_moment_counter_rejected',lambda x:x['optimizer']['state'][0].__setitem__('step',torch.tensor(31.))),
        ('negative_second_moment_rejected',lambda x:x['optimizer']['state'][0]['exp_avg_sq'].fill_(-1)),
    ):
        bad=copy.deepcopy(bundle);mutate(bad);reject(name,lambda bad=bad:R.validate_bundle(bad,lineage=lineage,rate=rate,origin='synthetic_fixture'))
    reject('continuation_cannot_skip_to34',lambda:stepper.ticket(dict(kind='update',absolute_step=35,relative_step=3)))
    class Ports:
        origin='synthetic_fixture'
        def __init__(self,mode=None):self.mode=mode;self.calls=0;self.applied=0;self.closed=None;self.unknown=False
        def initialize(self):return dict(schema='c010_W32_Adam_restore_receipt_v1',origin=self.origin,scheme=C.W,absolute_step=32,source_binding=p['source_endpoint']['binding'],parameter_sha256=p['source_endpoint']['new_parameter_sha256'],optimizer_sha256='synthetic_fixture',optimizer_state_exact=True,parameters_exact=True,fields_before_restore=0,updates_since_resume=0)
        def snapshot(self,absolute):return dict(schema='c010_W32_extension_snapshot_row_v1',origin=self.origin,scheme=C.W,absolute_step=absolute,relative_step=absolute-32)
        def graphs(self,task,tick,before_vjp):
            self.calls+=1
            for _ in range(8):tick()
            if task['kind']=='update':before_vjp();return {},dict(origin='synthetic_fixture')
            values=copy.deepcopy(p['restored_baseline_monitors'][task['source_index']]['values'])
            if self.mode=='baseline_drift' and task['absolute_step']==32:values['final_loss']+=1
            if task['absolute_step']>32 and self.mode!='operation_stop':values['final_loss']*=.99
            return values,None
        def apply(self,task,payload,commit):
            if self.mode=='unknown_before_commit':self.unknown=True;raise ValueError('Synthetic uncertain update')
            self.applied+=1;commit()
            if self.mode=='failure_after_commit':raise ValueError('Synthetic post-commit failure')
        def close(self,state):
            state.update(optimizer_instances=1,parents_verified_schemes=[C.W],optimizer_step_outcome_unknown=self.unknown);self.closed=copy.deepcopy(state)
    ports=Ports();state=C.drive(p,ports,budget);view=C.classify(p,state)
    require(ports.calls==528 and ports.applied==512 and state['fields']==4224 and len(state['snapshots'])==513 and view['status']=='SYNTHETIC_CONTROLLER_ONLY' and view['quality_eligible'] is False,'Full new metadata routing never earns quality admission')
    results.append(dict(name='full512_counter_fixture_absolute32_to544_not_actual_learning',passed=True))
    stopped=Ports('operation_stop');stop=C.drive(p,stopped,budget);require(not C.classify(p,stop)['operation_passed'] and stop['terminal_kind']=='OPERATION_STOP','Controlled original gate stop retained')
    results.append(dict(name='final_operation_stop_not_quality_pass',passed=True))
    for mode,expected_updates,expected_pending in [('baseline_drift',0,False),('unknown_before_commit',0,True),('failure_after_commit',1,False)]:
        ports=Ports(mode);reject(mode,lambda ports=ports:C.drive(p,ports,budget));failed=ports.closed
        require(failed['updates']==expected_updates and (failed['pending_update'] is not None)==expected_pending and failed['terminal_kind']=='RUNTIME_FAILURE','Durable partial outcome '+mode)
        reject(mode+'_not_admissible',lambda failed=failed:C.classify(p,failed))
    ports=Ports();ports.origin='prospective_learning';reject('real_drive_disabled_before_initialize',lambda:C.drive(p,ports,budget));require(ports.calls==0,'No real fields on disabled path')
    for name,change in [('historical_updates_not_new512',lambda x:x.__setitem__('updates',544)),('snapshot544_not32',lambda x:x['snapshots'][-1].__setitem__('absolute_step',32)),('relative_step_not_absolute',lambda x:x['snapshots'][-1].__setitem__('relative_step',544))]:
        bad=copy.deepcopy(state);change(bad);reject(name,lambda bad=bad:C.classify(p,bad))
    qp=C.read(ROOT/'logs/c010_cache_completion_v4_real_20261025T135818Z/enabled_protocol_v4.json');metrics=C.read(ROOT/'logs/c010_cache_completion_v4_real_20261025T135818Z/actual_run/paired_metrics_v1.json')
    prior={ (x['clip'],x['seed']):x for x in metrics['cases'] if x['scheme']==C.W};c32={(x['clip'],x['seed']):x for x in C.read(qp['cached_C32_metrics_binding']['path'])['cases']};rows=[]
    for identity in p['design']['quality_design']['case_identities']:
        value=prior[(identity['clip'],identity['seed'])]
        rows.append(dict(**identity,schema='c010_W544_quality_row_v1',origin='synthetic_fixture',endpoint_absolute_step=544,updates_since_resume=512,restored_absolute_step=32,protected_values_equal=True,baseline=value['baseline'],candidate=value['candidate']))
    result=Q.evaluate(rows,qp['data']['development'],prior,c32,origin='synthetic_fixture');require(result['quality_eligible'] is False and result['status']=='SYNTHETIC_NO_QUALITY_ADMISSION','Copied W32 metric values test only new544 identity, not a new quality candidate')
    results.append(dict(name='new544_wrapper_reuses_frozen_core_math_fixture_only',passed=True))
    for name,change in [('old32_endpoint_rejected',lambda x:x.__setitem__('endpoint_absolute_step',32)),('old_endpoint_update_alias_rejected',lambda x:x.__setitem__('endpoint_update',32)),('wrong_update_count_rejected',lambda x:x.__setitem__('updates_since_resume',544))]:
        bad=copy.deepcopy(rows[0]);change(bad);reject(name,lambda bad=bad:Q.check_identity(bad,origin='synthetic_fixture'))
    C.sources(p);require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU checks never load parent model/trainer or CUDA')
    report=dict(schema='c010_W32_extension_core_CPU_check_v1',status='RESTORE_CONTROLLER_AND_W544_IDENTITY_CPU_PASS_NOT_OWNED_RUNTIME_OR_TRAINING_ADMISSION',checks=results,check_count=len(results),CPU_seconds=time.monotonic()-start,
        actual_source_checkpoint_read_only=True,actual_source_proof=source_proof,actual_candidate_updates=0,actual_parent_fields=0,actual_AD=0,actual_sampling=0,label_payload_reads=0,
        synthetic_tensor_optimizer_instances=1,synthetic_tensor_optimizer_updates=1,synthetic_saved_snapshots=2,synthetic_full_controller_updates=512,synthetic_full_controller_field_callbacks=4224,
        full_controller_snapshots_are_metadata_only=True,synthetic_metrics_origin='copied existing W32 metric JSON only; no new target reads or physical scoring',
        real_training_process_owner_implemented=False,real_training_ports_implemented=False,full_quality_runner_implemented=False,
        protocol_binding=file_binding(C.DEFAULT),source_bindings=[file_binding(ROOT/x) for x in ('utils/c010_W32_extension_contract_v1.py','utils/c010_W32_Adam_restore_v1.py','utils/c010_W544_quality_identity_v1.py','assets/prepare_c010_W32_extension_runtime_v1.py','assets/verify_c010_W32_extension_core_v1.py')],queued_actions=[])
    bounded_json(out/'CPU_check_v1.json',report);print(dict(status=report['status'],checks=len(results),CPU_seconds=report['CPU_seconds'],actual_updates=0,synthetic_tensor_updates=1))


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args();checks(a.out)
