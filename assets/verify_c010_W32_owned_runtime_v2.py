"""New real-port bodies/full reader with CPU synthetic fields; no E9 or AD."""
import argparse
import copy
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W32_owned_contract_v2 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require


def checks(out):
    started=time.monotonic();out=Path(out).resolve();out.mkdir(exist_ok=False);p=C.load();results=[]
    def budget():require(time.monotonic()-started<180,'New CPU fixture test180s cap')
    def reject(name,fn,contains=None):
        budget()
        try:fn()
        except (ValueError,KeyError) as exc:
            if contains is not None:require(contains in str(exc),'Rejected at intended boundary '+name+': '+str(exc))
            results.append(dict(name=name,rejected=True));return
        raise ValueError('Unexpected acceptance: '+name)
    from assets import run_c010_W32_owned_training_v2 as R
    from assets import run_c010_whitened_zero_update_v2 as Owned
    require(C.digest(p)==Owned.digest(p),'Reused owner uses same protocol digest')
    results.append(dict(name='same_digest_for_reused_owned_pair',passed=True))
    with patch.object(R,'owned_pair',side_effect=AssertionError('No child allowed')):reject('disabled_before_resource_probe_or_owned_child',lambda:R.run(p,out/'must_not_exist',None))
    with patch.object(R,'await_release',side_effect=AssertionError('No handshake allowed')):reject('disabled_before_stage_handshake',lambda:R.stage(p,out/'none','none','worker'))
    import numpy as np
    import torch
    from utils.c010_W32_continuation_ports_v2 import RealPorts
    from utils.c010_W32_Adam_restore_v1 import W32Adam,NAMES,SHAPES
    from utils.c010_split_V_optimizer_v1 import load_scheme_components
    from utils import c010_W32_continuation_readback_v2 as Reader
    from utils import c010_whitened_original_objective_v2 as Objective
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    token=dict(start=time.monotonic(),worker_deadline=time.monotonic()+180,nonce='1'*48,protocol_sha256=C.digest(p),launch_scope=None)
    real=RealPorts(p,token,out,budget);reject('real_ports_disabled_before_data_or_parents',real.initialize)
    require(real.e is real.source is real.stepper is None and not real.optimizer_creation_attempted,'Lazy initialization protected')
    source=torch.load(p['source_endpoint']['binding']['path'],map_location='cpu',weights_only=True);group=copy.deepcopy(source['optimizer']['param_groups']);del source
    fixture=copy.deepcopy(p);fixture['source_lineage']=dict(p['source_lineage'],fixture_only=True);fixture['parent']['expected_model_state_sha256_from_archive']='synthetic_parent_only'
    bundle=dict(schema='c010_new_V_Adam_snapshot_v1',origin='synthetic_fixture',scheme=C.W,step=32,lineage=fixture['source_lineage'],new_parameters={},optimizer=dict(state={},param_groups=group))
    for i,(name,shape) in enumerate(zip(NAMES,SHAPES)):
        x=torch.arange(np.prod(shape),dtype=torch.float32).reshape(shape)
        bundle['new_parameters'][name]=.0001*torch.sin(x*.01+i);bundle['optimizer']['state'][i]=dict(step=torch.tensor(32.),exp_avg=.0001*torch.cos(x*.01),exp_avg_sq=torch.full(shape,.001))
    source_path=out/'synthetic_source_W32.pt'
    with source_path.open('xb') as f:torch.save(bundle,f)
    fixture['source_endpoint']=dict(p['source_endpoint'],binding=file_binding(source_path),new_parameter_sha256=_tree_hash(bundle['new_parameters']))
    root=out/'synthetic_full_run';root.mkdir();context=dict(task=None,slot=0,fail=False,synthetic_parent_calls=0)
    arms=list(__import__('utils.c010_arm_dual_executor',fromlist=['arm_coordinates']).arm_coordinates())
    class Field(torch.nn.Module):
        def __init__(self,e):
            super().__init__();self.e=e;self.encoder_ges=torch.nn.Module();self.encoder_ges.out=torch.nn.Identity()
        def forward(self,xt,*,timesteps,y):
            context['synthetic_parent_calls']+=1
            if context['fail'] and context['slot']==2:raise ValueError('Synthetic third-field failure')
            h=self.encoder_ges.out(context['hidden']);base=self.e.base_head.layers(h);dc,ac=self.e.adapter.components(h,y['outpainting_mask'])
            pred=torch.zeros((1,34,192));pred[...,arms]=base+dc+ac;return pred
    class Session:
        def __enter__(self):self.graphs=[];return self
        def __exit__(self,*a):return False
        def build(self,source,window,*,seed):
            slot=context['slot'];n=0 if window==0 else 20;h=torch.zeros((1,34,512));t=torch.arange(34,dtype=torch.float32)
            for k in range(3):h[0,:,k]=torch.sin(t*(.2+.03*k)+source*.1+slot*.07)
            mask=(torch.arange(34)<n)[None,:,None].expand(1,34,192).clone();xt=torch.zeros((1,34,192));tm=torch.tensor([.5]);prefix=torch.zeros_like(xt);context['hidden']=h
            with torch.no_grad():pred=ports.e.candidate(xt,timesteps=tm,y=dict(outpainting_mask=mask,gt=prefix))
            task=context['task'];logs=copy.deepcopy(fixture['restored_baseline_monitors'][source]['values'])
            if task['absolute_step']>32:logs['final_loss']*=.99
            graph=SimpleNamespace(logs=logs,prediction=pred,known_mask=mask);self.graphs.append(graph);context['slot']+=1;return graph
        def gradients(self,graphs):
            require(len(graphs)==8,'Synthetic8 graph route');a=context['task']['absolute_step'];raw=[]
            for i,shape in enumerate(SHAPES):raw.append(torch.sin(torch.arange(np.prod(shape),dtype=torch.float32).reshape(shape)*.01+a*.02+i))
            return dict(gradients=raw,graphs=8,field_calls=8,vjp_calls=1)
    class Source:
        def __init__(self,i):self.i=i
        def original_arguments(self,window,**kw):return self.i,window
    class SyntheticPorts(RealPorts):
        origin='synthetic_fixture'
        def initialize(self):
            base,adapter,_=load_scheme_components(C.W,fixture['factory_handoff_binding'])
            e=SimpleNamespace(origin='synthetic_fixture',base_head=base,adapter=adapter,_engine=SimpleNamespace(device=torch.device('cpu')),_session=None,_mutex=threading.Lock())
            e.adapter_parameters=lambda:(adapter.V_DC,adapter.V_AC);e._guard_fixed=lambda **kw:None;e.candidate=Field(e);e.reference=Field(e)
            self.e=e;self.source=[Source(i) for i in range(4)];self.optimizer_creation_attempted=True
            self.stepper=W32Adam(e,origin='synthetic_fixture',check=budget,fixture_bundle=bundle,fixture_lineage=fixture['source_lineage'],fixture_rate=fixture['design']['learning_rate']);self.optimizer_instances=1
            self.stepper.source_binding=fixture['source_endpoint']['binding'];self.stepper.restoration['source_binding']=fixture['source_endpoint']['binding'];(self.root/C.W).mkdir()
            bounded_json(self.root/'restore_receipt_v1.json',self.stepper.restoration);return self.stepper.restoration
        def graphs(self,task,tick,before_vjp):
            context.update(task=task,slot=0);return super().graphs(task,tick,before_vjp)
        def close(self,state):
            self.kept_component=self.e;self.kept_stepper=self.stepper;self.kept_source=self.source
            return super().close(state)
    token.update(protocol_sha256=C.digest(fixture));ports=SyntheticPorts(fixture,token,root,budget)
    with patch.object(Objective,'original_objective_session',lambda *a,**kw:Session()),patch('assets.measure_c010_e095_fixed_risk_v1.model_hash',lambda *a:'synthetic_parent_only'),patch.object(torch.cuda,'max_memory_allocated',return_value=0),patch.object(torch.cuda,'max_memory_reserved',return_value=0):
        state=C.CORE.drive(fixture,ports,budget)
    require(state['updates']==512 and state['absolute_step']==544 and len(state['snapshots'])==513 and len(state['traces'])==512 and context['synthetic_parent_calls']==4224,'New port bodies cover whole synthetic route')
    require(len(np.load(state['observations_binding']['path'],allow_pickle=False).files)==576,'Exactly32+544 observations64x9 arrays')
    results.append(dict(name='same_port_bodies_synthetic512_tensor_updates_and64_observation_sets',passed=True))
    read_start=time.monotonic();audit=Reader.audit_worker(fixture,root,state,budget,origin='synthetic_fixture');read_seconds=time.monotonic()-read_start
    require(audit['snapshots']==513 and audit['independent_Adam_steps']==512 and audit['observation_sets']==64 and audit['status']=='SYNTHETIC_CONTINUATION_READER_ONLY','Full independent reader never admits fixture quality')
    results.append(dict(name='independent_all513_snapshots512_Adam_steps_and64_endpoints',passed=True,seconds=read_seconds,max_relative_error=audit['maximum_relative_L2_error']))
    reject('synthetic_worker_not_real_CPU_scorer',lambda:R.scorer(fixture,token,root,budget))
    reject('synthetic_results_not_real_terminal_publication',lambda:C.publication(fixture,state,audit))
    bad=copy.deepcopy(state);bad['traces'].pop();reject('missing_gradient_trace_rejected',lambda:Reader.audit_snapshots(fixture,root,bad,budget,origin='synthetic_fixture'))
    bad=copy.deepcopy(state['snapshots'][-1]);bad['absolute_step']=32;reject('final544_cannot_be_relabelled32',lambda:Reader.read_snapshot(fixture,bad,544,'synthetic_fixture',root))
    bad=copy.deepcopy(state['snapshots'][0]);bad['source_endpoint_binding']=dict(path='wrong');reject('source_checkpoint_substitution_rejected',lambda:Reader.read_snapshot(fixture,bad,32,'synthetic_fixture',root))
    # Corrupt only a disposable copy. The complete fixture and original source
    # remain unchanged; test the initial-moment equality specifically.
    corrupt=out/'corrupt_initial_moments';(corrupt/C.W).mkdir(parents=True)
    oldrow=state['snapshots'][0];value=torch.load(oldrow['binding']['path'],map_location='cpu',weights_only=True);value['optimizer']['state'][0]['exp_avg'].add_(.01)
    f=corrupt/C.W/'absolute_000032.pt'
    with f.open('xb') as stream:torch.save(value,stream)
    bad=copy.deepcopy(state);bad['snapshots'][0]['binding']=file_binding(f)
    reject('initial_moment_reset_copy_detected',lambda:Reader.audit_snapshots(fixture,corrupt,bad,budget,origin='synthetic_fixture'),contains='Initial snapshot exactly equals')
    # New observer-hook failure path only. No second optimizer or rerun.
    ports.e=ports.kept_component;ports.stepper=ports.kept_stepper;ports.source=ports.kept_source;context['fail']=True;ticks=[]
    task=next(t for t in fixture['tasks'] if t['kind']=='monitor' and t['absolute_step']==544)
    with patch.object(Objective,'original_objective_session',lambda *a,**kw:Session()):
        reject('mid_observation_failure_removes_hooks',lambda:ports.graphs(task,lambda:ticks.append(1),lambda:None))
    require(len(ticks)==3 and not ports.e.candidate._forward_pre_hooks and not ports.e.reference._forward_pre_hooks and not ports.e.candidate.encoder_ges.out._forward_pre_hooks,'All three hooks removed after partial observation')
    results.append(dict(name='partial_observation_hook_cleanup_no_retry',passed=True,synthetic_extra_field_calls=3))
    require(file_binding(source_path)==fixture['source_endpoint']['binding'],'Synthetic source not overwritten')
    C.sources(p);require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No real parent/trainer/CUDA initialization')
    bounded_json(out/'CPU_check_v2.json',dict(schema='c010_W32_owned_runtime_CPU_check_v2',status='NEW_PORTS_FULL_READER_AND_DISABLED_ROUTING_PASS_NOT_GPU_TRAINING_ADMISSION',checks=results,check_count=len(results),CPU_seconds=time.monotonic()-started,
        protocol_binding=file_binding(C.DEFAULT),fixture_worker_binding=file_binding(root/'worker_result_v1.json'),fixture_reader=audit,
        actual_candidate_updates=0,actual_parent_fields=0,actual_AD=0,actual_sampling=0,label_payload_reads=0,child_processes=0,
        synthetic_tensor_optimizer_instances=1,synthetic_tensor_optimizer_updates=512,synthetic_parent_field_calls=4224,synthetic_extra_failure_probe_field_calls=3,synthetic_AD=0,synthetic_snapshot_count=513,
        original_objective_and_parent_model_stubbed=True,old_owned_process_primitives_reused_not_retested=True,real_GPU_training_not_run=True,quality_runner_implemented=False,
        source_bindings=[file_binding(ROOT/x) for x in ('utils/c010_W32_owned_contract_v2.py','utils/c010_W32_continuation_ports_v2.py','utils/c010_W32_continuation_readback_v2.py','assets/run_c010_W32_owned_training_v2.py','assets/verify_c010_W32_owned_runtime_v2.py')],queued_actions=[]))
    print(dict(status='NEW_OWNED_TRAINING_PORTS_READER_CPU_PASS',checks=len(results),CPU_seconds=time.monotonic()-started,actual_updates=0,synthetic_updates=512))


if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args();checks(a.out)
