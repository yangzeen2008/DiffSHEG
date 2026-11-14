"""Offline tests for new V Adam, snapshots and fixed controller only.

No neural/real training graphs, E9 parents, bank labels or GPU. Disposable3096
tensor fixtures execute optimizer steps for independent recurrence auditing.
"""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_split_learning_contract_v1 as C
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command


def main():
    start=time.monotonic();p=C.load();C.sources(p);root=C.DEFAULT.parent/'offline_checks_v1';root.mkdir(exist_ok=False)
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    import numpy as np
    import psutil
    import torch
    from utils.c010_split_V_optimizer_v1 import VAdam,load_scheme_components,audit_scheme,SHAPES
    from utils.c010_split_V_optimizer_v1 import finite_response_record
    from utils.c010_split_learning_ports_v1 import audit_worker
    torch.set_num_threads(1)
    tests=[];peak=[0];steps=[0];optimizers=[0]
    def budget():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<180 and peak[0]<1536<<20,'New optimizer/controller CPU budget')
    def passed(name,**values):budget();tests.append(dict(name=name,passed=True,**values))
    def reject(fn):
        try:fn()
        except (ValueError,RuntimeError):return
        raise AssertionError('Expected new-component rejection')
    reject(lambda:C.admit(p,None))
    denied=root/'disabled_CLI_must_not_exist'
    result=subprocess.run(python_command(ROOT/'assets/run_c010_split_learning_v1.py',['--run','--out',str(denied)],venv_root=ROOT/'.venv'),
        cwd=ROOT,capture_output=True,text=True,timeout=30,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    require(result.returncode!=0 and 'Learning disabled before token/output/data/model/optimizer' in result.stderr and not denied.exists(),'Public CLI disabled before output/model')
    passed('disabled_learning_scope_and_actual_CLI_reject_before_attempt_creation')
    baseU,aU,lU=load_scheme_components(C.SCHEMES[0],p['factory_handoff_binding']);baseW,aW,lW=load_scheme_components(C.SCHEMES[1],p['factory_handoff_binding'])
    require(lU['geometry']['kind']=='fixed_identity_roots' and 'binding' not in lU['geometry'] and lW['geometry']['kind']=='fixed_symmetric_SPD_roots','Distinct U and W geometry provenance')
    require(torch.equal(aU.DC_root,torch.eye(65)) and torch.equal(aU.AC_root,torch.eye(64)) and not torch.equal(aW.DC_root,aU.DC_root),'Actual identity vs frozen roots')
    require(all(torch.equal(a,b) and a.data_ptr()!=b.data_ptr() for a,b in zip(baseU.parameters(),baseW.parameters()))
        and all(torch.count_nonzero(q)==0 for a in (aU,aW) for q in a.parameters()),'Same frozen baseline and zero separate new parameters')
    passed('U_identity_factory_is_distinct_from_W_without_updating_real_components')
    del baseU,baseW,aU,aW

    class Fixture:
        def __init__(self):
            self.q=tuple(torch.nn.Parameter(torch.zeros(shape,dtype=torch.float32)) for shape in SHAPES)
            self._session=None;self._mutex=threading.Lock()
        def adapter_parameters(self):return self.q
        def _guard_fixed(self,**kw):pass  # No parent/base exists in this disposable fixture.
    def payload(task):
        values=tuple((.03*torch.sin(torch.arange(shape[0]*shape[1],dtype=torch.float32)*.037+task['step']*.11+i)).reshape(shape) for i,shape in enumerate(SHAPES))
        return dict(graphs=8,field_calls=8,vjp_calls=1,gradients=values)
    class Ports:
        origin='synthetic_fixture'
        def __init__(self,folder,fail_after_first=False):
            self.folder=folder;self.folder.mkdir(exist_ok=False);self.e=None;self.stepper=None;self.lineages={};self.traces=[];self.state=None
            self.stop=False;self.fail_after_first=fail_after_first;self.ticket=None
            self.components={}
        def check(self):budget();require(not self.stop,'Synthetic deadline after actual step return')
        def initialize(self,scheme):
            self.e=Fixture();base,adapter,lineage=load_scheme_components(scheme,p['factory_handoff_binding'])
            # Emulate transport flags only; snapshot origin remains synthetic.
            # The public scorer explicitly rejects this synthetic origin.
            lineage['actual_parent_checkpoint_verified']=True;self.components[scheme]=(base,adapter)
            self.lineages[scheme]=lineage;self.scheme=scheme;(self.folder/scheme).mkdir(exist_ok=False)
            self.stepper=VAdam(self.e,scheme,p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],lineage,origin=self.origin,check=self.check)
        def snapshot(self,step):require(step==self.stepper.step,'Own snapshot step');return self.stepper.save(self.folder/self.scheme)
        def graphs(self,task,tick,before_vjp):
            if task['kind']=='update':self.ticket=self.stepper.ticket(task)
            for _ in range(8):tick()  # Logical field receipts; no neural forwards.
            if task['kind']=='update':before_vjp();gradient=payload(task)
            else:gradient=None
            return dict(final_loss=100.-.02*task['step']-.01*task['source_index']),gradient
        def apply(self,task,gradient,committed):
            def recorded():
                committed()
                if self.fail_after_first:self.stop=True
            result=self.stepper.apply(self.ticket,gradient,recorded);self.ticket=None
            arrays={kind+'_'+str(i):v.numpy().copy() for kind in ('raw','clipped','delta') for i,v in enumerate(result[kind])}
            pairs=[self.hidden(task['source_index'],slot) for slot in range(8)]
            for i,(h,m) in enumerate(pairs):arrays['hidden_'+str(i)]=h;arrays['mask_'+str(i)]=m
            effect=finite_response_record(SimpleNamespace(adapter=self.components[self.scheme][1]),result['delta'],pairs)
            path=self.folder/self.scheme/f'gradient_{result["step"]:03d}.npz'
            with path.open('xb') as f:np.savez_compressed(f,**arrays)
            self.traces.append(dict(scheme=self.scheme,step=result['step'],binding=file_binding(path),**effect))
        def hidden(self,source,slot):
            h=np.sin(np.arange(34*512,dtype=np.float32).reshape(1,34,512)*.0009+source*.1+slot*.02)
            mask=np.zeros((1,34,192),dtype=bool)
            if slot:mask[:,:20]=True
            return h,mask
        def close(self,state):
            self.state=copy.deepcopy(state)
            self.state.update(lineages=self.lineages,traces=self.traces,parents_verified_schemes=list(C.SCHEMES),optimizer_step_outcome_unknown=False)
            if state['failure'] is None:
                from utils.c010_arm_dual_executor import arm_coordinates
                obs={};arms=np.asarray(arm_coordinates())
                for namespace,step in (('shared_zero',0),(C.SCHEMES[0],32),(C.SCHEMES[1],32)):
                    scheme=C.SCHEMES[0] if step==0 else namespace;base,adapter=self.components[scheme]
                    param=[np.zeros(shape) for shape in SHAPES] if step==0 else [v.numpy().astype(np.float64) for v in torch.load(self.folder/scheme/'step_032.pt',map_location='cpu',weights_only=True)['new_parameters'].values()]
                    w=base.layers[0].weight.detach().numpy().astype(np.float64);b=base.layers[0].bias.detach().numpy().astype(np.float64)
                    w2=base.layers[2].weight.detach().numpy().astype(np.float64);b2=base.layers[2].bias.detach().numpy().astype(np.float64)
                    roots=[getattr(adapter,k).numpy().astype(np.float64) for k in ('DC_root','AC_root')]
                    for source in range(4):
                        for slot in range(8):
                            h,mask=self.hidden(source,slot);n=20 if slot else 0;z=h.astype(np.float64)@w.T+b;a=z/(1+np.exp(-z));mean=a[:,n:].mean(1,keepdims=True);free=(np.arange(34)>=n)[None,:,None]
                            fd=np.concatenate((np.broadcast_to(mean,a.shape),np.ones((1,34,1))),-1)*free;fa=(a-mean)*free
                            basevalue=(a@w2.T+b2).astype(np.float32);dc=(fd@(param[0]@roots[0]).T).astype(np.float32);ac=(fa@(param[1]@roots[1]).T).astype(np.float32)
                            pred=np.zeros((1,34,192),np.float32);pred[...,arms]=basevalue+(dc+ac)
                            key=f'{namespace}_s{step}_r{source}_d{slot}'
                            for name,value in dict(hidden=h,mask=mask,xt=np.zeros_like(pred),time=np.zeros((1,),np.float32),prefix=np.zeros_like(pred),pred=pred,base=basevalue,DC=dc,AC=ac).items():obs[key+'_'+name]=value
                path=self.folder/'bridge_observations_v1.npz'
                with path.open('xb') as f:np.savez_compressed(f,**obs)
                self.state['observations_binding']=file_binding(path)
            bounded_json(self.folder/'synthetic_controller_result_v1.json',dict(**self.state,fixture_only=True))
    Adam=torch.optim.Adam;original_step=Adam.step
    def create(*args,**kwargs):optimizers[0]+=1;return Adam(*args,**kwargs)
    def step(self,*args,**kwargs):steps[0]+=1;return original_step(self,*args,**kwargs)
    with patch.object(torch.optim,'Adam',side_effect=create),patch.object(Adam,'step',new=step),patch.object(torch.autograd,'grad',side_effect=AssertionError('No AD in optimizer/controller unit fixtures')):
        ports=Ports(root/'complete_pair')
        state=C.drive(p,ports,budget)
        require(state['fields']==736 and state['updates']==state['VJPs']==64 and len(state['snapshots'])==66
            and state['operation_decision']=='BOTH_OPTIMIZATION_OPERATIONS_PASS_NOT_QUALITY','Complete92-task fixture flow')
        audits=[]
        for scheme in C.SCHEMES:
            rows=[r for r in state['snapshots'] if r['scheme']==scheme];traces=[r for r in ports.traces if r['scheme']==scheme]
            audits.append(audit_scheme(rows,traces,scheme,p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],ports.lineages[scheme],budget))
        require(all(a['independent_Adam_steps']==32 for a in audits),'Independent both32-step recurrence audits')
        passed('complete92_task_fixture_and_independent64_step_66_snapshot_readback',audits=audits,logical_fields_only=736,neural_fields=0,AD_calls=0)
        artifact_readback=audit_worker(p,ports.folder,ports.state,budget)
        require(artifact_readback['status']=='SYNTHETIC_PAIR_ARTIFACT_READER_PASS_ONLY' and artifact_readback['finite_step_receipts']==64
            and artifact_readback['observation_sets']==96,'Entire new CPU reader consumes coherent synthetic artifacts')
        passed('full_reader_checks96_observation_sets_and64_finite_response_receipts',actual_parent_provenance_verified=False)

        scheme=C.SCHEMES[0];rows=copy.deepcopy([r for r in state['snapshots'] if r['scheme']==scheme]);traces=[r for r in ports.traces if r['scheme']==scheme]
        original=rows[5]['binding'];bundle=torch.load(original['path'],map_location='cpu',weights_only=True)
        bundle['optimizer']['state'][0]['exp_avg'].add_(.01)
        bad=root/'deliberately_corrupt_step005.pt'
        with bad.open('xb') as f:torch.save(bundle,f)
        rows[5]['binding']=file_binding(bad)
        reject(lambda:audit_scheme(rows,traces,scheme,p['design']['optimizer']['LR_fixed_for_each_scheme'][scheme],ports.lineages[scheme],budget))
        require(file_binding(original['path'])==original,'Original fixture snapshot preserved')
        passed('moment_corruption_rejected_even_with_recomputed_container_hash')

        fault=Ports(root/'deadline_after_step',fail_after_first=True)
        reject(lambda:C.drive(p,fault,fault.check))
        require(fault.state['updates']==1 and fault.state['update_attempts']==1 and fault.state['VJPs']==1
            and fault.state['pending_update'] is None and fault.stepper.step==1
            and not fault.stepper.step_outcome_unknown and all(q.grad is None for q in fault.e.q),'Actual returned step recorded before deadline failure')
        passed('deadline_after_step_preserves_one_actual_fixture_update_and_clears_grad')

        a,b=Fixture(),Fixture();sa=VAdam(a,C.SCHEMES[0],1e-5,dict(scheme=C.SCHEMES[0]),origin='synthetic_fixture',check=budget)
        sb=VAdam(b,C.SCHEMES[1],1e-5,dict(scheme=C.SCHEMES[1]),origin='synthetic_fixture',check=budget)
        ta=dict(index=0,scheme=C.SCHEMES[0],kind='update',step=1);tb=dict(ta,scheme=C.SCHEMES[1])
        ticketA=sa.ticket(ta);ticketB=sb.ticket(tb)
        reject(lambda:sa.apply(ticketB,payload(ta),lambda:None))
        bad_payload=payload(ta);bad_payload['gradients'][0][0,0]=float('nan')
        reject(lambda:sa.apply(ticketA,bad_payload,lambda:None))
        a._mutex.acquire()
        try:reject(lambda:sa.apply(ticketA,payload(ta),lambda:None))
        finally:a._mutex.release()
        require(sa.step==sb.step==0 and not sa.optimizer.state and not sb.optimizer.state
            and all(q.grad is None and torch.count_nonzero(q)==0 for q in a.q+b.q),'Bad tickets cannot mutate fixture parameters/moments')
        passed('cross_scheme_nonfinite_and_concurrent_action_rejected_before_Adam')

    class IntegerPorts:
        origin='synthetic_fixture'
        def initialize(self,s):self.scheme=s
        def snapshot(self,step):return dict(scheme=self.scheme,step=step,integer_fixture_only=True)
        def graphs(self,t,tick,before):
            for _ in range(8):tick()
            if t['kind']=='update':before()
            weak=t['scheme']==C.SCHEMES[1] and t['step']==32 and t['source_index']==2
            return dict(final_loss=100. if weak else 100.-.02*t['step']),{} if t['kind']=='update' else None
        def apply(self,t,g,committed):committed()
        def close(self,s):self.state=s
    weak=IntegerPorts();s=C.drive(p,weak,budget)
    require(s['operation_decision']=='OPTIMIZATION_INCONCLUSIVE_STOP' and not s['quality_evaluated'] and not s['queued_actions'],'Weak manipulation does not start quality or extend')
    passed('failed_operation_gate_stops_without_quality_or_budget_extension')
    C.sources(p);budget()
    require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules),'No GPU/parent/model/data imports')
    report=dict(status='NEW_SPLIT_OPTIMIZER_SNAPSHOT_CONTROLLER_CPU_PASS',tests=tests,passed=len(tests),
        synthetic_Adam_instances=optimizers[0],synthetic_Adam_step_calls=steps[0],synthetic_neural_forwards=0,synthetic_AD_calls=0,
        real_training_updates=0,real_E9_fields=0,real_label_payload_reads=0,small_saved_C32_head_container_read=True,
        old_Adam_restored=False,old_GPU_or_connector_checks_rerun=False,actual_GPU_learning_runtime_validated=False,
        full_observation_reader_CPU_fixture_pass=True,synthetic_lineage_flags_are_not_actual_parent_provenance=True,
        quality_evaluated=False,execution_enabled=False,training_authorized=False,
        elapsed_seconds=time.monotonic()-start,sampled_peak_RSS_bytes=peak[0],protocol_binding=file_binding(C.DEFAULT),queued_actions=[])
    bounded_json(root/'offline_result_v1.json',report)
    print({k:report[k] for k in ('status','passed','synthetic_Adam_instances','synthetic_Adam_step_calls','real_training_updates','elapsed_seconds')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true',required=True);p.parse_args();main()
