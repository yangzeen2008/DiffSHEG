"""Only new C32 controller/admission/artifact tests; no real learning or E9.

Private synthetic ports and manually authored CPU tensor fixtures remain labeled
synthetic. No public fixture flag, enabled protocol or authorization is created.
"""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_c32_runtime_v2 import load,sources,admit,drive,classify,publication_fits
from utils.c010_es_owned_process import bounded_json,file_binding,require


class FakePorts:
    origin='synthetic_fixture'
    def __init__(self,p,mode='normal'):self.p,self.mode=p,mode;self.last=None
    def begin(self,p,tick,observed,active,within):self.tick,self.observed,self.active=tick,observed,active
    def graphs(self,task,before_vjp):
        for i in range(8):
            self.tick()
            if task['kind']=='original_monitor' and task['step'] in (0,32):
                if not (self.mode=='missing_observation' and task['step']==32 and task['source_index']==3 and i==7):self.observed()
        if self.mode=='extra_field':self.tick()
        if task['kind']=='original_update':
            before_vjp()
            if self.mode=='extra_vjp':before_vjp()
        value=100.+task['source_index']-.04*task['step']/32
        return dict({k:value/9 for k in self.p['original_terms']},final_loss=value),None
    def update(self,gradient,updated):
        step=self.active()['step']
        if self.mode=='before_update_failure' and step==3:raise ValueError('Before synthetic optimizer return')
        updated()
        if self.mode=='after_update_failure' and step==3:raise ValueError('After successful synthetic update')
        return 1.
    def snapshot(self,step):
        expected=self.p['prefix_replay']['initial_head_content_sha256'] if step==0 else self.p['prefix_replay']['step8_head_content_sha256']
        return dict(step=step,head_sha256='wrong' if self.mode=='prefix_mismatch' and step==8 else expected)
    def parents_unchanged(self):return self.mode!='parents_changed'
    def close(self,state):self.last=copy.deepcopy(state)


def main():
    p=load();sources(p);out=Path(p['protocol_file']).parent/'new_checks_v2';out.mkdir(exist_ok=False)
    checks=[]
    def passed(name):checks.append(name)
    def fails(fn):
        try:fn()
        except (ValueError,TypeError,KeyError):return
        raise AssertionError('Expected fail-closed condition')
    ports=FakePorts(p);state=drive(p,ports,lambda:None);decision=classify(p,state)
    require((state['fields'],state['updates'],state['VJPs'],len(state['snapshots']))==(384,32,32,33)
            and decision['status']=='SYNTHETIC_TEST_ONLY' and decision['control_optimized'],'New synthetic task coverage')
    passed('synthetic_fixed384_fields_32_steps_33_snapshots_64_observations')
    for mode in ('prefix_mismatch','extra_field','extra_vjp','missing_observation','parents_changed',
                 'before_update_failure','after_update_failure'):
        port=FakePorts(p,mode);fails(lambda:drive(p,port,lambda:None))
        require(port.last['failure'] is not None,'Failure retained')
        if mode=='prefix_mismatch':require(port.last['updates']==8 and port.last['fields']==96,'Stop before step9')
        if mode=='before_update_failure':require(port.last['updates']==2 and port.last['pending_update']==3,'In-flight step retained')
        if mode=='after_update_failure':require(port.last['updates']==3 and port.last['pending_update'] is None,'Successful step retained')
        passed(mode)
    def cancelled():raise ValueError('Synthetic STOP/deadline')
    port=FakePorts(p);fails(lambda:drive(p,port,cancelled));require(port.last['fields']==port.last['updates']==0,'Pre-task stop')
    passed('cancel_or_deadline_before_task')
    bad=copy.deepcopy(state)
    next(x for x in bad['monitors'] if x['step']==32 and x['source_index']==3)['values']['final_loss']=103.
    require(classify(p,bad)['control_optimized'] is False,'All four source drops required');passed('all_four_sources_required')
    bad=copy.deepcopy(state);bad['VJP_attempts']=33;fails(lambda:classify(p,bad));passed('extra_AD_receipt_rejected')
    bad=copy.deepcopy(state);bad['completed_tasks']=bad['completed_tasks'][:-1];fails(lambda:classify(p,bad));passed('missing_task_receipt_rejected')
    missing={'path':str(out/'does_not_exist.json'),'bytes':1,'sha256':'0'*64}
    fails(lambda:admit(p,missing));require(not (out/'does_not_exist.json').exists(),'No authorization access/mutation');passed('disabled_admission_before_authorization')
    spec=importlib.util.spec_from_file_location('c32_entry',ROOT/'assets/run_c010_c32_calibration_v2.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for mode in ('run','worker','watchdog'):
        argv=sys.argv;sys.argv=['c32','--'+mode,'--token',str(out/'missing_token'),'--out',str(out/'must_not_exist')]
        try:fails(module.main)
        finally:sys.argv=argv
        require(not (out/'must_not_exist').exists(),'Disabled public mode created output');passed('disabled_public_'+mode)
    class LatePorts(FakePorts):
        armed=False
        def graphs(self,task,before_vjp):
            result=super().graphs(task,before_vjp)
            if task['index']==p['tasks'][-1]['index']:self.armed=True
            return result
    late=LatePorts(p)
    def late_check():
        if late.armed:raise ValueError('Final graph resource/deadline event')
    fails(lambda:drive(p,late,late_check));require(late.last['failure'] is not None and late.last['fields']==384,'Final graph post-check')
    passed('resource_or_deadline_after_final_graph')
    bad=copy.deepcopy(state);bad.update(origin='prospective_run',peak_GPU_allocated_bytes=p['limits']['GPU_allocated_bytes']+1,peak_GPU_reserved_bytes=0)
    fails(lambda:classify(p,bad));passed('observed_GPU_peak_rejected')
    packet=dict(status='synthetic publication arithmetic')
    size=publication_fits(p,packet,0,0)
    fails(lambda:publication_fits(p,packet,p['limits']['output_bytes']-size+1,0));passed('completion_bytes_reserved_before_publish')
    fails(lambda:publication_fits(p,packet,0,p['limits']['log_bytes']+1));passed('final_log_cap_rejected')
    require('torch' not in sys.modules,'Controller/admission tests did not import Torch')
    bounded_json(out/'controller_readback_v1.json',dict(status='NEW_C32_SYNTHETIC_CONTROLLER_CHECKS_PASS',
        passed=checks,count=len(checks),synthetic_only=True,actual_E9_calls=0,actual_optimizer_instances=0,
        actual_updates=0,actual_AD=0,new_child_processes=0,enabled_protocol_created=False,authorization_created=False))

    # Manually constructed tensors, never an optimizer or a learned model.
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    from utils.c010_c32_real_ports import audit_saved
    root=out/'synthetic_artifacts';root.mkdir();heads={};snapshots=[]
    shapes={'layers.0.weight':(64,512),'layers.0.bias':(64,),'layers.2.weight':(24,64),'layers.2.bias':(24,)}
    for step in range(33):
        head={k:torch.full(shape,.001 if k.startswith('layers.0') else step*1e-5,dtype=torch.float32) for k,shape in shapes.items()}
        group=dict(params=[0,1,2,3],lr=p['optimizer']['learning_rate'],betas=tuple(p['optimizer']['betas']),
            eps=p['optimizer']['eps'],weight_decay=0,foreach=False)
        opt=dict(param_groups=[group],state={} if step==0 else {i:dict(step=torch.tensor(float(step)),
            exp_avg=torch.zeros(shape),exp_avg_sq=torch.zeros(shape)) for i,shape in enumerate(shapes.values())})
        path=root/('head_Adam_step_'+str(step)+'.pt')
        with path.open('xb') as f:torch.save(dict(step=step,head=head,optimizer=opt),f)
        snapshots.append(dict(step=step,head_sha256=_tree_hash(head),binding=file_binding(path)))
        if step in (0,32):heads[step]={k:v.numpy().astype(np.float64) for k,v in head.items()}
    arrays={}
    for step in (0,32):
        for source in range(4):
            for draw in range(8):
                prefix=f's{step}_r{source}_d{draw}';x=np.full((1,34,512),.01*(1+source+draw),dtype=np.float32);h=heads[step]
                a=x.astype(np.float64)@h['layers.0.weight'].T+h['layers.0.bias']
                y=((a*.5*(1+np.tanh(a*.5)))@h['layers.2.weight'].T+h['layers.2.bias']).astype(np.float32)
                arrays[prefix+'_hidden']=x;arrays[prefix+'_residual']=y
    path=root/'training_bridge_observations_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,**arrays)
    fixture=copy.deepcopy(p);fixture['prefix_replay'].update(initial_head_content_sha256=snapshots[0]['head_sha256'],step8_head_content_sha256=snapshots[8]['head_sha256'])
    packet=dict(origin='synthetic_fixture',snapshots=snapshots,observations_binding=file_binding(path))
    audit=audit_saved(fixture,root,packet,lambda:None)
    require(audit['status']=='SYNTHETIC_ARTIFACT_TEST_ONLY' and audit['snapshots']==33 and audit['observation_pairs']==64,'CPU artifact coverage')
    tensor_checks=['all33_manual_head_Adam_and64_hidden_residual_pairs']
    escape=copy.deepcopy(packet);escape['snapshots'][0]['binding']['path']=str(out/'outside.pt')
    fails(lambda:audit_saved(fixture,root,escape,lambda:None));tensor_checks.append('out_of_attempt_snapshot_rejected')
    badroot=out/'bad_moment_artifacts';badroot.mkdir()
    corrupt=copy.deepcopy(packet)
    for row in corrupt['snapshots']:
        source=Path(row['binding']['path']);target=badroot/source.name
        if row['step']==3:
            bundle=torch.load(str(source),map_location='cpu',weights_only=True);bundle['optimizer']['state'][0]['step']=torch.tensor(2.)
            with target.open('xb') as f:torch.save(bundle,f)
        else:shutil.copyfile(source,target)
        row['binding']=file_binding(target)
    target=badroot/'training_bridge_observations_v1.npz';shutil.copyfile(path,target);corrupt['observations_binding']=file_binding(target)
    fails(lambda:audit_saved(fixture,badroot,corrupt,lambda:None));tensor_checks.append('wrong_saved_Adam_step_rejected')
    require(not torch.cuda.is_initialized(),'CPU tensor fixture only')
    bounded_json(out/'artifact_readback_v1.json',dict(status='NEW_C32_CPU_SYNTHETIC_ARTIFACT_CHECKS_PASS',
        checks=tensor_checks,count=len(tensor_checks),positive_audit=audit,synthetic_only=True,
        actual_E9_calls=0,actual_optimizer_instances=0,actual_updates=0,actual_AD=0,CUDA_initialized=False))
    print(json.dumps(dict(controller_checks=len(checks),artifact_checks=len(tensor_checks),actual_model_calls=0,
        actual_optimizer_updates=0,real_runtime_not_executed=True)))


if __name__=='__main__':main()
