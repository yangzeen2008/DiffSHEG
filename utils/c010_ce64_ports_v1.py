"""New resumed compute caller; original C graphs, ES, Adam and sampler reused."""
import gc
import json
from pathlib import Path

from utils.c010_e32_real_ports_v1 import RealPorts as E32Ports
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils import c010_ce64_runtime_v1 as R


class RealPorts(E32Ports):
    origin='prospective_ce64_continuation'

    def __init__(self,plan,token,root,check,event,family):
        super().__init__(plan,token,root,check,event)
        self.family=family;self.restoration=None;self.quality_cases=[]

    def begin(self,ledger):
        import psutil
        p=self.p;require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Startup host RAM')
        require(psutil.disk_usage(str(self.root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Startup output floor')
        import torch
        self.torch=torch
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Startup GPU floor')
        from utils.c010_es_bound_inputs import load_original_parents,BoundInputs,checked_bytes
        from utils.c010_original_source_adapter import load_joined_training
        original=json.loads(checked_bytes(p['original_candidate_binding'],cap=1<<20,check_budget=self.check))
        require(original['training_source_metadata']==p['data']['train'],'Original four training inputs')
        self.sources,join=load_joined_training(original,check_budget=self.check)
        bounded_json(self.root/'runtime_original_join_v1.json',join)
        self.e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=self.check)
        opt=p['optimizer'];self.optimizer=torch.optim.Adam(self.e.residual.parameters(),lr=opt['learning_rate'],betas=tuple(opt['betas']),eps=opt['eps'],weight_decay=opt['weight_decay'],foreach=opt['foreach'])
        self.restoration=R.restore_into(self.e.residual,self.optimizer,p,self.family,self.check)
        bounded_json(self.root/'restoration_v1.json',self.restoration)
        self.inputs=BoundInputs(p,check_budget=self.check,read_receipt=lambda x:None);self.ledger=ledger
        self.hooks=[m.register_forward_pre_hook(lambda m,a:ledger.field()) for m in (self.e.reference,self.e.candidate)]

    def original_graphs(self,t):
        from utils.c010_c32_real_ports import RealPorts as C32
        values,gradient=C32.graphs(self,t,self.ledger.before_AD)
        if t['kind']=='original_update':
            self.ledger.after_AD()
            path=self.root/('gradient_step_'+str(t['step'])+'.pt')
            with path.open('xb') as f:self.torch.save(dict(step=t['step'],gradients=[g.detach().cpu().clone() for g in gradient['gradients']]),f)
            self.traces.append(dict(step=t['step'],binding=file_binding(path),preclip_gradient_L2=gradient['gradient_L2']))
        return values,gradient

    def quality_capture(self,t,snapshot):
        from utils.c010_arm_dual_executor import make_noise_schedule
        from utils.c010_arm_zero_update_pipeline import capture_zero_update_case
        case=t['case'];identity=case['identity'];before_reads=self.inputs.payload_reads
        features,actual=self.inputs.conditions(dict(self.p['data']['development'][t['source_index']],noise_seed=identity['seed']),device=self.e.device)
        require(identity==actual,'Fixed original16 source/seed order')
        folder=self.root/'captures'/str(case['index'])
        raw=capture_zero_update_case(self.e,features,make_noise_schedule(1,identity['seed'],device=self.e.device),identity=identity,origin='prospective_capture',
            output_dir=folder,deadline_monotonic=self.token['worker_deadline'],cancelled=lambda:(Path(self.token['output_dir'])/'STOP').exists())
        require(self.inputs.payload_reads==before_reads and raw['residual_sha256']==snapshot['head_sha256'],'No development labels during generation, exact64 head')
        row=dict(family=self.family,index=case['index'],identity=identity,endpoint_update=64,head_sha256=snapshot['head_sha256'],
            actual_fields=1600,AD=0,updates=0,development_label_reads=0,arrays_binding=file_binding(folder/'capture_arrays_v1.npz'),
            component_manifest_binding=file_binding(folder/'capture_manifest_v1.json'))
        self.quality_cases.append(row);bounded_json(folder/'CE64_lineage_v1.json',row)

    def close(self,state):
        for h in self.hooks:h.remove()
        self.hooks.clear()
        if self.optimizer is not None:self.optimizer.zero_grad(set_to_none=True)
        state.update(family=self.family,restoration=self.restoration,gradient_traces=list(self.traces),quality_cases=list(self.quality_cases),
            ES_training_label_reads=0 if self.inputs is None else self.inputs.payload_reads)
        self.e=self.optimizer=self.sources=self.inputs=None;gc.collect()
        if self.torch is not None and self.torch.cuda.is_initialized():self.torch.cuda.empty_cache()
        bounded_json(self.root/'branch_result_v1.json',state)


def generate(plan,token,root,check):
    root=Path(root);branches={};ports=None;family=None;failure=None;current=None
    with (root/'progress_v1.jsonl').open('x',encoding='utf8',buffering=1) as stream:
        def event(row):stream.write(json.dumps(row,allow_nan=False)+'\n')
        ledger=R.Ledger(plan,check,event)
        try:
            for t in plan['tasks']:
                ledger.begin(t);kind=t['kind'];family=t['family']
                if kind=='restore':
                    folder=root/family;folder.mkdir(exist_ok=False);current=dict(family=family,snapshots=[],monitors=[],update_readouts=[],failure=None)
                    ports=RealPorts(plan,token,folder,check,event,family);ports.begin(ledger)
                    snapshot=ports.snapshot(32);require(snapshot['head_sha256']==plan['start_snapshots'][family]['head_sha256'] and not snapshot['Adam_empty'],'Own exact restored32 snapshot')
                    current['snapshots'].append(snapshot)
                elif kind=='snapshot':
                    require(ledger.absolute[family]==t['step'],'Save only after returned absolute optimizer step')
                    current['snapshots'].append(ports.snapshot(t['step']))
                elif kind in ('original_update','endpoint_update','original_monitor','endpoint_monitor'):
                    if kind.startswith('original_'):values,gradient=ports.original_graphs(t)
                    else:values,gradient=ports.pair(t,ledger)
                    require(all(type(v) in (int,float) and __import__('math').isfinite(v) for v in values.values()),'Finite original readout')
                    if kind.endswith('_update'):
                        ledger.before_update();norm=ports.update(gradient,ledger.updated)
                        current['update_readouts'].append(dict(step=t['step'],source_index=t['source_index'],values=values,gradient_L2=norm))
                    else:current['monitors'].append(dict(kind=kind,step=t['step'],source_index=t['source_index'],values=values))
                elif kind=='quality_capture':ports.quality_capture(t,current['snapshots'][-1])
                elif kind=='close':
                    require(ports.parents_unchanged() and ledger.absolute[family]==64 and len(current['snapshots'])==33 and len(ports.traces)==32 and len(ports.quality_cases)==16,'Full own lineage and fixed16')
                    current['status']='OWN32_TO64_COMPLETE_NOT_QUALITY';ports.close(current);branches[family]=current;ports=None;current=None
                else:raise ValueError('Unknown continuation task')
                ledger.finish()
            require(ledger.fields==243520 and ledger.AD_completed==ledger.updates==64 and ledger.absolute==dict(C=64,E=64) and set(branches)=={'C','E'},'Complete paired total')
        except BaseException as exc:
            failure=dict(type=type(exc).__name__,message=str(exc))
            if current is not None:current['failure']=failure
            raise
        finally:
            if ports is not None:
                try:ports.close(current)
                except BaseException as exc:failure=failure or dict(type=type(exc).__name__,message=str(exc))
            import torch
            bounded_json(root/'generation_result_v1.json',dict(schema='c010_CE64_worker_v1',status='PAIRED64_AND_ALL32_CAPTURES_COMPLETE' if failure is None else 'CE64_STOP',
                failure=failure,protocol_sha256=R.digest(plan),attempt_nonce=token['nonce'],branches=branches,**ledger.accounting(),
                development_label_reads=0,quality_evaluated=False,queued_actions=[],
                peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
                peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0))
