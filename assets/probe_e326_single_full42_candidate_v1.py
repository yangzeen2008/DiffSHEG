"""One fixed E325 full42 candidate using actual native temporary inference only."""
from pathlib import Path
import gc,importlib,importlib.abc,importlib.util,json,os,sys,time,types,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
snapshot,verify,require=common.snapshot,common.verify,common.require
BASE,UUID,GPU_NAME,ENCODER=common.BASE,common.UUID,common.GPU_NAME,common.ENCODER
SOURCE='assets/probe_e326_single_full42_candidate_v1.py'
NS='logs/e326_single_full42_candidate_20261018';OUT=ROOT/NS
PREV='logs/e293_activity_projection_audit_20261014'


def export_bytes():
    return sum(x.stat().st_size for x in OUT.iterdir() if x.is_file() and
               not x.name.endswith('_gradients.bin')) if OUT.exists() else 0
def map_bytes():return sum(x.stat().st_size for x in OUT.glob('*_gradients.bin')) if OUT.exists() else 0
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<4<<20 and export_bytes()+len(raw)+(1<<20)<=32<<20,'Metadata/export cap')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return snapshot(NS+'/'+name)['binding']
def load(name):return json.loads((OUT/name).read_bytes())
def helpers():
    unused,jobs,closer,support=common.helpers()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    return qpc,jobs,closer,support


def resource_preflight():
    import ctypes,shutil,subprocess
    inventory=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free',
        '--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    gpu=[x.strip() for x in inventory.stdout.decode().strip().split(',')]
    require(inventory.returncode==0 and gpu[:2]==[UUID,GPU_NAME] and int(gpu[2])>=8192,'Fresh bound GPU8GiB')
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=Memory();m.length=ctypes.sizeof(m)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) and m.available>=16<<30,
            'Fresh free host16GiB')
    require(shutil.disk_usage(ROOT).free>=8<<30,'Fresh free disk8GiB')
    return dict(gpu_inventory=inventory.stdout.decode(),free_host_bytes=m.available,
                free_disk_bytes=shutil.disk_usage(ROOT).free)


def prepare():
    common.framework_free();require(not OUT.exists(),'Fresh single E325 candidate only')
    previous=json.loads((ROOT/'logs/e302_six_full_finite_20261014/protocol_v1.json').read_bytes())
    proposal=json.loads((ROOT/'logs/e325_full42_bounded_correction_20261018/author_review_v1.json').read_bytes())
    cpu=json.loads((ROOT/'logs/e325_full42_bounded_correction_20261018/independent_certificate_review_v1.json').read_bytes())
    final=json.loads((ROOT/'logs/e325_full42_bounded_correction_20261018/final_delivery_verification_v1.json').read_bytes())
    require(proposal['status']=='PASS_ONE_FULL42_BOUNDED_CPU_CANDIDATE_ONLY' and cpu['status']=='PASS_SAVED_CANDIDATE_AND_INDEPENDENT_KKT_CPU_REVIEW' and final['status']=='PASS_ONE_BOUNDED_CPU_CANDIDATE_NO_PAPER_EDITS','Earned complete candidate and independent review')
    require(proposal['full_coordinates']==156042224 and proposal['saved_CFM_backward_product']<0 and proposal['saved_joint_backward_product']<0,'Original complete displacement and backward checks')
    materials=[row for row in previous['materials'] if row['role'] in ('checkpoint','config','bank','raw_B1')]
    binding=proposal['candidate_binding'];row=snapshot(binding['path']);require(row['binding']==binding,'Exact E325 full displacement');materials.append(dict(role='full_group_delta',**row))
    extras=[('native_intervals','logs/e303_activity_restoration_20261014/native_interval_bank_v1.json'),('candidate_review','logs/e325_full42_bounded_correction_20261018/author_review_v1.json'),('candidate_summary','logs/e325_full42_bounded_correction_20261018/execution_summary_20261018_v1.json'),('quality_reference','logs/e296_finite_points_20261014/metrics_native_v1.json'),('reference_receipt','logs/e296_finite_points_20261014/delivery_receipt_v1.json'),('reference_raw','logs/e296_finite_points_20261014/finite_point_outputs_v1.npz'),('baseline_parity','logs/e306_restored_finite_20261015/progress_1.json')]
    for role,path in extras:materials.append(dict(role=role,**snapshot(path)))
    archive=json.loads((ROOT/extras[4][1]).read_bytes())
    for role in ('quality_reference','reference_raw'):
        row=next(x for x in materials if x['role']==role);require(row['binding'] in archive['bindings'],'Original strict reference receipt')
    sources=[row for row in previous['sources'] if row['binding']['path']!='assets/probe_e302_six_full_finite_v1.py']
    for path in (SOURCE,'assets/audit_e326_single_full42_candidate_v1.py','logs/run_e326_single_candidate_20261018_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/audit_e277_original_double_cfm_preflight_r3.py','assets/probe_e277_original_double_cfm_preflight_v1.py'):sources.append(snapshot(path))
    protected=list(previous['protected'])
    saved=json.loads((ROOT/'logs/e325_full42_bounded_correction_20261018/CPU_plan_v1.json').read_bytes())
    known={x['binding']['path'] for x in protected}
    protected += [x for x in saved['protected'] if x['binding']['path'] not in known]
    for row in sources+materials+protected:verify(dict(binding=row['binding'],identity=row['identity']))
    preflight=resource_preflight();OUT.mkdir()
    protocol=dict(previous,status='PREPARED_ONE_E325_FULL42_CANDIDATE_NO_NEW_SOLVE',sources=sources,materials=materials,protected=protected,
        point_order=['restored_proposed_point'],new_projection_rule='Exactly the single complete E325 minimum-norm original42-interval candidate; no new solve, scale search, VJP or training',
        physical_preflight=preflight,restoration_iterations=1,owner_seconds=600,worker_seconds=450,watchdog_seconds=470,whole_case_seconds=600,CPU_review_seconds=120,authorization_required_before_run=True,field_cap=800,expected_actual_field_calls=800,baseline_reused_from_archive=True,new_baseline_inference=False,independent_173_quality_required=True)
    pb=save('protocol_v1.json',protocol)
    cp=save('CPU_review_plan_v1.json',dict(source_binding=snapshot('assets/audit_e326_single_full42_candidate_v1.py')['binding'],CPU_seconds=120,uses_original_pipeline_deadline=True,all42_original_amplitude_errors=True,original_profile_metric_count=173,scientific_tolerance=0,training_authorized=False))
    save('user_authorization_v1.json',dict(scope='ONE_E325_FIXED_POINT_REUSE_B1_TOTAL_600_SECONDS',human_reply='好按方案进行',direct_human_reply_confirmed=True,protocol_binding=pb,CPU_plan_binding=cp,orchestrator_binding=snapshot('logs/run_e326_single_candidate_20261018_v1.py')['binding'],new_candidates=0,new_VJPs=0,new_updates=0))
    print(json.dumps(dict(status=protocol['status'],binding=pb)),flush=True)


def check(protocol):
    for s in protocol['sources']:verify(s)
    require(protocol['field_cap']==protocol['expected_actual_field_calls']==800 and protocol['parameter_VJPs']==protocol['optimizer_updates']==0 and protocol['owner_seconds']==600 and protocol['worker_seconds']==450 and protocol['perturbation_scale']==1.0 and protocol['point_order']==['restored_proposed_point'],'Frozen single E325 candidate inference scope')


def run():
    import subprocess
    common.framework_free();protocol=load('protocol_v1.json');check(protocol)
    require(not (OUT/'run_consumed_v1.json').exists(),'Single run; no automatic retry')
    resource_preflight()
    qpc,jobs,closer,support=helpers();clock=qpc.clock_module().NativeQPC()
    first=clock.sample();birth,birth_seconds=common.native_birth()
    authorization=load('user_authorization_v1.json');require(authorization['scope']=='ONE_E325_FIXED_POINT_REUSE_B1_TOTAL_600_SECONDS' and authorization['protocol_binding']==snapshot(NS+'/protocol_v1.json')['binding'] and authorization['direct_human_reply_confirmed'] is True,'Direct human continuation of single frozen E325 candidate')
    descriptor=qpc.clock_module().make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=birth_seconds,wall_seconds=600)
    save('pipeline_deadline_v1.json',dict(descriptor=descriptor,total_case_seconds=600,actual_field_calls=800,parameter_VJPs=0,optimizer_updates=0,authorization_binding=snapshot(NS+'/user_authorization_v1.json')['binding']))
    save('run_consumed_v1.json',dict(pid=os.getpid(),native_birth_100ns=birth,
        descriptor=descriptor,attempt=1,automatic_retries=0,optimizer_updates_authorized=0,
        scope='User continuation: the already specified one-case bounded zero-update diagnostic'))
    started=time.monotonic();last=first['tick'];job=None;active=None;construction=None
    peak=0;errors=[];result=None;cleanup=None
    def budget():
        nonlocal last,peak
        now=clock.sample();tick=qpc.require_domain(descriptor,now)
        require(last<=tick<descriptor['owner_deadline_tick'],'Owner deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        if job is not None:
            members=job.members();require(len(members)<=3,'Owned process count')
            rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            require(rss<=protocol['host_rss_bytes'],'Owned host RSS')
        require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'] and
                map_bytes()<=protocol['map_export_bytes'],'Output/map caps')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as e:construction=e;raise
        budget();start=clock.sample()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',
            CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline')
        command=[BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker']
        with (OUT/'stdout.txt').open('xb') as stdout,(OUT/'stderr.txt').open('xb') as stderr:
            active=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
            save('request_v1.json',dict(worker_pid=active.pid,parent_pid=os.getpid(),
                descriptor=descriptor,case_start_sample=start,
                case_deadline_tick=min(descriptor['owner_deadline_tick'],start['tick']+protocol['worker_seconds']*start['frequency_hz']),
                command=command,protocol_binding=snapshot(NS+'/protocol_v1.json')['binding']))
            job.attach_and_resume(active)
            while active.poll() is None:
                budget();now=clock.sample()
                require(now['tick']<start['tick']+protocol['watchdog_seconds']*now['frequency_hz'],'Worker watchdog')
                time.sleep(.1)
            require(active.returncode==0,'Actual worker completion')
            signal=support.wait_original_process_signal(active,time.monotonic()+2)
            closed=closer.close_original_popen_handle(active);active=None
            require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original handle close')
            result=load('worker_result_v1.json')
            require(result['status']=='COMPLETE_ONE_ALL42_RESTORED_FINITE_POINT_INFERENCE_NO_COMMIT' and
                    result['optimizer_updates']==0,'Actual finite completion')
            result.update(parent_popen_close=closed,parent_process_signal_wait=signal)
        budget()
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
        if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,
            lambda stage,e:errors.append(dict(stage=stage,type=type(e).__name__,message=str(e))))
    if cleanup is None or not cleanup['job_empty'] or not (cleanup['job_close'] or {}).get('closed') or cleanup['failure_facts']:
        errors.append(dict(type='CleanupIncomplete',message='Job empty/closed required'))
    for s in protocol['sources']+protocol['protected']:
        try:verify(s)
        except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)))
    status='COMPLETE_ONE_ALL42_RESTORED_FINITE_POINT_INFERENCE_NO_COMMIT' if not errors else 'FAIL_SIX_FULL_GROUP_FINITE_POINT_INFERENCE_NO_COMMIT'
    report=dict(status=status,result=result,errors=errors,owned_cleanup=cleanup,
        owner_descriptor=descriptor,outer_elapsed_seconds=time.monotonic()-started,
        peak_tree_RSS_bytes=peak,optimizer_updates=0,quality='NOT_EVALUATED',training_authorized=False)
    print(json.dumps(dict(status=status,binding=save('actual_outcome_v1.json',report),errors=errors)))
    return 0 if not errors else 1


def worker():
    protocol=load('protocol_v1.json');check(protocol);request=load('request_v1.json')
    require(os.getpid()==request['worker_pid'] and os.getppid()==request['parent_pid'] and
            sys.argv==request['command'][6:],'Original direct worker identity/args')
    require(snapshot(NS+'/protocol_v1.json')['binding']==request['protocol_binding'],'Bound worker protocol')
    qpc,unused,unused,unused=helpers();clock=qpc.clock_module().NativeQPC();last=request['case_start_sample']['tick'];torch=None
    def budget():
        nonlocal last
        now=clock.sample();tick=qpc.require_domain(request['descriptor'],now)
        require(last<=tick<request['case_deadline_tick'],'Worker deadline');last=tick
        require(not (OUT/'STOP.json').exists(),'Owned STOP')
        require(export_bytes()+protocol['reserve_bytes']<=protocol['export_bytes'] and
                map_bytes()<=protocol['map_export_bytes'],'Output caps')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=protocol['cuda_allocated_bytes'],'CUDA cap')
    for s in protocol['materials']:verify({k:s[k] for k in ('binding','identity')},budget)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    import torch as real_torch
    torch=real_torch
    require(str(torch.__version__)=='2.1.0+cu121' and torch.cuda.is_available() and
            torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==GPU_NAME,'Actual bound CUDA')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(protocol['cuda_allocated_bytes']/torch.cuda.get_device_properties(0).total_memory)
    import random
    random.seed(144123);np.random.seed(144123);torch.manual_seed(144123);torch.cuda.manual_seed_all(144123)
    rows={s['binding']['path']:s for s in protocol['sources']};leaves={};executed=[]
    for package in ('models','datasets','utils','trainers'):
        require(package not in sys.modules,'Fresh real package')
        m=types.ModuleType(package);m.__package__=package;m.__path__=[]
        m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in rows:
        if path.split('/')[0] in ('models','datasets','utils','trainers') and path.endswith('.py'):
            name=path[:-3].replace('/','.');leaves[name[:-9] if name.endswith('.__init__') else name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];verify(rows[path],budget);m.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'):return None
            require(name in leaves and target is None,'Bound real leaves');item=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/item),loader=Loader(),
                submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from models.transformer import UniDiffuser
    from assets import probe_development_sampling_source_cost_v7 as hasher
    from assets.diagnostic_live_rollout64_v1 import OriginalNoise64Flow,ActualFloat64Field,install_time_linear_bridges
    from assets.run_v5_rollout_stage0 import case_features,cfm_diagnostic_losses
    from assets.experimental_centered_motion_objective_e292_v1 import centered_motion_objective
    from utils.rollout_objectives import _physical,_groups,_rotation_log,CANONICAL_SPINE_NECK_141_JOINTS
    from utils.rollout_stage0 import run_stage0_rollout
    from utils.rollout_stage0_runtime import isolated_model_state,execution_state_hash
    from torch.utils.checkpoint import set_checkpoint_early_stop
    from torch.nn.utils.stateless import _reparametrize_module
    material={s['role']:s['binding']['path'] for s in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['raw_B1'],allow_pickle=False) as z:
        baseline=z['ordinary_B1'].copy();B1={name[10:]:z[name].copy() for name in z.files if name.startswith('buffer_B1_')}
    config=json.loads((ROOT/material['config']).read_bytes())
    source=torch.load(str(ROOT/material['checkpoint']),map_location='cpu',mmap=True,weights_only=True)
    def digest(value):return hasher.nested_tensor_hash(value,torch,check=budget)
    require(source['config']==config and source['ep']==9 and digest(source['encoder'])==ENCODER,'Exact actual E9')
    opt=types.SimpleNamespace(**config);opt.device=torch.device('cuda:0');opt.mode='test';opt.is_train=False
    opt.resume=False;opt.reset_lr=False;opt.mean_pose_path=None;opt.batch_size=1
    opt.gradient_diagnostics_every=0;opt.visualize_unify_x0_step=0
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(144123)
        model=UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
            num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,no_eff=opt.no_eff,pe_type=opt.PE)
    model.load_state_dict(source['encoder'],strict=True);del source;gc.collect()
    model.to(opt.device).eval().double();before=digest(model.state_dict())
    require(before==protocol['derived_encoder_hash'],'Exact Double source state')
    entry=execution_state_hash(model,opt.device);params=dict(model.named_parameters());buffers=dict(model.named_buffers())
    require(len(params)==552 and sum(x.numel() for x in params.values())==156042224 and len(B1)==len(buffers)==8,'Every source parameter/buffer')
    original_objects={n:id(v) for n,v in model.named_parameters()};buffer_objects={n:id(v) for n,v in buffers.items()}
    sampler=OriginalNoise64Flow(opt);sampler.set_axis_angle_stats(bank['aa_mean'],bank['aa_std'],141)
    case=protocol['case'];features=case_features(bank,case,opt,opt.device)
    calls=dict(joint=0,audio=0,expression=0,gesture=0);handles=[];records=[];raw={}
    def observed(label):
        def hook(module,args):
            budget();require(not module.training and not torch.is_grad_enabled(),'Native actual eval inference only')
            calls[label]+=1;require(calls[label]<=protocol['field_cap'],'Finite exact field cap')
        return hook
    for label,module in [('joint',model),('audio',model.encoder_aud),('expression',model.encoder_exp),('gesture',model.encoder_ges)]:
        handles.append(module.register_forward_pre_hook(observed(label)))
    handles+=install_time_linear_bridges(model)
    try:
        for point in protocol['point_order']:
            state={n:torch.from_numpy(v).to(opt.device) for n,v in B1.items()}
            require(digest(state)==protocol['B1_hash'],'Exactly same actual B1 for all points')
            if point=='baseline_B1':
                state.update({n:v.detach() for n,v in params.items()})
            else:
                role='full_group_delta'
                with (ROOT/material[role]).open('rb') as f:
                    for n,v in params.items():
                        budget();a=np.fromfile(f,dtype=np.float64,count=v.numel()).reshape(tuple(v.shape))
                        require(a.size==v.numel() and np.isfinite(a).all(),'Full finite fixed parameter displacement')
                        state[n]=v.detach()+torch.from_numpy(a).to(v.device)
                    require(f.read(1)==b'','All156M displacement coordinates used')
            budget();torch.cuda.synchronize();start=clock.sample();prior=dict(calls)
            with _reparametrize_module(model,state,tie_weights=True,strict=True):
                point_hash=digest(model.state_dict())
                with isolated_model_state(model,seed=protocol['seed'],training=False,device=opt.device):
                    with torch.no_grad():
                        result=run_stage0_rollout(sampler,ActualFloat64Field(model),features,
                            shape=(1,34,192),branch='cold_start',mode='normal',seed=case['seed'],
                            device=opt.device,before_forward=budget)
                raw[point]=result['committed'].cpu().numpy().copy();del result
                require(digest(model.state_dict())==point_hash,'Temporary point unchanged by inference')
                require(digest(dict(model.named_buffers()))==protocol['B1_hash'],'B1 buffers unchanged in temporary point')
            torch.cuda.synchronize();end=clock.sample();counts={k:calls[k]-prior[k] for k in calls}
            require(all(x==800 for x in counts.values()),'Every full four-window actual point')
            require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry,'Every point restores source bytes/options/RNG')
            require({n:id(v) for n,v in model.named_parameters()}==original_objects and
                    {n:id(v) for n,v in model.named_buffers()}==buffer_objects,'Original parameter/buffer object restoration')
            if point=='baseline_B1':require(np.array_equal(raw[point],baseline),'Exact full B1 baseline parity')
            row=dict(point=point,seconds=(end['tick']-start['tick'])/end['frequency_hz'],counts=counts,
                temporary_point_state_hash=point_hash,original_source_restored=True)
            records.append(row);save('progress_'+str(len(records))+'.json',row);print(json.dumps(row),flush=True)
            del state;gc.collect();torch.cuda.empty_cache();budget()
    finally:
        for h in handles:h.remove()
    require(all(x==800 for x in calls.values()),'All800 actual fields')
    require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry
            and all(v.grad is None for v in params.values()),'All original source state restored, empty gradients')
    with (OUT/'finite_point_outputs_v1.npz').open('xb') as f:np.savez_compressed(f,**raw)
    result=dict(status='COMPLETE_ONE_ALL42_RESTORED_FINITE_POINT_INFERENCE_NO_COMMIT',pid=os.getpid(),
        native_birth_100ns=common.native_birth()[0],actual_counts=calls,records=records,
        state_hash_before=before,state_hash_after=digest(model.state_dict()),
        execution_hash_before=entry,execution_hash_after=execution_state_hash(model,opt.device),
        raw_binding=snapshot(NS+'/finite_point_outputs_v1.npz',budget)['binding'],
        temporary_parameter_points=True,complete_proposal_displacements_evaluated=True,
        committed_model_updates=0,optimizer_updates=0,optimizer_created=False,optimizer_step_called=False,
        candidate_checkpoints_written=False,full_baseline_B1_parity=False,baseline_reused_from_archive=True,new_baseline_inference=False,
        CUDA_peak_allocated_bytes=torch.cuda.max_memory_allocated(),CUDA_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        quality='NOT_EVALUATED',training_admitted=False,executed_sources=executed,independent_review=False)
    del model;gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize();budget()
    for row in protocol['materials']:verify({k:row[k] for k in ('binding','identity')},budget)
    print(json.dumps(dict(status=result['status'],binding=save('worker_result_v1.json',result))),flush=True)
    return 0


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--run']:sys.exit(run())
    elif args==['--worker']:sys.exit(worker())
    else:print('DESCRIBE_ONLY_SIX_FULL_GROUP_FINITE_POINT_INFERENCE')
