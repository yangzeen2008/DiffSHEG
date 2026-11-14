"""One future owned CPU proof search; no parameter-coordinate solve or GPU."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e577_saved_output_mechanism_audit_20261020';OUT=ROOT/NS
PREP='logs/e577_saved_output_audit_preflight_20261020'
SOURCE='assets/execute_e577_saved_output_audit_v1.py'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']


def check(b):c.require(bind(b['path'])==b,'Frozen CPU proof input '+b['path'])


def save(folder,name,value):
    with (folder/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind((folder/name).relative_to(ROOT).as_posix())


def deadline(token,stop):
    now=time.monotonic_ns()
    c.require(token['owner_deadline_ns']-token['owner_start_ns']==120*10**9,'Original120-second CPU owner')
    c.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'CPU_PROOF_OWNER_DEADLINE')
    c.require(not stop.exists(),'CPU_PROOF_STOP')


def owned(folder,prefix,args,token,env,guard=False):
    qpc,unused,closer,support=c.helpers();jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();triggered=False
    def budget():
        nonlocal peak,triggered
        c.require(time.monotonic()-began<(5 if guard else 100),'CPU owner phase watchdog')
        if not guard:deadline(token,folder/'STOP.json')
        if job is not None:
            members=job.members();peak=max(peak,sum(r['rss_bytes'] for r in members.values()))
            c.require(len(members)<=1 and peak<(256<<20 if guard else 2<<30),'One CPU child and RSS cap')
        if guard and prefix=='STOP' and not triggered and (folder/'STOP_guard_ready_v1.json').exists():
            save(folder,'STOP_guard_STOP.json',dict(reason='Actual production CPU STOP preflight'));triggered=True
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (folder/(prefix+'_stdout.txt')).open('xb') as stdout,(folder/(prefix+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE)]+args,cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E577_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.01 if guard else .1)
        c.require(proc.returncode==0,'Actual original CPU worker returned0')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    result=dict(errors=errors,owned_cleanup=cleanup,resources_closed=bool(cleanup and closed(cleanup)),
        peak_RSS_bytes=peak,phase_seconds=time.monotonic()-began)
    save(folder,prefix+'_owned_outcome_v1.json',result);return result


def guard_worker(mode):
    c.framework_free();folder=ROOT/PREP;token=read(PREP+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E577_NONCE')==token['nonce'],'Original CPU guard identity')
    check(token['executor_binding']);stop=folder/(mode+'_guard_STOP.json');deadline(token,stop)
    save(folder,mode+'_guard_ready_v1.json',dict(original_descriptor=token,framework_imported=False))
    try:
        while True:deadline(token,stop);time.sleep(.005)
    except RuntimeError as exc:
        expected='CPU_PROOF_STOP' if mode=='STOP' else 'CPU_PROOF_OWNER_DEADLINE'
        c.require(str(exc)==expected,'Exact production guard condition')
        save(folder,mode+'_guard_result_v1.json',dict(status='PASS_ACTUAL_CPU_PRODUCTION_GUARD',condition=str(exc),solver_calls=0,new_GPU_calls=0))


def test_guard(mode,environment):
    start=time.monotonic_ns()-(119*10**9 if mode=='DEADLINE' else 0)
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9,executor_binding=bind(SOURCE))
    save(ROOT/PREP,mode+'_guard_token_v1.json',token)
    out=owned(ROOT/PREP,mode,['--guard-worker',mode],token,environment,True)
    c.require(not out['errors'] and out['resources_closed'],'Actual CPU production STOP/deadline resources closed')


"""Executor body, evaluated only after the original owned-lifecycle definitions."""


def worker():
    c.framework_free();token=read(NS+'/run_consumed_v1.json');check(token['plan_binding']);plan=read(token['plan_binding']['path'])
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E577_NONCE')==token['nonce']
        and sys.flags.isolated==sys.flags.no_site==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Original isolated CPU archive worker')
    allowed={str((ROOT/b['path']).resolve()).casefold() for b in plan['archive_bindings']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No archive worker children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));suffix=path.suffix.lower()
            c.require(suffix not in ('.bin','.tar','.pt','.pth','.npy'),'No checkpoint/map or loose arrays')
            if suffix=='.npz':c.require(str(path.resolve()).casefold() in allowed,'Only four fixed archived inputs')
    sys.addaudithook(audit)
    for b in plan['input_bindings']+plan['archive_bindings']:check(b)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import math,numpy as np,torch,psutil
    began=time.monotonic();process=psutil.Process();peak=0
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline(token,OUT/'STOP.json')
        c.require(time.monotonic()-began<90 and peak<2<<30 and not torch.cuda.is_initialized()
            and not any(n.split('.')[0] in ('models','trainers','scipy') for n in sys.modules),'CPU90s/2GiB/no network model/CUDA/solver')
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(plan['physical_protocol_binding']['path']),budget)
    from utils.rollout_objectives import _physical,_temporal,_groups,rollout_support,CANONICAL_SPINE_NECK_141_JOINTS
    from assets.cross_clip_contract_e523_v1 import profile_output,review_output
    def load(b):
        check(b)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    score=load(plan['archive_bindings'][3]);c.require(set(score)=={'aa_mean','aa_std','face_mean','face_std','gt_normalized'},'Original scoring-only keys')
    c.require(score['gt_normalized'].shape==(1,64,192) and all(np.isfinite(x).all() for x in score.values()),'Original scoring64/first60 and finite physical statistics')
    stats=dict(mean_axis_angle=score['aa_mean'],std_axis_angle=score['aa_std'],face_mean=score['face_mean'],face_std=score['face_std'])
    truth=torch.from_numpy(score['gt_normalized'][:,:60].astype(np.float64))
    Rt,Ft=_physical(truth,**stats);tg,tf=_temporal(Rt,Ft,1/15)
    gg,fg=_groups(CANONICAL_SPINE_NECK_141_JOINTS)
    contract=read(plan['reference_contract_binding']['path']);old_detail=read(plan['E521_details_binding']['path'])
    expected=dict(contract['strict_paired_reference_profiles']);expected['fixed_E521']=old_detail['native_profile']
    repro=[];decomposition=[];amplitudes=[];profiles=[];numeric=plan['numeric_verification']
    def near(x,y):return abs(x-y)<=numeric['absolute']+numeric['relative']*max(abs(x),abs(y))
    for b,method in zip(plan['archive_bindings'][:3],plan['methods']):
        budget();raw=load(b);keys={'fixed_candidate_committed'}|{'fixed_candidate_'+kind+'_'+str(i) for kind in ('window','prefix','mask') for i in range(4)}
        c.require(set(raw)==keys,'All13 unchanged original output arrays')
        for i in range(4):
            w=raw['fixed_candidate_window_'+str(i)];prefix=raw['fixed_candidate_prefix_'+str(i)];mask=raw['fixed_candidate_mask_'+str(i)]
            c.require(w.shape==prefix.shape==mask.shape==(1,34,192) and w.dtype==np.float64 and prefix.dtype==(np.float32 if i==0 else np.float64)
                and mask.dtype==np.bool_ and np.isfinite(w).all() and np.isfinite(prefix).all(),'Original serialized types, not converted')
            wanted=np.zeros_like(mask);wanted[:,:20]=i>0
            c.require(np.array_equal(mask,wanted) and np.array_equal(w[mask],prefix[mask]),'Exact original known-value masks')
            if i:c.require(prefix[:,:20].tobytes()==raw['fixed_candidate_window_'+str(i-1)][:,10:30].tobytes() and not prefix[:,20:].any(),'Actual generated history, not GT')
            else:c.require(not prefix.any(),'Empty cold prefix')
        y=raw['fixed_candidate_committed'];joined=np.concatenate([raw['fixed_candidate_window_0'][:,:30]]+[raw['fixed_candidate_window_'+str(i)][:,20:30] for i in (1,2,3)],axis=1)
        c.require(y.shape==(1,60,192) and y.dtype==np.float64 and y.tobytes()==joined.tobytes(),'Original unique60 committed frame bytes')
        metrics,native=profile_output(np,torch,y,score,budget,c.require)
        c.require(native==expected[method],'All173 original native values reproduced exactly, no tolerance')
        result=review_output(np,torch,y,score,contract,budget,c.require)
        if method=='fixed_E521':c.require(result==old_detail,'Every original E521 physical/floor/OR decision and primitive exactly reproduced')
        profiles.append(dict(method=method,archive_binding=b,all173_native_profile=native,full_original_gate_review=result))
        repro.append(dict(method=method,all173_exactly_reproduced=True,passed_native173=result['passed_native173'],
            passed_canonical42=result['passed_canonical42'],passed_floor1440=result['passed_floor1440'],
            failed_physical_sides=len(result['physical']['failed_physical_sides']),OR_passed=sum(g['passed'] for g in result['physical']['OR_groups']),
            all_original_guards_passed=result['all_guards_passed']))
        for label,pred,gt in [('block',metrics['amplitude']['prediction'],metrics['amplitude']['target']),
                              ('full',[metrics['full_unit_amplitude']['prediction']],[metrics['full_unit_amplitude']['target']])]:
            for x,z in zip(pred,gt):
                for kind in ('gesture_pairwise_rms_radians','face_temporal_std_coefficients'):
                    for group,value in x[kind].items():
                        key='amplitude_absolute_error/{}/{}:{}/{}/{}'.format(label,x['start'],x['stop'],kind,group)
                        amplitudes.append(dict(method=method,metric=key,prediction_amplitude=value,target_amplitude=z[kind][group],
                            original_absolute_error=native[key],relation='UNDER' if value<z[kind][group] else 'OVER' if value>z[kind][group] else 'EQUAL'))
        R,face=_physical(torch.from_numpy(y),**stats);ag,af=_temporal(R,face,1/15)
        for family,ps,ts,groups in [('gesture',ag,tg,gg),('face',af[1:],tf[1:],fg)]:
            for order,(pred,target) in enumerate(zip(ps,ts),1):
                component=family+'_'+('velocity','acceleration','jerk')[order-1];support=rollout_support('cold_start',order)
                for region,mask in support['masks'].items():
                    for group,ids in groups.items():
                        budget();u=pred[:,mask][:,:,ids].numpy().copy();v=target[:,mask][:,:,ids].numpy().copy()
                        # Gesture is mean squared vector norm; face is channel mean squared value.
                        denominator=u.size//3 if family=='gesture' else u.size
                        uf=u.reshape(-1);vf=v.reshape(-1)
                        P=float(np.square(uf).sum()/denominator);T=float(np.square(vf).sum()/denominator)
                        C=float(np.multiply(uf,vf).sum()/denominator);E=float(np.square(uf-vf).sum()/denominator)
                        independent=dict(P=math.fsum(float(x)*float(x) for x in uf)/denominator,
                            T=math.fsum(float(x)*float(x) for x in vf)/denominator,
                            C=math.fsum(float(x)*float(z) for x,z in zip(uf,vf))/denominator,
                            E=math.fsum((float(x)-float(z))**2 for x,z in zip(uf,vf))/denominator)
                        key='component_mse/{}/{}/{}'.format(component,region,group)
                        c.require(all(near(x,independent[k]) for k,x in dict(P=P,T=T,C=C,E=E).items()) and near(E,native[key])
                            and near(E,P+T-2*C),'Independent fsum/direct-error/P-T-C and original native MSE reconstruction')
                        radial=(math.sqrt(P)-math.sqrt(T))**2;alignment=2*(math.sqrt(P*T)-C)
                        c.require(near(E,radial+alignment),'Unclipped magnitude/alignment decomposition identity')
                        resolution=numeric['absolute']+numeric['relative']*max(P,T,abs(C),E)
                        resolved=P>resolution and T>resolution
                        decomposition.append(dict(method=method,metric=key,component=component,region=region,group=group,
                            derivative_order=order,endpoints=support['endpoints'][mask].tolist(),scalar_elements=len(uf),reduction_denominator=denominator,
                            P=P,T=T,C=C,E=E,independent_fsum=independent,native_MSE=native[key],
                            magnitude_mismatch=radial,alignment_mismatch=alignment,
                            magnitude_fraction=radial/E if E>resolution else None,alignment_fraction=alignment/E if E>resolution else None,
                            cosine=C/math.sqrt(P*T) if resolved else None,normalized_alignment_resolved=resolved,
                            verification_scale=resolution,direct_identity_residual=E-(P+T-2*C),decomposition_residual=E-radial-alignment,
                            no_clipping_or_output_transform=True))
        del raw,joined
    c.require(len(decomposition)==216 and len(amplitudes)==168 and len(profiles)==3,'Full72 derivative and56 amplitude rows per original method')
    budget();rb=save(OUT,'all_original_profiles_and_full_gates_reproduced_v1.json',dict(status='PASS_ALL_THREE_ORIGINAL173_AND_FULL_GATES',
        methods=profiles,summary=repro,scientific_tolerance=0,metric_reproduction_tolerance=0))
    db=save(OUT,'all_derivative_magnitude_alignment_rows_v1.json',dict(status='COMPLETE216_ORIGINAL_SUPPORT_DECOMPOSITIONS',
        rows=decomposition,numeric_verification=numeric,scientific_tolerance_unchanged=0,geometry_uses_original_source=True,
        independent_fsum_is_reduction_check_not_independent_rotation_implementation=True,
        convention='preceding_body_log_then_untransported_component_differences',no_causal_or_architecture_success_claim=True))
    ab=save(OUT,'all_original_physical_amplitudes_v1.json',dict(status='COMPLETE168_UNMODIFIED_OUTPUT_AMPLITUDES',rows=amplitudes))
    for b in plan['input_bindings']+plan['archive_bindings']:check(b)
    budget();save(OUT,'CPU_worker_result_v1.json',dict(status='COMPLETE_E577_SAVED_TRIPLET_MECHANISM_AUDIT',
        original_profiles_binding=rb,decomposition_binding=db,amplitudes_binding=ab,summary=repro,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,CUDA_initialized=False,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_outputs=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))


def run():
    c.framework_free();c.require(not OUT.exists(),'One E577 CPU audit attempt, no automatic retry')
    ready=read(PREP+'/ready_one_CPU_archive_audit_scope_v1.json')
    for b in ready['input_bindings']:check(b)
    plan=read(ready['plan_binding']['path']);environment=read(plan['environment_binding']['path'])
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=Memory();m.length=ctypes.sizeof(m);c.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)),'Current host RAM')
    if m.available<3<<30:print(json.dumps(dict(status='CPU_RESOURCE_NOT_READY_NO_ATTEMPT',available_bytes=int(m.available))));return 3
    OUT.mkdir();save(OUT,'execution_plan_v1.json',plan);start=time.monotonic_ns()
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9,
        plan_binding=bind(NS+'/execution_plan_v1.json'),available_host_bytes_at_start=int(m.available))
    save(OUT,'run_consumed_v1.json',token);out=owned(OUT,'CPU',['--worker'],token,environment)
    errors=list(out['errors']);result=None
    if not errors and out['resources_closed']:
        try:
            result=read(NS+'/CPU_worker_result_v1.json')
            for b in plan['input_bindings']+plan['archive_bindings']:check(b)
            for key in ('original_profiles_binding','decomposition_binding','amplitudes_binding'):check(result[key])
            deadline(token,OUT/'STOP.json')
        except BaseException as exc:errors.append(dict(stage='parent_readback',message=str(exc)))
    save(OUT,'actual_outcome_v1.json',dict(status='STOP_E577_CPU_AUDIT_NO_RETRY' if errors or result is None else result['status'],
        errors=errors,resources_closed=out['resources_closed'],owner_seconds=(time.monotonic_ns()-start)/1e9,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_outputs=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_outcome_v1.json')));return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('Explicit owned CPU archive audit entry only')
