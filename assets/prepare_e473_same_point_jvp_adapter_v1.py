"""Bounded CPU-only source and real dependency preflight; never run a model."""
from pathlib import Path
import ast,importlib,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
SOURCE='assets/prepare_e473_same_point_jvp_adapter_v1.py'
ADAPTER='assets/same_point_direction06_jvp_e473_v1.py'
NS='logs/e473_same_point_jvp_adapter_20261020';OUT=ROOT/NS
SCOPE='logs/e472_original23_sensitivity_20261020/next_CPU_same_point_JVP_adapter_scope_v1.json'
SCOPE_SHA='c257e79dae2da94098cad84f5dfe84b353f1b2b0f7f65ff28bf14a67fa744646'


def read(p):return json.loads((ROOT/p).read_bytes())


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<8<<20,'Bounded CPU preparation metadata')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def verified(b):
    c.require(c.snapshot(b['path'])['binding']==b,'Fixed input/source: '+b['path'])


def source_check():
    old=ast.parse((ROOT/'assets/directional_response_forward_ad_e417_v1.py').read_bytes())
    new=ast.parse((ROOT/ADAPTER).read_bytes())
    compile(new,ADAPTER,'exec')
    get=lambda tree,name:next(n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
    # Preserve the actual original noise guard, time-feature guard and full RK4 call.
    for name in ('ConstantNoiseGuard','constant_time_features'):
        c.require(ast.dump(get(old,name))==ast.dump(get(new,name)),'Original real '+name+' AST unchanged')
    def calls(tree,name):
        return [ast.dump(n) for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==name]
    for name in ('run_stage0_rollout','isolated_model_state','ActualFloat64Field','capture_dual_rollout'):
        c.require(calls(old,name)==calls(new,name),'Original real call expression preserved: '+name)
    # Importing the adapter cannot construct a state or load a scientific framework.
    module=importlib.import_module('assets.same_point_direction06_jvp_e473_v1')
    c.framework_free();design=module.design(ROOT,c.require)
    c.require(design['existing_direction_index']==6,'One immutable existing direction')
    return dict(status='PASS_SOURCE_AND_IMMUTABLE_DESIGN_CPU_ONLY',original_noise_guard_AST_identical=True,
                original_time_features_AST_identical=True,original_RK4_history_capture_calls_AST_identical=True,
                original_capture_helper_reused=True,adapter_import_has_no_framework_or_model_work=True,
                design_binding=module.DESIGN_BINDING,model_calls=0,actual_GPU_operator_coverage=False)


def cpu_worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E473_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Actual owned CPU preparation identity')
    for b in plan['bindings']:verified(b)
    original=read(plan['original_execution_plan_binding']['path'])
    protocol=read(original['original_runtime_protocol_binding']['path'])
    catalog=read(original['direction_catalog_binding']['path'])
    forbidden={str((ROOT/x['binding']['path']).resolve()).casefold() for x in protocol['materials']
               if x['role'] in ('checkpoint','config','bank','raw_B1','anchor_delta')}
    forbidden.update(str((ROOT/x['raw_gradient']['binding']['path']).resolve()).casefold() for x in catalog['directions'])
    forbidden.add(str((ROOT/catalog['common_materials']['anchor_delta']['binding']['path']).resolve()).casefold())
    def audit(event,args):
        c.require(event!='subprocess.Popen','CPU preparation cannot spawn children')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'No model/checkpoint/bank/parameter map reads during CPU preparation')
    sys.addaudithook(audit)
    environment={k:os.environ.get(k) for k in plan['CPU_environment']}
    c.require(environment==plan['CPU_environment'],'Complete CPU environment before scientific imports')
    from assets.worker_platform_cache_e390_v1 import install
    install(read(original['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from torch.autograd import forward_ad
    from torch.nn.utils.stateless import _reparametrize_module
    from torch.overrides import TorchFunctionMode
    from assets import same_point_direction06_jvp_e473_v1 as adapter
    from assets import directional_response_forward_ad_e417_v1 as old_adapter
    from assets import saved_output_proxy_e433_v1
    from assets import fixed_parameter_combination_e466_v1
    c.require(sys.flags.isolated==sys.flags.no_site==1 and str(torch.__version__)=='2.1.0+cu121',
              'Original real -I -S Python and Torch dependency build')
    c.require(callable(forward_ad.make_dual) and callable(forward_ad.unpack_dual)
              and callable(_reparametrize_module) and isinstance(TorchFunctionMode,type),'Actual forward AD, reparametrization and mode APIs present')
    reference=adapter.load_reference(root=ROOT,np=np,require=c.require)
    # Independently check the genuine saved E470 trajectories and their history.
    for i in range(4):
        mask=reference['mask_'+str(i)]
        c.require(mask.dtype==np.bool_ and np.array_equal(reference['window_'+str(i)][mask],reference['prefix_'+str(i)][mask]),'Actual E470 known values/masks')
        if i:c.require(np.array_equal(reference['prefix_'+str(i)][:,:20],reference['window_'+str(i-1)][:,10:30]),'Actual E470 generated history')
    stitched=np.concatenate([reference['window_0'][:,:30]]+[reference['window_'+str(i)][:,20:30] for i in range(1,4)],axis=1)
    c.require(stitched.tobytes()==reference['committed'].tobytes(),'Actual E470 unique committed output')
    # Review a pre-existing real JVP capture; no callbacks, replacement model or fabricated tangent.
    d=catalog['directions'][6];verified(d['JVP_capture_binding'])
    with np.load(ROOT/d['JVP_capture_binding']['path'],allow_pickle=False) as z:captured={k:z[k].copy() for k in z.files}
    physical=read(original['physical_plan_binding']['path']);anchor=physical['inputs']['anchor_raw']['binding'];verified(anchor)
    with np.load(ROOT/anchor['path'],allow_pickle=False) as z:old_reference={k[len('fixed_candidate_'):]:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')};tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')}
    adapter.validate_capture(np=np,primal=primal,tangent=tangent,archived=old_reference,require=c.require)
    mismatches=[k for k in primal if primal[k].tobytes()!=reference[k].tobytes()]
    c.require('committed' in mismatches,'Real E346 and E470 captures are distinct points')
    wrong_anchor_error=None
    try:adapter.validate_capture(np=np,primal=primal,tangent=tangent,archived=reference,require=c.require)
    except RuntimeError as exc:wrong_anchor_error=str(exc)
    c.require(wrong_anchor_error=='Every anchor array byte preserved','Old real anchor cannot be admitted as current E470 JVP')
    c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','datasets','trainers') for n in sys.modules),
              'CPU dependency/data review did not load a model or initialize CUDA')
    for b in plan['bindings']:verified(b)
    result=dict(status='PASS_REAL_ISOLATED_CPU_DEPENDENCIES_AND_EXISTING_DATA_REVIEW',
                torch=str(torch.__version__),numpy=np.__version__,CPU_RSS_bytes=psutil.Process().memory_info().rss,
                environment_before_Torch=environment,CUDA_initialized=False,model_imported=False,
                real_E470_reference_arrays=13,real_historical_JVP_arrays=22,
                historical_capture_passed_its_original_reference=True,historical_capture_rejected_as_E470=True,
                mismatch_arrays=mismatches,wrong_anchor_error=wrong_anchor_error,
                existing_original_capture_helper_callable=callable(old_adapter.capture_dual_rollout),
                sampler_or_model_callbacks_replaced=False,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,
                actual_current_JVP_executed=False,actual_GPU_operator_coverage=False,seconds=time.monotonic()-began)
    save('CPU_worker_review_v1.json',result);print(json.dumps(result),flush=True)


def run_owned(plan_binding):
    c.framework_free();unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[]
    began=time.monotonic();peak=0;nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding,automatic_retries=0))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'CPU preparation owner90 seconds/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One isolated CPU worker/1GiB RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        plan=read(NS+'/CPU_plan_v1.json');env=dict(os.environ,**plan['CPU_environment'],E473_NONCE=nonce)
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],
                                  cwd=ROOT,env=env,stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual CPU dependency/data worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
                               lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='CPU original native resources not confirmed closed'))
    outcome=dict(status='PASS_E473_CPU_PREFLIGHT_AND_RESOURCES_CLOSED' if not errors else 'STOP_E473_CPU_PREFLIGHT',
                 errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,
                 parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0)
    binding=save('CPU_owned_outcome_v1.json',outcome)
    c.require(not errors,'CPU preflight must complete and release original resources')
    return binding,outcome


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh E473 CPU preparation namespace')
    sb=c.snapshot(SCOPE)['binding'];c.require(sb['sha256']==SCOPE_SHA,'Accepted CPU adapter scope')
    scope=read(SCOPE)
    for b in scope['input_bindings']:verified(b)
    source=source_check();design=read(source['design_binding']['path'])
    original=read(design['original_execution_plan_binding']['path'])
    paths=[SOURCE,ADAPTER,'assets/directional_response_forward_ad_e417_v1.py',
           'assets/fixed_parameter_combination_e466_v1.py','assets/saved_output_proxy_e433_v1.py',
           'assets/worker_platform_cache_e390_v1.py']+list(c.HELPERS)
    bindings=[sb]+scope['input_bindings']+[c.snapshot(p)['binding'] for p in dict.fromkeys(paths)]
    bindings += [design[k] for k in ('catalog_binding','candidate_binding','original_execution_plan_binding',
                  'fixed_parameter_construction_binding','fixed_primal_reference_binding','original_runtime_protocol_binding','original_environment_contract_binding')]
    bindings += [original['platform_binding']]+[r['binding'] for r in original['protected']]
    for b in bindings:verified(b)
    OUT.mkdir();save('source_review_v1.json',source)
    plan=dict(status='FROZEN_E473_CPU_ADAPTER_DEPENDENCY_AND_REAL_DATA_PREFLIGHT',bindings=bindings,
              original_execution_plan_binding=design['original_execution_plan_binding'],
              CPU_environment=dict(CUDA_VISIBLE_DEVICES='',CUDA_DEVICE_ORDER='PCI_BUS_ID',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline',
                  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),
              owner_seconds=90,RSS_bytes=1<<30,automatic_retries=0,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0)
    pb=save('CPU_plan_v1.json',plan);owned,outcome=run_owned(pb)
    for b in bindings:verified(b)
    result=dict(status='COMPLETE_E473_SAME_POINT_JVP_ADAPTER_SOURCE_AND_CPU_PREFLIGHT',
                adapter_binding=c.snapshot(ADAPTER)['binding'],source_review_binding=c.snapshot(NS+'/source_review_v1.json')['binding'],
                CPU_review_binding=c.snapshot(NS+'/CPU_worker_review_v1.json')['binding'],CPU_owned_outcome_binding=owned,
                resources_closed=outcome['resources_closed'],full_execution_pipeline_implemented=False,
                actual_same_point_JVP_executed=False,actual_current_derivatives_available=False,
                new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_direction_points=0,new_solver_calls=0,
                optimizer_updates=0,training_authorized=False,sealed_holdout_read=False)
    save('CPU_preparation_result_v1.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:cpu_worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('CPU preparation only')
