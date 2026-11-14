"""CPU-only pipeline preparation with real saved-JVP analytic replay, no AD/model."""
from pathlib import Path
import ast,copy,importlib,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
SOURCE='assets/prepare_e476_complementary_direction21_v1.py'
TARGET='assets/execute_e477_same_point_direction21_v1.py'
REVIEW='assets/current_point_response_e476_v1.py'
NS='logs/e476_complementary_direction21_20261020';OUT=ROOT/NS
SCOPE='logs/e476_complementary_direction21_20261020/CPU_preparation_scope_v1.json'
SHA='b749a2bab15d79b53d8d93a76a3fa327f5cd8055a383b6d37fb1a6964e56c4ba'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Fixed CPU input/source '+b['path'])


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded preparation artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_preflight_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E476_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_preflight_plan_v1.json')['binding']==token['plan_binding'],'Original CPU preparation worker')
    for b in plan['bindings']:verify(b)
    original=read(plan['original_execution_plan_binding']['path']);catalog=read(original['direction_catalog_binding']['path'])
    protocol=read(original['original_runtime_protocol_binding']['path'])
    forbidden={str((ROOT/x['binding']['path']).resolve()).casefold() for x in protocol['materials'] if x['role']=='checkpoint'}
    forbidden.update(str((ROOT/x['raw_gradient']['binding']['path']).resolve()).casefold() for x in catalog['directions'])
    forbidden.add(str((ROOT/catalog['common_materials']['anchor_delta']['binding']['path']).resolve()).casefold())
    def audit(event,args):
        c.require(event!='subprocess.Popen','CPU analytic replay cannot spawn children')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'No model/checkpoint/full parameter map reads')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(original['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    from assets.saved_direction_protection_e383_v2 import scipy_geometry
    from assets.current_point_response_e476_v1 import current_slopes,primitive_column,context_from_energies
    c.require(not torch.cuda.is_initialized() and sys.flags.isolated==sys.flags.no_site==1,'Real isolated CPU-only environment')
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<1<<30 and not (OUT/'STOP.json').exists(),'CPU analytic replay90 seconds/1GiB/STOP')
    def archive(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    physical=read(original['physical_plan_binding']['path']);model=read(physical['inputs']['model']['binding']['path'])
    bank=archive(physical['inputs']['bank']['binding']['path']);old=archive(physical['inputs']['arrays']['binding']['path'])
    captured=archive(catalog['directions'][21]['JVP_capture_binding']['path'])
    rules=read(plan['response_numeric_binding']['path'])
    truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    core=scipy_geometry(np,Rotation,captured['primal_committed'],captured['tangent_committed'],truth,bank,budget,c.require)
    expressions,context=current_slopes(np,core,dict(native_guard_rows=model['native173_original_direct_guards']),c.require)
    native_errors=[]
    for i,row in enumerate(model['native173_original_direct_guards']):
        value=expressions['values'][row['metric']];dp,dm=expressions['slopes'][row['metric']]
        want=float(old['native_plus'][i,21]);minus=float(old['native_minus'][i,21])
        c.require(abs(value-row['E346_value'])<=rules['value_abs']+rules['value_rel']*abs(row['E346_value']), 'Real saved historical native value replay')
        c.require(abs(dp-want)<=rules['slope_abs']+rules['slope_rel']*abs(want)
                  and abs(dm-minus)<=rules['slope_abs']+rules['slope_rel']*abs(minus),'All historical173 signed responses replay at original limits')
        native_errors.append(abs(dp-want))
    values,derivatives=primitive_column(np,expressions,model,c.require);errors=[]
    for i,(value,d) in enumerate(zip(values,derivatives)):
        if i%128==0:budget()
        v=float(old['primitive_base'][i]);want=float(old['primitive_response'][i,21])
        c.require(abs(value-v)<=rules['value_abs']+rules['value_rel']*abs(v)
                  and abs(d-want)<=rules['slope_abs']+rules['slope_rel']*abs(want),'All5985 actual saved historical primitive responses replay')
        errors.append(abs(d-want))
    # Check actual current branch context directly from saved current primitives;
    # do not attach the historical tangent to E470 or fabricate a current response.
    current=read(plan['current_details_binding']['path']);energies={}
    for row,actual in zip(model['primitive_rows'],current['all5985_actual_values']):
        if row['family']=='amplitude_energy':energies[row['key']]=actual['value']
    current_context=context_from_energies(dict(native_guard_rows=model['native173_original_direct_guards']),energies,c.require)
    changes=[r['metric'] for oldrow,r in zip(model['native173_original_direct_guards'],current_context['native_guard_rows'])
             if r['kind']=='native_absolute_amplitude_error' and oldrow['current_abs_sign']!=r['current_abs_sign']]
    c.require(len(changes)==2,'Both known current absolute amplitude branch flips retained')
    # Recheck the actual physical-leaf bootstrap/dependencies, without model calls or AD.
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    importlib.import_module('utils.rollout_objectives')
    importlib.import_module('assets.experimental_rollout_pair_quality_v1')
    c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No CUDA/model/trainer during real CPU replay')
    for b in plan['bindings']:verify(b)
    budget();save('CPU_real_analytic_replay_v1.json',dict(status='PASS_REAL_SAVED_DIRECTION21_ALL173_AND5985_ANALYTIC_CPU_REPLAY',
        native_rows=173,primitive_rows=5985,current_amplitude_branch_changes=changes,
        maximum_native_derivative_error=max(native_errors),maximum_primitive_derivative_error=max(errors),
        historical_capture_binding=catalog['directions'][21]['JVP_capture_binding'],current_details_binding=plan['current_details_binding'],
        seconds=time.monotonic()-began,peak_RSS_bytes=peak,no_tangent_transplanted_to_E470=True,
        new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,CPU_output_geometry_dual_levels=0,
        actual_current_JVP_executed=False,current_full_Torch_SciPy_response_review_not_yet_run=True,
        scientific_tolerance=0,CUDA_initialized=False))


def owned(pb,env):
    c.framework_free();unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();peak=0
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU preparation parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One preparation CPU process/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**env,E476_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Actual real-data CPU replay completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
                             lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Native CPU cleanup incomplete'))
    b=save('CPU_owned_outcome_v1.json',dict(status='PASS_E476_REAL_CPU_REPLAY_AND_RESOURCES_CLOSED' if not errors else 'STOP_E476_REAL_CPU_REPLAY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,parent_seconds=time.monotonic()-began))
    c.require(not errors,'Actual CPU replay and resource closure required')
    return b


def main():
    c.framework_free();c.require(OUT.exists() and not (OUT/'CPU_preflight_plan_v1.json').exists(),'Fresh E476 CPU preparation not yet consumed')
    scope_b=c.snapshot(SCOPE)['binding'];c.require(scope_b['sha256']==SHA,'Accepted CPU pipeline scope')
    scope=read(SCOPE)
    for b in scope['input_bindings']+[scope['adapter_binding'],scope['design_binding']]:verify(b)
    design=read(scope['design_binding']['path']);original=read(design['original_execution_plan_binding']['path'])
    prior=read('logs/e475_same_point_direction06_20261020/CPU_owned_phase_outcome_v1.json')
    c.require(not prior['errors'] and closed(prior['owned_cleanup']),'Previous actual CPU probe resources closed')
    from assets.build_e476_complementary_direction21_v1 import execution_source as build
    text=(ROOT/TARGET).read_text('utf8');c.require(text==build(),'Complete executor equals deterministic original setup plus reviewed JVP wiring')
    for path in (SOURCE,REVIEW,TARGET):compile((ROOT/path).read_bytes(),path,'exec')
    physical=read(original['physical_plan_binding']['path'])
    selected_protocol=read(design['existing_direction']['protocol_binding']['path'])
    numeric=next(r['binding'] for r in selected_protocol['materials'] if r['role']=='protection_numeric_plan')
    current=read('logs/e470_real_fixed_point_20261020_v2/next_CPU_saved_real_point_diagnosis_scope_v1.json')['original_details_binding']
    sources=[SOURCE,REVIEW,TARGET,'assets/build_e476_complementary_direction21_v1.py','assets/same_point_direction21_jvp_e476_v1.py',
             'assets/saved_direction_protection_e383_v2.py','assets/audit_e376_saved_anchor_fixed_point_v1.py',
             'assets/experimental_rollout_pair_quality_v1.py']
    bindings=[scope_b]+scope['input_bindings']+[scope['adapter_binding'],scope['design_binding'],design['original_execution_plan_binding'],numeric,current]
    bindings+=[c.snapshot(p)['binding'] for p in sources]
    bindings+=[original['direction_catalog_binding'],original['original_runtime_protocol_binding'],original['platform_binding'],design['existing_direction']['JVP_capture_binding']]
    bindings+=[physical['inputs'][k]['binding'] for k in ('model','arrays','bank')]
    bindings+=[r['binding'] for r in original['protected']]
    for b in bindings:verify(b)
    OUT.mkdir(exist_ok=True)
    environment=read('logs/e469_original_environment_20261020_v2/worker_environment_contract_v1.json')
    save('worker_environment_contract_v1.json',environment)
    env=dict(CUDA_VISIBLE_DEVICES='',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8',MPLBACKEND='Agg',WANDB_MODE='offline',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    pb=save('CPU_preflight_plan_v1.json',dict(bindings=bindings,original_execution_plan_binding=design['original_execution_plan_binding'],
        response_numeric_binding=numeric,current_details_binding=current,CPU_environment=env,CPU_output_geometry_dual_levels=0))
    outcome=owned(pb,env)
    # No current GPU/AD call was made by the analytic replay. Freeze future plan.
    plan=copy.deepcopy(original);plan.update(status='PREPARED_ONE_SAME_E470_POINT_DIRECTION21_JVP_AND_CURRENT_CPU_REVIEW',
        maximum_new_parameter_points=0,maximum_parameter_JVPs=1,new_AD_calls=1,response_numeric_binding=numeric,current_details_binding=current,
        actual_GPU_runtime_exercised=False)
    plan['sources']+=[c.snapshot(p) for p in sources if p not in {r['binding']['path'] for r in plan['sources']}]
    plan['small_inputs']+=[c.snapshot(b['path']) for b in (scope['design_binding'],numeric,current) if b['path'] not in {r['binding']['path'] for r in plan['small_inputs']}]
    prepared=save('prepared_same_point_JVP_execution_plan_v1.json',plan)
    next_scope=save('next_one_same_point_JVP_execution_scope_v1.json',dict(status='PREPARED_ONE_SAME_POINT_JVP_NO_NEW_CANDIDATE',
        scope='One independently accounted same E470 point/existing direction21 JVP, exact current primals and current CPU geometry/guards review, original2100s owner/resource gates, no new candidate/solve/training/automatic retry. Existing user time authorization persists.',
        CPU_readiness_outcome_binding=outcome,prepared_execution_plan_binding=prepared,CPU_analytic_replay_binding=c.snapshot(NS+'/CPU_real_analytic_replay_v1.json')['binding'],
        design_binding=scope['design_binding'],adapter_binding=scope['adapter_binding']))
    for b in bindings:verify(b)
    save('CPU_preparation_result_v1.json',dict(status='COMPLETE_E476_OWNED_CURRENT_POINT_JVP_PIPELINE_PREPARED_CPU_ONLY',
        executor_binding=c.snapshot(TARGET)['binding'],reviewer_binding=c.snapshot(REVIEW)['binding'],prepared_plan_binding=prepared,next_execution_scope_binding=next_scope,
        CPU_outcome_binding=outcome,actual_current_JVP_executed=False,actual_current_derivatives_available=False,
        new_GPU_calls=0,new_model_calls=0,new_AD_calls=0,new_parameter_points=0,new_solver_calls=0,training_authorized=False,sealed_holdout_read=False))
    print('PASS_E476_CPU_PIPELINE_PREPARED_NO_CURRENT_GPU_JVP')


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('CPU preparation only')
