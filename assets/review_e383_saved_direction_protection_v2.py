"""One owned CPU physical-output transform review, never a network invocation."""
from pathlib import Path
import ast,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/review_e383_saved_direction_protection_v2.py'
HELPER='assets/saved_direction_protection_e383_v2.py'
NS='logs/e383_saved_direction_protection_20261018_v2';OUT=ROOT/NS
PRE='logs/e380_one_direction_preparation_20261018_v3/'


def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<12<<20,'Bounded native/atomic report')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh bounded CPU saved-response review')
    requirement=read(PRE+'next_CPU_saved_direction_protection_review_requirements_v1.json')
    actual=read(PRE+'actual_execution_result_20261018_v1.json');old=read(PRE+'protocol_v1.json')
    c.require(actual['status']=='PASS_E382_ONE_REAL_E346_DIRECTION_JVP_AND_INDEPENDENT_CPU_ADMITTED'
        and actual['actual_parameter_directions']==1 and actual['actual_native_adjoint_passed']==28,'Only one accepted real output response')
    mats={r['role']:r for r in old['materials']}
    paths=dict(prior_CPU_stop='logs/e383_saved_direction_protection_20261018/CPU_outcome_v1.json', aliases='logs/e378_proposal_protection_20261018_v2/two_saved_case_expression_review_v1.json',requirements=PRE+'next_CPU_saved_direction_protection_review_requirements_v1.json',
        actual=PRE+'actual_execution_result_20261018_v1.json',capture=requirement['actual_capture_binding']['path'],
        original28=PRE+'all28_adjoint_and13_primal_review_v1.json',original_protocol=PRE+'protocol_v1.json',
        contract='logs/e378_proposal_protection_20261018_v2/prospective_output_protection_contract_v1.json',
        native_gate='logs/e376_saved_anchor_fixed_point_20261018/native_metrics_and_full_gate_review_v1.json',
        bank=mats['bank']['binding']['path'],quality=mats['quality_requirements']['binding']['path'])
    source_paths=[SOURCE,HELPER,'assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/experimental_rollout_pair_quality_v1.py']+list(c.HELPERS)
    sources=[c.snapshot(path) for path in dict.fromkeys(source_paths)]
    selected=('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py',
        '.venv/Lib/site-packages/torch/autograd/forward_ad.py')
    sources += [r for r in old['sources'] if r['binding']['path'] in selected]
    for row in sources+old['protected']:c.verify(row)
    for path in (SOURCE,HELPER):ast.parse((ROOT/path).read_bytes())
    c.require(c.snapshot(paths['capture'])['binding']==requirement['actual_capture_binding']==actual['actual_raw_capture_binding'],'Exact previously admitted raw output/response capture')
    OUT.mkdir()
    b=save('CPU_plan_v1.json',dict(status='FROZEN_CPU_ONE_SAVED_RESPONSE_NATIVE_ATOMIC_EXPRESSIONS',
        inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=old['protected'],
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=24<<20,automatic_retries=0,
        direct_human_reply='好按方案进行',
        technical_repair='V1 stopped at bookkeeping lookup: current peak/range alias tables are in E378 two_saved_case_expression_review, not the prospective contract. Only input binding/lookup repaired; original physical calculus, numeric thresholds and budgets unchanged.',
        replacement_CPU_code_repair_attempt_count=1,
        scope='One CPU dual level on the existing60x192 normalized E346 output with its one saved real network JVP: only frozen physical Exp/Log/face transforms. Independent SciPy right-Jacobian Exp/Log calculus and explicit squared-loss/energy/abs/min/max directional rules. Replay original173 native values exactly, evaluate both formal orientations without selecting either, retain42/1440/upper and expanded2773/3060/7OR constraints. No perturbed point or network, new model direction, full parameter map, solve, coefficient, training or GPU.',
        CPU_output_geometry_dual_levels=1,output_coordinates=11520,new_full_network_JVPs=0,new_parameter_VJPs=0,
        primitive_abs=1e-8,primitive_rel=2e-7,value_abs=1e-10,value_rel=1e-9,
        slope_abs=1e-8,slope_rel=1e-7,known28_abs=1e-10,known28_rel=1e-7,
        principal_log_pi_min_distance=1e-8,angle_identity_distance=1e-10,
        numeric_identity_distance_is_not_a_quality_margin=True,
        primitive_method='Exp: body velocity Jr(a)*da; relative body velocity vj-S.T*vi; principal Log: Jr(w)^-1*relative_body_velocity. Scalar reductions explicit, no finite differences.',
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solves=0,new_updates=0,scientific_tolerance=0,
        training_authorized=False,sealed_holdout_authorized=False))
    print(json.dumps(dict(status='PASS_E383_CPU_TRANSFORMS_AND_NUMERIC_BUDGET_FROZEN',binding=b)),flush=True)


def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E383_NONCE')==token['nonce'],'Original owned CPU reviewer')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU90sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No network/trainer import or CUDA initialization')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<24<<20,'Output24MiB cap')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(get('original_protocol'),budget)
    from assets.saved_direction_protection_e383_v2 import torch_geometry,scipy_geometry,compare_geometry,assemble
    from utils.rollout_objectives import compute_rollout_objectives,rollout_support
    from assets.experimental_rollout_pair_quality_v1 import profile
    def archive(key):
        with np.load(ROOT/plan['inputs'][key]['binding']['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    captured=archive('capture');bank=archive('bank');y=captured['primal_committed'];v=captured['tangent_committed']
    c.require(y.shape==v.shape==(1,60,192) and y.dtype==v.dtype==np.float64 and np.isfinite(v).all(),'Only already admitted complete real response')
    truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    with torch.no_grad():native=profile(compute_rollout_objectives(torch.from_numpy(y),torch.from_numpy(truth),unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics'])
    c.require(native==get('native_gate')['profiles']['anchor_E346'] and len(native)==173,'Exact original173 native values on same saved E346, no new point')
    contract=get('contract');quality={r['metric']:r for r in get('quality')['requirements']}
    c.require(len(quality)==173 and sum(r['currently_passed'] for r in contract['native_guard_rows'])==147,'Original173/147 coverage')
    for row in contract['native_guard_rows']:
        q=quality[row['metric']];c.require(row['original_native_cap']==q['required_maximum']==min(q['original_B1_value'],q['original_CFM_value']) and q['scientific_tolerance']==0,'Unchanged original strict native dual caps')
    budget();forward=torch_geometry(np,torch,y,v,truth,bank,budget,c.require)
    budget();independent=scipy_geometry(np,Rotation,y,v,truth,bank,budget,c.require)
    geometry=compare_geometry(np,forward,independent,plan,budget,c.require)
    masks={i:{k:t.numpy().copy() for k,t in rollout_support('cold_start',i)['masks'].items()} for i in range(4)}
    report=assemble(np,forward,independent,contract,get('aliases'),masks,native,get('original28'),plan,budget,c.require)
    report.update(original_capture_binding=plan['inputs']['capture']['binding'],geometry_checks=geometry,
        minimum_independent_principal_log_pi_margin=independent['minimum_log_pi_margin'],
        all_original173_primal_values_exactly_replayed=True,
        all2773_transition_energy_directional_derivatives_verified=True,all3060_raw_face_coordinate_derivatives_verified=True,
        one_CPU_output_geometry_dual_level_only=True,no_new_network_or_parameter_derivative_acquisition=True,
        no_orientation_coefficient_margin_or_safe_radius_selected=True,training_authorized=False)
    b=save('complete173_and_atomic_saved_direction_review_v1.json',report)
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget()
    review=dict(status=report['status'],report_binding=b,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        coverage=report['coverage'],native173=173,canonical42=42,peak_energy2773=2773,raw_face3060=3060,raw_face_inequalities=6120,
        original1440_floors=1440,existential_obligations=7,known28_adjoint_checks=28,
        new_GPU_calls=0,new_model_calls=0,new_full_network_JVPs=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,new_solves=0,
        CPU_output_geometry_dual_levels=1,training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=review['status'],binding=save('CPU_review_v1.json',review),CPU_seconds=review['CPU_seconds'])),flush=True)


def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One frozen CPU response review, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Original CPU parent110sec/STOP')
        if job is not None:
            members=job.members();rss=sum(r['rss_bytes'] for r in members.values())
            c.require(len(members)<=1 and rss<2<<30,'Owned CPU process/RSS: '+json.dumps(members))
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E383_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='PASS_SINGLE_SAVED_DIRECTION_COMPLETE_NATIVE_AND_ATOMIC_CPU_EXPRESSIONS','Actual saved-response CPU scientific review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU Job/handle must close'))
    outcome=dict(status='PASS_E383_CPU_REVIEW_AND_ORIGINAL_RESOURCES_CLOSED' if not errors else 'E383_CPU_REVIEW_STOP_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=outcome['status'],binding=save('CPU_outcome_v1.json',outcome),errors=errors)),flush=True)
    return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
