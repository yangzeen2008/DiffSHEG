# -*- coding: utf-8 -*-
"""CPU scope: remaining derivative coverage and original-gate real-output replay."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/plan_e353_constraint_protection_v1.py';GUARD='assets/native_guard_protection_e353_v1.py'
NS='logs/e353_constraint_protection_20261018';OUT=ROOT/NS
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<4<<20,'Small bounded CPU results')
    with (OUT/name).open('xb') as f:f.write(raw)
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'New protection strategy CPU scope');summary=read('logs/e352_seven_current_gradient_analysis_20261018/execution_summary_20261018_v1.json');coverage=read(summary['coverage_binding']['path']);protocol=read('logs/e346_joint55_fixed_point_20261018/protocol_v1.json');mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    paths=dict(analysis='logs/e352_seven_current_gradient_analysis_20261018/execution_summary_20261018_v1.json',coverage=summary['coverage_binding']['path'],support='logs/e347_remaining26_attribution_20261018_r2/missing_same_anchor_derivative_expressions_CPU_plan_v1.json',quality=mats['quality_requirements'],floors=mats['full_floors'],intervals=mats['native_intervals'],reference=mats['quality_reference'],bank=mats['bank'],B1=mats['raw_B1'],raw_E346='logs/e346_joint55_fixed_point_20261018/finite_point_outputs_v1.npz',raw_E342='logs/e342_joint55_fixed_point_20261018/finite_point_outputs_v1.npz',raw_E326='logs/e326_single_full42_candidate_20261018/finite_point_outputs_v1.npz',gate_E346='logs/e346_joint55_fixed_point_20261018/native_metrics_and_full_gate_review_v1.json',gate_E342='logs/e342_joint55_fixed_point_20261018/native_metrics_and_full_gate_review_v1.json',gate_E326='logs/e326_single_full42_candidate_20261018/metrics_native_v1.json')
    sources=list({x['binding']['path']:x for x in protocol['sources']}.values())
    for path in (SOURCE,GUARD,'assets/audit_e346_joint55_fixed_point_v1.py','assets/fixed_point_gate_e342_v1.py','assets/experimental_rollout_pair_quality_v1.py','assets/face_min_branch_e338_v1.py'):
        if path not in {x['binding']['path'] for x in sources}:sources.append(c.snapshot(path))
    for row in sources+protocol['protected']:c.verify(row)
    OUT.mkdir();available={r['metric'] for r in coverage['rows'] if r['parameter_gradient_at_E346_available']};rows={r['metric']:r for r in coverage['rows']};support=read(paths['support']);requests=coverage['remaining_prepared_direct_scalar_requests']
    def closure(keys):
        found=set(keys)
        while True:
            added={r['metric'] for r in support['recovery_expressions'] if all(t['metric'] in found for t in r['terms'])}-found
            if not added:return found
            found|=added
    after=closure(available|{x['metric'] for x in requests});remaining_failed={k for k,v in rows.items() if not v['current_passed'] and k not in available};new=after-available;recovered=new-{x['metric'] for x in requests}
    c.require(len(available)==7 and len(requests)==15 and len(remaining_failed)==20 and remaining_failed<=after and len(after)==28 and len(recovered)==6,'Prepared15 plus six support recoveries cover all remaining20 failed rows')
    groups={}
    for request in requests:
        _,kind,region,group=request['metric'].split('/');groups.setdefault((kind,group),[]).append(request)
    family_rows=[]
    for (kind,group),direct in groups.items():
        extra=closure(available|{x['metric'] for x in direct})-available
        family_rows.append(dict(kind=kind,group=group,direct_scalar_metrics=[x['metric'] for x in direct],direct_scalar_count=len(direct),additional_original_metric_derivatives=sorted(extra),additional_failed_metric_count=sum(not rows[k]['current_passed'] for k in extra),max_current_cap_relative_excess=max((rows[k]['current_value']-rows[k]['original_cap'])/rows[k]['original_cap'] for k in extra),not_proven_minimum_VJP_count=True,GPU_execution_authorized=False))
    family_rows.sort(key=lambda r:(-r['max_current_cap_relative_excess'],r['kind'],r['group']));first=family_rows[0]
    c.require((first['kind'],first['group'])==('gesture_pose','right_fingers') and first['direct_scalar_count']==2 and first['additional_failed_metric_count']==3,'Priority by current cap-relative excess chooses two right-finger pose supports')
    strategy=save('remaining_derivative_and_finite_acceptance_strategy_v1.json',dict(status='CPU_STRATEGY_WITHOUT_NEW_DERIVATIVES_OR_CORRECTION',current_anchor_hash=summary['current_anchor_hash'],current_derivative_coverage=7,remaining_unmeasured_failed=20,remaining_unmeasured_passed=146,remaining_prepared_direct_scalar_count=15,remaining_direct_failed=14,remaining_direct_passing_support=1,additional_analytic_support_recoveries=sorted(recovered),conditional_total_metric_derivative_coverage=28,conditional_all26_failed_have_derivatives=True,conditional_two_passing_have_derivatives=True,conditional_unmeasured_passing_after15=145,not_a_proven_minimum_number_of_VJPs=True,remaining_families=family_rows,next_CPU_executor_preparation=first,
        derivative_strategy='Acquire a selected current-anchor failed-family derivative only when needed for model proposals; recover full support rows only after every required same-anchor term exists. The existing15 prepared scalar expressions are sufficient, not a proven minimum, to cover all20 unmeasured current failures through six additional full identities. Do not acquire every currently passing metric solely to permit actual output rejection.',
        finite_acceptance_strategy='Every separately authorized actual point must be evaluated by the unchanged original physical code on all173 strict dual-reference metric caps,42 activity intervals,1440 physical floors and existential upper. Missing/nonfinite/inconsistent evidence is STOP. All unmeasured passing metrics remain mandatory actual gates; no derivative availability is required to reject an actual violation.',
        finite_response_uncertainty='Measured derivatives supply only local predictions. No finite-step remainder bound, safe radius or universal no-regression claim follows from these matrices, small step size, an observed error, or the old signed50% residual bands. Actual all-gate evaluation is acceptance after evaluation, not a guarantee before or during a trial.',
        prospective_one_point_policy='A future trial needs a separately frozen unique parameter vector, input/source/anchor identities, bounded execution and full review. At most that named point; no automatic line search, second candidate, calibration-fit margin, retry, checkpoint commit or training. This strategy does not generate or authorize any such point.',
        already_passing_protection='Check all147 currently passing native rows at every future actual point, including the146 without current derivatives. Record every numeric worsening even below a cap; any new failed threshold blocks acceptance. The existing26 failures are not waived: final local gate still requires173/173,42/42,1440/1440 and the upper condition.',
        local_gate_pass_is_not_training_or_holdout_admission=True,new_GPU_authorized=False,new_parameter_VJP_authorized=False,new_correction_solve_authorized=False,new_parameter_point_authorized=False,training_authorized=False))
    save('CPU_plan_v1.json',dict(status='FROZEN_CPU_PROTECTION_STRATEGY_AND_THREE_REAL_OUTPUT_REPLAYS',strategy_binding=strategy,inputs={k:c.snapshot(v) for k,v in paths.items()},sources=sources,protected=protocol['protected'],CPU_seconds=60,parent_seconds=70,CPU_RSS_bytes=2<<30,expected_real_cases={'E346':147,'E342':116,'E326':129},physical_loader_protocol_binding=c.snapshot('logs/e346_joint55_fixed_point_20261018/protocol_v1.json')['binding'],new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0))

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss);c.require(time.monotonic()-began<60 and peak<2<<30 and not torch.cuda.is_initialized() and not any(x.split('.')[0] in ('models','trainers') for x in sys.modules),'CPU60sec/2GiB; no network or CUDA')
    protocol=read(plan['physical_loader_protocol_binding']['path']);c.require(c.snapshot(plan['physical_loader_protocol_binding']['path'])['binding']==plan['physical_loader_protocol_binding'],'Frozen original physical leaf source registry')
    from assets.audit_e346_joint55_fixed_point_v1 import physical_leaves
    physical_leaves(protocol,budget)
    from assets.fixed_point_gate_e342_v1 import evaluate
    from assets.native_guard_protection_e353_v1 import assess
    from assets.experimental_rollout_pair_quality_v1 import profile
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    with np.load(ROOT/plan['inputs']['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['B1']['binding']['path'],allow_pickle=False) as z:B1=z['ordinary_B1'].copy()
    with np.load(ROOT/plan['inputs']['raw_E346']['binding']['path'],allow_pickle=False) as z:anchor=z['anchor_theta1_committed'].copy();points={'E346':z['fixed_candidate_committed'].copy()}
    with np.load(ROOT/plan['inputs']['raw_E342']['binding']['path'],allow_pickle=False) as z:c.require(np.array_equal(anchor,z['anchor_theta1_committed']),'Common theta1 archive');points['E342']=z['fixed_candidate_committed'].copy()
    with np.load(ROOT/plan['inputs']['raw_E326']['binding']['path'],allow_pickle=False) as z:points['E326']=z['restored_proposed_point'].copy()
    quality=get('quality');floors=get('floors');intervals=get('intervals');reference=get('reference')['metrics'];coverage=get('coverage');cases=[]
    for name,value in points.items():
        budget();native=evaluate(np,torch,bank,dict(anchor_theta1=anchor,fixed_candidate=value,baseline_B1=B1),reference,quality,floors,intervals,budget,c.require)
        historical=get('gate_'+name);old_profile=profile(historical['metrics']['restored_proposed_point']) if name=='E326' else historical['profiles']['fixed_candidate']
        c.require(native['profiles']['fixed_candidate']==old_profile,'All173 freshly recomputed native values equal historical real output metrics exactly')
        decision=assess(native,quality,floors,intervals,coverage['rows']);c.require(decision['evidence_complete'] and not decision['full_local_gate_accepted'] and decision['passed_original173']==plan['expected_real_cases'][name],'Actual historical failures remain rejected by independent complete predicates')
        cases.append(dict(point=name,actual_saved_output_binding=plan['inputs']['raw_'+name]['binding'],decision=decision,all173_native_values_reproduced_exactly=True,independent_amplitude_checks=native['independent_amplitude_check_count'],original_native_gate_accepted=native['full_finite_gate_accepted']))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    budget();b=save('actual_CPU_replay_review_v1.json',dict(status='PASS_THREE_REAL_OUTPUTS_REJECTED_BY_COMPLETE_UNCHANGED_GUARDS',cases=cases,total_native_metric_evaluations=3*173,total_physical_floor_evaluations=3*1440,total_activity_interval_evaluations=3*42,total_independent_amplitude_checks=3*126,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,passed_real_full_gate_case_available=False,successful_admission_path_not_claimed_tested=True,no_synthetic_faults_or_simulated_callbacks=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,quality='LOCAL_REGRESSION_STOP',training_authorized=False))
    print(json.dumps(dict(status='PASS_ACTUAL_CPU_REPLAY',binding=b)),flush=True)

def run():
    c.framework_free();plan=load('CPU_plan_v1.json');c.require(not (OUT/'CPU_attempt_v1.json').exists(),'One actual CPU replay execution');save('CPU_attempt_v1.json',dict(scope='Replay existing actual outputs through original native gates; no new output, derivative, solve, parameter point or GPU'))
    unused,unused,closer,unused=c.helpers();proc=None;closed=None;errors=[];start=time.monotonic()
    try:
        with (OUT/'stdout.txt').open('xb') as out,(OUT/'stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=70)
        c.require(proc.returncode==0 and load('actual_CPU_replay_review_v1.json')['status']=='PASS_THREE_REAL_OUTPUTS_REJECTED_BY_COMPLETE_UNCHANGED_GUARDS','Actual three-point offline native guard replay')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);c.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original actual CPU replay handle physically closed')
    b=save('actual_CPU_outcome_v1.json',dict(status='PASS_E353_CPU_REPLAY_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'STOP_E353_CPU_REPLAY',errors=errors,CPU_parent_seconds=time.monotonic()-start,original_CPU_handle_close=closed,automatic_retries=0,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0))
    print(json.dumps(dict(status='PASS_E353_CPU' if not errors else 'STOP_E353_CPU',binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
