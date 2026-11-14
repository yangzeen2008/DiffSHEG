"""CPU-only materialization of observed reserves and a future one-call screen."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e517_empirical_reserve_protocol_20261020';OUT=ROOT/NS
SOURCE='assets/prepare_e517_empirical_reserve_protocol_v1.py'
FUTURE='assets/execute_e518_empirical_reserve_screen_v1.py'
SCOPE='logs/e516_saved_fixed_correction_residuals_20261020/next_CPU_residual_margin_protocol_preparation_scope_v1.json'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen reserve preparation input '+b['path'])


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded exact empirical reserve artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_preparation_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E517_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_preparation_plan_v1.json')['binding']==token['plan_binding'],'Original reserve preparation worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No reserve preparation children or network'))
    def budget():
        c.require(time.monotonic()-began<60 and not (OUT/'STOP.json').exists(),'Reserve preparation60/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules),
                  'Reserve preparation uses exact standard library only, no optimizer')
    for b in plan['input_bindings']:verify(b)
    original=read(plan['original_execution_plan_binding']['path']);model=read(plan['model_binding']['path'])
    base=read(original['E470_details_binding']['path']);actual=read(plan['actual_details_binding']['path'])
    registry=read(original['current_registry_binding']['path']);contract=read(original['correction_coefficient_binding']['path'])
    a=[F(x) for x in contract['exact_serialized_coefficients']];rows=[];predictions=[];positive={};failed=[]
    diagnosis=read(plan['prior_residual_binding']['path'])
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        b=F(base['all5985_actual_values'][i]['value']);v=F(actual['all5985_actual_values'][i]['value'])
        d=[F(g) for g in registry['primitive_plus_response_rows'][i]];prediction=b+sum(g*x for g,x in zip(d,a));predictions.append(prediction)
        for offset,sign,name in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;bound=F(Decimal(definition[name]));s0=sign*(bound-b);sp=sign*(bound-prediction);s1=sign*(bound-v)
            reserve=max(F(0),sp-s1);tightened=s0-reserve;old=sp-reserve
            c.require(old==min(sp,s1) and reserve>=0 and tightened<=s0,'Exact full residual reserve, no scientific bound relaxation or double square addition')
            if old<0:failed.append(side)
            if reserve>0:positive[definition['family']]=positive.get(definition['family'],0)+1
            scale=F(max(1.0,abs(float(s0)),max(abs(float(g)) for g in d)))
            rows.append(dict(original_side_index=side,primitive_index=i,key=definition['key'],
                exact_original_base_slack=str(s0),exact_empirical_reserve=str(reserve),
                exact_reserved_base_slack=str(tightened),exact_original_row_scale=str(scale),
                exact_existing_fixed_witness_reserved_slack=str(old)))
    c.require(failed==[19,25,228,262] and len(rows)==11970,'Only four old-witness reserve violations retained')
    for r in diagnosis['failures']:
        c.require(F(rows[r['original_side_index']]['exact_empirical_reserve'])==F(r['exact_adverse_slack_error']),
                  'Observed complete adverse error used once, no additional feature-square reserve')
    cb=save('all11970_original_side_empirical_reserves_v1.json',dict(
        status='OBSERVED_ONE_POINT_RESERVES_NOT_CERTIFIED_ERROR_BOUNDS',rows=rows,
        original_scientific_bounds_unchanged=True,positive_reserve_count=sum(positive.values()),positive_reserves_by_family=positive,
        existing_fixed_witness_reserved_failed_sides=failed,original_current_point_for_derivatives='E470',
        observed_residual_point='E515',reserve_rule='max(0, old_fixed_witness_prediction_slack - observed_E515_slack)',
        square_terms_added_separately=False,coefficients_changed=False))
    alternatives=[];groups=[]
    for group_index,group in enumerate(model['existential_obligations']):
        budget();bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';count=0
        for i in group['candidate_primitive_indices']:
            b=F(base['all5985_actual_values'][i]['value']);v=F(actual['all5985_actual_values'][i]['value']);pv=predictions[i]
            s0=bound-b if le else b-bound;sp=bound-pv if le else pv-bound;s1=bound-v if le else v-bound
            reserve=max(F(0),sp-s1);old=sp-reserve;count+=old>=0
            alternatives.append(dict(group_index=group_index,primitive_index=i,exact_empirical_reserve=str(reserve),
                exact_original_base_slack=str(s0),exact_reserved_base_slack=str(s0-reserve),
                exact_existing_fixed_witness_reserved_slack=str(old)))
        groups.append(dict(metric=group['metric'],operator=group['operator'],candidate_count=len(group['candidate_primitive_indices']),
            existing_fixed_witness_reserved_satisfying_count=count,existing_fixed_witness_reserved_group_passed=count>0))
    ob=save('all13680_OR_alternative_empirical_reserves_v1.json',dict(
        status='ALL_OR_ALTERNATIVES_RETAINED_NO_FUTURE_WITNESS_SELECTION',groups=groups,alternatives=alternatives,
        original_OR_groups=7,OR_alternatives=13680,no_single_witness_selected=True))
    caps={g['metric']:g['original_native_cap'] for g in model['native173_original_direct_guards']}
    c.require(sum(actual['native']['profiles']['fixed_candidate'][k]<=v for k,v in caps.items())==169
              and not actual['E470_newly_failed_metrics'] and len(actual['E470_resolved_failed_metrics'])==6,
              'E515 actual169 passes, six gains and all regressions stay visible')
    for b in plan['input_bindings']:verify(b)
    budget();save('CPU_preparation_result_v1.json',dict(status='COMPLETE_EXACT_EMPIRICAL_RESERVE_PREPARATION_NO_SOLVE',
        side_reserve_binding=cb,OR_reserve_binding=ob,positive_side_reserve_count=sum(positive.values()),
        old_fixed_witness_reserved_failed_sides=failed,old_fixed_witness_reserved_OR_groups_passed=sum(g['existing_fixed_witness_reserved_group_passed'] for g in groups),
        all_original_native_caps_unchanged=True,E470_columns_not_E515_derivatives=True,empirical_reserve_is_certified_error_bound=False,
        observed_quality='169/173_40/42_1440/1440_7/7_OR_NOT_FULLY_ACCEPTED',
        CPU_seconds=time.monotonic()-began,new_solver_calls=0,new_GPU_calls=0,new_model_calls=0,new_AD_calls=0,
        new_parameter_points=0,new_output_points=0,new_coefficients=0,optimizer_updates=0))


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU empirical-reserve protocol preparation')
    scope=read(SCOPE);original=read(scope['input_bindings'][-1]['path']);physical=read(original['physical_plan_binding']['path'])
    cpu=read('logs/e515_fixed_correction_20261020/CPU_review_v1.json')
    inputs=scope['input_bindings']+[c.snapshot(SCOPE)['binding'],cpu['details_binding'],original['E470_details_binding'],
        original['current_registry_binding'],original['correction_coefficient_binding'],physical['inputs']['model']['binding'],original['platform_binding']]
    inputs += [c.snapshot(path)['binding'] for path in (SOURCE,FUTURE)]
    for b in inputs:verify(b)
    compile((ROOT/FUTURE).read_bytes(),FUTURE,'exec')
    OUT.mkdir();pb=save('CPU_preparation_plan_v1.json',dict(input_bindings=inputs,scope_binding=c.snapshot(SCOPE)['binding'],
        original_execution_plan_binding=scope['input_bindings'][-1],actual_details_binding=cpu['details_binding'],
        model_binding=physical['inputs']['model']['binding'],prior_residual_binding=scope['input_bindings'][0],
        future_source_binding=c.snapshot(FUTURE)['binding'],CPU_worker_seconds=60,CPU_owner_seconds=80,CPU_RSS_cap_bytes=1<<30,
        scope='Prepare exact per-side and per-OR-alternative empirical reserves only. No numerical solver, new coefficients, point, step, AD or model call.',automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'Reserve preparation parent80/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One reserve preparation worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,E517_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Complete exact reserve preparation')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Reserve preparation native resources not closed'))
    outcome=save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_RESERVE_PROTOCOL_PREPARATION' if not errors else 'STOP_RESERVE_PREPARATION_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Reserve preparation and native cleanup complete')
    result=read(NS+'/CPU_preparation_result_v1.json')
    save('prepared_one_reserve_screen_plan_v1.json',dict(status='PREPARED_ONE_CONDITIONAL_EMPIRICAL_RESERVE_PROOF_SEARCH',
        input_bindings=inputs+[result['side_reserve_binding'],result['OR_reserve_binding'],outcome],
        original_execution_plan_binding=scope['input_bindings'][-1],current_registry_binding=original['current_registry_binding'],
        side_reserve_binding=result['side_reserve_binding'],OR_reserve_binding=result['OR_reserve_binding'],
        CPU_readiness_outcome_binding=outcome,source_binding=c.snapshot(FUTURE)['binding'],
        original_derivative_point='E470',residual_observation_point='E515',scientific_bounds_unchanged=True,
        empirical_reserve_is_certified_error_bound=False,CPU_worker_seconds=90,CPU_owner_seconds=110,CPU_RSS_cap_bytes=1<<30,
        automatic_retries=0,protocol=dict(scipy_version='1.13.1',method='highs-ds',maximum_calls=1,
            options=dict(time_limit=20.0,maxiter=10000,presolve=True,dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9),
            variables='nonnegative proof multipliers only; no parameter coordinates',
            row_scale='Frozen original max(1,abs(E470 original slack),maxabs(E470 G)), never rescaled by reserves',
            column_scale='maxabs original row-scaled G, floor1e-12',
            objective='min sum(lambda*(original_base_slack-observed_reserve)/original_row_scale)',
            equalities='sum(lambda*G/row_scale/column_scale)=0 for13 columns; sum(lambda)=1',
            exact_admission='at most14 strictly positive support entries; original unscaled Fraction proof; all13 residuals0 and exact reserved weighted base<0',
            conclusion='Only conditional empirical-reserve13 model infeasibility; not original model or real-network infeasibility',
            no_negative_exact_proof_result='UNDECIDED; no feasible-point claim and no coefficient reconstruction',
            OR_handling='Keep all13680 strengthened alternatives; a negative conjunction proof excludes every OR extension, otherwise no witness is chosen')))
    print(json.dumps(dict(status='PASS_E517_RESERVE_PREPARATION_NO_SOLVE',positive_reserves=result['positive_side_reserve_count'])))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One CPU reserve-protocol preparation only')
