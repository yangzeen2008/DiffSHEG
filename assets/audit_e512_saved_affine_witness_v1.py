"""Owned independent exact verification of the existing E511 coefficient file.

No coefficient solve or numerical optimizer. Stream exact checks into hashes;
retain counts, failing indices and extremal rows instead of huge fraction tables.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import hashlib,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e510_thirteen_current_column_feasibility_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.audit_e273_single_real_field_precision_v1 import not_live
c=p.c
NS='logs/e512_independent_saved_affine_witness_20261020';OUT=ROOT/NS
SOURCE='assets/audit_e512_saved_affine_witness_v1.py'
PRIOR='logs/e511_exact_thirteen_column_affine_witness_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<1<<20,'Bounded compact exact verification artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E512_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original compact verification CPU worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No audit worker child or network'))
    def budget():
        c.require(time.monotonic()-began<60 and not (OUT/'STOP.json').exists(),'Independent exact verification60/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules),
                  'Independent exact check uses standard library only')
    for b in plan['input_bindings']:p.verify(b)
    search=read(plan['search_plan_binding']['path']);w=read(plan['existing_coefficient_binding']['path'])
    discovery=read(plan['discovery_binding']['path']);model=read(search['model_binding']['path'])
    registry=read(search['registry_binding']['path']);data=read(search['current_details_bindings'][-1]['path'])
    a=[F(x) for x in w['exact_affine_coefficients']];t=F(w['exact_uniform_scaled_margin'])
    indices=registry['point']['existing_direction_indices'];active=w['active_original_side_indices']
    c.require(len(a)==13 and indices==w['current_existing_direction_indices']
              and active==discovery['strictly_positive_support_indices'] and len(active)==14,
              'Only saved coefficient file and original fourteen support rows')
    all_hash=hashlib.sha256();failed=[];margin_failed=[];minimum=None;least_residual=None
    primitive_values=[];active_rows=[];restored=[];conj_count=0
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        current=data['primitive_rows'][i];v=F(current['value']);d=[F(x) for x in registry['primitive_plus_response_rows'][i]]
        c.require(current['index']==i and current['key']==definition['key'] and len(d)==13,'All original primitive keys and current13 slopes')
        delta=sum(x*y for x,y in zip(d,a));predicted=v+delta;primitive_values.append(predicted)
        for offset,sign,bound in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;limit=F(Decimal(definition[bound]));base=sign*(limit-v)
            slack=sign*(limit-predicted)
            c.require(base==F(data['physical_sides'][side]['current_exact_slack']),'Original exact current base')
            scale=F(max(1.0,abs(float(base)),max(abs(float(x)) for x in d)))
            residual=slack-scale*t;scaled=slack/scale;conj_count+=1
            all_hash.update(('{}|{}|{}\n'.format(side,slack,residual)).encode('ascii'))
            if slack<0:failed.append(side)
            if residual<0:margin_failed.append(side)
            if minimum is None or scaled<minimum['value']:minimum=dict(value=scaled,side=side,key=definition['key'])
            if least_residual is None or residual<least_residual:least_residual=residual
            if base<0:restored.append(dict(original_side_index=side,key=definition['key'],exact_current_slack=str(base),
                                          exact_affine_slack=str(slack),affine_slack_float=float(slack),satisfied=slack>=0))
            if side in active:
                j=active.index(side);matrix_row=[-sign*x for x in d]+[-scale]
                c.require(matrix_row==[F(x) for x in w['exact_active_matrix'][j]]
                          and -base==F(w['exact_active_rhs'][j])
                          and residual==0,'Independent original active equalities reconstructed and satisfied')
                active_rows.append(side)
    c.require(conj_count==11970 and len(primitive_values)==5985 and sorted(active_rows)==active,
              'All11970 sides and all14 original active equalities checked')
    or_hash=hashlib.sha256();groups=[];alt_count=0
    for group in model['existential_obligations']:
        bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';good=0;best=None
        for i in group['candidate_primitive_indices']:
            if alt_count%256==0:budget()
            slack=bound-primitive_values[i] if le else primitive_values[i]-bound
            or_hash.update(('{}|{}|{}\n'.format(group['metric'],i,slack)).encode('ascii'));alt_count+=1
            if slack>=0:good+=1
            if best is None or slack>best['value']:best=dict(value=slack,index=i)
        groups.append(dict(metric=group['metric'],operator=group['operator'],satisfied=good>0,
            satisfied_alternative_count=good,candidate_count=len(group['candidate_primitive_indices']),
            largest_exact_slack=str(best['value']),largest_slack_primitive_index=best['index']))
    c.require(len(groups)==7 and alt_count==13680,'Every original OR group and alternative visited')
    all_OR=all(r['satisfied'] for r in groups);strict=t>0 and not failed and not margin_failed
    for b in plan['input_bindings']:p.verify(b)
    original=read(search['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:c.verify(row)
    budget();save('independent_exact_witness_readback_v1.json',dict(
        status='PASS_EXACT_STORED_THIRTEEN_COLUMN_AFFINE_CONJUNCTION_AND_ALL_OR_WITNESS' if strict and all_OR else 'EXACT_SAVED_WITNESS_NOT_FULLY_FEASIBLE',
        existing_coefficient_binding=plan['existing_coefficient_binding'],current_existing_direction_indices=indices,
        current_columns=13,primitive_rows=5985,original_conjunctive_sides_checked=conj_count,
        active_original_side_indices=active,all_fourteen_original_active_equalities_exact=True,
        exact_uniform_scaled_margin=str(t),uniform_scaled_margin_float=float(t),strict_uniform_conjunction_witness=strict,
        exact_minimum_scaled_slack=str(minimum['value']),minimum_scaled_side_index=minimum['side'],minimum_scaled_key=minimum['key'],
        exact_minimum_margin_residual=str(least_residual),failed_original_side_indices=failed,failed_margin_side_indices=margin_failed,
        conjunction_exact_check_sha256=all_hash.hexdigest(),check_hash_schema='ASCII original_side_index|exact_affine_slack|exact_margin_residual newline, original order',
        all_eleven_current_failed_side_responses=restored,OR_groups=groups,OR_alternatives_checked=alt_count,
        OR_exact_check_sha256=or_hash.hexdigest(),OR_hash_schema='ASCII metric|primitive_index|exact_affine_slack newline, original group and candidate order',
        all_seven_original_OR_groups_satisfied=all_OR,full_original_primitive_affine_contract_satisfied=strict and all_OR,
        no_OR_selection_used_during_coefficient_extraction=True,original_bounds_or_tolerances_relaxed=False,
        no_coefficient_radius_imposed=True,coefficients_recomputed=False,coefficients_applied=False,
        derivative_error_bounds_certified=False,finite_parameter_point_verified=False,finite_nonlinear_feasibility_claim=False,
        no_actual_quality_improvement_claim=True,same_point_quality='163/173_UNCHANGED_REJECTED',
        original_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        new_solver_calls=0,exact_linear_systems_solved=0,new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,
        new_parameter_points=0,optimizer_updates=0,CPU_seconds=time.monotonic()-began))


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh independent verification of saved coefficients, no re-extraction')
    search=p.read(p.NS+'/CPU_plan_v1.json');prior=read(PRIOR+'/CPU_owned_outcome_v1.json')
    c.require(prior['status']=='STOP_EXACT_CPU_WITNESS_NO_RETRY' and prior['resources_closed']
              and closed(prior['owned_cleanup']) and 'Bounded exact witness artifact' in (ROOT/PRIOR/'CPU_stderr.txt').read_text('utf8'),
              'Previous stage stopped at export cap and resources closed, no prior admission')
    proc=prior['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    coefficient=c.snapshot(PRIOR+'/exact_affine_coefficient_witness_v1.json')['binding']
    result=p.read(p.NS+'/CPU_result_v1.json')
    inputs=search['input_bindings']+[c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],result['numerical_discovery_binding'],coefficient]
    inputs+=[c.snapshot(PRIOR+'/'+n)['binding'] for n in ('CPU_plan_v1.json','CPU_owned_outcome_v1.json','CPU_stderr.txt')]
    inputs+=[c.snapshot(SOURCE)['binding']]
    for b in inputs:p.verify(b)
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(
        scope='Independently check existing E511 coefficients by exact original-bound arithmetic. No search, coefficient extraction, parameter point or numerical optimizer; stream full side/OR rational checks to hashes and retain counts, failed indices and extrema.',
        input_bindings=inputs,search_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],
        discovery_binding=result['numerical_discovery_binding'],existing_coefficient_binding=coefficient,
        original_E511_process_exit_fact=fact,previous_export_cap_stop_not_scientific_failure=True,
        protocol=dict(arithmetic='Exact standard-library Fraction, independent base-plus-primitive-value reconstruction',
            checks='all14 active equalities, all11970 original conjunctive slacks and scaled margin, all13680 alternatives of seven OR groups',
            numerical_solver_calls=0,exact_linear_systems_solved=0,coefficient_recomputations=0,
            original_bound_relaxation=0,output_limit_per_artifact_bytes=1<<20,automatic_retries=0),
        CPU_worker_seconds=60,CPU_owner_seconds=80,CPU_RSS_cap_bytes=1<<30))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'Compact verification owner80/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One compact independent CPU worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,E512_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent complete saved-witness check completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Compact verification native resources not closed'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_INDEPENDENT_SAVED_WITNESS_CHECK' if not errors else 'STOP_COMPACT_VERIFICATION_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Independent compact verification and resource closure completed')
    r=read(NS+'/independent_exact_witness_readback_v1.json')
    print(json.dumps(dict(status=r['status'],margin=r['uniform_scaled_margin_float'],failed_sides=r['failed_original_side_indices'],
        OR_passed=r['all_seven_original_OR_groups_satisfied'])))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One independent saved-coefficient CPU verification only')
