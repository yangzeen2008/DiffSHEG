"""Bounded CPU-only exact feasibility obstruction for five measured columns.

Enumerate six-row circuits among eleven currently failed conjunctive guards.
Proof multipliers are not parameter coefficients. No optimizer, model or AD.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import combinations
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
from assets.finalize_e400_composite_output_v1 import arrays
NS='logs/e486_five_current_column_feasibility_20261020';OUT=ROOT/NS
SOURCE='assets/analyze_e486_five_current_column_feasibility_v1.py'
PREVIOUS='logs/e485_same_point_direction01_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen CPU input '+b['path'])


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded CPU artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def det(matrix):
    rows=[row[:] for row in matrix];value=F(1);dimension=len(rows)
    for column in range(dimension):
        pivot=next((i for i in range(column,dimension) if rows[i][column]),None)
        if pivot is None:return F(0)
        if pivot!=column:rows[pivot],rows[column]=rows[column],rows[pivot];value=-value
        diagonal=rows[column][column];value*=diagonal
        for i in range(column+1,dimension):
            ratio=rows[i][column]/diagonal
            rows[i]=[a-ratio*b for a,b in zip(rows[i],rows[column])]
    return value


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E486_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original owned CPU proof worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU worker children or network'))
    def budget():
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'CPU proof90 seconds/STOP')
        c.framework_free()
    for b in plan['input_bindings']:verify(b)
    current=read(plan['registry_binding']['path']);model=read(plan['model_binding']['path'])
    data=[read(b['path']) for b in plan['current_details_bindings']]
    c.require(current['point']['existing_direction_indices']==[6,21,9,20,1],'Only current measured columns')
    failed=[];slopes=[];slacks=[]
    for i,row in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        p=[d['primitive_rows'][i] for d in data];v=p[0]['value']
        c.require(all(r['index']==i and r['key']==row['key'] and r['value']==v for r in p)
                  and [r['plus_derivative'] for r in p]==current['primitive_plus_response_rows'][i], 'All5985 current registry responses and exact common base')
        for offset,sign,bound in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;s=sign*(F(Decimal(row[bound]))-F(v));g=[-sign*F(r['plus_derivative']) for r in p]
            c.require(all(d['physical_sides'][side]['original_side_index']==side
                          and F(d['physical_sides'][side]['current_exact_slack'])==s
                          and F(d['physical_sides'][side]['plus_slack_derivative'])==g[j]
                          and d['physical_sides'][side]['failed']==(s<0) for j,d in enumerate(data)), 'All11970 original exact sides and five current responses')
            if s<0:
                failed.append(dict(original_side_index=side,key=row['key'],current_exact_slack=str(s),
                    exact_slack_derivatives=[str(x) for x in g],slack_derivatives=[float(x) for x in g]))
                slopes.append(g);slacks.append(s)
    c.require(len(failed)==11,'All eleven failed conjunctive sides retained')
    for i,guard in enumerate(model['native173_original_direct_guards']):
        p=[d['native_rows'][i] for d in data]
        c.require(all(r['metric']==guard['metric'] and r['original_cap']==guard['original_native_cap']
                      and r['current_E470_value']==p[0]['current_E470_value'] and r['current_passed']==p[0]['current_passed'] for r in p)
                  and [r['plus_derivative'] for r in p]==current['native_plus_response_rows'][i]
                  and [r['minus_derivative'] for r in p]==current['native_minus_response_rows'][i], 'All173 native bases/caps/signed current columns preserved')
    cursor=0
    for group in model['existential_obligations']:
        for i in group['candidate_primitive_indices']:
            if cursor%256==0:budget()
            value=F(data[0]['primitive_rows'][i]['value']);bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le'
            s=bound-value if le else value-bound
            for j,d in enumerate(data):
                a=d['OR_alternatives'][cursor];g=F(current['primitive_plus_response_rows'][i][j])*(-1 if le else 1)
                c.require(a['primitive_index']==i and a['metric']==group['metric'] and F(a['exact_slack'])==s
                          and a['satisfied']==(s>=0) and F(a['plus_slack_derivative'])==g,'All original13680 OR alternatives retained; no witness chosen')
            cursor+=1
    c.require(cursor==13680,'Original existential coverage')
    certificates=[];enumerated=0
    for ids in combinations(range(11),6):
        budget();enumerated+=1
        raw=[F((-1)**i)*det([slopes[ids[j]] for j in range(6) if j!=i]) for i in range(6)]
        if all(x<=0 for x in raw):raw=[-x for x in raw]
        if not(all(x>=0 for x in raw) and sum(raw)>0):continue
        w=[x/sum(raw) for x in raw];residuals=[sum(w[i]*slopes[ids[i]][j] for i in range(6)) for j in range(5)]
        rhs=sum(w[i]*slacks[ids[i]] for i in range(6))
        c.require(residuals==[F(0)]*5,'Exact five-column annihilator')
        if rhs<0:
            certificates.append(dict(original_side_indices=[failed[i]['original_side_index'] for i in ids],
                exact_nonnegative_multipliers=[str(x) for x in w],multiplier_floats=[float(x) for x in w],
                exact_column_residuals=[str(x) for x in residuals],exact_weighted_base_slack=str(rhs),weighted_base_slack_float=float(rhs)))
    c.require(enumerated==462 and len(certificates)>0,'Exhaustive six-row search found a stored-model obstruction')
    selected=certificates[0] # Fixed rule: lexicographically first ascending side tuple; no best-margin tuning.
    selected['rows']=[r for r in failed if r['original_side_index'] in selected['original_side_indices']]
    cb=save('exact_six_failed_sides_five_current_columns_obstruction_v1.json',dict(
        status='EXACT_INFEASIBILITY_OF_STORED_FIVE_COLUMN_CURRENT_AFFINE_MODEL',registry_binding=plan['registry_binding'],
        current_existing_direction_indices=[6,21,9,20,1],selection_rule='Lexicographically first ascending six-side tuple with nonnegative exact annihilator and negative exact base slack.',
        selected_certificate=selected,six_side_subsets_enumerated=enumerated,obstructing_six_side_subsets=len(certificates),
        all_obstructing_six_side_certificates=certificates,
        proof='Every feasible correction in the five measured coordinates would satisfy the six selected conjunctive affine slack inequalities. Their exact nonnegative weighted sum has zero derivative in all five columns and negative base slack, a contradiction. Hence the full conjunction, with or without any OR choice or coefficient radius, is infeasible in this stored affine model.',
        inference='A necessary conjunctive subset is inconsistent; the full11970-side and7-OR model cannot be feasible. No OR witness or mixed old column is needed for this proof.',
        no_conclusion_if_no_six_side_certificate_were_found=True,exact_for_stored_Float64_coefficients_only=True,
        true_network_derivative_error_bounds_certified=False,global_nonlinear_infeasibility_claim=False,
        finite_step_infeasibility_claim=False,proof_multipliers_are_not_loss_weights_or_parameter_coefficients=True,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    # Old data may rank a next measurement, but never fills a current column.
    old=arrays(plan['old_response_binding']['path']);response=old['primitive_response'][1]
    weights=[F(x) for x in selected['exact_nonnegative_multipliers']];projections=[]
    for j in range(23):
        value=sum(weights[k]*(1 if side%2 else -1)*F(response[(side//2)*23+j])
                  for k,side in enumerate(selected['original_side_indices']))
        projections.append(dict(existing_direction_index=j,old_anchor_weighted_slack_slope_exact=str(value),
            old_anchor_weighted_slack_slope=float(value),current_column_available=j in (6,21,9,20,1)))
    unknown=[r for r in projections if not r['current_column_available']]
    best=max(unknown,key=lambda r:abs(F(r['old_anchor_weighted_slack_slope_exact'])))
    selection=save('remaining18_old_projection_measurement_selection_v1.json',dict(
        status='OLD_ANCHOR_PRIORITY_ONLY_CURRENT_RESPONSE_UNKNOWN',certificate_binding=cb,all23_old_projections=projections,
        selection_rule='Largest absolute projection among the18 existing columns not yet measured at E470; ties keep ascending original index.',
        selected_existing_direction_index=best['existing_direction_index'],selected_old_projection=best,
        no_old_column_inserted_into_current_registry=True,no_parameter_coefficient_or_step_selected=True))
    catalog=read(plan['catalog_binding']['path']);idx=best['existing_direction_index'];original=read(plan['original_execution_plan_binding']['path'])
    save('next_CPU_existing_direction_preparation_scope_v1.json',dict(
        status='PREPARE_ONE_EXISTING_DIRECTION_ONLY_AFTER_CURRENT_FIVE_COLUMN_EXACT_OBSTRUCTION',
        scope='CPU preparation/replay for one existing direction at unchanged E470. The five-current-column exact obstruction justifies seeking more measured information rather than solving or generating a doomed affine correction. Old projection selects only an unknown measurement; no global nonlinear claim. Preserve original point, raw sign and positive existing orientation, primal/response/resource checks. Any actual GPU JVP is a distinct single case after preparation and resource gates; existing user time authorization persists. No training, new direction, parameter point, default inference, holdout or automatic retry.',
        certificate_binding=cb,selection_binding=selection,current_five_column_registry_binding=plan['registry_binding'],
        selected_existing_direction=catalog['directions'][idx],existing_orientation=1,
        original_normalized_direction_named_digest=original['normalized_direction_named_digests'][idx],
        input_bindings=[plan['registry_binding'],plan['current_admission_binding']],
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0))
    for b in plan['input_bindings']:verify(b)
    budget();save('CPU_result_v1.json',dict(status='COMPLETE_EXACT_FIVE_CURRENT_COLUMN_OBSTRUCTION_CPU_ONLY',
        certificate_binding=cb,selection_binding=selection,CPU_seconds=time.monotonic()-began,
        current_existing_columns=[6,21,9,20,1],original_native_rows=173,original_exact_sides=11970,original_OR_alternatives=13680,
        failed_side_count=11,six_side_subsets_enumerated=enumerated,obstructing_six_side_subsets=len(certificates),
        next_existing_direction_index=idx,same_point_quality='163/173_UNCHANGED_REJECTED',
        new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh E486 CPU proof only')
    original=read(PREVIOUS+'/execution_plan_v1.json');comparison=read(PREVIOUS+'/five_current_columns_comparison_result_v1.json')
    accepted=c.snapshot(PREVIOUS+'/next_CPU_five_current_column_feasibility_scope_v1.json')['binding']
    verify(accepted)
    accepted_scope=read(accepted['path'])
    c.require(accepted_scope['registry_binding']==comparison['registry_binding'] and accepted_scope['current_existing_direction_indices']==[6,21,9,20,1],'Accepted five-column CPU assessment')
    physical=read(original['physical_plan_binding']['path']);admission=c.snapshot(PREVIOUS+'/independent_five_column_extensions_readback_v1.json')['binding']
    details=[]
    for ns in ('logs/e475_same_point_direction06_20261020','logs/e477_same_point_direction21_20261020','logs/e479_same_point_direction09_20261020','logs/e482_same_point_direction20_20261020',PREVIOUS):
        for phase in ('GPU','CPU'):
            o=read(ns+'/'+phase+'_owned_phase_outcome_v1.json');c.require(not o['errors'] and closed(o['owned_cleanup']),'All previous owned phases closed')
        details.append(read(ns+'/CPU_review_v1.json')['details_binding'])
    inputs=[accepted,comparison['registry_binding'],admission,physical['inputs']['model']['binding'],physical['inputs']['arrays']['binding'],
        original['direction_catalog_binding'],c.snapshot(PREVIOUS+'/execution_plan_v1.json')['binding'],c.snapshot(SOURCE)['binding']]+details
    for b in inputs:verify(b)
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(scope='CPU-only exact arithmetic feasibility analysis of five measured columns, no solver or parameter coefficient selection.',accepted_scope_binding=accepted,
        input_bindings=inputs,registry_binding=comparison['registry_binding'],current_admission_binding=admission,
        model_binding=physical['inputs']['model']['binding'],old_response_binding=physical['inputs']['arrays']['binding'],
        catalog_binding=original['direction_catalog_binding'],original_execution_plan_binding=c.snapshot(PREVIOUS+'/execution_plan_v1.json')['binding'],
        current_details_bindings=details,CPU_worker_seconds=90,CPU_owner_seconds=110,CPU_RSS_cap_bytes=1<<30,
        six_side_search_count=462,selection_rule='First lexicographic exact obstruction',automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU proof parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One CPU proof worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,E486_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Complete exact CPU proof')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='CPU proof native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='PASS_E486_EXACT_CPU_PROOF_RESOURCES_CLOSED' if not errors else 'STOP_E486_CPU_PROOF_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'CPU proof and closure completed');print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One CPU exact proof only')
