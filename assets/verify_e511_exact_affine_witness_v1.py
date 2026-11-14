"""One owned CPU exact affine-witness extraction from E510's saved support.

Computes thirteen stored-model coefficients by exact elimination. This is a
separate stage, not a retry of E510's one LP. No parameter point is constructed.
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e510_thirteen_current_column_feasibility_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c
NS='logs/e511_exact_thirteen_column_affine_witness_20261020';OUT=ROOT/NS
SOURCE='assets/verify_e511_exact_affine_witness_v1.py'


def read(path):return json.loads((ROOT/path).read_bytes())


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<12<<20,'Bounded exact witness artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def solve(matrix,rhs,budget):
    a=[r[:]+[v] for r,v in zip(matrix,rhs)];n=len(a)
    c.require(all(len(r)==n+1 for r in a),'Exactly fourteen affine primal-dual unknowns')
    for j in range(n):
        budget();pivot=next((i for i in range(j,n) if a[i][j]),None)
        c.require(pivot is not None,'Saved positive support determines unique exact affine witness')
        a[j],a[pivot]=a[pivot],a[j];d=a[j][j];a[j]=[x/d for x in a[j]]
        for i in range(n):
            if i!=j:
                ratio=a[i][j];a[i]=[x-ratio*y for x,y in zip(a[i],a[j])]
    answer=[r[-1] for r in a]
    c.require(all(sum(v*x for v,x in zip(r,answer))==b for r,b in zip(matrix,rhs)),
              'Every original exact active equality holds')
    return answer


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E511_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original owned exact witness worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No exact worker child or network'))
    def budget():
        c.require(time.monotonic()-began<60 and not (OUT/'STOP.json').exists(),'Exact witness60 seconds/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules),
                  'Exact witness only standard library, no numerical solver or model framework')
    for b in plan['input_bindings']:p.verify(b)
    prior=read(plan['search_plan_binding']['path']);discovery=read(plan['discovery_binding']['path'])
    model=read(prior['model_binding']['path']);registry=read(prior['registry_binding']['path'])
    data=read(prior['current_details_bindings'][-1]['path'])
    indices=registry['point']['existing_direction_indices'];ids=discovery['strictly_positive_support_indices']
    c.require(len(indices)==13 and len(ids)==14 and discovery['objective_float']>0 and discovery['solver_success'],
              'Fourteen saved active rows of the positive thirteen-column numerical search')
    G=[];slacks=[];scales=[]
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        primitive=data['primitive_rows'][i]
        c.require(primitive['index']==i and primitive['key']==definition['key'],'Original primitive order')
        v=F(primitive['value']);d=[F(x) for x in registry['primitive_plus_response_rows'][i]]
        c.require(len(d)==13,'All thirteen stored actual current responses')
        for offset,sign,bound in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;s=sign*(F(Decimal(definition[bound]))-v);g=[-sign*x for x in d]
            c.require(F(data['physical_sides'][side]['current_exact_slack'])==s,'Original exact current slack')
            G.append(g);slacks.append(s)
            # Exactly recover the numerical discovery's Float64 row scale;
            # its stored value is used as an exact rational scaling constant.
            scales.append(F(max(1.0,abs(float(s)),max(abs(float(x)) for x in g))))
    c.require([float(scales[i]) for i in ids]==discovery['support_row_scales'],'Original row scaling recovered without NumPy')
    active=[G[i]+[-scales[i]] for i in ids]
    answer=solve(active,[-slacks[i] for i in ids],budget)
    coefficients=answer[:13];margin=answer[13]
    witness=save('exact_affine_coefficient_witness_v1.json',dict(
        status='EXACT_LINEAR_SYSTEM_SOLUTION_NOT_PARAMETER_POINT',current_existing_direction_indices=indices,
        exact_affine_coefficients=[str(x) for x in coefficients],coefficient_floats=[float(x) for x in coefficients],
        exact_uniform_scaled_margin=str(margin),uniform_scaled_margin_float=float(margin),
        active_original_side_indices=ids,exact_active_matrix=[[str(x) for x in r] for r in active],
        exact_active_rhs=[str(-slacks[i]) for i in ids],
        coefficient_equation='s_i + G_i dot a = row_scale_i*t on the fourteen saved support rows',
        coefficients_computed=True,parameter_point_materialized=False,coefficients_applied_to_parameters=False,
        new_numerical_solver_calls=0,exact_linear_systems_solved=1,optimizer_updates=0))
    failed=[];checks=[];minimum=None;minimum_residual=None
    for side,(g,s,r) in enumerate(zip(G,slacks,scales)):
        if side%128==0:budget()
        actual=s+sum(x*y for x,y in zip(g,coefficients));residual=actual-r*margin
        scaled=actual/r
        if minimum is None or scaled<minimum[0]:minimum=(scaled,side)
        if minimum_residual is None or residual<minimum_residual:minimum_residual=residual
        if actual<0:failed.append(side)
        checks.append(dict(original_side_index=side,exact_affine_slack=str(actual),
                           exact_scaled_slack=str(scaled),exact_margin_residual=str(residual)))
    sides_binding=save('all11970_exact_affine_side_checks_v1.json',dict(rows=checks,
        failed_original_side_indices=failed,exact_minimum_scaled_slack=str(minimum[0]),minimum_scaled_side_index=minimum[1],
        exact_minimum_uniform_margin_residual=str(minimum_residual),all_sides_satisfied=not failed,
        exact_uniform_margin_certified=margin>0 and minimum_residual>=0))
    primitives=[F(r['value'])+sum(F(v)*a for v,a in zip(ds,coefficients))
                for r,ds in zip(data['primitive_rows'],registry['primitive_plus_response_rows'])]
    groups=[];alternatives=[]
    for group in model['existential_obligations']:
        budget();bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';good=[]
        for i in group['candidate_primitive_indices']:
            slack=bound-primitives[i] if le else primitives[i]-bound
            alternatives.append(dict(metric=group['metric'],primitive_index=i,exact_affine_slack=str(slack),satisfied=slack>=0))
            if slack>=0:good.append(i)
        groups.append(dict(metric=group['metric'],operator=group['operator'],satisfied=bool(good),
                           satisfied_alternative_count=len(good),candidate_count=len(group['candidate_primitive_indices'])))
    or_binding=save('all13680_exact_affine_OR_checks_v1.json',dict(groups=groups,alternatives=alternatives,
        all_seven_OR_groups_satisfied=all(r['satisfied'] for r in groups),no_OR_witness_used_during_extraction=True))
    all_OR=all(r['satisfied'] for r in groups);strict=margin>0 and minimum_residual>=0 and not failed
    for b in plan['input_bindings']:p.verify(b)
    budget();save('CPU_result_v1.json',dict(
        status='EXACT_STORED_AFFINE_CONJUNCTION_AND_ALL_OR_WITNESS' if strict and all_OR else 'EXACT_WITNESS_READBACK_NOT_FULLY_ADMITTED',
        coefficient_witness_binding=witness,original_side_checks_binding=sides_binding,OR_checks_binding=or_binding,
        current_existing_direction_indices=indices,original_conjunctive_sides=11970,OR_groups=7,OR_alternatives=len(alternatives),
        exact_uniform_scaled_margin=str(margin),uniform_scaled_margin_float=float(margin),
        all_original_affine_conjunctive_sides_satisfied=not failed,strict_uniform_conjunction_witness=strict,
        all_original_affine_OR_groups_satisfied=all_OR,failed_original_side_indices=failed,
        failed_OR_groups=[r['metric'] for r in groups if not r['satisfied']],
        original_bounds_or_tolerances_relaxed=False,coefficient_radius_imposed=False,
        only_for_stored_primitive_affine_model=True,true_derivative_error_bounds_certified=False,
        finite_parameter_point_verified=False,finite_nonlinear_feasibility_claim=False,
        same_point_quality='163/173_UNCHANGED_REJECTED',new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,
        new_numerical_solver_calls=0,exact_linear_systems_solved=1,new_parameter_points=0,optimizer_updates=0,
        CPU_seconds=time.monotonic()-began))


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh exact support-readback stage, no retry')
    prior=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_search_classification_v1.json')
    c.require(audit['full_model_feasible'] is None and result['status'].startswith('UNDECIDED'),
              'Numerical positive search has not been promoted to exact admission')
    inputs=prior['input_bindings']+[c.snapshot(p.NS+'/'+name)['binding'] for name in (
        'CPU_plan_v1.json','CPU_result_v1.json','independent_search_classification_v1.json','CPU_owned_outcome_v1.json')]
    inputs+=[result['numerical_discovery_binding'],c.snapshot(SOURCE)['binding']]
    for b in inputs:p.verify(b)
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(
        scope='Extract one exact stored primitive-affine coefficient witness from the fourteen saved E510 support rows; verify all11970 original conjunctive sides and all13680 alternatives of seven OR groups. This computes thirteen affine coefficients but never materializes or applies a parameter point. Separate stage, no E510 retry or second numerical optimizer.',
        input_bindings=inputs,search_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],
        discovery_binding=result['numerical_discovery_binding'],
        protocol=dict(active_rows='All fourteen strictly positive saved E510 support entries, unchanged',
            unknowns='thirteen affine coefficients a plus uniform row-scaled margin t',
            equalities='s_i+G_i*a-row_scale_i*t=0 for each saved support row',
            arithmetic='Exact Fraction Gaussian elimination with exact active equality readback',
            acceptance='All11970 exact affine slacks>=0, t>0, every slack>=row_scale*t, all seven OR groups have at least one nonnegative original alternative',
            numerical_solver_calls=0,exact_linear_systems=1,original_bound_relaxation=0,automatic_retries=0),
        CPU_worker_seconds=60,CPU_owner_seconds=80,CPU_RSS_cap_bytes=1<<30))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'Exact witness parent80/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One exact CPU worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,E511_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Exact witness extraction and complete original-condition readback finished')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Exact CPU native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_EXACT_CPU_WITNESS_READBACK' if not errors else 'STOP_EXACT_CPU_WITNESS_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Exact CPU witness and resource closure completed')
    print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One owned exact CPU support readback only')
