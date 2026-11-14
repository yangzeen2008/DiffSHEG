"""Future one exact conditional witness extraction; no LP or parameter state."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,os,struct,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e518_empirical_reserve_screen_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c
NS='logs/e519_exact_empirical_reserve_witness_20261020';OUT=ROOT/NS
SOURCE='assets/execute_e519_exact_reserve_witness_v1.py'
PREP=p.NS


def read(path):return json.loads((ROOT/path).read_bytes())


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<1<<20,'Compact exact conditional witness artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E519_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original exact reserve-witness worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No exact witness children or network'))
    def budget():
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'Exact conditional witness90/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules),
                  'Exact witness standard library only; no optimizer, model or AD')
    for b in plan['input_bindings']:p.p.verify(b)
    previous=read(plan['screen_plan_binding']['path']);discovery=read(plan['discovery_binding']['path'])
    audit=read(plan['positive_support_binding']['path']);ids=discovery['support_indices']
    c.require(ids==audit['support_indices'] and len(ids)==14 and discovery['objective_float']>0,
              'One frozen positive fourteen-row support; no search or support changes')
    sides=read(previous['side_reserve_binding']['path'])['rows'];ors=read(previous['OR_reserve_binding']['path'])
    registry=read(previous['current_registry_binding']['path'])
    c.require(len(sides)==11970 and len(ors['alternatives'])==13680 and len(ors['groups'])==7
              and registry['point']['existing_direction_indices']==[6,21,9,20,1,13,2,10,4,22,0,16,3]
              and all(r['original_side_index']==i and r['primitive_index']==i//2 for i,r in enumerate(sides)),
              'Complete frozen original side order and thirteen E470 columns')
    def slopes(side):return [(1 if side%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][side//2]]
    matrix=[slopes(i)+[-F(sides[i]['exact_original_row_scale'])] for i in ids]
    rhs=[-F(sides[i]['exact_reserved_base_slack']) for i in ids]
    from assets.verify_e511_exact_affine_witness_v1 import solve
    answer=solve(matrix,rhs,budget);a=answer[:13];margin=answer[13]
    floats=json.loads(json.dumps([float(v) for v in a],allow_nan=False));blob=struct.pack('<13d',*floats)
    rounded=[F(v) for v in floats];errors=[x-y for x,y in zip(rounded,a)]
    witness=save('exact_and_serialized_empirical_reserve_coefficients_v1.json',dict(
        status='ONE_CONDITIONAL_AFFINE_COEFFICIENT_PROPOSAL_NOT_PARAMETER_POINT',
        derivative_point='E470',residual_observation_point='E515',current_existing_direction_indices=registry['point']['existing_direction_indices'],
        exact_coefficients=[str(x) for x in a],serialized_coefficients=floats,
        coefficient_bytes_hex=blob.hex(),coefficient_bytes_sha256=hashlib.sha256(blob).hexdigest(),
        exact_serialized_coefficients=[str(x) for x in rounded],exact_serialization_errors=[str(x) for x in errors],
        exact_uniform_conditional_margin=str(margin),uniform_conditional_margin_float=float(margin),
        active_original_side_indices=ids,exact_active_matrix=[[str(x) for x in r] for r in matrix],exact_active_rhs=[str(x) for x in rhs],
        exact_linear_systems_solved=1,new_parameter_coefficient_proposals=1,new_numerical_solver_calls=0,
        new_parameter_points=0,new_output_points=0,coefficients_applied=False,empirical_reserve_is_certified_error_bound=False))
    failed_exact=[];failed_serialized=[];hash_exact=hashlib.sha256();hash_serial=hashlib.sha256();max_loss=F(0);minimum=None;minimum_exact=None
    for i,r in enumerate(sides):
        if i%128==0:budget()
        g=slopes(i);b=F(r['exact_reserved_base_slack']);scale=F(r['exact_original_row_scale'])
        one=b+sum(x*y for x,y in zip(g,a));two=b+sum(x*y for x,y in zip(g,rounded))
        loss=sum(abs(x)*abs(y) for x,y in zip(g,errors))/scale;max_loss=max(max_loss,loss)
        if minimum_exact is None or one/scale<minimum_exact:minimum_exact=one/scale
        if minimum is None or two/scale<minimum:minimum=two/scale
        if one<0:failed_exact.append(i)
        if two<0:failed_serialized.append(i)
        hash_exact.update(('{}|{}\n'.format(i,one)).encode('ascii'))
        hash_serial.update(('{}|{}\n'.format(i,two)).encode('ascii'))
        c.require(one+F(r['exact_empirical_reserve'])==F(r['exact_original_base_slack'])+sum(x*y for x,y in zip(g,a)),
                  'Conditional and original side relation retained')
    groups=[];cursor=0
    for j,group in enumerate(ors['groups']):
        good_original_exact=good_conditional_exact=good_original_serial=good_conditional_serial=0
        for unused in range(group['candidate_count']):
            if cursor%256==0:budget()
            r=ors['alternatives'][cursor];cursor+=1
            c.require(r['group_index']==j,'Frozen original OR group order')
            sign=-1 if group['operator']=='some_cell_le' else 1
            g=[sign*F(v) for v in registry['primitive_plus_response_rows'][r['primitive_index']]]
            b=F(r['exact_reserved_base_slack']);reserve=F(r['exact_empirical_reserve'])
            one=b+sum(x*y for x,y in zip(g,a));two=b+sum(x*y for x,y in zip(g,rounded))
            good_conditional_exact+=one>=0;good_conditional_serial+=two>=0
            good_original_exact+=one+reserve>=0;good_original_serial+=two+reserve>=0
        groups.append(dict(metric=group['metric'],candidate_count=group['candidate_count'],
            original_exact_satisfied=good_original_exact,conditional_exact_satisfied=good_conditional_exact,
            original_serialized_satisfied=good_original_serial,conditional_serialized_satisfied=good_conditional_serial))
    guaranteed=margin-max_loss
    pass_conjunction=minimum_exact>=margin>0 and not failed_exact and not failed_serialized and minimum>=guaranteed>0
    pass_OR=len(groups)==7 and cursor==13680 and all(min(g[k] for k in (
        'original_exact_satisfied','conditional_exact_satisfied','original_serialized_satisfied','conditional_serialized_satisfied'))>0 for g in groups)
    checks=save('full_original_and_conditional_witness_checks_v1.json',dict(
        original_conjunctive_sides=11970,exact_conditional_failed_sides=failed_exact,serialized_conditional_failed_sides=failed_serialized,
        exact_conditional_check_sha256=hash_exact.hexdigest(),serialized_conditional_check_sha256=hash_serial.hexdigest(),
        hash_schema='ASCII original_side_index|exact_conditional_slack newline in original order',
        exact_maximum_scaled_scalar_rounding_loss=str(max_loss),exact_guaranteed_serialized_conditional_margin=str(guaranteed),
        minimum_serialized_conditional_scaled_slack_exact=str(minimum),OR_groups=groups,OR_alternatives=cursor,
        minimum_exact_conditional_scaled_slack=str(minimum_exact),
        exact_and_serialized_conditional_conjunction_passed=pass_conjunction,
        all_original_and_conditional_OR_groups_passed=pass_OR,original_scientific_bounds_unchanged=True,
        scalar_rounding_bound_not_parameter_or_network_error_bound=True))
    for b in plan['input_bindings']:p.p.verify(b)
    budget();save('CPU_result_v1.json',dict(status='CONDITIONAL_AFFINE_PROPOSAL_EXACT_AND_BINARY64_CHECKS_PASS_INDEPENDENT_REVIEW_PENDING'
        if pass_conjunction and pass_OR else 'EXACT_CONDITIONAL_PROPOSAL_NOT_ADMITTED',
        coefficient_binding=witness,checks_binding=checks,exact_linear_systems_solved=1,new_numerical_solver_calls=0,
        new_parameter_coefficient_proposals=1,new_parameter_points=0,new_output_points=0,new_GPU_calls=0,new_model_calls=0,
        current_actual_quality='169/173_UNCHANGED_NOT_FULLY_ACCEPTED',empirical_reserve_error_bound_certified=False,
        actual_network_feasibility_claim=False,optimizer_updates=0,CPU_seconds=time.monotonic()-began))


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh fixed-support exact proposal, no retry')
    scope=read(PREP+'/next_one_CPU_exact_reserve_witness_scope_v1.json')
    for b in scope['input_bindings']:p.p.verify(b)
    plan=read(scope['prepared_plan_binding']['path'])
    for b in plan['input_bindings']:p.p.verify(b)
    prior=read(plan['CPU_readiness_outcome_binding']['path']);c.require(not prior['errors'] and closed(prior['owned_cleanup']),'Previous CPU screen resources closed')
    OUT.mkdir();pb=save('CPU_plan_v1.json',plan)
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Exact proposal parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One exact proposal worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,E519_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Fixed-support exact coefficient proposal and checks finished')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Exact proposal native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_ONE_EXACT_CONDITIONAL_PROPOSAL' if not errors else 'STOP_EXACT_PROPOSAL_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Exact proposal and native resource closure completed')
    print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Explicit prepared --run only; this is not a GPU or model entry')
