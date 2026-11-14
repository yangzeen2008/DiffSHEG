"""Owned CPU scalar serialization and original affine-guard rounding check."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import hashlib,json,os,struct,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e510_thirteen_current_column_feasibility_v1 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c
NS='logs/e513_serialized_affine_witness_preparation_20261020';OUT=ROOT/NS
SOURCE='assets/prepare_e513_serialized_affine_witness_v1.py'
HELPER='assets/fixed_E470_affine_correction_e513_v1.py'
SCOPE='logs/e512_independent_saved_affine_witness_20261020/next_CPU_fixed_witness_finite_validation_preparation_scope_v1.json'


def read(path):return json.loads((ROOT/path).read_bytes())


def save(name,obj):
    raw=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<1<<20,'Compact serialization artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E513_NONCE')==token['nonce']
              and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original scalar CPU worker')
    sys.addaudithook(lambda event,args:c.require(event not in ('subprocess.Popen','socket.__new__'),'No scalar worker children or network'))
    def budget():
        c.require(time.monotonic()-began<60 and not (OUT/'STOP.json').exists(),'Scalar verification60/STOP')
        c.require(not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules),
                  'Scalar verification standard library only')
    for b in plan['input_bindings']:p.verify(b)
    scope=read(plan['scope_binding']['path']);w=read(scope['existing_coefficient_binding']['path'])
    search=read(plan['search_plan_binding']['path']);model=read(search['model_binding']['path'])
    registry=read(scope['current_thirteen_column_registry_binding']['path']);data=read(search['current_details_bindings'][-1]['path'])
    exact=[F(x) for x in w['exact_affine_coefficients']]
    floats=[float(x) for x in exact];blob=struct.pack('<13d',*floats)
    serialized=json.loads(json.dumps(floats,allow_nan=False))
    c.require(struct.pack('<13d',*serialized)==blob,'Canonical JSON roundtrip preserves every intended binary64 byte')
    rounded=[F(x) for x in serialized];errors=[x-y for x,y in zip(rounded,exact)]
    original_t=F(w['exact_uniform_scaled_margin']);predicted=[];failed=[];digest=hashlib.sha256()
    minimum=None;max_bound=F(0);restored=[];checks=0
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        v=F(data['primitive_rows'][i]['value']);d=[F(x) for x in registry['primitive_plus_response_rows'][i]]
        value=v+sum(x*y for x,y in zip(d,rounded));predicted.append(value)
        bound=sum(abs(x)*abs(y) for x,y in zip(d,errors))
        for offset,sign,limit_name in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;limit=F(Decimal(definition[limit_name]));base=sign*(limit-v);slack=sign*(limit-value)
            scale=F(max(1.0,abs(float(base)),max(abs(float(x)) for x in d)))
            scaled=slack/scale;loss=bound/scale;max_bound=max(max_bound,loss);checks+=1
            if minimum is None or scaled<minimum[0]:minimum=(scaled,side)
            if slack<0:failed.append(side)
            digest.update(('{}|{}|{}\n'.format(side,slack,bound)).encode('ascii'))
            if base<0:restored.append(dict(original_side_index=side,key=definition['key'],rounded_affine_slack_float=float(slack),satisfied=slack>=0))
    groups=[];alternatives=0;or_hash=hashlib.sha256()
    for group in model['existential_obligations']:
        budget();limit=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';good=0
        for i in group['candidate_primitive_indices']:
            slack=limit-predicted[i] if le else predicted[i]-limit
            or_hash.update(('{}|{}|{}\n'.format(group['metric'],i,slack)).encode('ascii'))
            good+=slack>=0;alternatives+=1
        groups.append(dict(metric=group['metric'],candidate_count=len(group['candidate_primitive_indices']),satisfied_count=good,passed=good>0))
    retained=original_t-max_bound
    passed=checks==11970 and not failed and retained>0 and minimum[0]>=retained and len(groups)==7 and alternatives==13680 and all(g['passed'] for g in groups)
    cb=save('serialized_coefficient_contract_v1.json',dict(
        status='SERIALIZED_BINARY64_WITNESS_ALL_ORIGINAL_AFFINE_GUARDS_PASS' if passed else 'SERIALIZED_BINARY64_WITNESS_NOT_ADMITTED',
        exact_source_coefficient_binding=scope['existing_coefficient_binding'],
        current_existing_direction_indices=registry['point']['existing_direction_indices'],
        coefficient_format='IEEE754_BINARY64_LITTLE_ENDIAN',serialized_coefficients=serialized,
        coefficient_bytes_hex=blob.hex(),coefficient_bytes_sha256=hashlib.sha256(blob).hexdigest(),
        exact_serialized_coefficients=[str(x) for x in rounded],exact_coefficient_errors=[str(x) for x in errors],
        scalar_JSON_roundtrip_bytes_preserved=True,serialized_affine_contract_passed=passed,
        exact_maximum_scaled_rounding_loss_bound=str(max_bound),maximum_scaled_rounding_loss_bound_float=float(max_bound),
        exact_guaranteed_retained_scaled_margin=str(retained),guaranteed_retained_scaled_margin_float=float(retained),
        exact_actual_minimum_scaled_slack=str(minimum[0]),actual_minimum_scaled_slack_float=float(minimum[0]),
        minimum_scaled_side_index=minimum[1],original_conjunctive_sides_checked=checks,failed_original_side_indices=failed,
        exact_side_check_sha256=digest.hexdigest(),side_hash_schema='ASCII side_index|exact_rounded_affine_slack|exact_unscaled_coefficient_rounding_bound newline in original order',
        OR_groups=groups,OR_alternatives_checked=alternatives,OR_check_sha256=or_hash.hexdigest(),
        OR_hash_schema='ASCII metric|primitive_index|exact_rounded_affine_slack newline, original order',
        all_eleven_current_failed_sides=restored,original_bounds_or_tolerances_relaxed=False,
        scalar_rounding_only_not_parameter_product_sum_or_network_error_bound=True,
        coefficients_applied=False,actual_finite_point_verified=False,new_solver_calls=0,new_parameter_points=0))
    for b in plan['input_bindings']:p.verify(b)
    budget();save('CPU_result_v1.json',dict(status='COMPLETE_FIXED_BINARY64_SERIALIZATION_CPU_PREPARATION' if passed else 'STOP_SERIALIZED_WITNESS_NOT_READY',
        serialized_coefficient_contract_binding=cb,original_conjunctive_sides=checks,OR_alternatives=alternatives,
        serialized_affine_contract_passed=passed,CPU_seconds=time.monotonic()-began,
        no_new_coefficient_solve=True,new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,
        new_solver_calls=0,new_parameter_points=0,optimizer_updates=0,same_point_quality='163/173_UNCHANGED_REJECTED'))


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh fixed scalar verification, no retry')
    scope=read(SCOPE);search=p.read(p.NS+'/CPU_plan_v1.json')
    for key,b in scope.items():
        if key.endswith('_binding'):p.verify(b)
    inputs=search['input_bindings']+[c.snapshot(SCOPE)['binding'],c.snapshot(p.NS+'/CPU_plan_v1.json')['binding']]
    inputs += [b for k,b in scope.items() if k.endswith('_binding')]
    inputs += [c.snapshot(x)['binding'] for x in (SOURCE,HELPER,'assets/fixed_parameter_combination_e466_v1.py')]
    for b in inputs:p.verify(b)
    compile((ROOT/HELPER).read_bytes(),HELPER,'exec')
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(scope_binding=c.snapshot(SCOPE)['binding'],input_bindings=inputs,
        search_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],construction_helper_binding=c.snapshot(HELPER)['binding'],
        protocol=dict(serialization='exact rational -> correctly rounded Python binary64 -> JSON -> identical packed <13d bytes',
            coefficient_changes='fixed nearest binary64 serialization only, no refit, rescale or solve',
            proof='exact original11970 affine sides, all13680 alternatives of seven OR groups, L1 coefficient-rounding bound for every side',
            guaranteed_margin='original exact t minus maximum(sum(abs(G_j)*abs(serialized_a_j-exact_a_j))/original_row_scale)',
            scalar_bound_covers_actual_parameter_products_and_sums=False,helper_is_source_preparation_only=True,
            actual_parameter_point_construction=False,automatic_retries=0),
        CPU_worker_seconds=60,CPU_owner_seconds=80,CPU_RSS_cap_bytes=1<<30))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'Serialization owner80/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<1<<30,'One scalar worker/1GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,E513_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Fixed scalar serialization and original-guard verification completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Scalar CPU resources not closed'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_SCALAR_CPU_PREPARATION' if not errors else 'STOP_SCALAR_PREPARATION_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,peak_RSS_bytes=peak,owner_seconds=time.monotonic()-began))
    c.require(not errors,'Scalar CPU preparation and native resources closed')
    print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('One CPU scalar preparation only')
