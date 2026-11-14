# coding: utf-8
"""Independent exact readback of the existing E452 point; no repair/optimizer."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e400_composite_output_v1 import arrays
SOURCE='assets/verify_e453_repaired_point_v1.py'
NS='logs/e453_independent_repair_review_20261019';OUT=ROOT/NS
PRIOR='logs/e452_one_coordinate_floor_20261019'
SCOPE=PRIOR+'/next_CPU_independent_repair_review_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded independent artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');scope=read(SCOPE)
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E453_NONCE')==token['nonce'],'Original owned independent worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter maps/checkpoints')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.framework_free();c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Independent CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('numpy','scipy','torch','models','trainers') for k in sys.modules),'No numeric/ML framework, network or optimizer')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);candidate=read(scope['selected_candidate_binding']['path']);expected=read(scope['selected_exact_review_binding']['path'])
    x=candidate['coefficients'];xf=[F(v) for v in x];c.require(len(x)==23 and x==expected['coefficients'],'Exactly the existing archived E452 coefficient vector')
    A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1];factors={}
    for key in ('existing69_factor_binding','new14_factor_binding'):
        bank=arrays(scope[key]['path']);c.require(not set(bank)&set(factors),'Disjoint factor keys');factors.update(bank)
    lookup={r['primitive_index']:r for r in partial['rows']};raw_count=sum(r['family']=='raw_face' for r in model['primitive_rows'])
    c.require(len(lookup)==83 and raw_count==3060 and len(model['primitive_rows'])==5985 and 5985-83-raw_count==2842,'Original83/2842/3060 accounting')
    values=[];violations=[];negative=[];side_margins=[];coordinates=0
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            anchor=factors[f'anchor_residual_{i}'][1];J=factors[f'residual_jacobian_{i}'][1];terms=[]
            for k,base in enumerate(anchor):
                if k%256==0:budget()
                r=F(float(base))
                for j in range(23):r+=F(float(J[23*k+j]))*xf[j]
                terms.append(r*r)
            value=sum(terms,F(0))/lookup[i]['normalization_denominator'];coordinates+=len(anchor)
        else:
            value=F(row['base'])
            for j in range(23):value+=F(float(A[23*i+j]))*xf[j]
        values.append(value)
        if row['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=row['key'],value_float=float(value),unmodeled_curvature=True))
        for side,slack in ((2*i,F(D(row['upper_exact']))-value),(2*i+1,value-F(D(row['lower_exact'])))):
            side_margins.append((slack,side,row['key']))
            if slack<0:
                excess=-slack;violations.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    c.require(coordinates==321198 and len(side_margins)==11970 and violations==expected['violations'] and negative==expected['negative_unmodeled_affine_energies'],'All exact energy/affine values and original11970 sides independently checked')
    OR=[]
    for g in model['existential_obligations']:
        budget();bound=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];ge=g['operator']=='some_cell_ge'
        count=sum(v>=bound if ge else v<=bound for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    keyed={r['key']:r['index'] for r in model['primitive_rows']};raw=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[];decisions={}
    for g in model['native173_original_direct_guards']:
        budget();key=g['metric'];cap=F(g['original_native_cap']);kind=g['kind'];numeric=None
        if kind=='native_component_MSE':v=values[keyed[key]];ok=0<=v<=cap;numeric=float(v)
        elif kind=='native_absolute_amplitude_error':
            start,stop=g['span'];v=values[keyed[f'{g["amplitude_kind"]}/{g["group"]}/{start}:{stop}']];target=F(g['target_amplitude']);lo=max(F(0),target-cap);hi=target+cap;ok=v>=0 and lo*lo<=v<=hi*hi
            if v>=0:numeric=abs(math.sqrt(float(v))-g['target_amplitude'])
        elif kind=='native_maximum_adjacent_angle':
            vs=[values[r['index']] for r in model['primitive_rows'] if r['family']=='transition_energy' and key in r['lineage']['native_parent_metrics']];ok=bool(vs) and all(0<=v<=cap*cap for v in vs)
            if vs and all(v>=0 for v in vs):numeric=math.sqrt(float(max(vs)))
        else:
            c.require(kind=='native_absolute_face_extreme_error','Original native kind');vs=[values[r['index']] for r in raw if r['lineage']['channel_index'] in g['group_indices']];extreme=(min if g['extreme']=='min' else max)(vs);v=abs(extreme-F(g['target_extreme']));ok=v<=cap;numeric=float(v)
        decisions[key]=ok;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=ok,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=decisions[g['metric']]) for g in model['canonical42_original_direct_guards']]
    floors=[values[g['primitive_index']]>=F(g['original_floor']['required_raw_floor']) for g in model['original1440_floor_links']]
    passed=not violations and all(g['passed'] for g in OR) and all(decisions.values()) and all(floors)
    c.require(OR==expected['all_OR_groups'] and native==expected['all173_surrogate_native_guards'] and canonical==expected['canonical42_surrogate'] and sum(floors)==expected['passed_exact_floor1440'] and passed==expected['exact_mixed_surrogate_passed'],'Independent full173/42/1440/7OR decisions and diagnostics exactly match')
    c.require(expected['scientific_tolerance']==0 and len(native)==173 and len(canonical)==42 and len(floors)==1440 and sum(g['candidate_count'] for g in OR)==13680,'Original scientific gates preserved')
    start=read(scope['starting_solver_outcome_binding']['path']);cp=read(scope['starting_checkpoint_binding']['path'])['record'];scale=arrays(scope['original_scale_arrays_binding']['path']);sigma=float(scale['single_binary_coefficient_scale'][1][0]);changed=[j for j in range(23) if x[j]!=start['selected_coefficients'][j]]
    c.require(changed==[1] and sigma==.015625 and start['selected_z']==cp['z'] and start['selected_coefficients']==[z*sigma for z in cp['z']],'Original scale/start and one changed coordinate')
    m=candidate['construction'];c.require(F(x[1])==F(m['new_z'])*F(sigma) and m['margin_added']==0 and not m['bound_relaxed'],'No bound or scale relaxation')
    row=model['primitive_rows'][4313];lower=F(D(row['lower_exact']));a=F(float(A[4313*23+1]));old_value=values[4313]+a*(F(start['selected_coefficients'][1])-F(x[1]));neighbor=math.nextafter(m['new_z'],math.inf if a<0 else -math.inf);neighbor_value=values[4313]+a*F(sigma)*(F(neighbor)-F(m['new_z']))
    c.require(old_value<lower<=values[4313] and neighbor_value<lower,'Independent directed rounding readback, no construction')
    minimum=min(side_margins,key=lambda t:t[0]);full=save('independent_exact83_review_v1.json',dict(status='PASS_INDEPENDENT_FULL83_LOCAL_REVIEW' if passed else 'INDEPENDENT_FULL83_LOCAL_REVIEW_REJECTED',coefficients=x,exact_mixed_surrogate_passed=passed,violations=violations,negative_unmodeled_affine_energies=negative,all173_surrogate_native_guards=native,canonical42_surrogate=canonical,all_OR_groups=OR,passed_floor1440=sum(floors),all11970_sides_checked=True,smallest_unscaled_side=dict(original_side_index=minimum[1],key=minimum[2],slack_exact=pack(minimum[0])),raw_face_27_11_floor_slack_exact=pack(values[4313]-lower),all_original_scientific_gates_unchanged=True,scientific_tolerance=0,real_parameter_admitted=False,real_quality_reevaluated=False))
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E453_INDEPENDENT_REPAIRED_POINT_REVIEW',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,full_review_binding=full,exact_passed=passed,exact_failed_sides=len(violations),passed_native173=sum(decisions.values()),passed_canonical42=sum(g['mixed_surrogate_passed'] for g in canonical),passed_floor1440=sum(floors),passed_OR_groups=sum(g['passed'] for g in OR),original11970_sides_checked=True,OR_alternatives=13680,factor_coordinates=coordinates,old_point_values_or_derivatives_reused=False,parameter_map_open_attempts=attempts,new_coefficients=0,new_solver_calls=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh one independent E453 run');scope=read(SCOPE);old=read(PRIOR+'/CPU_plan_v1.json')
    from assets.finalize_e431_screen23_v1 import closed
    previous=read(scope['selected_CPU_outcome_binding']['path']);c.require(not previous['errors'] and closed(previous['owned_cleanup']),'Original repair resources closed')
    for snap in old['inputs']+old['sources']+old['protected']:c.verify(snap)
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Immutable next review scope')
    inputs=old['inputs']+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for k,b in scope.items() if k.endswith('_binding')]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E453_INDEPENDENT_REVIEW_ONLY',inputs=inputs,sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0,new_coefficients=0,new_proxy_points=0,new_GPU_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Independent parent210sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(v['rss_bytes'] for v in members.values())<2<<30,'Single independent worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E453_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Independent native resources closed')
    result=dict(status='PASS_E453_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E453_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
