# coding: utf-8
"""Read-only provenance and omitted-remainder audit of the saved E431 coefficients."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D, localcontext
import collections, json, math, os, subprocess, sys, time, uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e400_composite_output_v1 import arrays
from assets.consolidate_e409_affine21_v1 import selectors, observed
NS='logs/e432_candidate_geometry_audit_20261018';OUT=ROOT/NS
SOURCE='assets/audit_e432_candidate_geometry_v1.py'
PRE='logs/e431_retained_screen23_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator))
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E432_NONCE')==token['nonce'],'Owned CPU worker')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No parameter/model archive opens')
    sys.addaudithook(audit)
    def budget():
        c.framework_free()
        c.require(time.monotonic()-began<90 and not (OUT/'STOP.json').exists(),'CPU90sec/STOP')
        c.require(not any(n.split('.')[0] in ('scipy','torch') for n in sys.modules),'No solver or AD')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(PRE+'next_CPU_screen23_information_scope_v1.json')
    model=read(scope['model_binding']['path']);subset=read(scope['subset_binding']['path'])
    old=read(scope['returned_screen_review_binding']['path']);x=[F(v) for v in old['coefficients']]
    primary=read(PRE+'LP_1_result_v1.json');c.require(primary['x']==old['coefficients'],'Unchanged actual solver coefficients')
    data=arrays(scope['arrays_binding']['path']);A=data['primitive_response'][1];C=data['conjunctive_matrix'][1]
    kept=set(subset['retained_side_indices']);negative_ids={r['primitive_index'] for r in old['negative_primitive_predictions']}
    bad_sides={r['original_side_index'] for r in old['retained_side_violations']}
    selected_ids=negative_ids|{i//2 for i in bad_sides}
    rows={i:model['primitive_rows'][i] for i in selected_ids};slope_checks=0;report_bindings=[]
    registry=read(scope['admitted23_registry_binding']['path'])
    for j,entry in enumerate(registry['original_column_reports']):
        budget();b=entry['binding'];c.require(entry['index']==j and c.snapshot(b['path'],budget)['binding']==b,'Ordered actual report SHA')
        s=selectors(read(b['path']))
        for i,row in rows.items():
            base,slope=observed(row,s)
            c.require(float(base).hex()==row['base'].hex() and float(slope).hex()==A[i*23+j].hex(),'Original base and actual slope bits')
            slope_checks+=1
        report_bindings.append(b)
    native={r['metric']:r for r in model['native173_original_direct_guards']}
    target={r['metric']:r for r in model['retained_two_local_targets']}
    boundary=[];negative=[];predictions=[];all_violations=[]
    with localcontext() as ctx:
        ctx.prec=240
        for i,row in enumerate(model['primitive_rows']):
            if i%64==0:budget()
            change=sum((F(A[i*23+j])*x[j] for j in range(23)),F(0));base=F(row['base']);value=base+change;predictions.append(value)
            for side,sign in ((2*i,1),(2*i+1,-1)):
                c.require(all(F(C[side*23+j])==sign*F(A[i*23+j]) for j in range(23)),'Original side signs')
                residual=sign*change-F(D(model['conjunctive_rhs_exact'][side]))
                if side in kept and residual>0:all_violations.append(side)
                if side not in bad_sides:continue
                family=row['family'];line=row['lineage'];guard=native.get(line.get('native'))
                if family=='amplitude_energy':lo=max(D(0),D(guard['exact_real_lower_amplitude']))**2;hi=D(guard['exact_real_upper_amplitude'])**2
                elif family=='MSE':lo=D(0);hi=D.from_float(min(guard['proposal_required_native_upper'],target.get(guard['metric'],{}).get('local_prediction_upper',math.inf)))
                elif family=='raw_face':lo=D.from_float(line['effective_raw_lower']);hi=D.from_float(line['effective_raw_upper'])
                else:raise RuntimeError('Unexpected boundary family')
                c.require(lo==D(row['lower_exact']) and hi==D(row['upper_exact']),'Independent original physical bounds')
                rhs=hi-D.from_float(row['base']) if sign==1 else D.from_float(row['base'])-lo
                c.require(rhs==D(model['conjunctive_rhs_exact'][side]),'Original exact RHS')
                saved=next(v for v in old['retained_side_violations'] if v['original_side_index']==side)
                c.require(pack(residual)==saved['violation_exact'],'Reproduce saved exact violation')
                boundary.append(dict(original_side_index=side,key=row['key'],family=family,side=saved['side'],base=row['base'],bound_exact=str(hi if sign==1 else lo),physical_lineage=line,residual_exact=pack(residual),residual_float=float(residual),RHS_binary64_ulp=math.ulp(float(rhs)),residual_in_RHS_binary64_ulps=float(residual/F(math.ulp(float(rhs)))),rounding_cause_proved=False,scientific_tolerance=0,no_repair_performed=True))
            if row['family']!='raw_face' and value<0:
                c.require(i in negative_ids and row['family']=='transition_energy' and row['lower_exact']=='0' and 2*i+1 not in kept and base>0,'Original positive-base transition with excluded lower tangent plane')
                cap=D.from_float(row['lineage']['effective_native_angle_cap'])**2
                c.require(cap==D(row['upper_exact']),'Original transition cap squared')
                low=-value;high=F(cap)-value
                negative.append(dict(primitive_index=i,key=row['key'],joint_name=row['lineage']['joint_name'],physical_lineage=row['lineage'],base_exact=pack(base),base_float=float(base),affine_change_exact=pack(change),affine_change_float=float(change),relative_first_order_decrease=float(-change/base),affine_prediction_exact=pack(value),affine_prediction_float=float(value),original_upper_exact=str(cap),required_omitted_remainder_interval_exact=dict(lower_inclusive=pack(low),upper_inclusive=pack(high)),interval_nonempty=low<=high,remainder_observed=False,finite_energy_observed=False,not_a_negative_real_energy_or_missing_gradient_proof=True))
    c.require(set(all_violations)==bad_sides and {v['primitive_index'] for v in negative}==negative_ids and len(boundary)==len(negative)==9,'No extra or missing failures')
    groups=[]
    for g in model['existential_obligations']:
        b=F(D(g['bound_exact']));values=[predictions[i] for i in g['candidate_primitive_indices']]
        count=sum(v>=b for v in values) if g['operator']=='some_cell_ge' else sum(v<=b for v in values)
        groups.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(values),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(groups==old['OR_groups'],'All original OR alternatives exactly reproduced')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget()
    save('CPU_review_v1.json',dict(status='PASS_E432_SAVED_CANDIDATE_PROVENANCE_AND_REMAINDER_AUDIT',actual_report_bindings=report_bindings,actual_report_slopes_rechecked=slope_checks,selected_primitives=len(rows),retained_sides_checked=9086,full_original_side_signs_checked=11970,boundary_rows=boundary,negative_transition_rows=negative,all_OR_groups=groups,parameter_map_open_attempts=attempts,CPU_seconds=time.monotonic()-began,conclusion='EXACT_BOUNDARY_FAILURE_REMAINS_AND_NONLINEAR_REMAINDER_IS_UNOBSERVED',new_LP_calls=0,new_AD_calls=0,new_GPU_calls=0,new_parameter_points=0,new_updates=0,original_quality='147/173',quality_reevaluated=False))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only audit namespace')
    oldplan=read(PRE+'CPU_plan_v1.json');scope=read(PRE+'next_CPU_screen23_information_scope_v1.json')
    paths=[PRE+'next_CPU_screen23_information_scope_v1.json',PRE+'LP_1_result_v1.json']+[b['path'] for k,b in scope.items() if k.endswith('_binding') and isinstance(b,dict)]
    for k,b in scope.items():
        if k.endswith('_binding') and isinstance(b,dict):c.require(c.snapshot(b['path'])['binding']==b,'Accepted scope binding')
    for row in oldplan['protected']:c.verify(row)
    inputs=[c.snapshot(p) for p in dict.fromkeys(paths)]
    sources=[c.snapshot(p) for p in [SOURCE,'assets/finalize_e400_composite_output_v1.py','assets/consolidate_e409_affine21_v1.py']+list(c.HELPERS)]
    OUT.mkdir();save('CPU_plan_v1.json',dict(inputs=inputs,sources=sources,protected=oldplan['protected'],worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_LP_calls=0,new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,automatic_retries=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'Parent110sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Single worker2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E432_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E432_CPU_AUDIT_AND_RESOURCES_CLOSED' if not errors else 'STOP_E432_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    c.require(not errors,'Audit stopped; inspect preserved logs')
    print(json.dumps(dict(status='PASS_E432_CPU_AUDIT_AND_RESOURCES_CLOSED',CPU_seconds=load('CPU_review_v1.json')['CPU_seconds'])),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:run()
    else:raise SystemExit('Use --run or --worker')
