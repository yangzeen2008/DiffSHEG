# coding: utf-8
"""Independent83-factor exact/scalar replay of one stored vector; no optimizer."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import collections,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import replay_e445_mixed83_existing_point_v2 as proposal
from assets.finalize_e400_composite_output_v1 import arrays
c=proposal.c;SOURCE='assets/verify_e446_existing_point83_v2.py'
NS='logs/e446_existing_point83_readback_v2_20261019';OUT=ROOT/NS

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded review artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E446_NONCE')==token['nonce'],'Original owned independent review')
    attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and os.fsdecode(args[0]).lower().endswith(('.bin','.tar','.pt','.pth')):
            attempts.append(os.fsdecode(args[0]));raise RuntimeError('No checkpoint/parameter-map opens')
    sys.addaudithook(audit);sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.framework_free();c.require(time.monotonic()-began<180 and peak<2<<30 and not (OUT/'STOP.json').exists(),'Independent CPU180sec/2GiB/STOP')
        c.require(not any(k.split('.')[0] in ('scipy','torch') for k in sys.modules),'No solver/framework/network/AD imports')
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    scope=read(proposal.SCOPE);model=read(scope['original_full_model_binding']['path']);partial=read(scope['actual83_model_binding']['path']);old_factor=arrays(scope['existing69_factor_binding']['path']);new_factor=arrays(scope['new14_factor_binding']['path']);c.require(not set(old_factor)&set(new_factor),'Disjoint old/new factor archive keys');factor=dict(old_factor,**new_factor);A=arrays(scope['original_full_arrays_binding']['path'])['primitive_response'][1]
    point=read(scope['stored_coefficients_binding']['path']);x=point['coefficients'];saved=proposal.load('exact83_mixed_surrogate_review_v1.json');original_review=proposal.load('CPU_review_v1.json');raw=arrays(original_review['callbacks_binding']['path']);scales=raw['primitive_binary_scales'][1];sigma=point['sigma'];added={r['primitive_index'] for r in partial['rows']}-{r['primitive_index'] for r in read(scope['existing69_model_binding']['path'])['rows']}
    c.require(saved['coefficients']==x and list(raw['coefficients'][1])==x and list(raw['z'][1])==point['z'] and original_review['existing_point_evaluations']==1,'Same one already stored coefficient point, not a solver return or new point')
    anchor_checks=[]
    xf=[F(v) for v in x];nz=[(j,v) for j,v in enumerate(xf) if v];lookup={row['primitive_index']:row for row in partial['rows']};values=[];violations=[];negative=[];gradient_checks=[];factor_coordinates=0
    for i,row in enumerate(model['primitive_rows']):
        if i%16==0:budget()
        if i in lookup:
            a=factor[f'anchor_residual_{i}'][1];J=factor[f'residual_jacobian_{i}'][1];n=lookup[i]['normalization_denominator'];total=F(0);numeric_residual=[]
            for k,base in enumerate(a):
                if k%512==0:budget()
                residual=F(float(base))+sum((F(float(J[k*23+j]))*v for j,v in nz),F(0));total+=residual*residual
                numeric_residual.append(float(base)+math.fsum(float(J[k*23+j])*x[j] for j in range(23)))
            value=total/n;numeric_energy=math.fsum(v*v for v in numeric_residual)/n;callback_value=float(raw['primitive_values'][1][i]);c.require(abs(numeric_energy-callback_value)<=1e-10+1e-9*abs(numeric_energy),'All83 fixed-point factor energies independently reduced')
            for j in range(23):
                projected=2*math.fsum(float(J[k*23+j])*v for k,v in enumerate(numeric_residual))/n;got=float(raw['primitive_gradient'][1][i*23+j]);limit=1e-8+1e-7*abs(projected)
                c.require(abs(projected-got)<=limit,'All1909 fixed-point factor derivatives independently reduced from serialized factors')
                gradient_checks.append(dict(primitive_index=i,direction_index=j,independent_fixed_point_gradient=projected,callback_gradient=got,numeric_error=abs(projected-got),original_numeric_limit=limit))
                if i in added:
                    anchor=2*math.fsum(float(J[k*23+j])*float(v) for k,v in enumerate(a))/n;want=float(A[i*23+j]);gate=1e-8+1e-7*abs(want);c.require(anchor==float(factor[f'linear_float64_{i}'][1][j]) and abs(anchor-want)<=gate,'All322 added anchor factor/linear/original slope readbacks');anchor_checks.append(dict(primitive_index=i,direction_index=j,anchor_factor_slope=anchor,original_slope=want,numeric_limit=gate))
            factor_coordinates+=len(a)
        else:value=F(row['base'])+sum((F(float(A[i*23+j]))*v for j,v in nz),F(0))
        values.append(value)
        if row['family']!='raw_face' and value<0:negative.append(dict(primitive_index=i,key=row['key'],value_float=float(value),unmodeled_curvature=True))
        for side,excess in ((2*i,value-F(D(row['upper_exact']))),(2*i+1,F(D(row['lower_exact']))-value)):
            if excess>0:violations.append(dict(original_side_index=side,key=row['key'],family=row['family'],excess_numerator=str(excess.numerator),excess_denominator=str(excess.denominator),excess_float=float(excess)))
    c.require(factor_coordinates==321198 and len(gradient_checks)==1909 and len(anchor_checks)==322 and violations==saved['violations'] and negative==saved['negative_unmodeled_affine_energies'],'Complete83 exact energies/11970 sides and1909 gradients/322 anchor slopes')
    OR=[]
    for g in model['existential_obligations']:
        budget();b=F(D(g['bound_exact']));vs=[values[i] for i in g['candidate_primitive_indices']];count=sum(v>=b for v in vs) if g['operator']=='some_cell_ge' else sum(v<=b for v in vs)
        OR.append(dict(metric=g['metric'],operator=g['operator'],candidate_count=len(vs),satisfying_count=count,passed=count>0,witness_selected=False))
    c.require(OR==saved['all_OR_groups'] and sum(g['candidate_count'] for g in OR)==13680,'Every original OR alternative, no selected witness')
    keyed={r['key']:r['index'] for r in model['primitive_rows']};raw_faces=[r for r in model['primitive_rows'] if r['family']=='raw_face'];native=[];passed={}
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
            c.require(kind=='native_absolute_face_extreme_error','Original native kind');vs=[values[r['index']] for r in raw_faces if r['lineage']['channel_index'] in g['group_indices']];extreme=min(vs) if g['extreme']=='min' else max(vs);v=abs(extreme-F(g['target_extreme']));ok=v<=cap;numeric=float(v)
        passed[key]=ok;native.append(dict(metric=key,exact_real_mixed_surrogate_passed=ok,numeric_surrogate_value_diagnostic_only=numeric,original_cap=g['original_native_cap'],not_original_Float64_native_output_evaluation=True))
    canonical=[dict(region=g['region'],metric=g['metric'],mixed_surrogate_passed=passed[g['metric']]) for g in model['canonical42_original_direct_guards']];floors=sum(values[row['primitive_index']]>=F(row['original_floor']['required_raw_floor']) for row in model['original1440_floor_links'])
    c.require(native==saved['all173_surrogate_native_guards'] and canonical==saved['canonical42_surrogate'] and floors==saved['passed_exact_floor1440'] and len(native)==173 and len(canonical)==42 and len(model['original1440_floor_links'])==1440,'Full independent exact173/42/floor1440 acceptance readback')
    exact_pass=not violations and all(g['passed'] for g in OR) and all(passed.values()) and floors==1440;c.require(exact_pass==saved['exact_mixed_surrogate_passed'] and saved['modeled_squared_rows']==83 and saved['unknown_squared_curvature_rows']==2842 and saved['raw_face_affine_rows']==3060 and saved['scientific_tolerance']==0,'Correct83 metadata and exact scientific gates')
    Jall=raw['constraint_Jacobian'][1];G=raw['primitive_gradient'][1];S=raw['constraint_slacks'][1];V=raw['primitive_values'][1];components=0
    for i,row in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        if i not in lookup:
            want=row['base']+math.fsum(float(A[i*23+j])*x[j] for j in range(23));c.require(abs(want-float(V[i]))<=1e-10+1e-9*abs(want),'All5902 unchanged affine squared/raw-face values')
        for j in range(23):
            if i not in lookup:c.require(float(G[i*23+j])==float(A[i*23+j]),'All5902 affine derivative rows unchanged')
            upper=-float(G[i*23+j])*scales[i]*sigma;lower=float(G[i*23+j])*scales[i]*sigma;c.require(float(Jall[2*i*23+j])==upper and float(Jall[(2*i+1)*23+j])==lower,'All11970 original side Jacobian signs and binary units');components+=2
        c.require(float(S[2*i])==(float(row['upper_exact'])-float(V[i]))*scales[i] and float(S[2*i+1])==(float(V[i])-float(row['lower_exact']))*scales[i],'All11970 scaled original bound slacks')
    for k,g in enumerate(model['existential_obligations']):
        ids=g['candidate_primitive_indices'];ge=g['operator']=='some_cell_ge';extreme=max(float(V[i]) for i in ids) if ge else min(float(V[i]) for i in ids);active=[i for i in ids if float(V[i])==extreme];sign=1 if ge else -1;scale=raw['OR_binary_scales'][1][k]
        c.require(float(S[11970+k])==sign*(extreme-float(g['bound_exact']))*scale,'All7 dynamic full-alternative OR slack reductions')
        for j in range(23):
            want=sign*(math.fsum(float(G[i*23+j]) for i in active)/len(active))*sigma*scale;c.require(abs(want-float(Jall[(11970+k)*23+j]))<=1e-12+1e-10*abs(want),'All161 full-alternative OR derivatives')
    neg=[min(float(v),0.) for v in S];phi=.5*math.fsum(v*v for v in neg);u=2.**-53;k=2*11977+8;gamma=2*k*u/(1-k*u);c.require(abs(phi-original_review['Phi'])<=gamma*phi+8*math.ulp(phi),'Independent all11977 Phase-I reduction')
    for j in range(23):
        products=[v*float(Jall[i*23+j]) for i,v in enumerate(neg) if v];want=math.fsum(products);bound=gamma*math.fsum(abs(v) for v in products)+8*math.ulp(want);c.require(abs(want-float(raw['feasibility_gradient'][1][j]))<=bound,'All23 independent feasibility-gradient reductions')
    c.require(components==275310,'Full11970x23 side-Jacobian component coverage')
    gradient_binding=save('all1909_fixed_point_factor_derivative_readbacks_v1.json',dict(status='PASS1909_FIXED_POINT_FACTORS_AND322_ANCHOR_SLOPES',rows=gradient_checks,added_anchor_checks=anchor_checks,new_Gram_constructions=0))
    for row in plan['inputs']+plan['sources']+plan['protected']:c.verify(row,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E446_ONE_STORED_POINT83_INDEPENDENT_EXACT_REVIEW',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,independent_existing_point_evaluations=1,exact_side_checks=11970,OR_alternatives=13680,native_surrogate_checks=173,canonical_checks=42,floor_checks=1440,modeled_squared_rows=83,unknown_squared_curvature_rows=2842,raw_face_affine_rows=3060,factor_coordinates=321198,factor_gradient_checks=1909,added_anchor_slope_checks=322,side_Jacobian_components=components,OR_Jacobian_components=161,Phi_independent=phi,exact_passed=exact_pass,exact_failed_sides=len(violations),negative_unmodeled_affine_energies=len(negative),OR_groups_passed=sum(v['passed'] for v in OR),gradient_readback_binding=gradient_binding,parameter_map_open_attempts=attempts,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh independent83 same-point review');old=proposal.load('CPU_plan_v1.json');review=proposal.load('CPU_review_v1.json');out=proposal.load('CPU_outcome_v1.json')
    c.require(out['status']=='PASS_E445_REPLAY_AND_RESOURCES_CLOSED' and not out['errors'] and review['existing_point_evaluations']==1 and review['CPU_seconds']<180 and out['parent_seconds']<210,'One bounded same-point83 replay and complete exact result')
    from assets.finalize_e431_screen23_v1 import closed
    c.require(closed(out['owned_cleanup']),'Original83 replay worker exited and handles closed')
    stopped='logs/e446_existing_point83_readback_20261019';failed=read(stopped+'/CPU_outcome_v1.json');c.require(failed['status']=='STOP_E446_NO_RETRY' and closed(failed['owned_cleanup']) and not (ROOT/stopped/'CPU_review_v1.json').exists(),'Previous verifier failed and closed, never misreported as PASS')
    c.require('TypeError: list indices must be integers or slices, not str' in (ROOT/stopped/'CPU_stderr.txt').read_text('utf8'),'Specific raw-face local-variable collision repaired')
    for row in old['inputs']+old['sources']+old['protected']:c.verify(row)
    paths=[stopped+'/CPU_plan_v1.json',stopped+'/CPU_outcome_v1.json',stopped+'/CPU_stderr.txt','assets/verify_e446_existing_point83_v1.py']+[proposal.NS+'/'+n for n in ['CPU_plan_v1.json','CPU_review_v1.json','CPU_outcome_v1.json','exact83_mixed_surrogate_review_v1.json','existing_point83_callbacks_v1.npz','all83_fixed_point_factor_checks_v1.json','same_point69_vs83_constraint_comparison_v1.json']]
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_E446_ONE_STORED_POINT83_INDEPENDENT_EXACT_REVIEW',inputs=old['inputs']+[c.snapshot(path) for path in paths],sources=old['sources']+[c.snapshot(SOURCE)],protected=old['protected'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,automatic_retries=0,new_solver_calls=0,new_coefficients=0,new_proxy_points=0,new_parameter_points=0,new_Gram_constructions=0,new_GPU_calls=0,new_AD_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<210 and not (OUT/'STOP.json').exists(),'Independent parent210sec/STOP')
        if job is not None:
            m=job.members();c.require(len(m)<=1 and sum(r['rss_bytes'] for r in m.values())<2<<30,'Single independent CPU2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E446_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Independent returned proposal exact review completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Original native resources closed')
    save('CPU_outcome_v1.json',dict(status='PASS_E446_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E446_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began));print(json.dumps(dict(status='PASS_E446_READBACK_AND_RESOURCES_CLOSED' if not errors else 'STOP_E446_NO_RETRY',errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
