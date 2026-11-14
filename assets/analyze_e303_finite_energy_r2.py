# -*- coding: utf-8 -*-
"""CPU decomposition of archived real finite outputs; never runs a model."""
from pathlib import Path
import ast, collections, hashlib, json, math, os, sys, time
ROOT=Path(__file__).absolute().parents[1]
OUT=ROOT/'logs/e303_finite_energy_20261014_r2'
SOURCE='assets/analyze_e303_finite_energy_r2.py'
F='logs/e302_six_full_finite_20261014/'

def read(path):return json.loads((ROOT/path).read_bytes())
def binding(path):
    file=ROOT/path;h=hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return dict(path=path,bytes=file.stat().st_size,sha256=h.hexdigest())
def require(ok,message):
    if not ok:raise RuntimeError(message)
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2);f.write('\n')
def literal(path,name):
    for node in ast.parse((ROOT/path).read_bytes()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):return ast.literal_eval(node.value)
    raise RuntimeError(name)
def groups():
    # Exact source function and literal layout, no package initialization/model import.
    node=next(n for n in ast.parse((ROOT/'utils/rollout_objectives.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='_groups')
    env={'FACIAL_CHANNELS':literal('utils/deployment_contract.py','FACIAL_CHANNELS')}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'bound_actual_groups','exec'),env)
    g,f=env['_groups'](literal('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS'))
    return {k:v for k,v in g.items() if k!='all'},{k:v for k,v in f.items() if k!='face'}

def prepare():
    require(not OUT.exists(),'Fresh CPU decomposition namespace')
    protocol=read(F+'protocol_v1.json');worker=read(F+'worker_result_v1.json')
    paths=[SOURCE,F+'author_review_v1.json',F+'metrics_native_v1.json',F+'protocol_v1.json',F+'worker_result_v1.json',worker['raw_binding']['path'],
        next(x['binding']['path'] for x in protocol['materials'] if x['role']=='bank'),'utils/rollout_objectives.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py']
    frozen=read('logs/e302_nested_physical_20261014_r2/delivery_receipt_v1.json')
    prior={b['path']:b for b in frozen['bindings']+frozen['protected_bindings']}
    inputs=[binding(path) for path in paths]
    for b in inputs:
        if b['path'] in prior:require(b==prior[b['path']],'Exact completed E302 evidence')
    protected=[b for b in frozen['protected_bindings'] if b['path'].startswith(('models/','trainers/','article/'))]
    protected+=[binding('article/thesis_draft_2026-10-14_multigroup_finite_boundary.md')]
    for b in protected:require(binding(b['path'])==b,'Protected scientific sources')
    OUT.mkdir();save('CPU_plan_v1.json',dict(inputs=inputs,protected=protected,CPU_seconds=180,CPU_RSS_bytes=2<<30,
        rule='For all42 physical energy coordinates z: deltaP=2*mean(inner(z0,dz))+mean(norm(dz)^2). For six full groups only, R=deltaP-a.dot(v)=Q+[secant_linear-a.dot(v)]. This is an endpoint identity, not Hessian bounds or causal attribution.',
        identity_abs=1e-12,identity_rel=1e-9,actual_model_calls=0,optimizer_updates=0,candidate_created=False))
    print('PREPARED_CPU_ENDPOINT_ENERGY_DECOMPOSITION')

def run():
    start=time.monotonic();plan=read('logs/e303_finite_energy_20261014_r2/CPU_plan_v1.json')
    require(not (OUT/'analysis_v1.json').exists(),'One CPU analysis')
    for b in plan['inputs']+plan['protected']:require(binding(b['path'])==b,'Frozen CPU inputs and sources')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np, psutil
    from scipy.spatial.transform import Rotation
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'],'CPU budget')
    protocol=read(F+'protocol_v1.json');worker=read(F+'worker_result_v1.json');review=read(F+'author_review_v1.json');native=read(F+'metrics_native_v1.json')['metrics']
    bank_path=next(x['binding']['path'] for x in protocol['materials'] if x['role']=='bank')
    with np.load(ROOT/bank_path,allow_pickle=False) as f:bank={k:f[k].copy() for k in f.files}
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    raw['GT']=bank['gt_normalized'][0,:60][None].astype(np.float64)
    gestures,faces=groups();physical={};energies={};parity=[]
    for point,x in raw.items():
        require(x.shape==(1,60,192) and np.isfinite(x).all(),'Actual full native output')
        rot=Rotation.from_rotvec((x[...,:141]*np.maximum(bank['aa_std'].astype(np.float64),.01)+bank['aa_mean']).reshape(-1,3)).as_matrix().reshape(1,60,47,3,3)
        face=x[...,141:]*bank['face_std']+bank['face_mean']
        for a,b in [(0,60)]+[(a,a+10) for a in range(0,60,10)]:
            budget();rr=rot[:,a:b];pairs=rr[:,:,None].swapaxes(-1,-2)@rr[:,None,:]
            z=Rotation.from_matrix(pairs.reshape(-1,3,3)).as_rotvec().reshape(1,b-a,b-a,47,3)
            f=face[:,a:b];center=f-f.mean(axis=1,keepdims=True)
            for group,ids in {**gestures,**faces}.items():
                key=f'{group}/{a}:{b}';value=z[...,ids,:] if group in gestures else center[...,ids]
                P=float(np.square(value).sum(-1).mean()) if group in gestures else float(np.square(value).mean())
                physical[point,key]=value;energies[point,key]=P
                m=native['baseline_B1'] if point=='GT' else native[point];side='target' if point=='GT' else 'prediction'
                scope=m['full_unit_amplitude'][side] if (a,b)==(0,60) else m['amplitude'][side][a//10]
                kind='gesture_pairwise_rms_radians' if group in gestures else 'face_temporal_std_coefficients';expected=scope[kind][group]**2
                require(math.isclose(P,expected,abs_tol=1e-12,rel_tol=1e-9),'All126 native physical energies match independent endpoint coordinates')
                parity.append(abs(P-expected))
        for group,ids in faces.items():
            part=face[...,ids];mu=part.mean(axis=1,keepdims=True);means=part.reshape(1,6,10,len(ids)).mean(axis=2)
            within=math.fsum(energies[point,f'{group}/{a}:{a+10}'] for a in range(0,60,10))/6
            between=float(np.square(means-mu).mean())
            require(math.isclose(within+between,energies[point,group+'/0:60'],abs_tol=1e-12,rel_tol=1e-9),'Exact face within/between block ANOVA')
    candidate='six_full_group_proposed_point';rows=[];full={r['group']:r for r in review['finite_full_group_constraints']}
    for saved in review['all_original_full_and_block_activity_intervals']:
        key=saved['key'];group,scope=key.split('/');z0=physical['baseline_B1',key];dz=physical[candidate,key]-z0
        reduce=lambda x:float(x.sum(-1).mean()) if group in gestures else float(x.mean())
        S=2*reduce(z0*dz);Q=reduce(dz*dz);delta=energies[candidate,key]-energies['baseline_B1',key]
        err=abs(delta-S-Q);require(math.isclose(delta,S+Q,abs_tol=1e-12,rel_tol=1e-9),'Exact endpoint energy identity')
        A0=math.sqrt(energies['baseline_B1',key]);A=math.sqrt(energies[candidate,key]);B=math.sqrt(energies['GT',key]);e0=abs(A0-B)
        status='PASS' if abs(A-B)<=e0 else 'ABOVE_UPPER' if A>B else 'BELOW_LOWER'
        require(status==saved['status'],'All42 original zero-tolerance gates preserved')
        row=dict(key=key,group=group,scope=scope,baseline_energy=energies['baseline_B1',key],candidate_energy=energies[candidate,key],
            target_energy=energies['GT',key],actual_change=delta,endpoint_secant_linear=S,positive_endpoint_square=Q,identity_error=err,status=status)
        if scope=='0:60':
            derivative=full[group]['first_order_energy_change'];R=delta-derivative;N=S-derivative
            require(math.isclose(R,full[group]['complete_physical_remainder'],abs_tol=1e-12,rel_tol=1e-9),'Saved complete physical parameter product preserved')
            row.update(parameter_linear=derivative,remainder=R,parameter_to_endpoint_nonlinearity=N)
        rows.append(row)
    loci={}
    for label,comparison in review['original_complete_quality_comparisons'].items():
        counts=collections.Counter();supports=collections.Counter()
        for row in comparison['rows']:
            if row['difference']>0:
                key=row['metric'];counts[key.split('/')[0] if not key.startswith('component_mse/') else '/'.join(key.split('/')[:2])]+=1
                supports['block' if '/block/' in key else 'seam' if '/seam/' in key else 'interior' if '/interior/' in key else 'full_or_range']+=1
        require(sum(counts.values())==comparison['regression_count'],'All173 comparison regressions retained')
        loci[label]=dict(total=sum(counts.values()),families=dict(counts),supports=dict(supports))
    # Exact rational boundary counterexample: a zero linear change cannot protect P(t)=1+t^2 <= 1.
    from fractions import Fraction
    example=[]
    for t in (Fraction(1),Fraction(1,2),Fraction(1,10),Fraction(1,100),Fraction(1,10000)):
        require(1+t*t>1,'Every nonzero tangent step still exceeds the upper bound')
        example.append(dict(step=str(t),linear_change='0',finite_excess=str(t*t)))
    grouped={g:collections.Counter(r['status'] for r in rows if r['group']==g and r['scope']!='0:60') for g in full}
    result=dict(status='PASS_REAL_ENDPOINT_ENERGY_DECOMPOSITION_ONLY',rows=rows,energy_parity_checks=len(parity),energy_parity_max_error=max(parity),
        identity_checks=len(rows),identity_max_error=max(r['identity_error'] for r in rows),block_status_by_group={g:dict(c) for g,c in grouped.items()},
        regression_loci=loci,exact_tangent_counterexample=example,CPU_seconds=time.monotonic()-start,CPU_RSS_peak_bytes=peak,
        actual_model_calls=0,optimizer_updates=0,candidate_created=False,training_admitted=False,
        interpretation='Positive square Q is an exact endpoint term. N includes model rollout nonlinearity and, for gestures, SO3 pair-log coordinate changes. Neither term is a Hessian bound or a separate causal experiment; block parameter derivatives were not collected.')
    budget();save('analysis_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','identity_checks','identity_max_error','energy_parity_checks','CPU_seconds','CPU_RSS_peak_bytes')}))

if __name__=='__main__':
    require(len(sys.argv)==2 and sys.argv[1] in ('prepare','run'),'Explicit CPU mode')
    (prepare if sys.argv[1]=='prepare' else run)()
