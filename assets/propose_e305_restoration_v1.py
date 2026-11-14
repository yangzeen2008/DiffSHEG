"""One minimum-norm merit restoration; full files, no model/optimizer calls."""
from pathlib import Path
import itertools,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e305_restoration_physical_v1 as p
NS='logs/e305_restoration_proposal_20261015';OUT=ROOT/NS;SOURCE='assets/propose_e305_restoration_v1.py'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    data=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');p.require(len(data)<4<<20,'Small report')
    with (OUT/name).open('xb') as f:f.write(data)
    return p.snapshot(NS+'/'+name)['binding']
def prepare():
    p.require(not OUT.exists(),'Fresh one restoration proposal')
    plan=p.load('CPU_review_plan_v1.json');p.require(p.snapshot(SOURCE)['binding']==plan['proposal_source_binding'],'Proposal fixed before new parameter maps')
    old=read('logs/e302_six_full_group_projection_20261014/proposal_review_v1.json')
    inputs=old['input_bindings'][6:8]+[old['proposal_binding']]
    for b in inputs:p.require(p.snapshot(b['path'])['binding']==b,'Original source CFM/aux and rejected anchor displacement')
    OUT.mkdir();save('offline_plan_v1.json',dict(status='FROZEN_ONE_ALL42_MERIT_RESTORATION_RULE',source_binding=plan['proposal_source_binding'],collector_review_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],
        source_bindings=inputs,group_order=p.load('protocol_v1.json')['VJP_order'],field_calls=0,optimizer_updates=0,maximum_corrections=1,
        rule='argmin_delta 0.5||delta||^2 s.t. all six m_i.dot(delta)<=-2M_i at theta0+v. Unique restored total = v+delta; all42 original supports in each merit. Enumerate64 exact mathematical active sets, no quality/scale grid.',
        primal=plan['proposal_primal'],dual=plan['proposal_dual'],system=plan['proposal_system'],complementarity=plan['proposal_complementarity'],
        CPU_seconds=plan['proposal_CPU_seconds'],CPU_RSS_bytes=plan['proposal_RSS_bytes'],output_bytes=plan['proposal_output_bytes'],
        lstsq_rcond=1e-12,coefficient_two=2,coordinate_abs=1e-12,coordinate_rel=1e-10,
        original_joint_coefficient=.125,inference_scale=1.0,step_weight_margin_search=False,
        finite_gate='Original42 direct amplitude-error and full173 against baseline and original CFM; exact single real scale1 point, zero scientific tolerance; failure STOP.',training_admitted=False))
    print('PREPARED_ONE_FIXED_ALL42_MERIT_PROJECTION')
def run():
    started=time.monotonic();plan=read(NS+'/offline_plan_v1.json');p.require(not (OUT/'consumed_v1.json').exists(),'One CPU restoration only')
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'],'Frozen solver')
    review=p.load('author_review_v1.json');p.require(review['status']=='PASS_ALL42_SIX_RESTORATION_PARAMETER_MAPS_DIAGNOSTICS_ONLY' and review['full_coordinates_reviewed']==936253344,'Six actual maps reviewed')
    groups=plan['group_order'];maps={r['group']:r['binding'] for r in review['full_maps']};inputs=[maps[g] for g in groups]+plan['source_bindings']
    for b in inputs:p.require(p.snapshot(b['path'])['binding']==b,'Frozen actual complete maps and sources')
    save('consumed_v1.json',dict(input_bindings=inputs,collector_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],optimizer_updates=0))
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0;N=156042224;size=65536
    pipeline=p.load('pipeline_deadline_v1.json');qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC()
    def budget():
        nonlocal peak
        tick=qpc.require_domain(pipeline['descriptor'],clock.sample());p.require(tick<pipeline['descriptor']['owner_deadline_tick'],'Whole original30min case deadline includes CPU projection')
        peak=max(peak,process.memory_info().rss);p.require(time.monotonic()-started<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'],'CPU projection budget');p.require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<=plan['output_bytes'],'Proposal output cap')
    def openinputs():return [(ROOT/b['path']).open('rb') for b in inputs]
    def block(files,count):
        x=[np.fromfile(f,dtype=np.float64,count=count) for f in files];p.require(all(v.size==count and np.isfinite(v).all() for v in x),'Every complete coordinate finite');return np.stack(x)
    files=openinputs();terms=[]
    try:
        for start in range(0,N,size):budget();x=block(files,min(size,N-start));terms.append(x@x.T)
        p.require(all(f.read(1)==b'' for f in files),'All Gram source EOF')
    finally:
        for f in files:f.close()
    gram=np.array([[math.fsum(float(x[i,j]) for x in terms) for j in range(9)] for i in range(9)]);del terms
    norms=np.sqrt(np.diag(gram)[:6]);p.require(np.isfinite(gram).all() and (norms>0).all(),'Finite nonzero merit normals')
    G=gram[:6,:6]/norms[:,None]/norms[None,:];hi=-2*np.array([review['actual_merits'][g] for g in groups])/norms;p.require(np.linalg.eigvalsh(G).min()>=-1e-10,'Gram numerical PSD')
    solutions=[]
    for assignment in itertools.product((0,1),repeat=6):
        budget();ids=np.flatnonzero(assignment);mu=np.zeros(6)
        if len(ids):
            active=G[np.ix_(ids,ids)];z=np.linalg.lstsq(active,-hi[ids],rcond=plan['lstsq_rcond'])[0]
            if np.max(np.abs(active@z+hi[ids]))>plan['system'] or z.min() < -plan['dual']:continue
            mu[ids]=z
        product=-G@mu;primal=float(np.max(product-hi));comp=float(np.max(np.abs(mu*(product-hi))))
        if primal>plan['primal'] or comp>plan['complementarity']:continue
        solutions.append(dict(assignment=list(assignment),multipliers=mu.tolist(),primal=primal,complementarity=comp,correction_squared_norm=float(mu@G@mu)))
    if not solutions:
        print(json.dumps(dict(binding=save('proposal_review_v1.json',dict(status='RESTORATION_NO_KKT_CERTIFICATE_STOP',candidate_created=False,optimizer_updates=0)))));return
    solution=min(solutions,key=lambda z:z['correction_squared_norm']);coefficient=-np.array(solution['multipliers'])/norms;total=np.r_[coefficient,0.,0.,1.]
    pred=gram@total;norm2=float(total@gram@total);CFM=float(pred[6]);joint=float(pred[6]+.125*pred[7]);progress=norm2>0 and CFM<0 and joint<0
    if not progress:
        print(json.dumps(dict(binding=save('proposal_review_v1.json',dict(status='RESTORATION_NO_ORIGINAL_BACKWARD_DESCENT_STOP',candidate_created=False,CFM_product=CFM,joint_product=joint,KKT_solution=solution,optimizer_updates=0)))));return
    candidate=OUT/'restored_displacement.bin';files=openinputs();products=[];coordinate_error=0.;checked=0
    try:
        with candidate.open('xb') as f:
            for start in range(0,N,size):
                budget();x=block(files,min(size,N-start));value=x[8]+np.einsum('i,ij->j',coefficient,x[:6]);p.require(np.isfinite(value).all(),'Full restored coordinate finite');f.write(memoryview(value).cast('B'));checked+=value.size
        p.require(all(f.read(1)==b'' for f in files),'All restored source files EOF')
    finally:
        for f in files:f.close()
    files=openinputs()
    try:
        with candidate.open('rb') as f:
            for start in range(0,N,size):
                budget();count=min(size,N-start);x=block(files,count);v=np.fromfile(f,dtype=np.float64,count=count);expected=x[8]+sum(coefficient[i]*x[i] for i in range(6));coordinate_error=max(coordinate_error,float(np.abs(v-expected).max()));products.append(np.r_[x@v,float(v@v)])
            p.require(f.read(1)==b'' and all(x.read(1)==b'' for x in files),'Actual proposal and sources exact EOF')
    finally:
        for f in files:f.close()
    saved=np.array([math.fsum(float(z[i]) for z in products) for i in range(10)]);delta_products=(saved[:6]-gram[:6,8])/norms
    primal=float(np.max(delta_products-hi));comp=float(np.max(np.abs(np.array(solution['multipliers'])*(delta_products-hi))))
    p.require(checked==N and coordinate_error<=1e-12 and primal<=plan['primal'] and comp<=plan['complementarity'],'Full restored equation and saved KKT');p.require(saved[6]<0 and saved[6]+.125*saved[7]<0 and saved[9]>0,'Actual file original covector progress')
    report=dict(status='ONE_ALL42_MERIT_RESTORATION_AND_BACKWARD_DESCENT_ONLY',groups=groups,input_bindings=inputs,proposal_binding=p.snapshot(NS+'/restored_displacement.bin')['binding'],
        source_binding=plan['source_binding'],collector_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],actual_merits=review['actual_merits'],
        full_Gram_matrix=gram.tolist(),KKT_solution=solution,raw_merit_coefficients=coefficient.tolist(),saved_merit_products={g:float(saved[i]) for i,g in enumerate(groups)},
        saved_correction_merit_products={g:float(saved[i]-gram[i,8]) for i,g in enumerate(groups)},required_correction_merit_products={g:-2*review['actual_merits'][g] for g in groups},
        saved_CFM_backward_product=float(saved[6]),saved_joint_backward_product=float(saved[6]+.125*saved[7]),saved_squared_displacement_norm=float(saved[9]),
        normalized_primal_residual=primal,complementarity_residual=comp,full_coordinate_checks=checked,coordinate_max_error=coordinate_error,
        CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak,restoration_iterations=1,candidate_created=True,optimizer_updates=0,training_admitted=False,finite_quality='NOT_EVALUATED')
    print(json.dumps(dict(status=report['status'],binding=save('proposal_review_v1.json',report))))
if __name__=='__main__':(prepare if sys.argv[1]=='prepare' else run)()
