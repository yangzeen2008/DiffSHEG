# -*- coding: utf-8 -*-
"""Future real-map CPU admission. Never called by CPU preparation."""
from pathlib import Path
import hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
SOURCE='assets/audit_e401_composite_vjp_v1.py'

def stream21(np,rows,layout,chunk,budget,require,identity,plain):
    require(len(rows)==21 and len({r['binding']['path'] for r in rows})==21,'Exactly original20 and new one map')
    files=[];sha=[hashlib.sha256() for _ in rows];named=[hashlib.sha256() for _ in rows]
    products=np.zeros(21);correction=np.zeros(21);absolute=np.zeros(21);norms=np.zeros(21);independent=[[] for _ in rows];coordinates=0;branches={}
    try:
        for row in rows:
            path=ROOT/row['binding']['path'];require(identity(plain(path))==row['identity'],'Original map identity before read')
            f=path.open('rb',buffering=0);files.append(f);require(identity(os.fstat(f.fileno()))==row['identity'],'Original open handle identity')
        for item in layout:
            require(item['offset']==coordinates and item['count']==math.prod(item['shape']),'Original complete552-tensor coordinate order')
            for h in named:h.update(item['name'].encode()+str(tuple(item['shape'])).encode())
            for start in range(0,item['count'],chunk):
                budget();n=min(chunk,item['count']-start);x=np.empty((21,n),dtype=np.float64)
                for i,f in enumerate(files):
                    data=memoryview(x[i]).cast('B');require(f.readinto(data)==len(data),'Every Float64 coordinate present');sha[i].update(data);named[i].update(data)
                require(np.isfinite(x).all(),'All21 complete maps finite')
                v=x[-1];partial=x@v;add=partial-correction;total=products+add;correction=(total-products)-add;products=total
                other=np.einsum('ij,j->i',x,v,optimize=False)
                for values,value in zip(independent,other):values.append(float(value))
                absolute+=np.abs(x*v).sum(axis=1);norms+=np.einsum('ij,ij->i',x,x,optimize=False)
                branches.setdefault(item['name'].split('.')[0],[]).append(float(other[-1]));coordinates+=n
        require(coordinates==156042224 and len(layout)==552 and all(not f.read(1) for f in files),'Exact21 EOFs and every156M coordinate')
        for row,f,d,h in zip(rows,files,sha,named):
            budget();require(identity(os.fstat(f.fileno()))==row['identity'] and identity(plain(ROOT/row['binding']['path']))==row['identity'],'Stable original handles and paths after read')
            require(d.hexdigest()==row['binding']['sha256'] and h.hexdigest()==row['named_digest'],'Every full raw SHA and named parameter digest')
    finally:
        for f in files:f.close()
    independent=np.asarray([math.fsum(v) for v in independent]);limit=1e-12+1e-10*absolute
    require(np.all(np.abs(products-independent)<=limit),'BLAS/Kahan versus independent einsum/fsum at fixed arithmetic limits')
    return dict(products=products,independent_products=independent,absolute_products=absolute,norms=norms,branch_squared_norms={k:math.fsum(v) for k,v in branches.items()},coordinates=coordinates,bytes_read=21*coordinates*8)

def main():
    from assets import probe_e401_composite_vjp_v1 as p
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');pipeline=p.load('pipeline_deadline_v1.json')
    outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();d=pipeline['descriptor'];start=clock.sample();deadline=min(start['tick']+180*start['frequency_hz'],d['owner_start_tick']+860*start['frequency_hz'])
    def phase_budget():p.require(qpc.require_domain(d,clock.sample())<deadline and not (p.OUT/'STOP.json').exists(),'CPU180 within shared owner860; STOP')
    phase_budget();p.require(plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Frozen original CPU reviewer and protocol')
    expected='COMPLETE_ONE_E346_COMPOSITE_OUTPUT_PARAMETER_VJPS_ZERO_UPDATE'
    p.require(outcome['status']==worker['status']==expected and not outcome['errors'],'Actual composite GPU worker completed')
    clean=outcome['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and outcome['result']['parent_popen_close']['physical_handle_closed'],'GPU resources closed before CPU map review')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(worker)
    for row in protocol['sources']+protocol['protected']:p.verify(row,phase_budget)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large model input identity after worker full SHA')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        phase_budget();peak=max(peak,proc.memory_info().rss);p.require(peak<2<<30 and 'torch' not in sys.modules,'CPU-only2GiB full-coordinate review')
    mats={r['role']:r['binding']['path'] for r in protocol['materials']};info=p.read(mats['current20_manifest']);layout=worker['named_layout']
    p.require(layout==info['named_layout'] and len(worker['gradient_maps'])==1 and worker['parameter_VJPs']==1 and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400),'One original-layout complete map and exact2400 field calls')
    p.require(len(worker['records'])==3 and len(worker['phase_receipts'])==2,'Exactly two forwards, one reverse and state restoration')
    restored=worker['phase_receipts'][-1]
    p.require(restored==p.load('restoration_receipt_v1.json') and restored['source_state_before']==restored['source_state_after']==protocol['derived_encoder_hash'] and restored['execution_before']==restored['execution_after'] and restored['source_restored'] and restored['original_objects_restored'] and restored['anchor_state_unchanged'],'Source/RNG/mode/options/objects/anchor restored')
    p.require(p.snapshot(worker['raw_binding']['path'],budget)['binding']==worker['raw_binding'],'Actual forward/seed capture SHA')
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:archive={k.replace('fixed_candidate','complete_condition_ordinary',1):z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/mats['output_seed'],allow_pickle=False) as z:q=z['cotangent'].copy();analytic=z['independent_cotangent'].copy()
    p.require(len(raw)==28 and len(archive)==13,'Every ordinary/checkpoint array and two admitted CPU seeds')
    for key,value in archive.items():
        p.require(raw[key].dtype==value.dtype and raw[key].tobytes()==value.tobytes() and raw[key.replace('ordinary','checkpoint',1)].tobytes()==value.tobytes(),'All26 ordinary/checkpoint arrays exact E346 byte parity')
    label='composite_output';phase=worker['phase_receipts'][0];m=worker['gradient_maps'][0];receipt=p.load(label+'_map_receipt_v1.json')
    p.require(receipt['gradient_map']==m and receipt['named_layout']==layout and receipt['temporary_anchor_hash']==protocol['temporary_anchor_hash'] and receipt['B1_hash']==protocol['B1_hash'] and not receipt['admitted'],'Original durable unadmitted map receipt')
    p.require(m['label']==phase['method']==label and phase['metric_spec']==protocol['metric_specs'][0] and phase['retain_graph'] is False and phase['internal_prefix_grad_flags']==[False,True,True,True],'Frozen q and complete live three-prefix reference graph')
    p.require(np.array_equal(q,raw[label+'_admitted_CPU_output_cotangent']) and np.array_equal(analytic,raw[label+'_analytic_CPU_output_cotangent']) and hashlib.sha256(q.tobytes()).hexdigest()==protocol['metric_specs'][0]['normal_sha256'],'GPU backward used exact admitted CPU q')
    p.require(abs(phase['metric_value']-protocol['metric_specs'][0]['scalar_value'])<=1e-10+1e-9*abs(protocol['metric_specs'][0]['scalar_value']),'Linear seed value at original anchor')
    new=dict(role='new_composite',binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path'])),named_digest=m['named_digest'])
    p.require(new['binding']['bytes']==1248337792 and [r['binding'] for r in plan['existing20_files']]==[r['binding'] for r in info['current20_maps']],'Original20 plus exact one full exported map')
    measured=stream21(np,plan['existing20_files']+[new],layout,plan['chunk_coordinates'],budget,p.require,p.common.identity,p.common.plain)
    products=measured['products'];H=np.asarray(info['current20_Gram']);norms=np.sqrt(np.diag(H))
    p.require(np.isfinite(H).all() and np.all(norms>0) and np.allclose(measured['norms'][:20],np.diag(H),atol=1e-6,rtol=1e-8),'All original20 full norms reproduce accepted Gram')
    total=math.fsum(m['branch_squared_norm'].values());p.require(math.isclose(float(products[-1]),total,abs_tol=1e-12,rel_tol=1e-8),'New full norm agrees with GPU export receipt')
    p.require(all(math.isclose(measured['branch_squared_norms'][k],v,abs_tol=1e-12,rel_tol=1e-8) for k,v in m['branch_squared_norm'].items()),'Every original parameter branch independently accumulated')
    checks=[]
    for j,target in enumerate(protocol['actual_output_seed_adjoint_targets']):
        want=target['actual_admitted_q_dot_saved_JVP'];got=float(products[j]/norms[j]);other=float(measured['independent_products'][j]/norms[j]);tol=plan['adjoint_abs_tolerance']+plan['adjoint_rel_tolerance']*abs(want)
        p.require(target['direction_index']==j and max(abs(got-want),abs(other-want))<=tol,'Every20 actual g dot unit_direction equals admitted q dot saved JVP at original numerical limits')
        checks.append(dict(direction_index=j,primary_expected_actual_q_dot_saved_JVP=want,observed_parameter_adjoint=got,independent_parameter_adjoint=other,numeric_limit=tol,scientific_tolerance=0))
    # Descriptive Gram information only; do not construct any parameter vector.
    R=H/np.outer(norms,norms);cross=products[:20]/norms;coeff=np.linalg.solve(R,cross);alternate=np.linalg.lstsq(R,cross,rcond=1e-12)[0]
    p.require(np.allclose(coeff,alternate,atol=1e-12,rtol=1e-7),'Independent small Gram information solves, not correction optimization')
    projection=float(cross@coeff);squared=float(products[-1]);residual=squared-projection
    p.require(residual>=-(1e-12+1e-8*squared),'Parameter Gram residual not materially negative')
    seed_review=p.read(mats['seed_review']);secondary=[dict(direction_index=r['direction_index'],actual_seed_pairing=r['actual_output_seed_pairing'],rounded_coefficient_reference=r['expected_float'],expected_exact=r['expected_exact']) for r in seed_review['real20_JVP_pairings']]
    budget();report=dict(status='PASS_ONE_COMPOSITE_PARAMETER_MAP_AND20_ADJOINTS_CPU_REVIEW',new_current_anchor_parameter_covectors=1,all21_full_input_SHAs_verified=True,fully_read_input_bytes=measured['bytes_read'],complete_parameter_coordinates=measured['coordinates'],named_layout=layout,gradient_map=m,adjoint_checks=checks,secondary_original_machine_coefficient_reference=secondary,
        descriptive_parameter_information=dict(squared_norm=squared,projection_on_existing20_squared_norm=projection,outside_existing20_squared_norm_raw=residual,normalized_outside_fraction=None if squared==0 else residual/squared,no_parameter_direction_constructed=True,numerical_diagnostic_not_finite_quality_proof=True),
        original_source_state_and_objects_restored=True,original_GPU_resources_closed=True,native_worker_exit=exit_fact,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,actual_stage_costs=worker['records'],new_parameter_points=0,new_parameter_directions=0,new_parameter_solutions=0,new_updates=0,quality='NOT_REEVALUATED',training_authorized=False,all_original173_metrics_42_regions_1440_floor_and_OR_protections_retained=True)
    print(json.dumps(dict(status=report['status'],binding=p.save('author_review_v1.json',report))),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Only --run inside a separately authorized owned pipeline')
