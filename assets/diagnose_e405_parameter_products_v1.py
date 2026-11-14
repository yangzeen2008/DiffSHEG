# -*- coding: utf-8 -*-
"""Read three admitted maps to localize a stopped case; no execution retry.

Dekker error-free product expansions and fsum separate product/sum error from
the already observed forward/reverse discrepancy. No new direction is saved.
"""
from pathlib import Path
import hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
SOURCE='assets/diagnose_e405_parameter_products_v1.py'

def main():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');co=p.load('coordinator_result_v1.json');failure=p.load('saved_native28_failure_localization_v1.json')
    p.require(co['status']=='E404_DIRECTION_PIPELINE_STOP_NO_RETRY' and failure['failed_count']==2,'Only read-only localization of the original stopped case')
    qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();domain=co['original_deadline_descriptor']
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        p.require(time.monotonic()-began<70 and qpc.require_domain(domain,clock.sample())<domain['owner_deadline_tick'] and peak<2<<30,'Read-only CPU localization70sec/2GiB inside original600sec')
        p.require('torch' not in sys.modules,'No AD/model/GPU import')
    mats={r['role']:r for r in protocol['materials']};info=p.read(mats['manifest']['binding']['path']);spec=p.read(mats['normal_spec']['binding']['path']);indices=sorted(set(j for r in failure['failed_rows'] for j in r['raw20_support_indices']))
    p.require(indices==[9,11] and all(len(r['raw20_support_indices'])==1 for r in failure['failed_rows']),'Exactly the two observed one-basis failures; no unbounded map scan')
    authority=p.read('logs/e401_composite_vjp_preparation_20261018/CPU_review_plan_v1.json')['existing20_files']
    rows=[mats['direction']]+[authority[j] for j in indices];files=[];sha=[hashlib.sha256() for _ in rows];named=[hashlib.sha256() for _ in rows];partials={j:dict(g=[],ge=[],d=[],de=[],absolute_d=[]) for j in indices};coords=0;tiny_bound=0.
    def expanded_dot(a,b):
        product=a*b;ca=134217729.*a;ah=ca-(ca-a);al=a-ah;cb=134217729.*b;bh=cb-(cb-b);bl=b-bh
        e1=product-ah*bh;e2=e1-al*bh;e3=e2-ah*bl;error=al*bl-e3
        return math.fsum(product),math.fsum(error)
    try:
        for row in rows:
            p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original map identity before diagnostic read');f=(ROOT/row['binding']['path']).open('rb',buffering=0);files.append(f);p.require(p.common.identity(os.fstat(f.fileno()))==row['identity'],'Original diagnostic map handle')
        for item in info['named_layout']:
            for h in named:h.update(item['name'].encode()+str(tuple(item['shape'])).encode())
            for start in range(0,item['count'],262144):
                budget();n=min(262144,item['count']-start);values=[]
                for f,h,digest in zip(files,sha,named):
                    a=np.fromfile(f,dtype='<f8',count=n);p.require(a.size==n and np.isfinite(a).all() and float(np.max(np.abs(a),initial=0.))<1e100,'Complete finite coordinates in safe Dekker range');raw=memoryview(a).cast('B');h.update(raw);digest.update(raw);values.append(a)
                g=values[0];same_d=-g/protocol['direction_raw_norm']
                for j,h in zip(indices,values[1:]):
                    for key,a in (('g',g),('d',same_d)):
                        hi,lo=expanded_dot(a,h);partials[j][key].append(hi);partials[j][key+'e'].append(lo)
                    partials[j]['absolute_d'].append(float(np.abs(same_d*h).sum()))
                # A conservative allowance for any subnormal-product handling;
                # this is far below the original1e-10 gate and not new slack.
                tiny_bound+=n*float(np.finfo(np.float64).tiny)*32;coords+=n
        p.require(coords==156042224 and all(not f.read(1) for f in files),'Full156M coordinates and three exact EOFs')
        for row,f,h in zip(rows,files,sha):p.require(h.hexdigest()==row['binding']['sha256'] and p.common.identity(os.fstat(f.fileno()))==row['identity'] and p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Full diagnostic map SHA and stable original handles/paths')
    finally:
        for f in files:f.close()
    results=[]
    for failed in failure['failed_rows']:
        j=failed['raw20_support_indices'][0];v=partials[j];gdot=math.fsum(v['g']+v['ge']);actual_d_dot=math.fsum(v['d']+v['de']);normalization_after_sum=-gdot/protocol['direction_raw_norm'];observed=float(failed['independent_Decimal70_pairing']);tol=failed['original_numeric_limit']
        results.append(dict(metric=failed['metric'],raw_basis_index=j,original_predicted_adjoint=failed['expected_existing_parameter_map_adjoint'],compensated_full_g_dot_raw_basis=gdot,compensated_dot_then_normalize=normalization_after_sum,
            compensated_actual_rounded_d_dot_raw_basis=actual_d_dot,saved_output_Decimal70_pairing=failed['independent_Decimal70_pairing'],old_prediction_to_compensated_dot_difference=normalization_after_sum-failed['expected_existing_parameter_map_adjoint'],per_coordinate_normalization_rounding_effect=actual_d_dot-normalization_after_sum,
            output_vs_actual_rounded_d_parameter_dot_error=abs(observed-actual_d_dot),original_numeric_limit=tol,within_original_limit_using_actual_rounded_d=abs(observed-actual_d_dot)<=tol,absolute_parameter_product_sum=math.fsum(v['absolute_d'])))
    budget();report=dict(status='STOP_E405_PARAMETER_PRODUCT_DIAGNOSIS_ONLY_NO_ADMISSION',source_binding=p.snapshot(SOURCE)['binding'],fully_read_map_bindings=[r['binding'] for r in rows],full_map_bytes_read=3*1248337792,original_named_layout_hashes=[h.hexdigest() for h in named],coordinates=coords,rows=results,subnormal_product_allowance=tiny_bound,
        method='Dekker two-product residuals with independent fsum high/low reductions. CPU reconstruction uses exactly the already executed signed expression -g/positive_norm; no new direction or file is created. This analysis neither retries the stopped reviewer nor changes its target/tolerance/status.',
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,case_elapsed_at_diagnostic_end=(qpc.require_domain(domain,clock.sample())-domain['owner_start_tick'])/domain['frequency_hz'],new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,new_updates=0,new_column_admitted=False)
    b=p.save('parameter_product_failure_localization_v1.json',report);print(json.dumps(dict(status=report['status'],binding=b,seconds=report['CPU_seconds'],rows=results)),flush=True)
if __name__=='__main__':main()
