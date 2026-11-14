# -*- coding: utf-8 -*-
"""Pure CPU: native left-arm seam-pose map and cached probes against old44 span."""
from pathlib import Path
import ast,hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e336_left_arm_seam_pose_parameter_v1 as p
SOURCE='assets/audit_e336_left_arm_seam_pose_parameter_v1.py';COMPLETE='COMPLETE_ONE_LEFT_ARM_POSE_PARAMETER_VJP_ZERO_UPDATE'

def read(path):return json.loads((ROOT/path).read_bytes())

def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);p.require(not (p.OUT/'run_consumed_v1.json').exists(),'CPU preflight before GPU')
    from assets.left_arm_pose_saved_output_e336_v1 import physical_pose,output_checks
    paths=dict(metric_cotangent='logs/e335_left_arm_seam_pose_preflight_20261018/fixed_left_arm_seam_pose_output_cotangent_v1.npz',old44_certificate='logs/e334_joint51_constraints_20261018/joint51_minimum_norm_certificate_v1.json',body_review='logs/e333_body_energy_parameter_20261018/author_review_v1.json',metric_preflight='logs/e335_left_arm_seam_pose_preflight_20261018/author_review_v1.json',metric_numeric='logs/e335_left_arm_seam_pose_preflight_20261018/cached_parameter_numeric_reference_v1.json',old43_certificate='logs/e331_jerk_constraint_extension_20261018/extended50_minimum_norm_certificate_v1.json',jerk_review='logs/e330_seam_jerk_parameter_20261018/author_review_v1.json',numeric_worker='logs/e312_parameter_direction_20261015/worker_result_v1.json',numeric_protocol='logs/e312_parameter_direction_20261015/protocol_v1.json',numeric_review='logs/e312_parameter_direction_20261015/author_review_v1.json',
        basis_manifest='logs/e323_sixth_basis_batch_20261018/complete42_parameter_basis_manifest_v1.json',geometry='logs/e324_full_parameter_geometry_20261018_r2/author_review_v1.json',Gram='logs/e324_full_parameter_geometry_20261018_r2/verified_stream_checkpoint_v1.json',design='logs/e313_region_information_20261015/acquisition_design_v2.json')
    w=read(paths['numeric_worker']);paths['numeric_raw']=w['raw_binding']['path'];numeric_protocol=read(paths['numeric_protocol']);numeric_review=read(paths['numeric_review'])
    p.require(numeric_review['passed_checks']==numeric_review['total_checks']==3 and numeric_protocol['temporary_anchor_hash']==protocol['temporary_anchor_hash']==w['temporary_anchor_hash'],'Previously validated real four parameter points and identical theta1')
    p.require(p.snapshot(paths['numeric_raw'])['binding']==w['raw_binding']==numeric_review['raw_binding'],'Exact archived real parameter outputs')
    sources=[p.snapshot(path) for path in (SOURCE,'assets/left_arm_pose_saved_output_e336_v1.py','assets/individual_region_basis_e313_v1.py')]
    # Original successful initialization, live generated prefixes and restoration.
    text=(ROOT/p.SOURCE).read_text(encoding='utf8');old=(ROOT/'assets/probe_e323_sixth_basis_batch_v1.py').read_text(encoding='utf8');begin='    def run_phase(label,model_class):';end="                            committed=result['committed'];stats="
    p.require(text[text.index(begin):text.index(end)]==old[old.index(begin):old.index(end)],'Successful actual complete graph initialization and checkpoint parity unchanged')
    begin="                require(digest(model.state_dict())==anchor_hash";end='    for label,cls in'
    p.require(text[text.index(begin):text.index(end)]==old[old.index(begin):old.index(end)],'Original exact model/RNG/object restoration checks unchanged')
    tree=ast.parse(text);forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_')]
    p.require(not forbidden and 'retain_graph=False' in text and "['gesture_pose']['seam']['left_arm']" in text,'One original parameter VJP, real native metric and no optimizer/update')
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    old_plan=read('logs/e324_full_parameter_geometry_20261018_r2/CPU_plan_v1.json');big=[dict(role=x['role'],binding=x['binding'],identity=x['identity']) for x in old_plan['big_files'][:42]]
    direction=numeric_protocol['direction_binding'];direction_row=p.snapshot(direction['path']);p.require(direction_row['binding']==direction,'Exact existing unit parameter direction');big.append(dict(role='cached_unit_joint_Adam',**direction_row))
    jerk=read(paths['jerk_review']);jerk_binding=jerk['gradient_map']['binding'];jerk_file=p.snapshot(jerk_binding['path']);p.require(jerk_file['binding']==jerk_binding and jerk['anchor_hash']==protocol['temporary_anchor_hash'],'Previously verified complete jerk map and same anchor');big.append(dict(role='verified_jerk_map',**jerk_file))
    body=read(paths['body_review']);body_binding=body['gradient_map']['binding'];body_file=p.snapshot(body_binding['path']);p.require(body_file['binding']==body_binding and body['anchor_hash']==protocol['temporary_anchor_hash'],'Verified complete body-energy map at same anchor');big.append(dict(role='verified_body_energy_map',**body_file))
    for item in big:p.require(p.common.identity(p.common.plain(ROOT/item['binding']['path']))==item['identity'],'Old full basis file identity stable; full SHA is checked in CPU pass')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/paths['numeric_raw'],allow_pickle=False) as z:raw={key:z[key+'_committed'].copy() for key in numeric_protocol['point_order']}
    values={key:physical_pose(np,v,bank) for key,v in raw.items()};derivatives=dict(h=(values['joint_Adam_h_plus']-values['joint_Adam_h_minus'])/2e-4,half_h=(values['joint_Adam_half_h_plus']-values['joint_Adam_half_h_minus'])/1e-4)
    original_preflight=read(paths['metric_preflight']);original_numeric=read(paths['metric_numeric']);p.require(original_preflight['status']=='PASS_CPU_NATIVE_LEFT_ARM_SEAM_POSE_PREFLIGHT' and all(abs(derivatives[k]-original_numeric['derivatives'][k])<1e-7 for k in derivatives),'Same original verified native pose derivative reference')
    error=abs(derivatives['h']-derivatives['half_h']);tol=1e-7+1e-4*max(map(abs,derivatives.values()));p.require(error<=tol,'Fixed two-resolution parameter probe agrees before new GPU work')
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/mats['quality_bank'],allow_pickle=False) as z:q=z['primitive79'][protocol['quality_cotangent_index']].reshape(1,60,192).copy()
    with np.load(ROOT/paths['metric_cotangent'],allow_pickle=False) as z:q_preflight=z['cotangent'].copy()
    p.require(np.array_equal(q,q_preflight) and original_preflight['cotangent_binding']==p.snapshot(paths['metric_cotangent'])['binding'] and original_preflight['cached_numeric_binding']==p.snapshot(paths['metric_numeric'])['binding'],'Exact E335 native cotangent and parameter probe bindings')
    output_fd=output_checks(np,anchor,bank,q)
    p.save('independent_output_preflight_v1.json',dict(status='PASS_FOUR_INDEPENDENT_OUTPUT_POSE_DIFFERENCES',checks=output_fd,anchor_pose_error=physical_pose(np,anchor,bank),GPU_calls=0))
    numeric=p.save('cached_parameter_numeric_reference_v1.json',dict(metric=protocol['selected_metric'],values=values,central_derivatives=derivatives,fixed_h=[1e-4,5e-5],two_resolution_error=error,tolerance=tol,raw_binding=w['raw_binding'],direction_binding=direction,actual_new_model_calls=0))
    cp=p.save('CPU_review_plan_v1.json',dict(status='FROZEN_ONE_LEFT_ARM_POSE_FULL_MAP_NUMERIC_AND_44_SPAN_REVIEW',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],helper_sources=sources,
        inputs={k:p.snapshot(v) for k,v in paths.items()},big_files=big,numeric_binding=numeric,CPU_seconds=150,CPU_RSS_bytes=2<<30,chunk_coordinates=262144,BLAS_threads=4,
        expected_parameter_coordinates=156042224,expected_numeric_checks=3,derivative_abs=1e-7,derivative_rel=1e-4,rank_relative=1e-10,rank_sensitivity=[1e-8,1e-10,1e-12],whole_case_seconds=600,all_original_model_and_quality_gates_held=True))
    p.save('prepared_review_v1.json',dict(status='PASS_PREPARED_SINGLE_REAL_LEFT_ARM_POSE_VJP_AND_CACHED_NUMERIC_REVIEW',CPU_plan_binding=cp,actual_graph_initialization_unchanged=True,restoration_checks_unchanged=True,cached_numeric_derivatives=derivatives,new_GPU_calls=0))
    print(json.dumps(dict(status='PASS_PREPARED_SINGLE_REAL_LEFT_ARM_POSE_VJP_AND_CACHED_NUMERIC_REVIEW',binding=cp,derivatives=derivatives)),flush=True)

def main():
    p.common.framework_free();start=time.monotonic();plan=p.load('CPU_review_plan_v1.json');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');pipeline=p.load('pipeline_deadline_v1.json')
    qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC()
    def total_budget():p.require(qpc.require_domain(pipeline['descriptor'],clock.sample())<pipeline['descriptor']['owner_deadline_tick'],'Original10min includes full CPU review')
    total_budget();p.require(o['status']==w['status']==COMPLETE and not o['errors'],'Original GPU worker successful')
    clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'GPU resources closed before fresh CPU')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w)
    for row in protocol['sources']+protocol['materials']+protocol['protected']+list(plan['inputs'].values())+plan['helper_sources']:p.verify(dict(binding=row['binding'],identity=row['identity']),total_budget)
    p.require(plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Frozen source and protocol')
    final=w['phase_receipts'][-1];phase=w['phase_receipts'][0];p.require(p.load('restoration_receipt_v1.json')==final and final['source_state_before']==final['source_state_after']==protocol['derived_encoder_hash'] and final['execution_before']==final['execution_after'] and final['source_restored'] and final['original_objects_restored'] and final['anchor_state_unchanged'],'Actual source/options/RNG/object restoration')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400) and len(w['records'])==3 and w['parameter_VJPs']==1 and len(w['gradient_maps'])==1,'Exactly one real metric VJP and2400 fields')
    m=w['gradient_maps'][0];receipt=p.load(m['label']+'_map_receipt_v1.json');p.require(receipt['gradient_map']==m and receipt['named_layout']==w['named_layout'] and not receipt['admitted'],'Same durable original map publication')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]=str(plan['BLAS_threads'])
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.left_arm_pose_saved_output_e336_v1 import physical_pose,output_checks
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        total_budget();peak=max(peak,proc.memory_info().rss);p.require(time.monotonic()-start<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not (p.OUT/'STOP.json').exists(),'CPU150sec/2GiB/STOP')
        p.require('torch' not in sys.modules,'CPU review cannot initialize Torch or CUDA')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};get=lambda k:read(plan['inputs'][k]['binding']['path'])
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    p.require(p.snapshot(w['raw_binding']['path'])['binding']==w['raw_binding'],'Complete native raw output binding')
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/mats['quality_bank'],allow_pickle=False) as z:q_cpu=z['primitive79'][protocol['quality_cotangent_index']].reshape(1,60,192).copy()
    p.require(np.array_equal(raw['complete_condition_ordinary_committed'],anchor) and np.array_equal(raw['complete_condition_checkpoint_committed'],anchor),'Exact full ordinary/checkpoint forward parity with original anchor')
    for key in list(raw):
        if key.startswith('complete_condition_checkpoint_'):p.require(np.array_equal(raw[key],raw[key.replace('checkpoint','ordinary',1)]),'Every actual checkpoint window/history/mask equal')
    value=physical_pose(np,anchor,bank);qb=raw[m['label']+'_bank_output_cotangent'];qd=raw[m['label']+'_direct_output_cotangent'];qerror=float(np.max(np.abs(qb-qd)));output_fd=output_checks(np,anchor,bank,qb)
    p.require(np.array_equal(qb,q_cpu) and qerror<=phase['output_normal_tolerance'] and math.isclose(value,phase['metric_value'],abs_tol=1e-6,rel_tol=1e-10),'All11520 CPU/bank/GPU native pose cotangent and independent scalar coordinates and scalar')
    layout=w['named_layout'];manifest=get('basis_manifest');numeric_worker=get('numeric_worker');p.require(layout==manifest['named_layout']==numeric_worker['named_layout'] and sum(x['count'] for x in layout)==156042224 and len(layout)==552,'Every source552 tensor name/shape/offset matches original basis and parameter direction')
    spec=get('design')['spec'];G=np.asarray(get('Gram')['parameter_Gram']);geometry=get('geometry');p.require(np.array_equal(G,np.asarray(geometry['geometry']['parameter_Gram'])) and protocol['temporary_anchor_hash']==manifest['anchor_hash']==geometry['anchor_hash'],'Same verified old42 Gram and complete model anchor')
    old43=np.asarray(get('old43_certificate')['parameter_Gram43']);jerk=get('jerk_review');p.require(np.array_equal(old43[:42,:42],G) and np.array_equal(old43[:42,42],np.asarray(jerk['old42_parameter_cross_products'])) and old43[42,42]==jerk['parameter_squared_norm'] and jerk['anchor_hash']==protocol['temporary_anchor_hash'],'Exact independently certified old43 Gram')
    old44=np.asarray(get('old44_certificate')['parameter_Gram44']);body=get('body_review');p.require(np.array_equal(old44[:43,:43],old43) and np.array_equal(old44[:43,43],np.asarray(body['old43_parameter_cross_products'])) and old44[43,43]==body['parameter_squared_norm'] and body['anchor_hash']==protocol['temporary_anchor_hash'],'Exact independently certified old44 Gram')
    inputs=plan['big_files'][:42]+[dict(role='new_left_arm_pose_map',binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path'])))]+plan['big_files'][42:]
    files=[];flat=[hashlib.sha256() for x in inputs];named=hashlib.sha256();cross=np.zeros(42);correction=np.zeros(42);norm_terms=[];dot_terms=[];jerk_dot_terms=[];body_dot_terms=[];nonzero=0;coordinates=0
    try:
        for item in inputs:
            p.require(p.common.identity(p.common.plain(ROOT/item['binding']['path']))==item['identity'],'Original full input identity');files.append((ROOT/item['binding']['path']).open('rb',buffering=0))
        for item in layout:
            named.update(item['name'].encode()+str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],plan['chunk_coordinates']):
                budget();n=min(plan['chunk_coordinates'],item['count']-offset);x=np.empty((46,n),dtype=np.float64)
                for i,f in enumerate(files):
                    data=memoryview(x[i]).cast('B');p.require(f.readinto(data)==len(data),'Every full original/basis/direction coordinate');flat[i].update(data)
                p.require(np.isfinite(x).all(),'All46 complete native streams finite');g=x[42];named.update(memoryview(g).cast('B'));add=x[:42]@g-correction;t=cross+add;correction=(t-cross)-add;cross=t;norm_terms.append(float(g@g));dot_terms.append(float(g@x[43]));jerk_dot_terms.append(float(g@x[44]));body_dot_terms.append(float(g@x[45]));nonzero+=int(np.count_nonzero(g));coordinates+=n
        p.require(coordinates==156042224 and all(f.read(1)==b'' for f in files),'All46 files exact full EOF')
        for item,f,h in zip(inputs,files,flat):p.require(p.common.identity(os.fstat(f.fileno()))==item['identity'] and h.hexdigest()==item['binding']['sha256'],'All46 complete byte SHAs and stable original handles')
    finally:
        for f in files:f.close()
    p.require(named.hexdigest()==m['named_digest'],'New complete named-coordinate hash');norm2=math.fsum(norm_terms);dot=math.fsum(dot_terms);p.require(norm2>0 and math.isclose(norm2,math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-6,rel_tol=1e-8),'Actual full parameter gradient norm and branch accounting')
    numeric=p.load('cached_parameter_numeric_reference_v1.json');checks=[]
    for label,d in numeric['central_derivatives'].items():
        tol=plan['derivative_abs']+plan['derivative_rel']*abs(dot);checks.append(dict(kind=label+'_vs_complete_parameter_dot',numeric=d,parameter_dot=dot,error=abs(d-dot),tolerance=tol,passed=abs(d-dot)<=tol))
    d=numeric['central_derivatives'];tol=plan['derivative_abs']+plan['derivative_rel']*max(map(abs,d.values()));checks.append(dict(kind='two_resolution_agreement',error=abs(d['h']-d['half_h']),tolerance=tol,passed=abs(d['h']-d['half_h'])<=tol))
    B,C=coefficient_matrices(spec,np);individual_cross=np.r_[C@cross,math.fsum(jerk_dot_terms),math.fsum(body_dot_terms)];G=old44;norms=np.sqrt(np.diag(G));R=G/np.outer(norms,norms);normalized_cross=individual_cross/norms/math.sqrt(norm2);projection=np.linalg.solve(R,normalized_cross);projection2=np.linalg.lstsq(R,normalized_cross,rcond=1e-12)[0]
    p.require(np.allclose(projection,projection2,atol=1e-10,rtol=1e-8),'Two independent old44-span projection solvers agree');fraction=1.-float(normalized_cross@projection);p.require(-1e-7<=fraction<=1+1e-7,'Physical new gradient projection fraction')
    extended=np.block([[R,normalized_cross[:,None]],[normalized_cross[None,:],np.ones((1,1))]]);eig=np.linalg.eigvalsh(extended);p.require(eig[0]>=-1e-8,'Augmented45 Gram numerically PSD');ranks={str(t):int(np.count_nonzero(eig>t*eig[-1])) for t in plan['rank_sensitivity']}
    passed=sum(x['passed'] for x in checks);p.require(passed==3,'Actual new parameter gradient passes both cached real directional derivatives')
    budget();result=dict(status='PASS_ONE_REAL_LEFT_ARM_POSE_PARAMETER_VJP_NUMERICS_COST_AND_44_SPAN',source_binding=p.snapshot(SOURCE)['binding'],gradient_map=m,named_layout=layout,raw_binding=w['raw_binding'],metric=protocol['selected_metric'],anchor_hash=protocol['temporary_anchor_hash'],B1_hash=protocol['B1_hash'],
        complete_parameter_coordinates=coordinates,parameter_nonzero_coordinates=nonzero,parameter_squared_norm=norm2,parameter_directional_product=dot,numerical_checks=checks,passed_checks=passed,total_checks=3,
        CPU_bank_GPU_cotangent_max_error=qerror,independent_output_derivative_checks=output_fd,all46_full_input_SHAs_verified=True,fully_read_input_bytes=46*coordinates*8,
        old44_parameter_cross_products=individual_cross.tolist(),outside_old44_squared_norm_fraction=fraction,augmented45_normalized_eigenvalues=eig.tolist(),augmented45_rank_sensitivity=ranks,new_independent_parameter_direction_verified=all(v==45 for v in ranks.values()),
        actual_stage_costs=w['records'],GPU_parent_seconds=o['outer_elapsed_seconds'],CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,GPU_peak_allocated_bytes=w['CUDA_peak_allocated_bytes'],native_worker_exit=exit_fact,
        original_source_state_and_objects_restored=True,original_GPU_resources_closed=True,new_actual_parameter_VJPs=1,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,actual_field_calls_per_network=2400,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False,
        interpretation='This one native left-arm seam-pose gradient is genuinely measured in parameter space. It does not validate the other72 output directions, a parameter update, finite quality, or a19-map cost projection.')
    total_budget();print(json.dumps(dict(status=result['status'],binding=p.save('author_review_v1.json',result),passed=passed,outside_fraction=fraction,rank_sensitivity=ranks,seconds=result['CPU_seconds'])),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
