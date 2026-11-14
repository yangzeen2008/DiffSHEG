# -*- coding: utf-8 -*-
"""Three native physical cell maps: full49-file CPU numeric and geometry review."""
from pathlib import Path
import ast, hashlib, json, math, os, sys, time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e340_three_face_floors_parameter_v1 as p
SOURCE='assets/audit_e340_three_face_floors_parameter_v1.py'
COMPLETE='COMPLETE_THREE_FACE_FLOOR_PARAMETER_VJPS_ZERO_UPDATE'

def read(path):return json.loads((ROOT/path).read_bytes())

def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);p.require(not (p.OUT/'run_consumed_v1.json').exists(),'CPU startup review before GPU')
    paths=dict(known45='logs/e336_left_arm_seam_pose_parameter_20261018/augmented45_parameter_information_manifest_v1.json',numeric='logs/e339_three_face_floors_prepared_20261018/three_cell_cached_parameter_reference_v1.json',cell_review='logs/e339_three_face_floors_prepared_20261018/author_review_v1.json',basis='logs/e323_sixth_basis_batch_20261018/complete42_parameter_basis_manifest_v1.json',design='logs/e313_region_information_20261015/acquisition_design_v2.json',numeric_worker='logs/e312_parameter_direction_20261015/worker_result_v1.json',numeric_protocol='logs/e312_parameter_direction_20261015/protocol_v1.json')
    previous=read('logs/e336_left_arm_seam_pose_parameter_20261018/CPU_review_plan_v1.json');known=read(paths['known45']);numeric=read(paths['numeric']);old_protocol=read('logs/e336_left_arm_seam_pose_parameter_20261018/protocol_v1.json');proposal=read(protocol['proposal_binding']['path'])
    p.require(known['anchor_hash']==numeric['anchor_hash']==protocol['temporary_anchor_hash'] and known['B1_hash']==numeric['B1_hash']==protocol['B1_hash'] and known['named_layout']==read(paths['basis'])['named_layout']==read(paths['numeric_worker'])['named_layout'],'Exact fixed anchor/B1/552-name layout')
    p.require(p.snapshot(paths['known45'])['binding']==proposal['known45_manifest_binding'] and p.snapshot(paths['numeric'])['binding']==proposal['numeric_reference_binding'],'Exact independently completed known45 and three-cell references')
    # Reuse already SHA-verified original raw42/direction/jerk/body identities.
    big=previous['big_files'][:42]+[previous['big_files'][43],previous['big_files'][44]]
    pose=p.snapshot(known['additional_map']['binding']['path']);p.require(pose['binding']==known['additional_map']['binding'],'Exact existing full native pose map')
    big+=[dict(role='verified_pose',**pose),previous['big_files'][42]]
    p.require(len(big)==46 and len({x['binding']['path'] for x in big})==46 and all(x['binding']['bytes']==1248337792 for x in big),'Raw42+jerk/body/pose+direction in fixed46-file order')
    for row in big:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Stable big inputs; all full SHAs deferred to actual CPU streaming')
    text=(ROOT/p.SOURCE).read_text('utf8');old=(ROOT/'assets/probe_e336_left_arm_seam_pose_parameter_v1.py').read_text('utf8')
    for begin,end in [('    def run_phase(label,model_class):',"                            with np.load(ROOT/material['"),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:
        p.require(text[text.index(begin):text.index(end,text.index(begin))]==old[old.index(begin):old.index(end,old.index(begin))],'Actual initialization/checkpoint/live history and complete source/RNG/object restoration unchanged')
    tree=ast.parse(text);forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_')]
    p.require(not forbidden and "P=_physical(committed,**stats)[1][0,cell['frame'],cell['channel_index']]" in text and 'retain_graph=retain' in text,'Native physical scalar and direct real parameter VJP without update')
    for path in (p.SOURCE,SOURCE,'logs/run_e340_three_face_floors_pipeline_20261018_v1.py','assets/three_face_floors_review_e340_v1.py'):ast.parse((ROOT/path).read_text('utf8'))
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    # Small-matrix control uses measured existing parameter Gram, not simulated
    # module callbacks: duplicate three known vectors must add zero rank.
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    from assets.three_face_floors_review_e340_v1 import geometry,scalar
    G=np.asarray(known['parameter_Gram45']);control=geometry(np,G,G[:,42:45],G[42:45,42:45],p.require,[1e-8,1e-10,1e-12])
    p.require(all(v==45 for v in control['augmented48_rank_sensitivity'].values()) and max(map(abs,control['outside_old45_squared_norm_fractions']))<1e-8,'Measured known-map duplicate geometry control adds no rank')
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['anchor_raw'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/material['cell_cotangents'],allow_pickle=False) as z:q=z['critical_floor_normals'].copy()
    p.require(hashlib.sha256(anchor.tobytes()).hexdigest()==proposal['fixed_output_sha256'] and q.shape==(3,11520),'Exact archived anchor and three prepared normals')
    for cell,row,normal in zip(protocol['cells'],numeric['cells'],q):
        p.require(scalar(np,anchor,bank,cell)==row['values']['anchor']==cell['anchor_value'],'Independent original physical cell scalar')
        expected=np.zeros(11520);expected[cell['flattened_output_index']]=cell['output_normal_scale'];p.require(np.array_equal(normal,expected),'Every full output normal coordinate')
    cp=p.save('CPU_review_plan_v1.json',dict(status='FROZEN_THREE_CELL_FULL49_STREAM_REVIEW',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],inputs={k:p.snapshot(v) for k,v in paths.items()},big_files=big,CPU_seconds=180,CPU_RSS_bytes=2<<30,chunk_coordinates=262144,BLAS_threads=4,expected_parameter_coordinates=156042224,expected_full_files=49,expected_full_stream_bytes=61168551808,derivative_abs=1e-7,derivative_rel=1e-4,rank_sensitivity=[1e-8,1e-10,1e-12],all_original_quality_guards_retained=True))
    binding=p.save('prepared_review_v1.json',dict(status='PASS_THREE_NATIVE_CELL_EXECUTOR_AND_CPU_STATIC_STARTUP_CHECKS',CPU_plan_binding=cp,source_initialization_and_restoration_unchanged=True,known_parameter_Gram_duplicate_control=control['augmented48_rank_sensitivity'],all46_existing_big_file_identities_checked=True,small_source_and_input_SHAs_checked=True,full49_file_SHAs_not_yet_checked=True,live_resource_inventory_pending=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0))
    print(json.dumps(dict(status='PASS_THREE_CELL_EXECUTOR_CPU_PREPARED',binding=binding,GPU_started=False)),flush=True)

def main():
    p.common.framework_free();start=time.monotonic();plan=p.load('CPU_review_plan_v1.json');protocol=p.load('protocol_v1.json');pipeline=p.load('pipeline_deadline_v1.json');o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json')
    qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();begin=clock.sample();descriptor=pipeline['descriptor']
    deadline=min(begin['tick']+180*begin['frequency_hz'],descriptor['owner_start_tick']+860*begin['frequency_hz'])
    def phase_budget():p.require(qpc.require_domain(descriptor,clock.sample())<deadline and not (p.OUT/'STOP.json').exists(),'Shared owner860/CPU180 deadline and STOP')
    phase_budget();p.require(o['status']==w['status']==COMPLETE and not o['errors'],'Actual native GPU batch completed')
    clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Original GPU resources closed before CPU')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w)
    for row in protocol['sources']+protocol['materials']+protocol['protected']+list(plan['inputs'].values()):p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
    p.require(plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Frozen actual CPU source/protocol')
    phases=w['phase_receipts'];restored=phases[-1]
    p.require(p.load('restoration_receipt_v1.json')==restored and restored['source_state_before']==restored['source_state_after']==protocol['derived_encoder_hash'] and restored['execution_before']==restored['execution_after'] and restored['original_objects_restored'] and restored['source_restored'] and restored['anchor_state_unchanged'],'Actual original source/RNG/options/object restoration')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),4000) and w['parameter_VJPs']==3 and len(w['records'])==5 and len(w['gradient_maps'])==3 and len(phases)==4,'Exactly three native VJPs and4000 calls per network')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]=str(plan['BLAS_threads'])
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    from assets.three_face_floors_review_e340_v1 import scalar,stream,geometry
    from assets.individual_region_basis_e313_v1 import coefficient_matrices
    proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        phase_budget();peak=max(peak,proc.memory_info().rss);p.require(peak<plan['CPU_RSS_bytes'] and 'torch' not in sys.modules,'CPU2GiB and no Torch/device initialization')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};get=lambda key:read(plan['inputs'][key]['binding']['path']);known=get('known45');numeric=get('numeric');layout=w['named_layout']
    p.require(layout==known['named_layout']==get('basis')['named_layout']==get('numeric_worker')['named_layout'] and len(layout)==552 and sum(x['count'] for x in layout)==156042224,'All original552 tensor names/shapes/offsets')
    p.require(p.snapshot(w['raw_binding']['path'],budget)['binding']==w['raw_binding'],'Full raw parity/cotangent output SHA')
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['cell_cotangents'],allow_pickle=False) as z:q=z['critical_floor_normals'].copy()
    p.require(len(raw)==32 and np.array_equal(raw['complete_condition_ordinary_committed'],anchor) and np.array_equal(raw['complete_condition_checkpoint_committed'],anchor),'Every native committed output equal to fixed archived anchor')
    for key,value in raw.items():
        if key.startswith('complete_condition_checkpoint_'):p.require(np.array_equal(value,raw[key.replace('checkpoint','ordinary',1)]),'Every checkpoint/ordinary window/prefix/mask equal')
    new_inputs=[]
    for i,(m,phase,cell,label,retain) in enumerate(zip(w['gradient_maps'],phases[:3],protocol['cells'],protocol['cell_order'],protocol['VJP_retain_graph'])):
        receipt=p.load(label+'_map_receipt_v1.json');p.require(m['label']==phase['method']==label and receipt['gradient_map']==m and receipt['named_layout']==layout and not receipt['admitted'] and phase['coordinate']==cell and phase['retain_graph']==retain,'Exact per-cell ordered map/phase/durable receipt')
        qb=raw[label+'_bank_output_cotangent'];qd=raw[label+'_direct_output_cotangent'];p.require(np.array_equal(qb.reshape(-1),q[i]) and np.array_equal(qb,qd) and math.isclose(scalar(np,anchor,bank,cell),phase['metric_value'],abs_tol=1e-12,rel_tol=1e-12) and phase['internal_prefix_grad_flags']==[False,True,True,True],'Every native CPU/GPU11520 normal and physical scalar; live history')
        new_inputs.append(dict(role=label,binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path']))))
    result=stream(np,ROOT,plan['big_files']+new_inputs,layout,plan['chunk_coordinates'],budget,p.require);products=result['products'];checks=[]
    for i,(m,row) in enumerate(zip(w['gradient_maps'],numeric['cells'])):
        norm=float(products[46+i,i]);dot=float(products[45,i]);p.require(result['named_digests'][i]==m['named_digest'] and math.isclose(norm,math.fsum(m['branch_squared_norm'].values()),abs_tol=1e-6,rel_tol=1e-8),'All full named-coordinate hashes and exported branch norms')
        for resolution,d in row['cached_true_parameter_derivatives'].items():
            tol=plan['derivative_abs']+plan['derivative_rel']*abs(dot);checks.append(dict(cell=i,kind=resolution+'_vs_native_parameter_dot',numeric=d,parameter_dot=dot,error=abs(d-dot),tolerance=tol,passed=bool(abs(d-dot)<=tol)))
        d=row['cached_true_parameter_derivatives'];tol=plan['derivative_abs']+plan['derivative_rel']*max(map(abs,d.values()));checks.append(dict(cell=i,kind='two_parameter_step_resolutions',error=abs(d['h']-d['half_h']),tolerance=tol,passed=bool(abs(d['h']-d['half_h'])<=tol)))
    p.require(len(checks)==9 and all(x['passed'] for x in checks),'All nine native parameter checks against saved true probes')
    unused,C=coefficient_matrices(get('design')['spec'],np);cross=np.vstack([C@products[:42],products[42:45]]);H=products[46:49];geom=geometry(np,known['parameter_Gram45'],cross,H,p.require,plan['rank_sensitivity']);budget()
    report=dict(status='PASS_THREE_REAL_FACE_FLOOR_PARAMETER_MAPS_FULL_CPU_REVIEW',anchor_hash=known['anchor_hash'],B1_hash=known['B1_hash'],gradient_maps=w['gradient_maps'],named_layout=layout,cell_order=protocol['cell_order'],complete_parameter_coordinates=result['coordinates'],all49_full_input_SHAs_verified=True,fully_read_input_bytes=result['bytes_read'],parameter_nonzero_coordinates=result['nonzero'],parameter_directional_products=products[45].tolist(),new3_squared_norms=np.diag(H).tolist(),old45_parameter_cross_products=cross.tolist(),new3_parameter_cross_products=H.tolist(),numerical_checks=checks,passed_checks=9,total_checks=9,geometry=geom,actual_stage_costs=w['records'],GPU_parent_seconds=o['outer_elapsed_seconds'],CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,native_worker_exit=exit_fact,original_source_state_and_objects_restored=True,original_GPU_resources_closed=True,new_actual_parameter_VJPs=3,new_parameter_points=0,new_parameter_solutions=0,new_updates=0,actual_field_calls_per_network=4000,full1440_lower_floors_and_existential_upper_guard_retained=True,known_original_parameter_conditions_before_case=52,remaining_original_parameter_conditions_before_case=121,finite_quality_certified=False,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False)
    phase_budget();print(json.dumps(dict(status=report['status'],binding=p.save('author_review_v1.json',report),passed=9,seconds=report['CPU_seconds'])),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
