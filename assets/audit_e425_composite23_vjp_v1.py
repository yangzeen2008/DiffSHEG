"""Future one-map full CPU review. Never run during E425 preparation."""
from pathlib import Path
import hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
SOURCE='assets/audit_e425_composite23_vjp_v1.py'

def main():
    from assets import probe_e425_composite23_vjp_v1 as p
    from assets.composite23_parameter_review_e425_v1 import stream23,check_dependencies
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');pipeline=p.load('pipeline_deadline_v1.json')
    outcome=p.load('actual_outcome_v1.json');worker=p.load('worker_result_v1.json');qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();d=pipeline['descriptor'];start=clock.sample();deadline=min(start['tick']+1300*start['frequency_hz'],d['owner_start_tick']+2040*start['frequency_hz'])
    p.require(os.getppid()==d['owner_pid'] and plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Original CPU owner, reviewer source and plan')
    def phase_budget():p.require(qpc.require_domain(d,clock.sample())<deadline and not (p.OUT/'STOP.json').exists(),'CPU1300 within owner2040 and STOP')
    phase_budget();p.require(outcome['status']==worker['status']=='COMPLETE_ONE_E346_COMPOSITE23_OUTPUT_PARAMETER_VJPS_ZERO_UPDATE' and not outcome['errors'],'Completed real fixed-seed parameter VJP')
    clean=outcome['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and outcome['result']['parent_popen_close']['physical_handle_closed'],'GPU closed before full CPU streaming')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(worker)
    for row in protocol['sources']+protocol['protected']:p.verify(row,phase_budget)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),phase_budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large model inputs unchanged after actual worker full SHA')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    np.seterr(over='raise',invalid='raise',divide='raise',under='ignore');process=psutil.Process();peak=0;check_dependencies(p.require)
    def budget():
        nonlocal peak
        phase_budget();peak=max(peak,process.memory_info().rss);p.require(peak<2<<30 and 'torch' not in sys.modules,'CPU-only original2GiB bound')
        p.require(p.export_bytes()<32<<20,'Original bounded metadata exports')
    mats={r['role']:r['binding']['path'] for r in protocol['materials']};info=p.read(mats['current20_manifest']);layout=worker['named_layout']
    p.require(layout==info['named_layout'] and len(layout)==552 and len(worker['gradient_maps'])==worker['parameter_VJPs']==1 and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),2400),'Exact full graph, one map,552 tensors and2400 actual calls')
    p.require(len(worker['records'])==3 and len(worker['phase_receipts'])==2,'Two true forwards and one parameter VJP')
    restored=worker['phase_receipts'][-1]
    p.require(restored==p.load('restoration_receipt_v1.json') and restored['source_state_before']==restored['source_state_after']==protocol['derived_encoder_hash'] and restored['execution_before']==restored['execution_after'] and restored['source_restored'] and restored['original_objects_restored'] and restored['anchor_state_unchanged'],'Original state, RNG, mode, options, buffer and object restoration')
    p.require(p.snapshot(worker['raw_binding']['path'],budget)['binding']==worker['raw_binding'],'Actual primal/seed capture SHA')
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:archive={k.replace('fixed_candidate','complete_condition_ordinary',1):z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/mats['output_seed'],allow_pickle=False) as z:q=z['cotangent'].copy();analytic=z['independent_cotangent'].copy()
    p.require(len(raw)==28 and len(archive)==13,'Original13 normal,13 checkpoint and2 seed arrays')
    for key,value in archive.items():
        other=raw[key.replace('ordinary','checkpoint',1)];p.require(raw[key].dtype==other.dtype==value.dtype and raw[key].tobytes()==other.tobytes()==value.tobytes(),'Every original array exactly reproduces E346, including Float32 prefix/bool mask')
    label='composite23_output';phase=worker['phase_receipts'][0];m=worker['gradient_maps'][0];receipt=p.load(label+'_map_receipt_v1.json')
    p.require(receipt['gradient_map']==m and receipt['named_layout']==layout and receipt['temporary_anchor_hash']==protocol['temporary_anchor_hash'] and receipt['B1_hash']==protocol['B1_hash'] and not receipt['admitted'],'Original durable unadmitted map receipt')
    p.require(m['label']==phase['method']==label and phase['metric_spec']==protocol['metric_specs'][0] and phase['retain_graph'] is False and phase['internal_prefix_grad_flags']==[False,True,True,True],'One frozen seed on full generated-history graph')
    p.require(np.array_equal(q,raw[label+'_admitted_CPU_output_cotangent']) and np.array_equal(analytic,raw[label+'_analytic_CPU_output_cotangent']) and hashlib.sha256(q.tobytes()).hexdigest()==protocol['metric_specs'][0]['normal_sha256'],'Actual GPU seed matches admitted E424 full11520 coordinates')
    p.require(abs(phase['metric_value']-protocol['metric_specs'][0]['scalar_value'])<=1e-10+1e-9*abs(protocol['metric_specs'][0]['scalar_value']),'Fixed linear q dot Y anchor value')
    new=dict(role='new_composite23',binding=m['binding'],identity=p.common.identity(p.common.plain(ROOT/m['binding']['path'])),named_digest=m['named_digest'])
    p.require(new['binding']['bytes']==1248337792 and len(plan['existing22_files'])==22,'Exactly one complete new map plus22 original maps')
    # Uniform stable products on the actual rounded directions; never a BLAS
    # raw-dot result divided afterwards. Do not solve a Gram system here.
    measured=stream23(np,[new]+plan['existing22_files'],layout,plan['direction_rules'],plan['chunk_coordinates'],budget,p.require,p.common.identity,p.common.plain)
    p.require(measured['bytes_read']==plan['expected_full_stream_bytes'] and measured['full_SHAs_verified'] and measured['all_original_handles_closed'],'All23 full files and handles independently checked')
    products=measured['products'];total=math.fsum(m['branch_squared_norm'].values())
    p.require(math.isclose(products[-1],total,abs_tol=1e-12,rel_tol=1e-8),'Complete stable new-map norm agrees with GPU export')
    p.require(all(math.isclose(measured['branch_squared_norms'][k],v,abs_tol=1e-12,rel_tol=1e-8) for k,v in m['branch_squared_norm'].items()),'Every new-map named branch norm')
    checks=[]
    for j,target in enumerate(protocol['actual_output_seed_adjoint_targets']):
        want=target['actual_admitted_q_dot_saved_JVP'];got=products[j];tol=plan['adjoint_abs_tolerance']+plan['adjoint_rel_tolerance']*abs(want)
        checks.append(dict(direction_index=j,primary_expected_actual_q_dot_saved_JVP=want,observed_stable_parameter_adjoint=got,numeric_limit=tol,absolute_error=abs(got-want),arithmetic_allowance=measured['arithmetic_allowances'][j],scientific_tolerance=0,passed=target['direction_index']==j and abs(got-want)<=tol))
    # Preserve diagnostics even when a strict original adjoint fails. Coordinator
    # can only admit PASS; no rounding allowance enlarges the AD agreement gate.
    sample_binding=p.save('real_coordinate_product_checks_v1.json',dict(checks=measured['exact_coordinate_checks'],no_synthetic_inputs=True))
    all_pass=all(row['passed'] for row in checks);budget()
    report=dict(status='PASS_ONE_COMPOSITE23_PARAMETER_MAP_AND22_ADJOINTS_CPU_REVIEW' if all_pass else 'STOP_COMPOSITE23_ORIGINAL_ADJOINT_GATE_NO_RETRY',
        new_current_anchor_parameter_covectors=1,all23_full_input_SHAs_verified=True,fully_read_input_bytes=measured['bytes_read'],complete_parameter_coordinates=measured['coordinates'],named_layout=layout,gradient_map=m,adjoint_checks=checks,
        secondary_original_machine_coefficient_reference=plan['secondary_original_machine_expectations'],stable_product_sample_binding=sample_binding,
        descriptive_parameter_information=dict(squared_norm=products[-1],actual22_unit_direction_pairings=products[:22],parameter_nonzero=products[-1]>0,outside_existing22_norm_not_computed=True,no_Gram_solve_no_parameter_direction=True,no_finite_quality_proof=True),
        original_source_state_and_objects_restored=True,original_GPU_resources_closed=True,native_worker_exit=exit_fact,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,actual_stage_costs=worker['records'],new_parameter_points=0,new_parameter_directions=0,new_parameter_solutions=0,new_updates=0,quality='NOT_REEVALUATED',training_authorized=False,all_original173_metrics_42_regions_1440_floor_and_OR_protections_retained=True)
    b=p.save('author_review_v1.json',report);print(json.dumps(dict(status=report['status'],binding=b)),flush=True)
    p.require(all_pass,'All22 actual parameter/output adjoints must pass original gate')

if __name__=='__main__':
    if sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Only --run inside a separately authorized owned pipeline')
