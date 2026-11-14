"""Future independent CPU actual JVP/protection review, no parameter reread."""
from pathlib import Path
from decimal import Decimal,localcontext
import hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
SOURCE='assets/audit_e428_direction_v1.py'

def review_composites(np,captured,material,ref,protocol,require,root):
    rows=[]
    for role,key in [('old_output_seed','old_composite_adjoint'),('middle_output_seed','middle_composite_adjoint'),('new_output_seed','new_composite_adjoint')]:
        with np.load(root/material[role]['binding']['path'],allow_pickle=False) as z:q=z['cotangent'].reshape(-1).copy();anchor=z['original_anchor_committed'].copy()
        require(np.array_equal(anchor,captured['primal_committed']),'Same genuine E346 seed anchor')
        v=captured['tangent_committed'].reshape(-1);observed=math.fsum(float(a)*float(b) for a,b in zip(q,v))
        with localcontext() as ctx:
            ctx.prec=100;independent=sum((Decimal.from_float(float(a))*Decimal.from_float(float(b)) for a,b in zip(q,v)),Decimal(0))
        want=ref[key];limit=protocol['adjoint_abs_tolerance']+protocol['adjoint_rel_tolerance']*abs(want)
        rows.append(dict(composite=key,expected=want,observed=observed,Decimal100_observed=str(independent),numeric_limit=limit,passed=max(abs(observed-want),abs(float(independent)-want))<=limit))
    require(len(rows)==3 and all(row['passed'] for row in rows),'All3 actual composite adjoints at original gates')
    return rows


def main():
    from assets import probe_e428_direction_v1 as p
    p.common.framework_free();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');d=p.load('pipeline_deadline_v1.json')['descriptor'];qpc,*unused=p.helpers();clock=qpc.clock_module().NativeQPC();began=time.monotonic();start=clock.sample();deadline=min(start['tick']+240*start['frequency_hz'],d['owner_start_tick']+2040*d['frequency_hz'])
    p.require(os.getppid()==d['owner_pid'],'Original shared owner starts independent CPU review')
    peak=0;process=None
    def budget():
        nonlocal peak
        p.require(qpc.require_domain(d,clock.sample())<deadline and not (p.OUT/'STOP.json').exists(),'Response CPU240/owner2040/STOP')
        if process is not None:peak=max(peak,process.memory_info().rss);p.require(peak<2<<30,'Original CPU2GiB')
    for row in protocol['sources']+protocol['protected']:p.verify(row,budget)
    p.require(plan['source_binding']==p.snapshot(SOURCE)['binding'] and plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Frozen reviewer and protocol')
    w=p.load('worker_result_v1.json');o=p.load('actual_outcome_v1.json');clean=o['owned_cleanup'];ref=p.load('stable_parameter_reference_v1.json')
    p.require(w['status']==o['status']=='COMPLETE_ONE_E428_DIRECTION_CAPTURE_NO_ADMISSION' and not o['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual GPU and owned resources closed before response review')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800) and w['source_probe_restored'] and w['original_parameter_and_buffer_objects_and_versions_restored'] and w['state_hash_before']==w['state_hash_after']==protocol['derived_encoder_hash'] and w['temporary_E346_and_B1_restored'] and w['durable_capture_before_post_hash'] and w['new_parameter_points']==w['optimizer_updates']==w['parameter_VJPs']==0,'Actual original model/state/object restoration and one true forward AD')
    p.require(w['reference_binding']==p.snapshot(p.NS+'/stable_parameter_reference_v1.json')['binding'] and ref['status']=='PASS_E428_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP' and ref['raw_JVP_not_observed'],'Same pre-output actual full parameter references')
    construction=p.read(w['signed_direction_binding']['path']);p.require(p.snapshot(w['signed_direction_binding']['path'],budget)['binding']==w['signed_direction_binding'] and construction['rounded_direction_named_digest']==ref['rounded_direction_named_digest'],'Actual GPU materializer exactly matches CPU named direction bytes')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    from assets.worker_platform_cache_e390_v1 import install
    p.require(p.snapshot(p.NS+'/platform_metadata_before_worker_v1.json',budget)['binding']==p.load('request_v1.json')['platform_metadata_binding'],'Actual owned same-host platform metadata binding')
    install(p.load('platform_metadata_before_worker_v1.json')['actual_metadata'],p.require)
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();p.require(not torch.cuda.is_initialized(),'No GPU context in CPU review')
    material={r['role']:r for r in protocol['materials']};get=lambda role:p.read(material[role]['binding']['path'])
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row),budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large original material identity only after actual worker/reference full SHA')
    p.require(w['direction_input']['binding']==material['direction']['binding'] and w['direction_input']['full_SHA_verified'] and w['direction_input']['named_digest']==protocol['direction_named_digest'] and w['anchor_input']['binding']==material['anchor_delta']['binding'] and w['anchor_input']['full_SHA_verified'],'Original full direction/anchor input provenance')
    p.require(p.snapshot(w['raw_binding']['path'],budget)['binding']==w['raw_binding']==p.load('direction_capture_v1.json')['raw_binding'],'Actual durable capture SHA')
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:captured={k:z[k].copy() for k in z.files}
    with np.load(ROOT/material['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/material['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    from assets.one_direction_data_e428_v1 import review_capture
    spec=dict(get('normal_spec'),actual_stable_expected_native28=[row['stable_expected_native_adjoint'] for row in ref['native28']]);result=review_capture(np,captured,archive,normals,spec,protocol,budget,p.require,direction_index=22)
    p.save('all28_adjoint_and13_primal_review_v1.json',result)
    extras=review_composites(np,captured,material,ref,protocol,p.require,ROOT)
    p.save('all3_composite_adjoint_review_v1.json',dict(rows=extras,reference_binding=w['reference_binding']))
    from assets.column_protection_e428_v1 import protect
    protection=protect(np,torch,captured,material,protocol,budget,p.require)
    from assets.certificate_column23_e427_v1 import evaluate
    certificate=evaluate(p.read(protection['path']),get('certificate_packet'),get('certificate'),get('primitive_model'),get('protection_numeric_plan'),p.require);cb=p.save('actual_new_column_certificate_review_v1.json',certificate)
    p.require(not certificate['original_certificate_still_annihilates_this_serialized_column'] and certificate['exact_entry_float']+certificate['inherited_numeric_agreement_envelope']<0,'Actual new column must support the fixed negative certificate direction; no feasibility inference')
    physical=p.read(protection['path']);eye=next(row for row in physical['raw_face_coordinates'] if (row['frame'],row['channel_index'])==(5,9))
    p.require(eye['raw_coordinate_plus_derivative']==eye['lower_slack_plus_derivative'],'Explicit original raw-eye lower response')
    p.save('original_eye_lower_response_v1.json',dict(row=eye,certificate_binding=cb,no_finite_step_claim=True))
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w);budget()
    b=p.save('author_review_v1.json',dict(status='PASS_E428_REFERENCE_FIRST_REAL_JVP31_AND_ALL_PROTECTIONS',all31_adjoint_checks_passed=True,all13_primal_arrays_exact=True,all3_internal_prefix_tangents_checked=True,all173_and_atomic_protection_checked=True,certificate_new_column_checked=True,protection_binding=protection,certificate_binding=cb,reference_binding=w['reference_binding'],actual_direction_index=22,native28_rows=result['rows'],composite3_rows=extras,original_worker_exit=exit_fact,original_source_and_GPU_resources_closed=True,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_parameter_points=0,new_parameter_VJPs=0,new_solves=0,new_updates=0,quality='NOT_REEVALUATED',training_authorized=False))
    print(json.dumps(dict(status='PASS_E428_ACTUAL_RESPONSE_REVIEW',binding=b)),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Only the separately authorized owned pipeline may run this review')
