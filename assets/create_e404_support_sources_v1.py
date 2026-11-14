# -*- coding: utf-8 -*-
"""Generate a source-auditable CPU reviewer and one-case launcher."""
from pathlib import Path
import ast,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.build_e404_direction_preparation_v1 import rename,once,REVIEW,START

def main():
    text=rename((ROOT/'assets/audit_e392_direction_v1.py').read_text('utf8'))
    begin=text.index('    if preflight:\n        # Actual immutable');end=text.index('\n    else:\n        outcome=',begin)
    preflight="""    if preflight:
        from fractions import Fraction as F
        # Only existing output arrays and admitted receipts. Do not invoke the
        # future materializer, a real model, or a fake new-direction capture.
        for role in ('direction','anchor_delta'):
            p.require(p.common.identity(p.common.plain(ROOT/material[role]['binding']['path']))==material[role]['identity'],'Full parameter input identity only; no full map read in CPU preparation')
        prediction=get('signed_prediction');design=get('acquisition_design');admission=get('signed_source_admission')
        p.require(material['direction']['binding']==admission['gradient_map']['binding']==protocol['signed_gradient_binding'] and protocol['direction_named_digest']==admission['gradient_map']['named_digest'],'Actual admitted composite parameter map, named digest and fixed input')
        p.require(protocol['direction_index']==20 and protocol['direction_sign']==-1 and protocol['direction_raw_norm']==prediction['parameter_norm']==design['raw_gradient_normalizer'] and protocol['direction_raw_squared_norm']==admission['descriptive_parameter_information']['squared_norm'],'Fixed negative direction and positive measured normalization')
        oldb=design['original_normal_spec_binding'];p.require(p.snapshot(oldb['path'],budget)['binding']==oldb,'Original20 normal spec binding');old=p.read(oldb['path'])
        p.require(spec['expected_native_adjoint_response']==[r+[prediction['native28_predictions'][i]['expected_native_adjoint']] for i,r in enumerate(old['expected_native_adjoint_response'])],'Keep original20 columns and append one non-zero-filled predicted column')
        raw=[-F(math.sqrt(manifest['current20_Gram'][j][j]))*F(r['observed_parameter_adjoint'])/F(protocol['direction_raw_norm']) for j,r in enumerate(admission['adjoint_checks'])]
        for i,row in enumerate(prediction['native28_predictions']):
            value=F(spec['native_chain_factors'][i])*sum((F(a)*v for a,v in zip(spec['recovery28_from_current20'][i],raw)),F(0))
            exact=row['exact_expression_from_archived_rounded_observations']
            p.require(value==F(int(exact['numerator']),int(exact['denominator'])) and row['expected_native_adjoint']!=0,'All28 exact rounded-observation expressions independently reconstructed; preserve small nonzero predictions')
        with np.load(ROOT/material['extra_output_seed']['binding']['path'],allow_pickle=False) as z:seed={k:z[k].copy() for k in ('cotangent','original_anchor_committed')}
        p.require(seed['cotangent'].shape==(1,60,192) and seed['cotangent'].dtype==np.float64 and np.isfinite(seed['cotangent']).all() and np.any(seed['cotangent']) and np.array_equal(seed['original_anchor_committed'],archive['fixed_candidate_committed']),'Actual fixed output q at exact saved E346 output')
        parsed=[]
        for path in (p.SOURCE,p.ADAPTER,p.COORD,p.REVIEW,p.START,'assets/signed_direction_e404_v1.py'):
            tree=ast.parse((ROOT/path).read_bytes());parsed.append(path)
            p.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','grad','Adam','SGD','AdamW','step') for n in ast.walk(tree)),'No reverse-mode, solver or optimizer calls in new executor sources')
        adapter=(ROOT/p.ADAPTER).read_text('utf8');old_adapter=(ROOT/'assets/directional_response_forward_ad_e380_v1.py').read_text('utf8')
        p.require(adapter.replace('ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD','ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE')==old_adapter,'Original actual forward AD algorithm byte-identical except authorized scope')
        worker=(ROOT/p.SOURCE).read_text('utf8')
        p.require('consume=signed.consume' in worker and 'signed_receipt=signed.receipt()' in worker and 'model=CompleteReference(' in worker and worker.index('capture_binding=snapshot(')<worker.index('receipt=dict(status='),'Real complete reference and durable raw capture before final state receipt')
        old_gate=get('native_gate_receipt');p.require(old_gate['status']=='PASS_NATIVE_GATE_PREFLIGHT_ON_EXISTING_REAL_OUTPUTS' and old_gate['passed_original173_metrics']==147 and old_gate['passed_original42_regions']==41 and old_gate['passed_lower_floors']==1440 and old_gate['existential_upper_guard_passed'],'Existing complete original native gate facts retained')
        budget();result=dict(status='PASS_E404_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY',original28_predictions_independently_reassembled=True,archived_output_normal_rows_rehashed=20,original13_saved_arrays_loaded=True,actual_output_q_binding=material['extra_output_seed']['binding'],parsed_executor_sources=parsed,
            full_parameter_map_reads=0,large_parameter_inputs_identity_only=True,actual_JVP_observations=0,actual_direction_materializer_not_invoked=True,actual_capture_review_not_invoked=True,no_fake_model_or_tangent_inputs=True,
            new_GPU_calls=0,new_model_calls=0,new_AD_operations=0,new_parameter_directions=0,new_solves=0,new_parameter_points=0,new_updates=0,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak)
        binding=p.save('real_input_CPU_preflight_v1.json',result)
"""
    text=text[:begin]+preflight+text[end:]
    text=once(text,"time.monotonic()-began<(60 if preflight else 80)","time.monotonic()-began<(90 if preflight else 80)")
    text=once(text,"if preflight and row['role'] not in ('anchor_delta','direction'):p.verify(p.clean_row(row),budget)","if preflight:\n            if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row),budget)\n            else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large input original identity only during CPU preflight')")
    anchor="        result=review_capture(np,captured,archive,normals,spec,protocol,budget,p.require,direction_index=protocol['direction_index'])"
    extra="""        construction_binding=w['signed_direction_binding'];p.require(p.snapshot(construction_binding['path'],budget)['binding']==construction_binding,'Actual signed materialization receipt binding')
        construction=p.read(construction_binding['path'])
        p.require(construction['direction_sign']==-1 and construction['positive_raw_normalizer']==protocol['direction_raw_norm'] and construction['source_gradient_binding']==material['direction']['binding'] and construction['source_gradient_full_SHA_and_named_digest']==w['direction_input'],'Actual negative signed full input stream, never substitute theoretical target')
        with np.load(ROOT/material['extra_output_seed']['binding']['path'],allow_pickle=False) as z:seed={k:z[k].copy() for k in ('cotangent','original_anchor_committed')}
        from assets.signed_direction_e404_v1 import composite_review
        composite=composite_review(np,captured,seed,construction,protocol,budget,p.require)
        composite_binding=p.save('extra_composite_adjoint_review_v1.json',composite)
"""
    text=once(text,anchor,extra+anchor)
    anchor="        protection_binding=protect(np,torch,captured,material,protocol,budget,p.require)"
    extra="""
        from assets.certificate_new_column_e403_v1 import evaluate
        certificate_review=evaluate(p.read(protection_binding['path']),get('certificate_packet'),get('certificate'),get('primitive_model'),get('protection_numeric_plan'),p.require)
        certificate_binding=p.save('actual_new_column_certificate_review_v1.json',certificate_review)
        p.require(not certificate_review['original_certificate_still_annihilates_this_serialized_column'] and certificate_review['negative_at_inherited_numeric_agreement_limits'],'New actual column must corroborate fixed negative certificate direction at original numeric agreement limits; no feasibility claim')
"""
    text=once(text,anchor,anchor+extra)
    text=once(text,"all173_and_atomic_protection_checked=True,protection_binding=protection_binding,","all173_and_atomic_protection_checked=True,protection_binding=protection_binding,extra_composite_adjoint_checked=True,extra_composite_adjoint_binding=composite_binding,certificate_new_column_checked=True,certificate_new_column_binding=certificate_binding,")
    text=once(text,"time.monotonic()-began<80 and", "time.monotonic()-began<110 and")
    launcher=rename((ROOT/'assets/start_e392_direction_v1.py').read_text('utf8'))
    begin=launcher.index('def ready():');end=launcher.index('\n\ndef launch():',begin)
    ready="""def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);review=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');plan=p.load('CPU_review_plan_v1.json')
    p.require(review['status']=='PASS_E404_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED' and not review['errors'] and not review['GPU_started'],'Actual real-output CPU preflight passed, new GPU direction remains unmeasured')
    clean=review['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'CPU preflight original Job and handle closed')
    clean=native['owned_cleanup'];p.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual nested CPU lifecycle hard stop and closure')
    p.require(plan['preflight_full_map_reads']==0 and protocol['watchdog_seconds']+protocol['CPU_seconds']+protocol['cleanup_reserve_seconds']==600 and protocol['direction_sign']==-1 and protocol['direction_index']==20,'Concrete single600sec case with negative sign and full original protections')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identity; full SHA deferred to actual case')
    p.require(not any((p.OUT/name).exists() for name in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json','signed_direction_materialization_v1.json')),'CPU preparation has not issued GPU authorization or materialized a new direction')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_E404_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED',direction_index=20,protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],GPU_started=False,new_direction_materialized=False,actual_new_direction_JVP_unmeasured=True,shared_seconds=600,field_cap=800,parameter_VJPs=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E404_STARTUP_READY_NO_GPU',binding=b)),flush=True)
"""
    launcher=launcher[:begin]+ready+launcher[end:]
    launcher=once(launcher,"and not (p.OUT/'pipeline_deadline_v1.json').exists(),'Separate future actual authorization, one unconsumed total clock'","and not (p.OUT/'pipeline_deadline_v1.json').exists() and not (p.OUT/'root_attempt_v1.json').exists(),'Separate future actual authorization, one unconsumed total clock'")
    anchor='    unused,unused,closer,support=p.helpers();proc=None;closed=None;errors=[];began=time.monotonic()'
    launcher=once(launcher,anchor,"    p.save('root_attempt_v1.json',dict(authorization_binding=p.snapshot(p.NS+'/user_authorization_v1.json')['binding'],case_seconds=600,root_guard_seconds=610,automatic_retries=0))\n"+anchor)
    for path,source in ((REVIEW,text),(START,launcher)):
        ast.parse(source)
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(source)
    print('Created real-review and one-case startup sources; no framework or model imported')
if __name__=='__main__':main()
