# -*- coding: utf-8 -*-
"""Adapt a real single-JVP worker without constructing any direction or model."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e404_direction_preparation_v1.py';NS='logs/e404_certificate_direction_preparation_20261018';OUT=ROOT/NS
WORKER='assets/probe_e404_direction_v1.py';REVIEW='assets/audit_e404_direction_v1.py';START='assets/start_e404_direction_v1.py';COORD='logs/run_e404_direction_pipeline_20261018_v1.py'
ADAPTER='assets/directional_response_forward_ad_e404_v1.py';MATERIALIZER='assets/signed_direction_e404_v1.py';PROTECTION='assets/column_protection_e404_v1.py'
OLD='logs/e392_final_direction_batch_20261018/direction_19/';PRIOR='logs/e403_direction_expansion_design_20261018/'

def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('xb') as f:f.write((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def once(text,old,new):
    c.require(text.count(old)==1,'Unique adaptation: '+old[:65]);return text.replace(old,new)
def rename(text):
    for a,b in [('e392_direction','e404_direction'),('E392','E404'),('column_protection_e392','column_protection_e404'),('e392_final_direction_batch_20261018',NS.split('/')[-1])]:text=text.replace(a,b)
    return text

def main():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh signed-JVP CPU preparation')
    def budget():c.require(time.monotonic()-began<90,'CPU builder90sec')
    prior=read(PRIOR+'execution_summary_20261018_v1.json');sb=prior['next_CPU_scope_binding'];c.require(c.snapshot(sb['path'],budget)['binding']==sb,'Accepted CPU-only executor scope');scope=read(sb['path'])
    for key in ('acquisition_design_binding','prediction_binding','independent_design_review_binding','certificate_helper_binding'):
        b=scope[key];c.require(c.snapshot(b['path'],budget)['binding']==b,'Fixed E403 signed design and helper')
    c.require(c.identity(c.plain(ROOT/scope['gradient_binding']['path']))==scope['gradient_identity'],'Admitted g identity only; never full map read here')
    design=read(scope['acquisition_design_binding']['path']);prediction=read(scope['prediction_binding']['path']);old=read(OLD+'protocol_v1.json')
    actual=read('logs/e401_composite_vjp_preparation_20261018/actual_execution_summary_20261018_v1.json');g=read(actual['CPU_review_binding']['path'])['gradient_map']
    c.require(g['binding']==scope['gradient_binding'] and prediction['prospective_direction_sign']==-1 and prediction['parameter_norm']==design['raw_gradient_normalizer'],'Exactly admitted full g, fixed negative sign and normalization')
    baseline=(ROOT/'assets/probe_e392_direction_v1.py').read_text('utf8');worker=rename(baseline)
    begin=worker.index("BATCH_NS='");end=worker.index('\n\n\ndef read(',begin)
    worker=worker[:begin]+"BATCH_NS='"+NS+"'\nDIRECTION_INDEX=20\nNS=BATCH_NS;OUT=ROOT/NS\nSCOPE='ONE_E404_NEW_CERTIFICATE_DIRECTION_AND_CPU_TOTAL_600_SECONDS'"+worker[end:]
    worker=once(worker,"ADAPTER='assets/directional_response_forward_ad_e380_v1.py'","ADAPTER='"+ADAPTER+"'")
    worker=once(worker,'DIRECTION_INDEX in (16,17,18,19)','DIRECTION_INDEX==20 and protocol[\'direction_sign\']==-1')
    worker=once(worker,"shutil.disk_usage(ROOT).free>=2<<30,'Fresh disk2GiB available'","shutil.disk_usage(ROOT).free>=16<<30,'Fresh disk16GiB available'")
    worker=once(worker,'from assets.directional_response_forward_ad_e380_v1 import run_one_direction','from assets.directional_response_forward_ad_e404_v1 import run_one_direction')
    first=worker.index('    def direction_tensor(item,value):');last=worker.index("    require(digest(state)",first)
    worker=worker[:first]+"""    from assets.signed_direction_e404_v1 import Materializer
    signed=Materializer(np=np,torch=torch,device=opt.device,protocol=protocol,require=require)
    direction_input=stream(material_rows['direction'],layout,np,ROOT,common,budget,consume=signed.consume,named_digest=protocol['direction_named_digest'])
    require(math.isclose(direction_input['squared_norm'],protocol['direction_raw_squared_norm'],rel_tol=1e-10,abs_tol=1e-12),'Actual complete source gradient norm, fixed normalization')
    direction=signed.direction;signed_receipt=signed.receipt()
    signed_binding=save('signed_direction_materialization_v1.json',dict(**signed_receipt,source_gradient_full_SHA_and_named_digest=direction_input))
"""+worker[last:]
    worker=once(worker,"scope='ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE'","scope='ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD'")
    worker=once(worker,'del result,state,direction,model;','del result,state,direction,signed,model;')
    worker=once(worker,"actual_counts=calls,raw_binding=capture_binding,anchor_input=anchor_input,direction_input=direction_input,named_layout=layout,","actual_counts=calls,raw_binding=capture_binding,anchor_input=anchor_input,direction_input=direction_input,named_layout=layout,signed_direction_binding=signed_binding,")
    # Keep restoration/source-probe, original raw noise, same reference graph,
    # and durable capture ordering. Only the adapter authorization string differs.
    adapter=(ROOT/'assets/directional_response_forward_ad_e380_v1.py').read_text('utf8').replace('ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE','ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD')
    coord=rename((ROOT/'logs/run_e392_direction_pipeline_20261018_v1.py').read_text('utf8'))
    coord=once(coord,"and review['all173_and_atomic_protection_checked']","and review['all173_and_atomic_protection_checked'] and review['extra_composite_adjoint_checked'] and review['certificate_new_column_checked']")
    protection=rename((ROOT/'assets/column_protection_e392_v1.py').read_text('utf8'))
    texts={WORKER:worker,ADAPTER:adapter,COORD:coord,PROTECTION:protection}
    for path,text in texts.items():ast.parse(text);c.require(not (ROOT/path).exists(),'Fresh adapted source')
    for path in (REVIEW,START,MATERIALIZER):c.require((ROOT/path).is_file(),'Concrete new source before freeze');ast.parse((ROOT/path).read_bytes())
    # The known source/body tests do not invoke the future materializer or any AD.
    c.require(adapter.replace('ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD','ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE')==(ROOT/'assets/directional_response_forward_ad_e380_v1.py').read_text('utf8'),'Actual forward AD algorithm byte-identical, only scope renamed')
    for start,end in [('    def source_probe():','    before_probe=source_probe();'),('    def on_capture(captured):','    torch.cuda.synchronize();start=clock.sample()')]:
        c.require(worker[worker.index(start):worker.index(end,worker.index(start))]==baseline[baseline.index(start):baseline.index(end,baseline.index(start))],'Original state probe and capture blocks unchanged')
    for path,text in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    for row in old['sources']+old['protected']:c.verify(row,budget)
    OUT.mkdir()
    spec_old=read(next(r['binding']['path'] for r in old['materials'] if r['role']=='normal_spec'));spec=dict(spec_old)
    spec['expected_native_adjoint_response']=[list(row)+[prediction['native28_predictions'][i]['expected_native_adjoint']] for i,row in enumerate(spec_old['expected_native_adjoint_response'])]
    spec.update(status='ORIGINAL20_PLUS_FROZEN_NEW_CERTIFICATE_DIRECTION_NATIVE28_PREDICTIONS',new_direction_index=20,new_direction_sign=-1,new_direction_positive_raw_norm=prediction['parameter_norm'],new_prediction_binding=scope['prediction_binding'],new_column_not_actual_JVP_observations=True,near_zero_values_not_filled=True)
    specb=save('new_direction_normal_spec_v1.json',spec)
    drop={'direction','normal_spec','prior_batch_result','prior_third_actual_stop','prior_actual_resource_stop','prior_projected_columns','prior_batch_admission','requirements'}
    materials=[r for r in old['materials'] if r['role'] not in drop]
    materials.extend([dict(role='direction',binding=scope['gradient_binding'],identity=scope['gradient_identity']),dict(role='normal_spec',**c.snapshot(specb['path'],budget))])
    p403=read(PRIOR+'CPU_plan_v1.json')
    for role,path in [('signed_prediction',scope['prediction_binding']['path']),('acquisition_design',scope['acquisition_design_binding']['path']),('signed_source_admission',actual['CPU_review_binding']['path']),('extra_output_seed',design['actual_output_seed_binding']['path']),('certificate_packet',p403['inputs']['packet']['binding']['path']),('certificate',p403['inputs']['certificate']['binding']['path']),('primitive_model',p403['inputs']['model']['binding']['path']),('accepted_CPU_scope',sb['path'])]:materials.append(dict(role=role,**c.snapshot(path,budget)))
    for row in materials:
        if row['binding']['bytes']<4<<20:c.verify(dict(binding=row['binding'],identity=row['identity']),budget)
        else:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Large input original identity; full hash deferred to real case')
    source_paths=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+list(texts)+[REVIEW,START,MATERIALIZER,SOURCE,'assets/create_e404_support_sources_v1.py','assets/certificate_new_column_e403_v1.py']))
    sources=[c.snapshot(path,budget) for path in source_paths]
    protocol=dict(old,status='PREPARED_ONE_NEW_CERTIFICATE_DIRECTION_REAL_JVP_CPU_ONLY',sources=sources,materials=materials,direction_index=20,direction_metric='negative_admitted_certificate_composite_parameter_gradient',direction_sign=-1,direction_named_digest=g['named_digest'],direction_raw_norm=prediction['parameter_norm'],direction_raw_squared_norm=prediction['parameter_squared_norm'],signed_gradient_binding=g['binding'],cuda_allocated_bytes=6<<30,
        prospective_scope='Separately accepted one600sec real new-direction JVP with full28+composite adjoints,173/atomic protections, exact/machine certificate new-column check and cleanup. No later batch, solve, parameter point, update or training.',selection_rule='Fixed E403 negative admitted composite gradient with positive verified normalizer; no direction, sign, step or threshold selected from later outputs.',original_design_binding=scope['acquisition_design_binding'],new_direction_file_exported=False,full_map_read_in_CPU_preparation=False,
        actual_new_direction_JVP_compatibility_unmeasured=True,physical_preflight='CPU_SAVED_OUTPUT_AND_SOURCE_ONLY_NEW_GPU_DIRECTION_PENDING')
    for k in ('containing_batch_protocol_binding','outer_batch_total_cap_seconds','outer_column_total_cap_seconds','outer_watchdog_limits_override_internal600_ceiling','prior_actual_attempt_not_retried','prior_actual_attempt_stopped_before_worker'):protocol.pop(k,None)
    pb=save('protocol_v1.json',protocol)
    save('CPU_review_plan_v1.json',dict(status='FROZEN_E404_REAL_INPUT_NO_DIRECTION_MATERIALIZATION_PREFLIGHT',source_binding=c.snapshot(REVIEW,budget)['binding'],protocol_binding=pb,CPU_seconds=80,CPU_RSS_bytes=2<<30,latest_owner_second=580,preflight_worker_seconds=90,preflight_parent_seconds=110,preflight_full_map_reads=0,training_authorized=False,
        review='Exact13 primals/3 histories/native28/extra actual fixed-q adjoint, full173 atomic protection and exact/machine certificate entry. No fake new-direction capture.'))
    b=save('CPU_builder_review_v1.json',dict(status='PASS_E404_SOURCES_AND_FROZEN_INPUTS_CREATED_NO_GPU',accepted_scope_binding=sb,protocol_binding=pb,new_spec_binding=specb,original_forward_AD_algorithm_unchanged=True,original_source_probe_and_capture_blocks_unchanged=True,new_direction_sign=-1,positive_normalizer=prediction['parameter_norm'],full_parameter_map_reads=0,new_parameter_directions=0,new_GPU_calls=0,new_model_calls=0,new_AD_operations=0,CPU_seconds=time.monotonic()-began))
    budget();c.framework_free();print(json.dumps(dict(status='PASS_E404_CPU_BUILDER',binding=b)),flush=True)
if __name__=='__main__':main()
