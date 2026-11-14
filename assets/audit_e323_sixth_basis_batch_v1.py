# -*- coding: utf-8 -*-
"""Final real basis batch: full coordinate identities and derived other-face row and independent direct comparison."""
from pathlib import Path
import ast,hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e323_sixth_basis_batch_v1 as p
SOURCE='assets/audit_e323_sixth_basis_batch_v1.py';COMPLETE='COMPLETE_SIX_BASIS_REGIONS_ZERO_UPDATE'
def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Prepared first batch before execution')
    for r in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:r[k] for k in ('binding','identity')})
    source=(ROOT/p.SOURCE).read_text(encoding='utf8');old=(ROOT/'assets/probe_e314_first_basis_batch_v1.py').read_text(encoding='utf8');tree=ast.parse(source)
    start='    def run_phase(label,model_class):';end="                            committed=result['committed'];stats="
    p.require(source[source.index(start):source.index(end)]==old[old.index(start):old.index(end)],'Successful original actual graph/source/checkpoint initialization remains identical')
    start="                require(digest(model.state_dict())==anchor_hash";end='    for label,cls in'
    expected=old[old.index(start):old.index(end)]
    old_restore="        require(digest(model.state_dict())==before and execution_state_hash(model,opt.device)==entry\n            and all(v.grad is None for n,v in params),'Complete source bytes/options/RNG restored, empty grad')\n        phase_receipts.append(dict(model=label,source_state_before=before,source_state_after=digest(model.state_dict()),\n            execution_before=entry,execution_after=execution_state_hash(model,opt.device),source_restored=True,\n"
    new_restore="        restored_source_hash=digest(model.state_dict())\n        restored_execution_hash=execution_state_hash(model,opt.device)\n        require(restored_source_hash==before and restored_execution_hash==entry\n            and all(v.grad is None for n,v in params),'Complete source bytes/options/RNG restored, empty grad')\n        budget()\n        phase_receipts.append(dict(model=label,source_state_before=before,source_state_after=restored_source_hash,\n            execution_before=entry,execution_after=restored_execution_hash,source_restored=True,\n"
    p.require(expected.count(old_restore)==1,'Exact old restoration span')
    expected=expected.replace(old_restore,new_restore).replace("            temporary_anchor_hash=anchor_hash,anchor_state_unchanged=True,original_objects_restored=True))", "            temporary_anchor_hash=anchor_hash,anchor_state_unchanged=True,original_objects_restored=True))\n        save('restoration_receipt_v1.json',phase_receipts[-1])")
    p.require(source[source.index(start):source.index(end)]==expected,'Same restoration checks; source and RNG hashes computed once, then saved')
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    jobcalls=[n for n in ast.walk(functions['run']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='create_owned_job']
    forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_')]
    p.require(len(jobcalls)==1 and not forbidden and 'cleanup_original' in source,'Single original owned Job and zero optimizer/source updates')
    p.require("individual_parameter_pullback(committed,params,q_bank,retain_graph=index<len(protocol['region_order'])-1)" in source
        and "torch.autograd.grad(P,committed,retain_graph=True)" in source,'Each actual original parameter pullback and independent physical output normal')
    import json
    w305=json.loads((ROOT/'logs/e305_restoration_physical_20261015/worker_result_v1.json').read_bytes())
    oldmap=next(x for x in w305['gradient_maps'] if x['label']=='other_face')
    known_worker=json.loads((ROOT/'logs/e322_fifth_basis_batch_20261017/worker_result_v1.json').read_bytes())
    known_map=next(x for x in known_worker['gradient_maps'] if x['label']=='region_036')
    direction=json.loads((ROOT/'logs/e312_parameter_direction_basis_20261015/pairing_review_v1.json').read_bytes())['direction_binding']
    cpu_inputs={role:p.snapshot(path) for role,path in {
        'collection_design':'logs/e313_region_information_20261015/acquisition_design_v2.json',
        'numeric42':'logs/e313_region_information_20261015/all42_saved_output_directional_derivatives_v1.json',
        'shared_anchor':'logs/e313_region_information_20261015/shared_anchor_and_inventory_review_v1.json',
        'old_merit_worker':'logs/e305_restoration_physical_20261015/worker_result_v1.json',
        'old_merit_other_face':oldmap['binding']['path'],'known_region_map':known_map['binding']['path'],
        'known_region_worker':'logs/e322_fifth_basis_batch_20261017/worker_result_v1.json',
        'fifth_basis_batch_review':'logs/e322_fifth_basis_batch_20261017/author_review_v1.json','direction':direction['path']}.items()}
    for row in cpu_inputs.values():p.verify(row)
    p.require(cpu_inputs['old_merit_other_face']['binding']==oldmap['binding'] and cpu_inputs['known_region_map']['binding']==known_map['binding'] and cpu_inputs['direction']['binding']==direction,'Original actual native map and existing numeric direction')
    helpers=[p.snapshot(x) for x in ('assets/individual_region_basis_e313_v1.py','assets/stream_individual_region_basis_e313_v1.py')]
    compile((ROOT/SOURCE).read_bytes(),SOURCE,'exec')
    plan=dict(status='FROZEN_SIXTH6_MAPS_AND_VIRTUAL_OTHER_FACE_DIRECT_REVIEW',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        CPU_seconds=180,CPU_RSS_bytes=2<<30,whole_original_case_seconds=1800,shared_QPC_schema='development_sampling_owned_qpc_clock_e305_1800_v1',
        cpu_inputs=cpu_inputs,helper_sources=helpers,old_merit_map=oldmap,known_region_map=known_map,coordinate_chunk=65536,
        expected_new_maps=6,each_map_coordinates=156042224,expected_new_map_coordinates=936253344,
        derived_row='other_face/0:60',derived_row_virtual_NOT_direct_VJP=True,derived_full_coordinate_digest_required=True,
        fixed_h=[1e-4,5e-5],derivative_abs=1e-7,derivative_rel=1e-4,expected_numeric_checks=21,
        direct_comparison_region='other_face/0:60',direct_comparison_label='region_035',
        coordinate_atol=1e-10,coordinate_rtol=1e-7,relative_L2_max=1e-7,cosine_min=1.-1e-10,
        expected_recovery_checks=3,comparison_requires_all_coordinates=True,comparison_no_sampling=True,
        CPU_requires_fresh_process=True,CPU_requires_original_GPU_success_and_handles_closed=True,
        complete42_admitted=False,new_parameter_solution=False,new_parameter_points=0,new_updates=0)
    binding=p.save('CPU_review_plan_v1.json',plan)
    p.save('prepared_review_v1.json',dict(status='PASS_PREPARED_SIXTH6_NATIVE_MAPS_AND_CPU_DIRECT_COMPARISON',CPU_plan_binding=binding,
        successful_actual_graph_unchanged=True,all_original_restoration_checks_retained=True,
        single_pass_final_hash=True,durable_receipts=True,single_original_native_Job=True,new_model_calls=0,new_VJPs=0,execution_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_SIXTH6_NATIVE_MAPS_AND_CPU_DIRECT_COMPARISON',binding=binding)))

def main():
    p.common.framework_free()
    from assets import development_sampling_qpc_contract_e305_v1 as qpc
    pipeline=p.load('pipeline_deadline_v1.json');clock=qpc.clock_module().NativeQPC()
    def total_budget():p.require(qpc.require_domain(pipeline['descriptor'],clock.sample())<pipeline['descriptor']['owner_deadline_tick'],'Original30min includes complete CPU review')
    total_budget();start=time.monotonic();plan=p.load('CPU_review_plan_v1.json');protocol=p.load('protocol_v1.json')
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'] and p.snapshot(p.NS+'/protocol_v1.json')['binding']==plan['protocol_binding'],'Frozen complete CPU source and protocol')
    o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');cleanup=o['owned_cleanup']
    p.require(o['status']==w['status']==COMPLETE and not o['errors'] and cleanup['job_empty'] and cleanup['job_close']['closed']
        and not cleanup['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'Original actual worker success and owned resources closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(w)
    for row in protocol['sources']+protocol['materials']+protocol['protected']+list(plan['cpu_inputs'].values())+plan['helper_sources']:
        p.verify({k:row[k] for k in ('binding','identity')},total_budget)
    final=w['phase_receipts'][-1]
    p.require(p.load('restoration_receipt_v1.json')==final,'Durable restoration receipt matches final successful worker')
    for m in w['gradient_maps']:
        receipt=p.load(m['label']+'_map_receipt_v1.json')
        p.require(receipt['gradient_map']==m and receipt['named_layout']==w['named_layout']
            and receipt['temporary_anchor_hash']==protocol['temporary_anchor_hash'] and receipt['B1_hash']==protocol['B1_hash']
            and receipt['admitted'] is False,'Durable original map publication agrees with actual worker; only this audit admits it')
    p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),6400) and len(w['records'])==8
        and w['parameter_VJPs']==w['unique_parameter_regions']==6 and w['optimizer_updates']==0 and not w['optimizer_created']
        and final['source_state_before']==final['source_state_after']==protocol['derived_encoder_hash'] and final['execution_before']==final['execution_after']
        and final['source_restored'] and final['original_objects_restored'] and final['anchor_state_unchanged'],'Exact calls, same source state/options/RNG/objects and zero updates')
    mats={x['role']:x['binding']['path'] for x in protocol['materials']};cpu={k:v['binding']['path'] for k,v in plan['cpu_inputs'].items()}
    design=json.loads((ROOT/cpu['collection_design']).read_bytes());numeric=json.loads((ROOT/cpu['numeric42']).read_bytes())
    p.require(numeric['anchor_hash']==final['temporary_anchor_hash']==design['anchor_hash']==protocol['temporary_anchor_hash'],'All maps and saved numeric points at same native full anchor')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        total_budget();peak=max(peak,process.memory_info().rss);p.require(time.monotonic()-start<180 and peak<2<<30,'CPU180sec/2GiB shared original deadline')
    p.require(p.snapshot(w['raw_binding']['path'],total_budget)['binding']==w['raw_binding'],'Complete original raw output publication')
    with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as f:anchor=f['six_full_group_proposed_point'].copy()
    with np.load(ROOT/mats['normal_bank'],allow_pickle=False) as f:normal_bank={k:f[k].copy() for k in f.files}
    suffix=['committed']+[kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')]
    expected={phase+'_'+s for phase in ('complete_condition_ordinary','complete_condition_checkpoint') for s in suffix}|{m+'_'+tag+'_output_cotangent' for m in protocol['VJP_order'] for tag in ('bank','direct')}
    p.require(set(raw)==expected and len(raw)==38 and np.array_equal(raw['complete_condition_ordinary_committed'],anchor),'All38 actual arrays and archived full60 point')
    for s in suffix:p.require(np.array_equal(raw['complete_condition_ordinary_'+s],raw['complete_condition_checkpoint_'+s]),'Every actual normal/checkpoint window/prefix/mask coordinate exact')
    phases=[x for x in w['phase_receipts'] if 'region' in x];normal_errors=[]
    review=json.loads((ROOT/mats['normal_review']).read_bytes());energies={x['key']:x['energy'] for x in review['interval_rows']}
    for key,method,phase in zip(protocol['region_order'],protocol['VJP_order'],phases):
        q=normal_bank[key];q_direct=raw[method+'_direct_output_cotangent'];error=float(np.abs(q-q_direct).max())
        p.require(np.array_equal(raw[method+'_bank_output_cotangent'],q) and error<=1e-10+1e-8*float(np.abs(q_direct).max())
            and phase['region']==key and phase['internal_prefix_grad_flags']==[False,True,True,True]
            and math.isclose(phase['physical_energy'],energies[key],abs_tol=1e-12,rel_tol=1e-9),'Exact original CPU bank and actual GPU energy and graph flags')
        normal_errors.append(dict(region=key,max_output_normal_error=error))
    layout=w['named_layout'];maps=w['gradient_maps'];p.require(len(maps)==len(phases)==6 and [x['label'] for x in maps]==protocol['VJP_order']
        and len(layout)==552 and sum(x['count'] for x in layout)==156042224,'Every complete named native parameter map')
    old=plan['old_merit_map'];oldworker=json.loads((ROOT/cpu['old_merit_worker']).read_bytes())
    p.require(oldworker['named_layout']==layout and oldworker['phase_receipts'][-1]['temporary_anchor_hash']==final['temporary_anchor_hash'],'Original grouped native map at exactly same physical graph anchor')
    known=plan['known_region_map'];known_worker=json.loads((ROOT/cpu['known_region_worker']).read_bytes())
    p.require(known_worker['named_layout']==layout and known_worker['phase_receipts'][-1]['temporary_anchor_hash']==final['temporary_anchor_hash'],'Existing known other_face0:10 shares the same exact native layout and anchor')
    for m in maps+[old,known]:p.require(p.snapshot(m['binding']['path'],total_budget)['binding']==m['binding'],'Each actual full file byte SHA')
    from assets.individual_region_basis_e313_v1 import recover_chunk
    files=[(ROOT/m['binding']['path']).open('rb') for m in maps+[old,known]]+[(ROOT/cpu['direction']).open('rb')]
    hashes=[hashlib.sha256() for _ in range(9)];norms=[[] for _ in range(9)];dots=[[] for _ in range(9)];nonzero=[0]*9;coordinates=0
    p.require(protocol['region_order'][-1]==plan['direct_comparison_region'] and maps[5]['label']==plan['direct_comparison_label'],'Preregistered extra direct check is final map')
    diff_squared=[];cross_terms=[];max_abs_error=0.;max_scaled_error=0.;failed_coordinates=0
    try:
        for item in layout:
            for h in hashes:h.update(item['name'].encode());h.update(str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],65536):
                budget();n=min(65536,item['count']-offset);v=[np.fromfile(f,dtype=np.float64,count=n) for f in files]
                p.require(all(x.size==n and np.isfinite(x).all() for x in v),'All actual native basis and direction coordinates complete and finite')
                values={'individual:'+k:x for k,x in zip(protocol['region_order'],v[:6])};values['merit:other_face']=v[6];values['individual:other_face/0:10']=v[7]
                derived=recover_chunk(plan['derived_row'],design['spec'],values,np);allrows=v[:8]+[derived];direction=v[8]
                delta=derived-v[5];tolerance=plan['coordinate_atol']+plan['coordinate_rtol']*np.maximum(np.abs(derived),np.abs(v[5]))
                p.require(np.isfinite(derived).all() and np.isfinite(delta).all() and np.isfinite(tolerance).all(),'Finite complete direct/recovered coordinate comparison')
                diff_squared.append(float(delta@delta));cross_terms.append(float(derived@v[5]))
                max_abs_error=max(max_abs_error,float(np.abs(delta).max()));max_scaled_error=max(max_scaled_error,float((np.abs(delta)/tolerance).max()))
                failed_coordinates+=int(np.count_nonzero(np.abs(delta)>tolerance))
                for i,x in enumerate(allrows):
                    hashes[i].update(memoryview(x).cast('B'));norms[i].append(float(x@x));dots[i].append(float(x@direction));nonzero[i]+=int(np.count_nonzero(x))
                coordinates+=n
        p.require(all(f.read(1)==b'' for f in files),'Every original actual full file exact EOF')
    finally:
        for f in files:f.close()
    p.require(coordinates==156042224 and all(h.hexdigest()==m['named_digest'] for h,m in zip(hashes[:8],maps+[old,known])),'All eight native complete names/shapes/coordinate digests')
    map_reviews=[]
    for i,key in enumerate(protocol['region_order']+[plan['derived_row']]):
        index=i if i<6 else 8;norm2=math.fsum(norms[index]);p.require(norm2>0 and nonzero[index]>0,'Every raw/derived complete parameter normal nonzero')
        row=dict(region=key,coordinates=coordinates,squared_norm=norm2,nonzero_coordinates=nonzero[index],named_digest=hashes[index].hexdigest(),
            directional_product=math.fsum(dots[index]),type='direct_native_VJP' if i<6 else 'virtual_fixed_linear_recovery')
        if i<6:row['binding']=maps[i]['binding'];p.require(math.isclose(norm2,math.fsum(maps[i]['branch_squared_norm'].values()),abs_tol=1e-10,rel_tol=1e-8),'Raw native norm and branch accounting')
        else:row['fixed_coefficients']=design['spec']['row_coefficients'][key];row['basis_bindings']=[m['binding'] for m in maps]+[old['binding'],known['binding']]
        map_reviews.append(row)
    direct_norm2=math.fsum(norms[5]);derived_norm2=math.fsum(norms[8]);difference_norm2=math.fsum(diff_squared)
    relative_L2=math.sqrt(difference_norm2/direct_norm2);cosine=math.fsum(cross_terms)/math.sqrt(direct_norm2*derived_norm2)
    p.require(all(math.isfinite(x) for x in (relative_L2,cosine,max_abs_error,max_scaled_error)),'Finite original complete recovery metrics')
    recovery_checks=[dict(kind='all_coordinates',passed=failed_coordinates==0 and max_scaled_error<=1.,failed_coordinates=failed_coordinates,coordinates=coordinates,max_abs_error=max_abs_error,max_scaled_error=max_scaled_error,atol=plan['coordinate_atol'],rtol=plan['coordinate_rtol']),
        dict(kind='relative_L2',passed=relative_L2<=plan['relative_L2_max'],value=relative_L2,maximum=plan['relative_L2_max']),
        dict(kind='cosine',passed=cosine>=plan['cosine_min'] and cosine<=1.+1e-12,value=cosine,minimum=plan['cosine_min'])]
    recovery_passed=sum(x['passed'] for x in recovery_checks)
    checks=[]
    for row in map_reviews:
        key=row['region'];exact=row['directional_product'];D=numeric['central_derivatives'][key];tol=1e-7+1e-4*abs(exact)
        for tag,value in D.items():checks.append(dict(region=key,parameter_source_type=row['type'],kind=tag+'_vs_parameter',numeric=value,parameter_dot=exact,error=abs(value-exact),tolerance=tol,passed=abs(value-exact)<=tol))
        error=abs(D['h']-D['half_h']);tol=1e-7+1e-4*max(map(abs,D.values()));checks.append(dict(region=key,parameter_source_type=row['type'],kind='two_resolution_agreement',error=error,tolerance=tol,passed=error<=tol))
    budget();passed=sum(x['passed'] for x in checks);end=clock.sample();whole=(qpc.require_domain(pipeline['descriptor'],end)-pipeline['descriptor']['owner_start_tick'])/end['frequency_hz']
    report=dict(status='PASS_SIXTH6_RAW_AND_OTHER_FACE_FULL_COORDINATE_RECOVERY' if passed==21 and recovery_passed==3 else 'SIXTH6_REGION_PARAMETER_OR_RECOVERY_UNRESOLVED',
        source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=plan['protocol_binding'],map_reviews=map_reviews,
        full_new_native_coordinates_reviewed=6*coordinates,existing_native_merit_coordinates_reviewed=coordinates,existing_known_region_coordinates_reviewed=coordinates,full_derived_coordinates_reviewed=coordinates,
        cached_original_parameter_direction='joint_Adam',cached_h=[1e-4,5e-5],numerical_checks=checks,passed_checks=passed,total_checks=21,
        original_output_normal_checks=normal_errors,new_native_parameter_VJPs=6,new_direct_parameter_regions=6,derived_regions=1,
        individual_regions_available_including_prior=42 if passed==21 and recovery_passed==3 else 36,
        missing_individual_regions=0 if passed==21 and recovery_passed==3 else 6,all42_parameter_basis_completed=passed==21 and recovery_passed==3,
        recovery_checks=recovery_checks,recovery_checks_passed=recovery_passed,recovery_checks_total=3,
        recovery_compared_coordinates=coordinates,recovery_relative_L2=relative_L2,recovery_cosine=cosine,
        recovery_max_abs_error=max_abs_error,recovery_max_scaled_error=max_scaled_error,recovery_failed_coordinates=failed_coordinates,
        global_all42_operator_streamed=False,parameter_rank_evaluated=False,nonlinear_feasibility_evaluated=False,
        actual_field_calls_per_network=6400,actual_stage_costs=w['records'],actual_GPU_parent_seconds=o['outer_elapsed_seconds'],actual_whole_case_seconds=whole,
        CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak,GPU_peak_allocated_bytes=w['CUDA_peak_allocated_bytes'],parent_peak_RSS_bytes=o['peak_tree_RSS_bytes'],
        original_source_state_and_objects_restored=True,native_resources_closed=True,native_worker_exit=exit_fact,
        direct_comparison_of_derived_region_completed=True,worst_coefficient_direct_check_NOT_run=False,
        new_parameter_points=0,new_parameter_solutions=0,new_updates=0,old_quality_STOP=True,quality='NOT_EVALUATED',training_admitted=False,independent_review=False)
    total_budget();print(json.dumps(dict(status=report['status'],passed=passed,whole_case_seconds=whole,binding=p.save('author_review_v1.json',report))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
    else:print('DESCRIBE_ONLY_FIRST_SIX_REAL_BASIS_MAP_REVIEW')
