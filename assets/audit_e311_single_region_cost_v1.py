# -*- coding: utf-8 -*-
"""Prepare and audit a real one-region/two-path complete parameter cost case."""
from pathlib import Path
import ast,hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e311_single_region_cost_v1 as p
SOURCE='assets/audit_e311_single_region_cost_v1.py'
COMPLETE='COMPLETE_ONE_REGION_TWO_PATH_PARAMETER_COST_ZERO_UPDATE'
def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Fresh prepared cost case')
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    source=(ROOT/p.SOURCE).read_text(encoding='utf8');old=(ROOT/'assets/probe_e305_restoration_physical_v1.py').read_text(encoding='utf8')
    prefix_start='    def run_phase(label,model_class):';prefix_end="                            committed=result['committed'];stats="
    p.require(source[source.index(prefix_start):source.index(prefix_end)]==old[old.index(prefix_start):old.index(prefix_end)],'Actual model init/state/seed/checkpoint forward code unchanged')
    suffix_start="                require(digest(model.state_dict())==anchor_hash";suffix_end='    for label,cls in'
    p.require(source[source.index(suffix_start):source.index(suffix_end)]==old[old.index(suffix_start):old.index(suffix_end)],'Actual source/object/buffer/RNG restoration code unchanged')
    tree=ast.parse(source);forbidden=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and n.attr in ('step','backward','Adam','SGD','add_','clip_grad_norm_')]
    p.require(not forbidden,'No optimizer/source update')
    temporary=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_reparametrize_module']
    p.require(len(temporary)==1 and {k.arg:ast.literal_eval(k.value) for k in temporary[0].keywords}==dict(tie_weights=True,strict=True),'Original strict temporary reparameterization')
    functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    run_calls=[n for n in ast.walk(functions['run']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='create_owned_job']
    p.require(len(run_calls)==1 and 'cleanup_original' in source and 'case_deadline_tick' in source,'One native GPU Job construction and original STOP/deadline/close path')
    p.require('individual_parameter_pullback(committed,params,q_bank,retain_graph=True)' in source and 'torch.autograd.grad(P,[v for n,v in params],allow_unused=True,retain_graph=False)' in source,'Two actual independent autograd paths')
    p.require(protocol['new_parameter_perturbations']==0 and protocol['maximum_restoration_iterations']==0,'No extra parameter point or solve')
    compile((ROOT/SOURCE).read_bytes(),SOURCE,'exec')
    plan=dict(status='FROZEN_SINGLE_REGION_REAL_PARAMETER_EQUIVALENCE_AND_COST_REVIEW',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        CPU_seconds=180,CPU_RSS_bytes=2<<30,coordinate_abs=1e-10,coordinate_rel=1e-8,physical_energy_abs=1e-12,physical_energy_rel=1e-9,
        expected_parameter_maps=2,equivalence_coordinates=156042224,full_coordinates_reviewed=312084448,expected_raw_arrays=28,
        total_original_case_seconds=1200,shared_QPC_schema='development_sampling_owned_qpc_clock_e279_1200_v1',
        CPU_stage_requires_fresh_process=True,CPU_stage_requires_successful_closed_GPU_outcome=True,
        no_model_parameter_finite_difference_claim=True,no_quality_or_training_admission=True,new_updates=0)
    binding=p.save('CPU_review_plan_v1.json',plan)
    p.save('prepared_review_v1.json',dict(status='PASS_PREPARED_SINGLE_REGION_TWO_REAL_PATHS_NO_UPDATE',CPU_plan_binding=binding,
        original_model_and_restore_code_preserved=True,one_native_Job_factory_attempt=True,actual_model_calls=0,parameter_VJPs=0,execution_authorized=False))
    print(json.dumps(dict(status='PASS_PREPARED_SINGLE_REGION_TWO_REAL_PATHS_NO_UPDATE',binding=binding)))
def main():
    p.common.framework_free()
    from assets import development_sampling_qpc_contract_e279_v1 as qpc
    pipeline=p.load('pipeline_deadline_v1.json');clock=qpc.clock_module().NativeQPC()
    def total_budget():p.require(qpc.require_domain(pipeline['descriptor'],clock.sample())<pipeline['descriptor']['owner_deadline_tick'],'Original20min whole case includes final CPU review')
    total_budget();started=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json')
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'],'Frozen actual CPU reviewer')
    outcome=p.load('actual_outcome_v1.json');p.require(outcome['status']==COMPLETE and not outcome['errors'],'GPU completion before CPU map review')
    worker=p.load('worker_result_v1.json');cleanup=outcome['owned_cleanup']
    p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'] and outcome['result']['parent_popen_close']['physical_handle_closed'],'Original GPU Job/Popen handles closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exit_fact=not_live(worker)
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')},total_budget)
    p.require(worker['status']==COMPLETE and worker['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),3200) and len(worker['records'])==4
        and worker['parameter_VJPs']==2 and worker['unique_parameter_regions']==1 and not worker['optimizer_created'] and worker['optimizer_updates']==0,'Exactly one region/two VJPs and3200 actual fields')
    final=worker['phase_receipts'][-1]
    p.require(final['source_restored'] and final['source_state_before']==final['source_state_after']==protocol['derived_encoder_hash'] and final['execution_before']==final['execution_after']
        and final['anchor_state_unchanged'] and final['original_objects_restored'],'Original source bytes/options/RNG/objects restored')
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        total_budget();peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-started<plan['CPU_seconds'] and peak<plan['CPU_RSS_bytes'] and not torch.cuda.is_initialized(),'CPU180sec/2GiB and same whole deadline')
    materials={r['role']:r['binding']['path'] for r in protocol['materials']}
    p.require(p.snapshot(worker['raw_binding']['path'])['binding']==worker['raw_binding'],'Actual original forward/output normals publication')
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as f:raw={k:f[k].copy() for k in f.files}
    with np.load(ROOT/materials['anchor_raw'],allow_pickle=False) as f:anchor=f['six_full_group_proposed_point'].copy()
    suffix=['committed']+[kind+'_'+str(i) for i in range(4) for kind in ('window','prefix','mask')]
    expected={phase+'_'+s for phase in ('complete_condition_ordinary','complete_condition_checkpoint') for s in suffix}|{'bank_output_cotangent','direct_output_cotangent'}
    p.require(set(raw)==expected and len(raw)==28 and np.array_equal(raw['complete_condition_ordinary_committed'],anchor),'Actual28 arrays and archived full60 point')
    for s in suffix:p.require(np.array_equal(raw['complete_condition_ordinary_'+s],raw['complete_condition_checkpoint_'+s]),'Every ordinary/checkpoint window, generated prefix, mask and committed coordinate matches')
    with np.load(ROOT/materials['normal_bank'],allow_pickle=False) as f:q=f[protocol['selected_region']].copy()
    p.require(np.array_equal(raw['bank_output_cotangent'],q),'Exactly original CPU42-bank selected normal')
    qerror=float(np.abs(q-raw['direct_output_cotangent']).max());p.require(qerror<=1e-10+1e-8*float(np.abs(q).max()),'Actual bank/direct GPU output normal agreement')
    reviewed=json.loads((ROOT/materials['normal_review']).read_bytes());physical=next(x for x in reviewed['interval_rows'] if x['key']==protocol['selected_region'])
    phase=[x for x in worker['phase_receipts'] if 'method' in x]
    p.require(len(phase)==2 and all(x['internal_prefix_grad_flags']==[False,True,True,True] and math.isclose(x['physical_energy'],physical['energy'],abs_tol=plan['physical_energy_abs'],rel_tol=plan['physical_energy_rel']) for x in phase),'Same actual individual energy and complete generated-history graph')
    layout=worker['named_layout'];maps=worker['gradient_maps'];p.require(len(layout)==552 and sum(x['count'] for x in layout)==156042224 and [x['label'] for x in maps]==protocol['VJP_order'],'Every original parameter and both ordered maps')
    for item in maps:p.require(p.snapshot(item['binding']['path'],total_budget)['binding']==item['binding'],'Complete actual map file SHA')
    files=[(ROOT/item['binding']['path']).open('rb') for item in maps];hashes=[hashlib.sha256(),hashlib.sha256()];norm_parts=[[],[]];nonzero=[0,0]
    maximum=0.;differing=0;over_tolerance=0;coordinates=0;branch_parts=[{},{}]
    try:
        for entry in layout:
            budget()
            for h in hashes:h.update(entry['name'].encode());h.update(str(tuple(entry['shape'])).encode())
            for offset in range(0,entry['count'],65536):
                count=min(65536,entry['count']-offset);values=[np.fromfile(f,dtype=np.float64,count=count) for f in files]
                p.require(all(v.size==count and np.isfinite(v).all() for v in values),'All312M actual coordinates finite')
                for i,v in enumerate(values):
                    hashes[i].update(memoryview(v).cast('B'));n=float(v@v);norm_parts[i].append(n);nonzero[i]+=int(np.count_nonzero(v));branch_parts[i].setdefault(entry['name'].split('.')[0],[]).append(n)
                difference=np.abs(values[0]-values[1]);tolerance=plan['coordinate_abs']+plan['coordinate_rel']*np.maximum(np.abs(values[0]),np.abs(values[1]))
                maximum=max(maximum,float(difference.max()));differing+=int(np.count_nonzero(difference));over_tolerance+=int(np.count_nonzero(difference>tolerance));coordinates+=count
            budget()
        p.require(all(f.read(1)==b'' for f in files),'Both full parameter files exact EOF')
    finally:
        for f in files:f.close()
    p.require(coordinates==156042224 and over_tolerance==0,'Complete156M two-path coordinate equivalence')
    map_reviews=[]
    for i,item in enumerate(maps):
        norm2=math.fsum(norm_parts[i]);branches={k:math.fsum(v) for k,v in branch_parts[i].items()}
        p.require(hashes[i].hexdigest()==item['named_digest'] and nonzero[i]>0 and norm2>0 and math.isclose(norm2,math.fsum(item['branch_squared_norm'].values()),rel_tol=1e-8,abs_tol=1e-10),'Full names/shapes/coordinate digest and nonzero norm/branch energy accounting')
        map_reviews.append(dict(method=item['label'],binding=item['binding'],coordinates=coordinates,nonzero_coordinates=nonzero[i],squared_norm=norm2,branch_squared_norm=branches,connected_parameter_count=item['connected_parameter_count']))
    budget();end=clock.sample();total_seconds=(qpc.require_domain(pipeline['descriptor'],end)-pipeline['descriptor']['owner_start_tick'])/end['frequency_hz']
    report=dict(status='PASS_SINGLE_REGION_TWO_REAL_PARAMETER_PATHS_COST_DIAGNOSTICS_ONLY',source_binding=p.snapshot(SOURCE)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        selected_region=protocol['selected_region'],map_reviews=map_reviews,equivalence_coordinates=coordinates,full_coordinates_reviewed=2*coordinates,
        max_absolute_coordinate_difference=maximum,differing_float64_coordinates=differing,over_tolerance_coordinates=over_tolerance,output_normal_max_error=qerror,
        actual_field_calls_per_network=3200,parameter_VJPs=2,unique_parameter_regions=1,complete_model_parameter_directional_finite_difference_checks=0,
        actual_stage_costs=worker['records'],actual_GPU_parent_seconds=outcome['outer_elapsed_seconds'],actual_whole_case_seconds=total_seconds,
        original_source_state_and_objects_restored=True,native_owned_resources_closed=True,native_worker_exit=exit_fact,
        temporary_anchor_hash=final['temporary_anchor_hash'],GPU_peak_allocated_bytes=worker['CUDA_peak_allocated_bytes'],GPU_peak_reserved_bytes=worker['CUDA_peak_reserved_bytes'],parent_peak_RSS_bytes=outcome['peak_tree_RSS_bytes'],
        CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak,new_parameter_solution=False,new_parameter_perturbations=0,optimizer_updates=0,
        all42_parameter_maps_completed=False,full_42_map_cost_estimated=False,old_quality_STOP_retained=True,quality='NOT_EVALUATED',training_admitted=False)
    total_budget();print(json.dumps(dict(status=report['status'],coordinate_max_error=maximum,whole_case_seconds=total_seconds,binding=p.save('author_review_v1.json',report))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
    else:print('DESCRIBE_ONLY_SINGLE_REGION_CPU_PREPARATION_OR_REVIEW')
