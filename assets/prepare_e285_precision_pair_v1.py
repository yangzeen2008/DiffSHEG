"""Standard-library-only precision decision and bounded paired proposal compiler.

This command writes CPU planning evidence. It never imports a framework,
deserializes a checkpoint, runs the new kernel, queries GPU, or starts training.
"""
from pathlib import Path
import ast,hashlib,json,math,sys
ROOT=Path(__file__).absolute().parents[1]
NS='logs/e285_precision_pair_preparation_20261014'
OUT=ROOT/NS
KERNEL='assets/experimental_rollout_pair64_kernel_v1.py'
SOURCE='assets/prepare_e285_precision_pair_v1.py'

def binding(path):
    p=ROOT/path;h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return dict(path=path,bytes=p.stat().st_size,sha256=h.hexdigest())
def load(path):return json.loads((ROOT/path).read_bytes())
def require(v,message):
    if not v:raise ValueError(message)
def save(name,v):
    raw=(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(raw)<2<<20,'CPU metadata budget')
    with (OUT/name).open('xb') as f:f.write(raw)
    return binding(NS+'/'+name)

def prepare():
    require(not OUT.exists(),'Fresh namespace; no automatic rerun or overwrite')
    protected=[]
    cold_ns='logs/e284_original_two_fresh_branch_cold_reference_20261014'
    self_ns='logs/e283_original_two_fresh_branch_self_reference_20261014_r2'
    cases=[];reviews=[];protocols=[]
    for ns in (cold_ns,self_ns):
        r=load(ns+'/author_review_v1.json');p=load(ns+'/protocol_v1.json')
        require(r['equivalence_matches'] and all(x['over_tolerance_coordinates']==0 for x in r['comparison_summaries'].values()),'Actual selected Double full gates pass')
        for key in ('actual_outcome_binding','protocol_binding','source_binding','archive_binding'):
            require(binding(r[key]['path'])==r[key],'Exact reviewed input '+key);protected.append(r[key])
        cases.append(p['original_case']);reviews.append(binding(ns+'/author_review_v1.json'));protocols.append(p)
    require([x['mode'] for x in cases]==['cold_start','self_history'],'Exact two predeclared units')
    transition=load(cold_ns+'/research_transition_plan_v1.json')
    require(transition['status']=='CPU_PLANNING_ONLY_NO_RUN_ADMISSION','Previous stage closed without training')
    protected.append(binding(cold_ns+'/research_transition_plan_v1.json'))
    old='bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1/origin_e162'
    old_report=load(old+'/diagnostic_report.json');post=load(old+'/posthoc_analysis.json')
    require(old_report['status']=='FAILED_DIAGNOSTIC' and old_report['gates']['gradient.original_total']['matches'] and not old_report['gates']['gradient.rollout_weighted']['matches'] and not old_report['gates']['gradient.total']['matches'],'Original Float32 failure remains')
    protected.extend(binding(old+'/'+n) for n in ('diagnostic_report.json','posthoc_analysis.json','failure_manifest.json'))
    layout=old_report['gradient_comparison']['original_total']['parameters']
    require(len(layout)==552 and sum(x['elements'] for x in layout)==156042224,'Full original parameter ledger')
    old_summaries={}
    for stage,values in post['comparisons'].items():
        old_summaries[stage]={k:values[k] for k in ('failed_parameter_tensors','compared_coordinates','mismatch_coordinates','nonfinite_coordinates','strict_sign_flip_coordinates','max_abs_difference_all_coordinates')}
    material={x['role']:x['binding'] for x in protocols[0]['materials']}
    for key in ('config','bank','checkpoint'):
        require(binding(material[key]['path'])==material[key],'Frozen original '+key);protected.append(material[key])
    config=load(material['config']['path'])
    require((config['lr'],config['fm_prefix_frames'],config['fm_sample_steps'],config['fm_solver'])==(.0002,20,50,'rk4'),'Original LR/prefix/solver source')
    sources=[KERNEL,SOURCE,'assets/run_v5_rollout_stage0.py','assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py','utils/rollout_stage0.py','utils/rollout_stage0_runtime.py','utils/rollout_objectives.py','trainers/ddpm_beat_trainer.py','models/transformer.py','models/flow_matching.py']
    source_bindings=[binding(s) for s in sources]
    for path in sources:compile((ROOT/path).read_bytes(),path,'exec',dont_inherit=True)
    tree=ast.parse((ROOT/KERNEL).read_bytes());collector=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='collect_step']
    require(len(collector)==1 and not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','save') for n in ast.walk(tree)),'New collector has no optimizer/update/writer path')
    coord=156042224;P=coord*8
    max_parameter=max(math.prod(x['shape']) for x in load(old+'/failure_manifest.json')['parameters'])*8
    base_ns='logs/e282_original_two_branch_self_history_cost_20261014'
    cost=load(base_ns+'/worker_self_history_result.json');protected.append(binding(base_ns+'/worker_self_history_result.json'))
    measured=sum(x['seconds'] for x in cost['records'] if x['stage']!='full_ordinary_RK4_50')
    diag_peak=max(x['cuda_peak_allocated_bytes'] for x in cost['records'])
    shared=dict(checkpoint=material['checkpoint'],source_config=material['config'],bank=material['bank'],precision='isolated experimental Float64 model/gradient/moments; original Float32 source factories preserved',default_precision_changed=False,learning_rate=config['lr'],gradient_clip_norm=.5,gradient_clip_timing='after original+auxiliary total is assigned, once per update',optimizer=dict(name='Adam',betas=[.9,.999],eps=1e-8,weight_decay=0,amsgrad=False,foreach=False,preserve_saved_moments_and_steps=True,reset_optimizer=False,validate_saved_configuration_before_first_update=True,moment_conversion='Lossless Float32 to Float64; saved scalar step preserved',checkpoint_state_deserialized_now=False),BN_policy='Each original CFM consumes its graph, captures B1, restores B0; rollout uses B0; after total gradient and successful optimizer step commit captured B1 once. Baseline also commits its original B1 once.',steps=[dict(update_index=i+1,case=c,original_CFM_seed=c['seed']+1000000,CFM_epoch=9,CFM_batch_windows=4,rollout_batch_units=1) for i,c in enumerate(cases)],max_updates=2,postprocessing=False)
    arms=[dict(name='original_only',shared=shared,rollout_coefficients=[0]*8),dict(name='original_plus_rollout',shared=shared,rollout_coefficients=[.125]*8)]
    require(arms[0]['shared']==arms[1]['shared'] and len(shared['steps'])==2,'Paired non-treatment settings match')
    require(sum(1 if a['name']=='original_only' else 1601 if s['case']['mode']=='cold_start' else 1801 for a in arms for s in a['shared']['steps'])==3404,'Exact proposed training field count')
    # Model, assigned gradient, m and v are four maps; the diagnostic peak
    # already includes model + autograd gradient and must not count them twice.
    resources=dict(parameter_coordinates=coord,bytes_per_complete_Double_map=P,weights_gradient_two_moments_bytes=4*P,saved_moment_bytes=2*P,largest_parameter_Double_bytes=max_parameter,observed_no_optimizer_self_peak_bytes=diag_peak,rollout_peak_plus_resident_moments_projection_bytes=diag_peak+2*P,Adam_scalar_loop_projection_bytes=4*P+3*max_parameter,projections_NOT_peak_bounds=True,optimizer_step_peak_NOT_measured=True,CPU_RSS_NOT_measured=True,proposed_fixed_owner_seconds=1200,proposed_worker_seconds=1080,proposed_watchdog_seconds=1105,proposed_CUDA_cap_bytes=6<<30,proposed_RSS_cap_bytes=8<<30,proposed_min_free_host_bytes=16<<30,proposed_min_free_GPU_bytes=8<<30,proposed_min_free_disk_bytes=8<<30,proposed_log_cap_bytes=32<<20,proposed_two_inference_weight_archives_cap_bytes=3<<30,models_and_optimizers_resident_simultaneously=1,serial_arm_reset_from_exact_same_checkpoint=True,retain_CPU_gradient_maps=1,save_optimizer_resume_checkpoint=False,actual_physical_preflight_NOT_performed=True)
    quality=dict(scope='One already-trained Scott source, seed144123, overlapping cold/self units; local two-update intervention only, not independent samples/generalization or a five-epoch pilot',initial='Shared initial Double E9; fresh replay must reproduce bound E283/E284 original outputs before updates',endpoints=[0,2],cases=cases,raw_committed_outputs_required=True,postprocessing=False,metrics_source='utils/rollout_objectives.py',required_metrics=['all component/group MSE with full/seam/internal support','max adjacent SO3 angle by group and region','10-frame block and complete-unit activity amplitude against GT','left/right fingers and arms independently','face and mouth/jaw errors and ranges'],decision='Any pose, amplitude error, left/right finger or face regression versus matched baseline: fail/stop. Otherwise at least one predeclared continuity metric must improve to count as a local promising direction. Report all other metrics, no composite best score.',seed_diversity='NOT_EVALUATED: only one seed in this bounded feasibility stage',tolerance='Do not reuse gradient coordinate tolerances as animation quality thresholds',automatic_extension=False,quality_admission='NOT_EVALUATED')
    plan=dict(status='CPU_PREPARED_EXPERIMENTAL_PAIR_NOT_RUNTIME_ADMITTED',precision_decision='Float64 chosen only for the proposed isolated local pair; Float32 original gate remains 0/2 and default precision unchanged',evidence=dict(Double_reviews=reviews,original_Float32_cold=old_summaries,Float32_failure_scope='Original_total/forward/B1 exact; weighted and total fail in archived cold. No claim that both original units failed or Float32 model cannot train.',cross_dtype_boundary='Different arithmetic changes full trajectory/Jacobian. Precision evidence does not prove identical Float32/Float64 objects or animation quality.'),arms=arms,coefficient_origin='Existing engineering uniform-eighth recipe; scientifically unvalidated, not chosen from norm/cosine; no coefficient search',resources=resources,work=dict(training_field_calls=3404,initial_shared_eval_field_calls=1800,two_final_arm_evaluations_field_calls=3600,total_expected_actual_field_calls=8804,training_parameter_VJPs=6,ordinary_per_step_parity_in_training=False,initial_raw_parity_only=True,observed_self_two_stage_seconds=measured,initial_two_update_collection_projection_seconds=2*measured,projection_excludes_Adam_and_total_pipeline_overhead=True),quality=quality,execution_ready=False,pending=['Owned paired runner with fixed existing 1200 QPC/native Job/STOP caps and serial exact model+Adam reload','Real saved Adam coverage/settings/dtype validation and observed allocation/step peak under original caps','B1 exactly-once commit after consumed graphs, measured field counts, fresh initial output parity and raw endpoint evaluation','Explicit start authorization for at most 2 updates per arm, 4 total; this preparation authorizes none'],optimizer_updates=0,training_authorized=False,quality_admission='NOT_EVALUATED',independent_review=False,source_bindings=source_bindings,protected_bindings=protected)
    article=binding('article/thesis_draft.md');require(article['bytes']==88504 and article['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a','Original formal draft')
    require('torch' not in sys.modules and 'numpy' not in sys.modules,'CPU stdlib compiler never imports framework')
    OUT.mkdir();pb=save('paired_proposal_v1.json',plan)
    review=dict(status='CPU_PAIRED_PROPOSAL_COMPILED_AND_VALIDATED',proposal_binding=pb,source_binding=binding(SOURCE),kernel_binding=binding(KERNEL),kernel_compile_only=True,kernel_real_runtime_executed=False,matched_arm_settings=True,complete_parameter_ledger=coord,framework_imported=False,GPU_queries=0,checkpoint_deserializations=0,optimizer_updates=0,formal_article_binding=article,training_authorized=False,independent_review=False)
    for b in protected+source_bindings:require(binding(b['path'])==b,'Preserved source/input '+b['path'])
    rb=save('CPU_review_v1.json',review)
    print(json.dumps(dict(status=review['status'],proposal_binding=pb,review_binding=rb,resources=resources),ensure_ascii=False))

if __name__=='__main__':prepare()
