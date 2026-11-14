"""AST/frozen-metadata and integer-support analysis; no production execution."""
import ast
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_training_support_observability_JSON_20261109_v1'
PARENT=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1/plan.json'
FORMAL=ROOT/'logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def bind(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=sha(raw))
def main():
    start=time.monotonic();P.mkdir(exist_ok=False)
    def save(name,value):
        with (P/name).open('x',encoding='utf-8')as f:json.dump(value,f,indent=2,allow_nan=False)
    def table(name,rows):
        with (P/name).open('x',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save('scope.json',dict(question='Do the actual full-nine targets lack cross-block geometry information, or merely omit an explicit full60 rollout/pair loss?',
        tests=['H_ALL_CROSS_BLOCK_GEOMETRY_UNOBSERVED: every off-diagonal10-frame-block pair lacks training target information',
               'H_EXPLICIT_FULL60_ROLLOUT_SUPERVISED_BY_NINE: original branch directly supervises its own60-frame multiwindow rollout'],
        permitted='Original frozen source ZIP/config/protocol, pinned adapter source, integer pair-index enumeration and algebra only',
        prohibited='No source execution/import, tensors/LMDB/NPZ/weights/GT data/model/gradients/physical/Q/remote contact',
        geometry_maps_are_structural_templates_not_actual_training_case_identity_or_frequency=True,
        no_new_execution_or_training_budget=True))
    parent=json.loads(PARENT.read_text('utf-8'));formal=json.loads(FORMAL.read_text('utf-8'))
    spec=parent['spec'];frozen=formal['training_definition']['backend_spec'];metadata={}
    for key in ('original_config','original_protocol','source_archive'):
        b=spec[key];assert b==frozen[key];q=Path(b['path']);raw=q.read_bytes()
        assert len(raw)==b['bytes'] and sha(raw)==b['sha256'];metadata[key]=b
    cfg=json.loads(Path(spec['original_config']['path']).read_text('utf-8'))
    protocol=json.loads(Path(spec['original_protocol']['path']).read_text('utf-8'))
    assert (cfg['n_poses'],cfg['stride'],cfg['fm_prefix_frames'],cfg['fm_future_lookahead_frames'],cfg['dim_pose'],cfg['net_dim_pose'])==(34,10,20,4,141,192)
    assert cfg['multi_length_training']==[1.0] and cfg['fm_prefix_unconditional_prob']==.2 and cfg['fm_prefix_context_noise_std']==.02
    assert cfg['flow_matching'] and cfg['fm_prefix_loss_free_only'] and cfg['fm_joint_expression_temporal'] and not cfg['rot_6d']
    assert cfg['expr_weight']==1 and cfg['diversity_loss_weight']==0 and not cfg['expression_only'] and not cfg['gesCondition_expression_only']
    members=['trainers/ddpm_beat_trainer.py','models/flow_matching.py','datasets/beat.py','utils/prefix_conditioning.py',
        'utils/temporal_training.py','utils/training_safety.py','utils/window_stitching.py','utils/motion_metrics.py']
    texts={};trees={};member_bindings=[]
    with zipfile.ZipFile(spec['source_archive']['path'])as z:
        for name in members:
            raw=z.read(name);assert sha(raw)==protocol['source_hashes'][name]
            dest=P/'archived_source_text'/(name+'.txt');dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb')as f:f.write(raw)
            texts[name]=raw.decode('utf-8');trees[name]=ast.parse(texts[name],filename=name)
            member_bindings.append(dict(archive_member=name,source_sha256=sha(raw),bytes=len(raw),readable_copy=str(dest)))
    adapters=['assets/c010_antithetic_learning_backend_v1.py','assets/c010_antithetic_nine_term_adapter_v1.py',
        'assets/c010_antithetic_pair_cold_v1.py','assets/c010_antithetic_components_v1.py',
        'assets/c010_matched_exposure_training_v1.py','utils/c010_auxiliary_bundle_prepare_v1.py','utils/c010_auxiliary_bundle_real_backend_v1.py']
    adapter_text={}
    for name in adapters:
        raw=(ROOT/name).read_bytes();assert sha(raw)==parent['source_bindings'][name]
        adapter_text[name]=raw.decode('utf-8')
    def function(member,name):
        nodes=[n for n in ast.walk(trees[member])if isinstance(n,ast.FunctionDef)and n.name==name]
        assert len(nodes)==1,(member,name);return nodes[0]
    wanted={'trainers/ddpm_beat_trainer.py':['forward','backward_G','_gesture_angular_kinematics','_masked_batch_mean','_reduce_temporal_loss','_joint_expression_temporal_loss'],
        'models/flow_matching.py':['training_losses'],
        'utils/prefix_conditioning.py':['make_training_prefix_condition','prediction_frame_mask','future_derivative_mask','anchor_known_prefix'],
        'utils/temporal_training.py':['temporal_frame_weights','weighted_vector_mse','topk_temporal_tail_loss','expression_temporal_errors'],
        'utils/window_stitching.py':['make_prefix_inpaint','inference_commit_end']}
    excerpts=[]
    for member,names in wanted.items():
        for name in names:
            fn=function(member,name);excerpts.append(dict(member=member,function=name,start_line=fn.lineno,end_line=fn.end_lineno,
                source=ast.get_source_segment(texts[member],fn),AST_sha256=sha(ast.dump(fn,include_attributes=False).encode())))
    flow=function('models/flow_matching.py','training_losses')
    assert sum(isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='model'for n in ast.walk(flow))==1
    flow_text=ast.get_source_segment(texts['models/flow_matching.py'],flow)
    for literal in ['xt = (1.0 - t_expand) * x0 + t_expand * x1','target_v = x1 - x0','x0_pred = xt - t_expand * model_output']:assert literal in flow_text
    assert not any(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr in ('sample','sample_with_inpaint')for n in ast.walk(flow))
    assert 'Exact current microbatch shape'in adapter_text[adapters[0]] and "(len(positions), 34, 192)"in adapter_text[adapters[0]]
    term_tree=ast.parse(adapter_text['utils/c010_auxiliary_bundle_prepare_v1.py'])
    terms=next(ast.literal_eval(n.value)for n in term_tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='ORIGINAL_TERMS'for t in n.targets));assert len(terms)==9
    temporal=trees['utils/temporal_training.py'];constants={}
    for n in temporal.body:
        if isinstance(n,ast.Assign):
            for t in n.targets:
                if isinstance(t,ast.Name)and t.id in ('ARM_CHAIN_NAMES','FOREARM_NAMES'):constants[t.id]=ast.literal_eval(n.value)
    assert len(constants['ARM_CHAIN_NAMES'])==8 and len(constants['FOREARM_NAMES'])==2
    recipes={
        'loss_model_pred':(1000,0,'normalized per-channel FM vector MSE, expr_weight1'),
        'loss_vel_rec':(cfg['vel_loss_weight'],1,'adjacent SO3 Log displacement-vector MSE, no dt division'),
        'loss_temporal_tail':(cfg['temporal_tail_loss_weight'],1,'top10percent eligible arm-joint angular-vector errors, not last14-frame tail weighting'),
        'loss_acc_rec':(cfg['acc_loss_weight'],2,'difference of adjacent Log vectors'),
        'loss_jerk_rec':(cfg['jerk_loss_weight'],3,'second difference of adjacent Log vectors'),
        'loss_expression_vel':(cfg['expression_vel_loss_weight'],1,'raw facial-coefficient first difference MSE'),
        'loss_expression_acc':(cfg['expression_acc_loss_weight'],2,'raw facial-coefficient second difference MSE'),
        'loss_expression_jerk':(cfg['expression_jerk_loss_weight'],3,'raw facial-coefficient third difference MSE'),
        'loss_x0_rec':(cfg['x0_rec_weight'],0,'endpoint-proxy smoothL1 beta.1, semantic multiplier sem+1 before loss')}
    objective_rows=[];stencils=[];pointwise=[]
    for mode,prefix in [('cold',0),('conditioned',20)]:
        for e in range(34):
            pointwise.append(dict(mode=mode,frame=e,free_direct_supervision=e>=prefix,
                normalized_primary_frame_weight=1/(34-prefix)if e>=prefix else 0,
                target='clean_data'if e>=prefix else'given_GT_plus_normalized_noise_std.02',
                actual_mode_frequency='UNKNOWN; configured probabilities are not observed draws'))
        for order in (1,2,3):
            endpoints=list(range(max(order,prefix),34));raw_weights=[]
            for e in endpoints:
                raw_weight=1.0
                if mode=='conditioned':
                    if e>=20:raw_weight*=2
                    if 18<=e<=22:raw_weight*=4
                raw_weights.append(raw_weight)
            for e,w in zip(endpoints,raw_weights):
                stencils.append(dict(mode=mode,derivative_order=order,destination=e,frames=':'.join(map(str,range(e-order,e+1))),
                    gesture_raw_frame_weight=w,gesture_normalized_frame_weight=w/sum(raw_weights),
                    expression_normalized_frame_weight=1/len(endpoints),prefix_is_anchored_given_augmented_context=True))
        for term in terms:
            weight,order,meaning=recipes[term];destinations=list(range(max(order,prefix),34))
            objective_rows.append(dict(term=term,mode=mode,configured_weight=weight,derivative_order=order,
                destination_start=destinations[0],destination_stop_exclusive=34,destination_count=len(destinations),
                input_frame_count=34,input_channels=192,endpoint='single straight-bridge endpoint proxy, not ODE rollout',
                meaning=meaning,explicit_SO3_all_pairs_amplitude_loss=False,
                topk_arm_error_entries=math.ceil(len(destinations)*8*.1)if term=='loss_temporal_tail'else'',
                temporal_gesture_weights='boundary/tail weights then per-sample normalize'if term in('loss_vel_rec','loss_acc_rec','loss_jerk_rec')else'not this weighting'))
    assert len(objective_rows)==18 and len(stencils)==138 and len(pointwise)==68
    table('all_18_objective_mode_supports.csv',objective_rows);table('all_138_derivative_stencil_supports.csv',stencils);table('all_68_pointwise_frame_supports.csv',pointwise)
    local=[]
    for i in range(34):
        for j in range(34):
            local.append(dict(i=i,j=j,different_10frame_blocks=i//10!=j//10,cold_both_free_targeted=True,
                conditional_category='free_free'if min(i,j)>=20 else'known_known'if max(i,j)<20 else'known_free',
                known_context_target_is_augmented_not_clean=True))
    assert len(local)==1156;table('all_1156_local_training_pair_categories.csv',local)
    pairs=[];starts=(0,10,20,30);owner=[0]*30+[1]*10+[2]*10+[3]*10
    for i in range(60):
        for j in range(60):
            gt_windows=[k for k,s in enumerate(starts)if s<=i<s+34 and s<=j<s+34]
            actual_endpoint_windows=[k for k,s in enumerate(starts)if s<=i<s+30 and s<=j<s+30]
            pairs.append(dict(i=i,j=j,lag=abs(i-j),within_original10frame_block=i//10==j//10,
                can_fit_arbitrary34_frame_span=abs(i-j)<=33,
                aligned34_GT_template_window_ids=':'.join(map(str,gt_windows)),aligned34_GT_template_joint=bool(gt_windows),
                actual_committed_value_joint_endpoint_ids=':'.join(map(str,actual_endpoint_windows)),actual_committed_joint_endpoint=bool(actual_endpoint_windows),
                generation_owner_i=owner[i],generation_owner_j=owner[j],jointly_free_generated_same_ODE_window=owner[i]==owner[j],
                describes_training_dataset_identity_or_actual_pair_frequency=False))
    assert len(pairs)==3600;table('all_3600_committed_frame_pair_support_map.csv',pairs)
    counts=dict(ordered_pairs_including_self=3600,within10block=sum(x['within_original10frame_block']for x in pairs),
        cross10block=sum(not x['within_original10frame_block']for x in pairs),
        cannot_fit_any34frame_span=sum(not x['can_fit_arbitrary34_frame_span']for x in pairs),
        aligned34_GT_template_joint=sum(x['aligned34_GT_template_joint']for x in pairs),
        aligned34_GT_template_not_joint=sum(not x['aligned34_GT_template_joint']for x in pairs),
        actual_committed_value_joint_in_any30visible_endpoint=sum(x['actual_committed_joint_endpoint']for x in pairs),
        actual_committed_values_never_joint_in_one_endpoint=sum(not x['actual_committed_joint_endpoint']for x in pairs),
        jointly_free_generated_same_window=sum(x['jointly_free_generated_same_ODE_window']for x in pairs),
        generated_in_different_windows=sum(not x['jointly_free_generated_same_ODE_window']for x in pairs),
        conditional_local_known_known=sum(x['conditional_category']=='known_known'for x in local),
        conditional_local_known_free=sum(x['conditional_category']=='known_free'for x in local),conditional_local_free_free=sum(x['conditional_category']=='free_free'for x in local))
    assert counts['cannot_fit_any34frame_span']==702 and counts['aligned34_GT_template_joint']==2640
    assert counts['actual_committed_value_joint_in_any30visible_endpoint']==2400 and counts['jointly_free_generated_same_window']==1200
    assert counts['conditional_local_known_known']==400 and counts['conditional_local_known_free']==560 and counts['conditional_local_free_free']==196
    u=Fraction(1,5);conditional=1-u;early=u/34;late=early+conditional/14
    save('configured_primary_position_weights.json',dict(cold_probability=.2,conditional_probability=.8,not_actual_draw_frequencies=True,
        expectation_only_per_row_mean_normalization=True,prefix_position_expected_primary_coefficient=float(early),
        free_tail_position_expected_primary_coefficient=float(late),ratio=str(late/early),
        not_gradient_importance_or_global_recording_frame_frequency=True))
    save('source_excerpts.json',dict(functions=excerpts,whole_original_source_members=member_bindings))
    save('source_and_metadata_bindings.json',dict(metadata=metadata,parent_plan=bind(PARENT),formal_definition=bind(FORMAL),
        current_adapter_sources=[bind(ROOT/name)for name in adapters],source=bind(Path(__file__)),
        original_archived_trainer_sha256=protocol['source_hashes']['trainers/ddpm_beat_trainer.py'],
        current_workspace_trainer_sha256=bind(ROOT/'trainers/ddpm_beat_trainer.py')['sha256'],
        live_workspace_trainer_used_as_numeric_evidence=False))
    result=dict(status='COMPLETE_SOURCE_METADATA_TRAINING_SUPPORT_OBSERVABILITY_REVIEW_NOT_MODEL_QUALITY',
        H_ALL_CROSS_BLOCK_GEOMETRY_UNOBSERVED=False,H_EXPLICIT_FULL60_ROLLOUT_SUPERVISED_BY_NINE=False,
        counterexamples=[dict(local_pair=[0,10],mode='cold',both_clean_free_targets=True),dict(local_pair=[20,30],mode='conditioned',both_clean_free_targets=True)],
        algebra=dict(free_frames='xt=(1-t)*d+t*z,u=z-d,d_hat=xt-t*v_pred',identity='d_hat-d=t*(u-v_pred)',
            consequence='Exact per-sample free vector target implies exact clean free endpoint and all deterministic within-window geometry',
            conditioned_prefix='Given GT augmented by normalized context noise std.02; no clean-prefix reconstruction claim',
            not_claims=['Zero training risk is attainable','Model input contains the supervised target at inference','Good finite bridge loss guarantees an own-path60 rollout','No need for a correct conditional generative distribution']),
        source_findings=dict(sample_frames=34,prefix_frames=20,free_conditioned_frames=14,lookahead=4,first_commit=30,later_commits=[10,10,10],
            one_model_call_expression_per_training_losses_body=True,all_nine_targets_are_bridge_endpoint_or_vector_not_own_ODE_rollout=True,
            no_explicit_full60_or_all_pair_amplitude_term_in_active_nine=True,source_metadata_cannot_establish_actual_training_pair_frequencies=True,
            actual_training_case_identity_coverage_not_read=True),
        counts=counts,original_config_probabilities_not_actual_mode_counts=True,
        fixed_objective_weights={k:v[0]for k,v in recipes.items()},configured_primary_late_to_prefix_expected_coefficient_ratio=str(late/early),
        losses_nonzero_or_nonconvex_optimization_main_cause_not_identified=True,
        original_FM_main_cause_unresolved=True,original_quality='ALL6_REGRESSION_STOP_17340_COSTS30CORES_PRESERVED',
        naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',historical_and_current_unknowns='PRESERVED',
        model_or_source_execution_arrays_GT_payload_physical_gradients_Q_remote=0,new_experiment_or_training_budget=False,
        analysis_seconds=time.monotonic()-start)
    save('result.json',result)
    assert time.monotonic()-start<10
    save('analysis_manifest.json',dict(files=[bind(q)for q in P.rglob('*')if q.is_file()],new_motion_measurement_or_neural_call=False))
    print(json.dumps(dict(status=result['status'],counts=counts,objectives=len(objective_rows),stencils=len(stencils),
        H_ALL_CROSS_BLOCK_GEOMETRY_UNOBSERVED=False,bridge_inverse_identifies_free_endpoint=True,analysis_seconds=result['analysis_seconds'])))
if __name__=='__main__':main()
