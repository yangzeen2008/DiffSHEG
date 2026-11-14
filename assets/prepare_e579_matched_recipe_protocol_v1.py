"""One metadata/source-only matched recipe pilot protocol; never launches training."""
from pathlib import Path
from collections import Counter
import copy,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets.reserve_v5_brow_information_split import source_mapping,strings,LOG
NS='logs/e579_matched_recipe_pilot_protocol_20261020';SOURCE='assets/prepare_e579_matched_recipe_protocol_v1.py'
PREV='logs/e578_original_mainline_reset_20261020'
BASE='bvh_output/root_motion_validation/principal_v5_temporalA'
CACHE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4'
FIT=BASE+'/brow_information_split_v1'
SALT='E579-existing-recipe-pilot-source-partition-v1'
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_outputs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npy','.npz','.mdb','.bin','.tar','.pth','.pt'), 'Protocol preparation reads no raw data/weights')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_matched_recipe_protocol_preparation_scope_v2.json';scope=e.read(scope_path)
    e.require(scope['maximum_protocols']==1 and not scope['automatic_launch'] and not scope['training_admitted'],'Exactly one protocol preparation, no launch')
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']
    qualification=e.read(PREV+'/condition_recipe_scope_qualification_v1.json')
    drafts=[e.read(b['path'])['candidate_configuration'] for b in qualification['draft_bindings']]
    e.require(qualification['configuration_scientific_difference']==['fm_expression_condition'] and len(qualification['coupled_behavioral_differences'])==2,'Full existing recipe including prefix anchoring is the treatment')
    meta_paths=[CACHE+'/train/bvh_rot_cache_len34_stride10/motion_manifest.json',CACHE+'/train/aud_feat_cache/hubert_large_ls960_ft/manifest.json',
        CACHE+'/train/axis_angle_stats_manifest.json',CACHE+'/train/temporal_alignment_manifest.json',FIT+'/protocol.json',FIT+'/fit_run.json',FIT+'/fit_verification.json',
        'bvh_output/root_motion_validation/local_v5_probe/full_cache_inventory.json','bvh_output/root_motion_validation/local_v5_probe/full_cache_download_complete.json']
    inputs += [e.binding(x) for x in meta_paths]+[e.binding(LOG.relative_to(ROOT).as_posix())]
    motion,hubert,stats,temporal,fit_protocol,fit_run,fit_verify,inventory,transfer=map(e.read,meta_paths)
    e.require(motion['cache_id']==drafts[0]['motion_cache_ids']['train']==hubert['source_motion_cache_id']
        and motion['axis_angle_stats_id']==drafts[0]['axis_angle_stats_id'] and motion['sample_count']==hubert['sample_count']==38468,
        'Actual train metadata agrees with both draft configurations')
    e.require(motion['split']=='train' and motion['pose_length']==hubert['pose_length']==34 and motion['stride']==hubert['stride']==10
        and motion['gesture_layout']=='beat_spine_neck_141_canonical_v1' and motion['axis_angle_std_floor']==.01
        and motion['temporal_manifest_id']==temporal['manifest_id'] and temporal['target_pose_fps']==15,
        'Physical layout, statistics and timebase metadata')
    e.require(fit_verify['status']=='PASS_FIT_ROLLOUT_INTEGRITY' and fit_verify['fit_clips']==fit_run['fit_clips']==32
        and fit_verify['fit_rollouts_sha256']==fit_run['fit_rollouts_sha256'],'Only already-opened fit sources, no sealed output reads')
    e.require(transfer['status']=='HASH_VERIFIED' and transfer['inventory_sha256']==e.binding(meta_paths[7])['sha256'],'Historical transfer receipt binds the current JSON inventory')
    mapping={r['clip']:r for r in source_mapping()};all_names=set(mapping)
    protocols=sorted((ROOT/BASE).glob('**/protocol.json'));reserved=set();reserved_facts=[]
    def visit(value,path):
        if isinstance(value,dict):
            role=' '.join(str(value.get(k,'')) for k in ('split','role','data_role','source_role')).lower()
            if any(w in role for w in ('check','reserv','sealed','holdout')):
                hits=set(strings(value))&all_names
                if hits:reserved.update(hits);reserved_facts.append(dict(protocol=path,role=role,clips=sorted(hits)))
            for key,child in value.items():
                if any(w in key.lower() for w in ('reserved','sealed','holdout','check_clips')):
                    hits=set(strings(child))&all_names
                    if hits:reserved.update(hits);reserved_facts.append(dict(protocol=path,role=key,clips=sorted(hits)))
                visit(child,path)
        elif isinstance(value,list):
            for child in value:visit(child,path)
    reservation_bindings=[]
    for path in protocols:
        rel=path.relative_to(ROOT).as_posix();reservation_bindings.append(e.binding(rel));visit(e.read(rel),rel)
    inputs+=reservation_bindings
    opened=[r for r in fit_protocol['selected_clips'] if r['split']=='fit' and r['clip'] not in reserved]
    e.require(len(opened)==32 and Counter(r['speaker'] for r in opened)=={0:8,1:8,2:8,3:8},'All32 eligible opened fit sources, no reserved overlap')
    selection=[]
    for speaker in range(4):
        ordered=sorted([r for r in opened if r['speaker']==speaker],key=lambda r:hashlib.sha256((SALT+'|'+r['clip']).encode()).hexdigest())
        for i,row in enumerate(ordered):
            original=mapping[row['clip']]
            e.require(all(row[k]==original[k] for k in ('start','count','speaker')) and row['speaker']==int(row['clip'].split('_')[0])-1,
                'Actual train source index/clip and zero-based speaker mapping')
            role='development_monitor' if i<2 else 'pilot_training';windows=row['window_indices'][:4] if i<2 else row['window_indices']
            e.require(row['window_indices']==list(range(row['start']+10,row['start']+26)),'Existing fixed open window range, not chosen by score')
            selection.append(dict(clip=row['clip'],speaker_bank_value=speaker,source_speaker_id=speaker+1,role=role,
                source_first_index=row['start'],source_window_count=row['count'],window_indices=windows,
                original_role='E127_OPEN_FIT',prior_exposure='EXPOSED_DEVELOPMENT_NOT_UNTOUCHED_TEST'))
    train=sorted(i for r in selection if r['role']=='pilot_training' for i in r['window_indices'])
    monitor=sorted(i for r in selection if r['role']=='development_monitor' for i in r['window_indices'])
    e.require(len(train)==len(set(train))==384 and len(monitor)==len(set(monitor))==32 and not set(train)&set(monitor),'24x16 train windows/8x4 monitor windows, source disjoint')
    schedule=[]
    for epoch in range(5):
        order=sorted(train,key=lambda i:hashlib.sha256(('E579-training-order-v1|{}|{}'.format(epoch,i)).encode()).hexdigest())
        schedule.extend(dict(epoch=epoch,step_in_epoch=j//8,indices=order[j:j+8]) for j in range(0,len(order),8))
    e.require(len(schedule)==240 and all(len(x['indices'])==8 for x in schedule),'Fixed240-step same-data schedule per arm')
    records={r['path']:r for r in inventory['files']};stat_meta=[]
    for rel in ('axis_angle_mean.npy','axis_angle_std.npy','facial52/json_mean.npy','facial52/json_std.npy'):
        old=records['train/'+rel];path=ROOT/CACHE/'train'/rel
        e.require(path.is_file() and path.stat().st_size==old['bytes'],'Statistics exist with historical recorded size; content not read')
        if rel in stats['files']:e.require(old['sha256']==stats['files'][rel],'Axis-angle stats metadata agrees with transfer inventory')
        stat_meta.append(dict(path=(path.relative_to(ROOT)).as_posix(),bytes=old['bytes'],expected_sha256=old['sha256'],current_content_verified=False))
    sources=['models/flow_matching.py','models/transformer.py','trainers/ddpm_beat_trainer.py','utils/prefix_conditioning.py',
        'utils/rollout_stage0.py','utils/rollout_objectives.py','utils/training_safety.py','utils/temporal_training.py','datasets/beat.py',
        'assets/train_local_v5_paired_short.py','assets/local_v5_pilot.py','assets/reserve_v5_brow_information_split.py']
    inputs += [e.binding(x) for x in sources]
    for b in inputs:e.check(b)
    (ROOT/NS).mkdir(exist_ok=False)
    data=save('opened_fit_source_split_and_cache_metadata_contract_v1.json',dict(status='SOURCE_DISJOINT_OPEN_FIT_PILOT_SELECTION_METADATA_ONLY',
        source_selection=selection,selection_salt=SALT,selection_rule='Lowest2 SHA256(salt|clip) per speaker are exposed development monitor, other6 pilot training. Original E127 fit sources only; no score-based selection.',
        train_clips=24,monitor_clips=8,train_windows=384,monitor_windows=32,distinct_selected_cache_records=416,
        current_reservation_protocol_bindings=reservation_bindings,reservation_facts=reserved_facts,
        reserved_or_check_clip_overlap=False,train_monitor_source_overlap=False,
        cache_metadata=dict(motion=motion,hubert=hubert,temporal_manifest_id=temporal['manifest_id']),
        statistics_expected_metadata=stat_meta,cache_inventory_binding=e.binding(meta_paths[7]),historical_transfer_binding=e.binding(meta_paths[8]),
        current_raw_records_and_statistics_not_read=True,full_cache_SHA_not_freshly_verified=True,
        speaker_scope='Only bank values0..3/source IDs1..4. Six training sources per bank value are scheduled; actual consumed-step coverage must be proved in the future run. Other26 model style columns not evaluated.',
        normalization_limit='Existing normalization was computed from the full original train cache, including these monitor sources and other reserved train-source roles. Reuse as a shared exposed-development preprocessing constant, not a clean unseen-test estimate.',
        future_export='Read only selected416 train-cache records with build_cache=False and four bound statistics. Hash selected serialized record bytes and resulting canonical banks. Do not load val/test or other reserved records, hash all9.77GB LMDB, rebuild data, or open old candidate outputs. Exact current stats SHA and schema/time/overlap checks are prerequisites.',
        bank_separation='Separate384-record training bank (training GT allowed),32-record monitor-generation bank (audio/style/statistics only, no target motion), and offline monitor-scoring bank (GT/statistics). Generation/forward permissions must exclude monitor-scoring path; scoring never invokes the model.',**ZERO))
    order_binding=save('fixed_matched_training_schedule_v1.json',dict(status='FIXED_BEFORE_NEW_DATA_OR_OUTPUT_READ',rows=schedule,
        steps_per_arm=240,batch_size=8,grad_accum_steps=1,effective_batch=8,epochs=5,
        noise_and_prefix_seed_rule='100000 + global_step (0-based), reset independently in each arm.',
        shared_initialization_seed=2468,sampler_seed_bases=[144123,244123],**ZERO))
    common=dict(batch_size=8,grad_accum_steps=1,num_epochs=5,workers=0,persistent_workers=False,gradient_diagnostics_every=0,
        resume=False,seed=2468,max_eval_samples=0,fm_eval_unconditional_samples=0)
    variants=[]
    for draft in drafts:
        cfg=copy.deepcopy(draft);cfg.update(common);cfg['name']='e579_matched_'+cfg['fm_expression_condition']+'_PILOT_DEFINITION_ONLY'
        variants.append(save('pilot_'+cfg['fm_expression_condition']+'_definition_v1.json',dict(status='FROZEN_PILOT_DEFINITION_NOT_RUNNABLE',configuration=cfg,
            execution_enabled=False,training_admitted=False,no_old_checkpoint_or_optimizer_resume=True,**ZERO)))
    configs=[e.read(b['path'])['configuration'] for b in variants];diff=sorted(k for k in configs[0] if configs[0][k]!=configs[1][k])
    e.require(diff==['fm_expression_condition','name'],'Both common overrides matched, one option treatment remains')
    pairing=save('shared_initialization_randomness_and_real_method_contract_v1.json',dict(status='FROZEN_PAIRED_TRAINING_CONTROLS_NOT_EXECUTED',
        candidate_definition_bindings=variants,common_overrides_from_E578_drafts=common,exact_variant_differences=diff,
        treatment='Complete existing x0 recipe, including known-prefix expression anchoring, versus complete legacy velocity recipe. Both detach predicted expression.',
        source_bound_real_methods=['UniDiffuser.forward','FlowMatching.training_losses','DDPMTrainer_beat.forward','DDPMTrainer_beat.backward_G','DDPMTrainer_beat.update'],
        initialization='Construct one new full production model from seed2468; record all parameter/buffer names, bytes and SHA plus original RNG state. No E521/E9/official/legacy weights loaded. Restore exactly that common new state for every smoke and pilot arm, proving equality before each arm.',
        optimizer='Fresh Adam for each arm, lr2e-4, production defaults and production0.5 norm clipping. Empty optimizer moments/counters initially; identical parameter name order. Do not carry smoke optimizer/RNG/buffers into pilot.',
        stochastic_pairing='Reset Python/NumPy/Torch CPU/CUDA and per-step data order. Record input/target, noise, t, prefix mask/GT/noise hashes before each update; require equality across arms. Divergence STOP, no hidden replay or data replacement.',
        precision='FP32, deterministic algorithms, TF32 off, no AMP; identical module train/eval modes and BatchNorm policy across arms.',
        loss='All production FM/auxiliary loss definitions and numerical weights unchanged from common inherited config. Ordinary single-forward FM training, not a differentiated4-window ODE or new rollout objective.',
        smoke='One actual forward/backward/update per arm from common new initialization on the same first training minibatch, then discard both smoke states. Finite losses/gradients/state, real resource/cost and all stochastic pairing required before any pilot. Smoke is not a training-result comparison.',
        pilot='Exactly240 optimizer updates per arm on fixed5-pass384-window schedule. Evaluate only step0 and step240; fixed terminal checkpoint, no best-of-epochs or seed/clip picking. No automatic continuation.',
        actual_initialization_optimizer_or_GPU_control_exercised=False,old_checkpoint_or_method_source_modified=False,**ZERO))
    evaluation=save('prospective_development_pilot_endpoints_and_decision_v1.json',dict(status='ENDPOINTS_FROZEN_BEFORE_NEW_PILOT_OUTPUTS',
        unit='Eight source-disjoint monitor clips; two generation seeds nested in each source. All previously exposed development sources, not an untouched test. Source-level mean of two seed scores, then equal-source mean; windows/joints/frames are not sample replicates.',
        generation='Both recipes, steps0 and240, same2 seed bases, each batch of8 monitor clips uses all4 original34-frame windows. Cold empty mask then own generated20-frame history,50RK4 steps,30+10+10+10 unique committed frames. No GT history, shared output history, release blend, smoothing or speed cap.',
        primary='Final60-frame physical SO3 geodesic pose RMS over all47 gesture joints. Compare equal-monitor-source means of x0 and velocity; preserve arm/finger/side-specific rows and baseline-at-initialization scores.',
        pilot_promising_rule=dict(gesture_pose_x0_over_velocity_at_most=.95,full51_face_RMSE_x0_over_velocity_at_most=1.02,
            activity_distance_x0_over_velocity_at_most=1.05,
            activity_definition='For left/right arm and left/right fingers separately, equal-source mean abs(log(prediction pairwise-SO3 RMS amplitude / GT amplitude)); each of4 must satisfy margin. No denominator epsilon. Zero or numerically unresolved activity -> UNRESOLVED, no promising verdict.'),
        margins_status='Prospective engineering pilot effect/margin choices, not prior observed quality fit, a statistical significance threshold, formal noninferiority margin or an application acceptance guarantee.',
        learning_requirement='Both arms have finite nonzero updates and lower fixed-training-probe FM error at step240 versus step0. One fixed first-minibatch probe per arm at each endpoint, fixed random draws. A failing pilot indicates insufficient evidence, not architectural impossibility.',
        mandatory_reporting=['All8 clip x2 seed x2 arm x2 checkpoint outcomes, no selected-pair omission.',
            'Original173 native values per60-frame case, complete physical primitive values, face raw ranges, activity and true seam/interior derivatives; retain raw outputs unmodified.',
            'Full/native amplitude and face fidelity, arm/finger pose, max adjacent angles, self derivative energy versus matched error, seed response and data-role exposure.',
            'No claim that pose/MSE proves audio-lip synchronization, naturalness or distributional diversity; those remain outside this pilot.',
            'Report negative/regressing metrics even if pilot screen is promising; no source/window/seed can be reselected.'],
        outcomes=['STOP_INCOMPLETE_OR_UNPAIRED: any source/bank/RNG/resource/nonfinite/control failure or unequal completed endpoints.',
            'PILOT_UNRESOLVED: failed learning gate, unresolved activity, or missing complete metrics; no inference of no-effect or global impossibility.',
            'PILOT_NOT_PROMISING: complete paired endpoints but prospective screen not met, stop this budget without tuning on monitor sources.',
            'PILOT_PROMISING_DEVELOPMENT_ONLY: complete learning/control gates and all screen margins met. Record a hypothesis for a later independently designed experiment; no default promotion, training extension or novelty/generalization claim.'],
        original_E521_failed173_Pareto_claim_not_relabelled_or_relaxed=True,no_inferential_test_or_population_claim=True,**ZERO))
    resources=save('proposed_single_owner_cost_and_resource_budget_v1.json',dict(status='PROPOSED_HARD_CAPS_NOT_ACTUAL_READINESS_OR_TIMING',
        one_owner_seconds=1800,maximum_optimizer_updates=dict(smoke=2,pilot=480,total=482),
        evaluation_batched_forward_calls=6400,training_forward_calls=482,fixed_training_probe_forward_calls=4,
        expected_total_full_network_forward_calls=6886,hard_forward_cap=7000,
        arithmetic='2 recipes x2 checkpoints x2 seeds x4 windows x50RK4 x4 fields =6400 evaluation batch calls, each batch8. Training482 plus4 fixed probes =>6886; backward work is separate, not hidden in NFE.',
        CPU_selected_export='Before any GPU launch, CPU bank export confined to416 selected records and bound statistics; its own bounded read-only preparation is not performed now. No9.77GB whole-cache hashing or val/test loading.',
        gpu_limits=dict(allocated_bytes=6<<30,reserved_bytes=8<<30,minimum_free_before_launch_bytes=9<<30),
        host_limits=dict(worker_RSS_bytes=8<<30,minimum_available_before_launch_bytes=10<<30),
        export_limit_bytes=3<<30,
        prospective_outputs='One common newly initialized model state plus two final model-only states, selected raw finite monitor outputs, losses/RNG/buffer/resource/provenance reports. No resumable checkpoint or old-state overwrite; no optimizer moments retained for continuation.',
        timing_basis='Historical fresh batch8 64-step training reports27.77/26.93 seconds and about3089MiB allocated. Different source/runtime and treatment; useful context only, not a current prediction or upper bound.',
        actual_cost_unknown=True,actual_current_resources_not_queried_or_certified=True,
        stops=['One monotonic owner includes GPU initialization/model construction, hash/IO, both smokes, both pilot arms, all endpoint scoring/readback and cleanup. No renewal or automatic retry.',
            'Fresh CPU export and actual isolated source/resource/readiness validation must precede launch; metadata presence is not permission or content-integrity admission.',
            'Reserve cleanup time and all remaining phases before each phase. Stop without scientific verdict if the original deadline, memory, forward or output cap cannot be respected.',
            'Kill/close only owned Job/process handles and verify PID plus creation time exits. Do not terminate unrelated applications or change system settings.',
            'No generic runner --mode eval or trainer.train that can update/load unrestricted validation; use explicit bounded genuine production forward/update calls over selected bank only.'],
        automatic_retries=0,automatic_followup_runs=0,server_required_now=False,**ZERO))
    readiness=save('concrete_readiness_gaps_and_no_launch_decision_v1.json',dict(status='REVIEWABLE_PROTOCOL_COMPLETE_EXECUTION_NOT_READY',
        protocol_preparation_complete=True,current_raw_integrity_admitted=False,training_admitted=False,
        ready_for_GPU_launch=False,training_driver_implemented=False,
        remaining_execution_prerequisites=['CPU-only exact selected-record/statistics bank export and schema/provenance verification; no restricted split reads.',
            'One minimal source-bound paired pilot driver using existing lifecycle machinery and actual production methods; no mock training callback and no new architecture.',
            'Actual matched initialization/RNG, resource/cost and owned STOP/cleanup preflight within this one protocol.',
            'Explicit training execution authorization for this reviewed protocol; duration permission alone is not a request to perform optimizer updates.'],
        no_more_mechanism_or_gradient_audit_needed_to_define_this_question=True,
        next_task='Implement and CPU-validate only this minimal bank/driver, then present actual readiness and the concrete reviewed training action. Do not start optimizer updates as a heartbeat side effect.',**ZERO))
    protocol=save('one_matched_existing_condition_recipe_pilot_protocol_v1.json',dict(status='PREPARED_NOT_EXECUTABLE_OR_TRAINING_AUTHORIZED',
        research_question=qualification['correct_question'],data_binding=data,schedule_binding=order_binding,pairing_binding=pairing,
        evaluation_binding=evaluation,resources_binding=resources,readiness_binding=readiness,variant_bindings=variants,
        input_bindings=inputs,initialization_seed=2468,train_clips=24,monitor_clips=8,steps_per_pilot_arm=240,
        proposed_total_updates_including_discarded_smokes=482,proposed_total_full_network_forwards=6886,
        current_completed_optimizer_updates=0,source_or_architecture_changed=False,scope_is_development_pilot_not_formal_main_claim=True,**ZERO))
    # Separate readback of all saved selections and configurations before delivery.
    again=e.read(data['path']);new_cfg=[e.read(b['path'])['configuration'] for b in variants]
    e.require(again['source_selection']==selection and sorted(k for k in new_cfg[0] if new_cfg[0][k]!=new_cfg[1][k])==diff,
        'Saved source/config contrast readback')
    for epoch in range(5):e.require(sorted(i for x in schedule if x['epoch']==epoch for i in x['indices'])==train,'Every original train window exactly once each pass')
    independent=save('independent_metadata_schedule_and_budget_readback_v1.json',dict(status='PASS_E579_SOURCE_SELECTION_CONFIG_DIFFERENCE_AND_CALL_ARITHMETIC',
        source_clips_by_role=dict(Counter(r['role'] for r in selection)),source_counts_per_role_speaker={str(s):dict(Counter(r['role'] for r in selection if r['speaker_bank_value']==s)) for s in range(4)},
        five_pass_exact_training_schedule=True,train_monitor_window_and_source_overlap=False,reserved_overlap=False,
        original_stats_metadata_agrees=True,raw_content_not_verified=True,config_difference=diff,
        independently_reassembled_forward_calls=2*2*2*4*50*4+2*(240+1)+4,
        independent_update_count=2*(240+1),protocol_binding=protocol,**ZERO))
    next_scope=save('next_CPU_minimal_selected_bank_and_paired_driver_scope_v1.json',dict(status='CPU_ONLY_MINIMAL_MATCHED_PILOT_PREPARATION_NO_TRAINING',
        input_bindings=[protocol,independent,readiness]+[data,order_binding,pairing,evaluation,resources]+variants,
        scope='Complete only the minimum selected416-record/statistics CPU bank and one paired pilot driver for the frozen E579 existing-recipe protocol. Read only the allowed train-cache rows/statistics, bind exact content/provenance and expose8-source monitor labels to offline scorer only. Reuse real production model/trainer methods and existing owned resource lifecycle, never mock training callbacks. Validate source/config/schedule and bank parity with bounded CPU checks, no model/checkpoint load, forward/backward, CUDA/GPU, optimizer update, new candidate output, architecture change or training. Preserve original1800s/482update/7000forward/3GiB and memory proposal; if impossible report concrete gaps, do not start a new diagnostic chain. Deliver one reviewable ready-or-not result and explicit training-action card; no automatic launch or retry.',
        training_admitted=False,automatic_launch=False,**ZERO))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E579_ONE_MATCHED_RECIPE_PROTOCOL_PREPARED',input_bindings=inputs,
        protocol_binding=protocol,independent_binding=independent,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,arrays_or_models_read=False,**ZERO))
    publish(protocol,independent,next_scope,inputs)


def publish(protocol,independent,next_scope,inputs):
    lines=['# E579：一份匹配条件配方pilot协议','',
        '**协议准备完成：24条开放fit源片训练、8条源片隔离的开发监控；x0/velocity两配方从相同全新初始化分别做240次更新。加两次独立丢弃的smoke，共482次拟议更新，单次总上限30分钟。当前实际更新0，尚不能启动。**','',
        '## 比较什么','',
        '比较当前完整x0配方与legacy velocity配方，包含两者原有的已知前缀表情锚定差异；两者都detach。其余网络、正式loss、权重、优化器、数据顺序和随机流相同。此实验不隔离纯干净估计公式、detach或定向结构，也不是与扩散算法的公平训练比较。','',
        '## 已固定的数据和随机控制','',
        '| 项目 | 预先固定定义 |','|---|---|',
        '| 来源 | 只取E127已开放32条fit；109份当前protocol元信息查保留角色，无check/reserved/sealed重叠 |',
        '| 训练 | 四个speaker各6源片，共24片；每片原16窗，384窗；batch8、累积1、每pass48更新、5pass共240更新/配方 |',
        '| 开发监控 | 每speaker各2源片，共8片；不参与新配方梯度训练，每片原前4窗用于60唯一帧cold闭环 |',
        '| 划分 | 每speaker以固定盐SHA256排序，前2监控、后6训练；不按质量结果选片 |',
        '| 初始化 | seed2468共同全新完整模型；每臂恢复同一新状态，Adam从空状态开始；禁止加载E521/E9/官方旧权重 |',
        '| 训练随机流 | 每step固定100000+step；输入、noise、t、prefix mask及条件逐项哈希配对 |',
        '| 生成 | seed144123/244123，step0及240各一次；8片batch、各4窗、RK4/50、自身20帧历史，无后处理 |','',
        '按整条源片划分，不是把同片相邻窗拆成训练/监控。所有源片都有历史开发暴露，既有归一化也来自原完整train缓存，包含这些源片和其他原train角色，因此不冒充干净独立测试或严格train-only预处理。原E127 check及sealed数据仍不读取。',
        '38468窗的motion ID、HuBERT来源ID、141关节轴角/51脸统计、15FPS、34/stride10及zero-based speaker0..3已在JSON元信息中对齐。四个统计文件只查历史SHA和现有大小；本轮不读数组/LMDB，不把元信息一致冒充数据现态已准入。','',
        '## 评价和停止规则','',
        '主指标是8个监控源片各自双种子均值后等源片平均的60帧/47关节SO3姿态RMS。pilot“值得进一步研究”须姿态误差至少下降5%，全脸RMSE最多增加2%，左右臂及左右手指各自的动作幅度对GT绝对log距离最多增加5%；这是预先提出的工程短筛，不是统计显著性、正式非劣或应用质量标准。',
        '还须两臂都通过有限非零更新、固定训练探针loss下降、同初始化/随机流/样本配对及完整结果读回。零/数值不可分辨活动不加任意epsilon强行过线，记UNRESOLVED。保留全部逐片/种子、原173指标、物理量、脸部原值、幅度与接缝/段内动态，不挑有利组；SO3 MSE也不能代替音唇同步或自然度。',
        '未完成或配对失败记STOP；未学到或活动不明确记UNRESOLVED；完整但短筛不满足就停止该预算。即使满足也仅是开发pilot线索，不续训、不改默认、不宣布创新或泛化。旧E521严格门失败不被改写，新的pilot目标也不被冒称已通过旧全部保护。','',
        '## 实际预算与还缺什么','',
        '拟议一次owner1800秒，包含初始化、IO、两次smoke、双臂训练、初末评估、CPU读回及清理。评估6400次batch网络前向，训练/smoke482次，加4次固定训练探针，共6886，硬上限7000；反向另列，不把batch8乘成调用数。GPU allocated/reserved上限6/8GiB，host worker RSS上限8GiB；启动前拟议空闲显存至少9GiB、可用主存10GiB，输出上限3GiB。',
        '历史batch8的64更新约27秒、峰值约3.09GiB只能提供背景，不是本次耗时上界。当前没有查询或认证现场资源。首先须完成仅416选定记录与4统计量的CPU导出，不读val/test，也不为准备全量扫描9.77GB LMDB。',
        '还缺一份最小真实配方driver、选定数据的当前完整性、真实初始化/随机流及资源退出预检。不得调用会自动全val或更新的通用eval/train入口，不引入模拟训练回调或新模型机制。下一步只补这一个协议所需的最小准备，给出明确ready或具体缺口；**没有GPU/训练授权或自动启动**。','',
        '[完整协议](one_matched_existing_condition_recipe_pilot_protocol_v1.json) · [具体32源片与元信息](opened_fit_source_split_and_cache_metadata_contract_v1.json) · [固定240步顺序](fixed_matched_training_schedule_v1.json) · [配对控制](shared_initialization_randomness_and_real_method_contract_v1.json) · [预定评价](prospective_development_pilot_endpoints_and_decision_v1.json) · [成本预算](proposed_single_owner_cost_and_resource_budget_v1.json) · [未就绪项](concrete_readiness_gaps_and_no_launch_decision_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    notice='> **2026-10-20 E579匹配配方pilot协议准备完成**：24开放fit源片训练/8源片开发监控、两配方各240拟议更新，含smoke482更新/6886前向/单owner30分钟上限；当前实际0更新。数据仅元信息绑定，driver/选定记录完整性和真实预检未完成，下一只补最小CPU准备，不自动训练。见[可审阅协议]({link})。'
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E579匹配配方pilot协议准备完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';add=(notice.format(link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md')+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require(b'| E-579 |' not in raw and raw.count(b'| E-578 |')==1,'Fresh protocol ledger row')
    row='| E-579 | 一份匹配x0/velocity配方pilot协议 | 开放32源片元信息/24训练8监控/同新初始化/每臂240步 | 拟议482更新6886前向，数据内容与driver未就绪；本轮0实验 | [可审阅协议](../'+NS+'/result_summary_zh.md) | 完整条件配方非纯公式；开发短筛非训练结果/泛化/非劣 | 下一仅CPU416记录bank和最小真实driver，不自动训练 |'
    path.write_bytes(raw.replace(b'| E-578 |',(row+nl).encode('utf8')+b'| E-578 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    checked=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE])
    e.require('broken links     : 0' in update['stdout'],'Zero broken workbench links')
    for b in inputs:e.check(b)
    paths=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE]
    save('post_delivery_check_v1.json',dict(status='PASS_E579_ONE_REVIEWABLE_MATCHED_PILOT_PROTOCOL_DELIVERED',bindings=[e.binding(x) for x in paths],
        protocol_binding=protocol,independent_binding=independent,next_scope_binding=next_scope,
        arrays_models_or_checkpoint_read=False,training_admitted=False,ready_for_execution=False,
        production_source_or_manuscript_changed=False,workbench_update=update,workbench_check=checked,diff_check=diff,**ZERO))
    print(json.dumps(dict(status='PASS_E579_PROTOCOL_DELIVERY',train_clips=24,monitor_clips=8,train_windows=384,monitor_windows=32,
        proposed_pilot_updates_per_arm=240,proposed_total_updates_including_smoke=482,current_updates=0,training_ready=False,broken_links=0)))


if __name__=='__main__':main()
