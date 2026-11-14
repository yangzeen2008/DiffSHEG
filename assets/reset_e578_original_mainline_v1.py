"""Recover original research deliverables from source/config and admitted reports only."""
from pathlib import Path
import ast,copy,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e578_original_mainline_reset_20261020'
SOURCE='assets/reset_e578_original_mainline_v1.py'
PREV='logs/e577_saved_output_mechanism_audit_20261020'
CONFIG='checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_outputs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)
SOURCES=['models/flow_matching.py','models/transformer.py','options/train_options.py','options/base_options.py','trainers/ddpm_beat_trainer.py','runner.py']
RECORDS=['paper-workbench/records/2026-08-30-directed-joint-fm-novelty.md',
    'paper-workbench/records/2026-09-25-method-chapter-source-contract.md',
    'paper-workbench/records/2026-09-26-official-diffsheg-baseline-smoke.md',
    'paper-workbench/records/2026-09-27-official-shared-speaker-replication.md',
    'paper-workbench/records/2026-10-11-e9-quality-first-closed-loop-comparison.md',
    'paper-workbench/records/2026-10-11-e9-batch4-closed-loop-quality-comparison.md']


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pth','.pt'),'Mainline reset reads no arrays, models or weights')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_original_mainline_objective_and_baseline_reset_scope_v1.json';scope=e.read(scope_path)
    e.require(scope['no_next_experiment_issued'] and all(scope[k]==0 for k in ZERO),'Original nonexperimental source/config scope')
    paths=[SOURCE,CONFIG]+SOURCES+RECORDS
    evidence_paths=['bvh_output/official_diffsheg/shared_speaker_replication_v1/metrics.json',
        'bvh_output/official_diffsheg/shared_speaker_replication_v1/verification.json',
        'bvh_output/official_diffsheg/shared_speaker_replication_v1/directional_replication.json',
        'bvh_output/official_diffsheg/e9_solver_closed_loop_quality_first_v2/runtime/terminal_manifest.json',
        'logs/e172_batch4_quality_first_20261011/actual_result_summary_v1.json',
        'bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/terminal_manifest.json',
        'bvh_output/official_diffsheg/e9_batch4_quality_first_v1/runtime/worker_report.json']
    inputs=[e.binding(scope_path)]+scope['input_bindings']+[e.binding(x) for x in paths+evidence_paths]
    for b in inputs:e.check(b)
    config=e.read(CONFIG);fm=(ROOT/SOURCES[0]).read_text('utf8');network=(ROOT/SOURCES[1]).read_text('utf8')
    options=(ROOT/'options/train_options.py').read_text('utf8');trainer=(ROOT/'trainers/ddpm_beat_trainer.py').read_text('utf8')
    e.require(config['flow_matching'] and config['unidiffuser'] and config['fm_expression_condition']=='x0' and not config['resume']
        and config['net_dim_pose']==192 and config['split_pos']==141,'Actual historical joint x0 config, not the old velocity checkpoint')
    e.require('target_v = x1 - x0' in fm and 'xt = (1.0 - t_expand) * x0 + t_expand * x1' in fm
        and "self.nfe_per_step = 4 if self.use_rk4 else 1" in fm,'Actual conditional linear FM and RK4 computational units')
    e.require("getattr(self.opt, 'fm_expression_condition', 'x0') == 'velocity'" in network
        and 'expr_cond = exp_noise_t.detach()' in network
        and 'expr_cond = (expression - t_expand * exp_noise_t).detach()' in network,'Existing two signal choices, same detach behavior')
    e.require("choices=['auto', 'x0', 'velocity']" in options and "saved_condition if saved_condition in ('x0', 'velocity') else 'velocity'" in trainer,
        'Explicit available switch and legacy auto fallback; never silently flip a resumed checkpoint')
    anchors=[]
    for path,symbols in {'models/flow_matching.py':['FlowMatching'],'models/transformer.py':['UniDiffuser'],
        'options/train_options.py':['TrainCompOptions'],'trainers/ddpm_beat_trainer.py':['DDPMTrainer_beat']}.items():
        nodes={n.name:n for n in ast.parse((ROOT/path).read_text('utf8')).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for symbol in symbols:
            n=nodes[symbol];anchors.append(dict(binding=e.binding(path),symbol=symbol,line=n.lineno,end_line=n.end_lineno))
    metrics=e.read(evidence_paths[0]);verified=e.read(evidence_paths[1]);directional=e.read(evidence_paths[2]);two=e.read(evidence_paths[3]);four=e.read(evidence_paths[4]);four_end=e.read(evidence_paths[5]);four_worker=e.read(evidence_paths[6])
    e.require(verified['status']=='PASS' and verified['independent_numeric_elements']==1123724 and verified['models']==3
        and directional['status']=='NOT_ALL_THREE_REPLICATED' and not directional['quality_acceptance'],'Original paired baseline exists, not a missing executable')
    e.require(two['completed'] and two['cleanup_verified'] and two['actual_field_calls']==9900 and two['optimizer_updates']==0
        and four_end['completed'] and four_end['cleanup_verified'] and four_end['actual_field_calls']==9900 and four_worker['state_unchanged'],
        'Two already executed closed-loop25/50 comparisons; do not redesign the same completed task')
    e.require(four['status']=='INDEPENDENTLY_VERIFIED_ACTUAL_E172_DESCRIPTIVE_SUMMARY' and four['actual_batched_calls']==9900,
        'Verified existing4-source efficiency report')
    e.require(verified['metrics_sha256']==e.binding(evidence_paths[0])['sha256'],'Original baseline verification pins the current metrics JSON')
    # No output archives/checkpoints are opened. Historical status facts are tied to their original current JSON hashes.
    (ROOT/NS).mkdir(exist_ok=False)
    original=save('original_research_objective_and_stopped_branch_map_v1.json',dict(status='ORIGINAL_RESEARCH_OBJECTIVE_RESTORED',
        objective='Speech-conditioned joint facial-expression and gesture generation using conditional flow matching; assess joint fidelity, temporal/physical activity, coordination and sampling cost.',
        implemented_candidate='Joint expression/gesture state; expression velocity first, detached clean-expression estimate or legacy detached velocity as the gesture condition.',
        source_anchors=anchors,historical_candidate_record_binding=e.binding(RECORDS[0]),
        current_literature_or_novelty_not_reverified=True,novelty_firstness_or_superiority_not_claimed=True,
        stopped_branch='E521 same-point five-direction correction under strict per-case min(B1,CFM) zero-tolerance conjunction, plus gate over that measured basis.',
        logical_boundary='Failure of that candidate and saved local model does not reject FM as a task method or the clean-expression signal. Conversely code existence or new derivative information does not establish original research gains.',
        original_strict_failed_gates_remain_failed=True,not_relabelled_as_formal_test=True,
        research_evaluation_not_identical_to_every_overlapping_guard_beating_best_of_two=True,
        no_retrospective_threshold_relaxation_or_success_reclassification=True,**ZERO))
    baseline_rows=[]
    labels=list(metrics['pooled'])
    e.require('official' in labels and len(labels)==3,'Original baseline3-method metrics labels')
    for label,panel in metrics['pooled'].items():
        full=panel['full'];baseline_rows.append(dict(method=label,arm_pose_rms_deg=full['arm']['pose_rms_deg'],
            finger_pose_rms_deg=full['finger']['pose_rms_deg'],arm_jerk_over_GT=full['arm']['jerk_deg_s3_ratio'],
            arm_amplitude_over_GT=full['arm']['amplitude_deg_ratio']))
    existing=save('existing_mainline_baseline_and_efficiency_evidence_index_v1.json',dict(status='EXISTING_MAINLINE_COMPARISONS_NOT_REPEATED',
        official_versus_FM=dict(original_metrics_binding=e.binding(evidence_paths[0]),original_verification_binding=e.binding(evidence_paths[1]),
            original_directional_verdict_binding=e.binding(evidence_paths[2]),method_rows=baseline_rows,
            directional_verdict=directional['status'],hypotheses={k:dict(replicated=v['replicated'],wins=v['wins'],total_pairs=v['total_pairs']) for k,v in directional['hypotheses'].items()},
            unit='Two exposed common-speaker development source clips, two nested generation seeds, common180 frames; not algorithm-only matched training or independent final test.',
            preserve_official_outlier_and_FM_regressions=True,not_an_FM_superiority_conclusion=True),
        RK4_25_versus50=dict(original_two_source_terminal_binding=e.binding(evidence_paths[3]),original_four_source_summary_binding=e.binding(evidence_paths[4]),
            original_four_source_terminal_binding=e.binding(evidence_paths[5]),original_four_source_worker_binding=e.binding(evidence_paths[6]),
            two_source_actual_batched_field_calls=two['actual_field_calls'],four_source_actual_batched_field_calls=four_end['actual_field_calls'],
            four_source_sampling_seconds=four['sampling_seconds'],four_source_sampling_saving_percent=four['sampling_saving_percent'],
            unit='Each original batch width remains separate; single ordered50 then25 timing, no end-to-end audio latency or formal noninferiority claim.',
            no_new_model_calls=True,not_missing_for_next_GPU_rerun=True),raw_outputs_or_checkpoint_not_reopened=True,**ZERO))
    ablations=save('claim_to_missing_control_and_scope_matrix_v1.json',dict(status='IMPLEMENTATION_AND_RESEARCH_EVIDENCE_SEPARATED',rows=[
        dict(question='FM versus original diffusion task quality',existing='E147 runnable official baseline; E149 same-input common-frame development comparison.',missing='Matched training/data budget and independently selected evaluation plus full joint quality/sync/perceptual reporting.',next='Do not rerun the same2 examples or relabel them as algorithm ablation.'),
        dict(question='Sampling quality versus compute',existing='E169 batch2 and E172 batch4 closed-loop25/50 sampling/cost reports.',missing='Order/repetition-controlled timing and prospective quality criterion for any formal efficiency claim.',next='Use existing evidence with its limits; no same-point repeated GPU required in this task.'),
        dict(question='Clean-expression condition versus velocity condition',existing='Both forward branches and explicit CLI option exist; historical x0 pilot config available.',missing='Fresh same-initialization matched training pair; same budgets/data/seed and standalone provenance, no runtime swap of a trained checkpoint.',next='Deliver only a frozen one-scientific-field configuration contrast now.'),
        dict(question='Direction structure, no expression condition and detach effect',existing='Current network is one-directional with detach; no off/no-detach option is established by this source review.',missing='Separate controlled architecture/gradient variants and matched training, not answered by x0-versus-velocity.',next='Defer implementation; no new mechanism or innovation acceptance.')],**ZERO))
    drafts=[]
    for signal in ('x0','velocity'):
        variant=copy.deepcopy(config);variant['name']='e578_expression_signal_'+signal+'_DRAFT';variant['fm_expression_condition']=signal
        drafts.append(save('draft_'+signal+'_configuration_v1.json',dict(status='CONFIGURATION_CONTRAST_ONLY_NOT_RUNNABLE_ADMISSION',
            source_config_binding=e.binding(CONFIG),candidate_configuration=variant,
            sole_scientific_axis='fm_expression_condition',administrative_field='name',
            execution_enabled=False,training_authorized=False,original5_epochs_and_cache_are_historical_template_not_admitted_budget_or_data=True,
            no_checkpoint_selected_or_loaded=True,**ZERO)))
    x=e.read(drafts[0]['path'])['candidate_configuration'];v=e.read(drafts[1]['path'])['candidate_configuration']
    differences=[k for k in x if x[k]!=v[k]]
    e.require(sorted(differences)==['fm_expression_condition','name'] and x['fm_expression_condition']=='x0' and v['fm_expression_condition']=='velocity'
        and not x['resume'] and not v['resume'],'Exactly one scientific field differs; fresh-run templates')
    contrast=save('one_factor_expression_signal_contrast_contract_v1.json',dict(status='DELIVERED_ONE_FACTOR_CONFIG_PAIR_NOT_A_READY_TRAINING_JOB',
        draft_bindings=drafts,exact_different_keys=sorted(differences),scientific_different_keys=['fm_expression_condition'],
        unchanged_common_configuration_sha256=__import__('hashlib').sha256(json.dumps({k:value for k,value in x.items() if k not in differences},sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        question='Does a detached clean-expression estimate versus detached expression velocity improve gesture generation under a properly matched training protocol?',
        what_it_does_not_test=['No expression versus expression','Detach versus no detach','Directed versus bidirectional','FM versus diffusion','Novelty or general superiority'],
        required_future_controls=['Exact same initialized full model and optimizer/RNG states, data order and audio features, training seeds and bounded update budget.',
            'Use explicit x0/velocity settings throughout training and evaluation. Never flip a trained x0 checkpoint to velocity or use auto fallback as the control.',
            'Bind admitted cache/statistics/layout and speaker coverage by metadata before any data access; the historical cache name alone is not admission.',
            'Predefine independent train/development/evaluation units and primary quality hypotheses/margins, retaining physical amplitude, face quality, tails, seam and seed reporting.',
            'Define compute/cost/resource stop and same paired metric protocol. Do not inherit min(B1,CFM) gates as a universal task definition or weaken old E521 failure.',
            'A small pilot is a learning/safety check only. Original5-epoch template is not proof that the structure has been fairly trained.',
            'New training requires its own concrete execution protocol; no launch command or automatic update is issued here.'],
        unresolved_before_execution=['Current admitted data/statistics identities and split roles','Matched initialization and sampler-RNG capture','Prospective primary endpoint/margins','Training/update budget and actual memory/time cost'],
        ready_for_training=False,production_model_changes=0,existing_config_changed=False,**ZERO))
    independent=save('independent_source_config_and_original_report_review_v1.json',dict(status='PASS_E578_ORIGINAL_SOURCE_CONFIG_PAIR_AND_PRIOR_REPORT_REFERENCES',
        actual_source_anchors=anchors,actual_config_pair_difference=sorted(differences),common_config_identical_except_declared_axis_and_name=True,
        original_E149_metrics_hash_matches_its_verification=True,prior25_50_GPU_comparisons_complete_and_closed=True,
        new_code_only_reads_sources_JSON_and_emits_drafts=True,no_new_test_or_diagnostic_experiment=True,
        configuration_pair_not_a_runtime_ablation_or_training_admission=True,**ZERO))
    next_scope=save('next_CPU_matched_signal_protocol_preparation_scope_v1.json',dict(status='CPU_ONLY_ONE_MATCHED_SIGNAL_PROTOCOL_PREPARATION_NO_TRAINING',
        input_bindings=[original,existing,ablations,contrast,independent]+drafts,
        scope='Prepare exactly one concrete x0-versus-velocity matched fresh-training pilot protocol using the delivered single-field drafts and original-task evidence. Read source and already available JSON metadata only to bind permitted data/statistics/speaker coverage and split roles, define same initialization/RNG/data-order controls, original-task quality endpoints and bounded resource/cost plan. Identify unresolved readiness honestly. No model/checkpoint/array load, method changes, new diagnostics, GPU/AD/optimizer update, solver, point/direction search, new case outputs, training, manuscript or literature superiority/novelty claim. No automatic launch or return to the stopped five-direction correction route. This is one reviewable original-research preparation deliverable, not another gradient/audit series.',
        maximum_protocols=1,automatic_launch=False,training_admitted=False,**ZERO))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E578_ORIGINAL_MAINLINE_AND_CONFIG_CONTRAST_DELIVERED',input_bindings=inputs,
        objective_binding=original,baseline_index_binding=existing,missing_controls_binding=ablations,contrast_binding=contrast,
        independent_binding=independent,next_scope_binding=next_scope,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        new_scientific_experiment=False,production_source_changed=False,**ZERO))
    publish(original,existing,contrast,independent,next_scope,inputs,differences)


def publish(original,existing,contrast,independent,next_scope,inputs,differences):
    lines=['# E578：恢复原主线，交付一个真实单变量消融配置对','',
        '**主线恢复为语音驱动表情—手势联合Flow Matching的质量、效率及条件信号价值。官方配对基线和25/50步效率对照已有结果，不重跑。当前具体交付是`x0`与`velocity`条件信号的双配置草案，唯一科学差异已核验；没有启动训练。**','',
        '## 原目标与最近支线的关系','',
        '原代码实现联合表情/手势状态，先预测表情速度，随后以停止梯度的干净表情估计或旧速度信号条件化手势分支；FM使用独立数据/噪声配对的线性条件路径。代码存在不证明该设计更优、首次提出或已实现最优输运配对。历史创新记录仅作项目意图来源，本轮没有重新查新。',
        'E521及五方向检查问的是：某个固定参数修正能否在两个开发片段同时不劣于B1/CFM逐项最小值，并满足全部物理保护。这个强干预要求不是原研究任务的全部定义。它失败及其局部不可行证据均保持，不再重试；也不能据此宣布FM或干净表情条件无效。新研究若另设评价，须事先固定，不能把旧失败重标成通过。','',
        '## 已有主线证据，避免重复做','',
        '| 问题 | 已有内容 | 当前边界 |','|---|---|---|',
        '| 官方DiffSHEG与FM | 官方权重/原生FOPPAS已运行；E149两共同身份片、双种子、180帧配对，原JSON核验PASS | 原版部分姿态/表情更好，三个描述性方向仅两个复现；训练预算不匹配、开发片已见，不是算法总体排名 |',
        '| FM采样效率 | E169 batch2、E172 batch4均完成完整自身历史RK4 50/25实测 | E172同步采样216.612→109.110秒，节省49.63%；指动态有回归，不是正式非劣或端到端音频延迟 |',
        '| 条件信号独立价值 | 当前源码和CLI已有`x0`、`velocity`两分支，二者均detach | 尚不能用现有异起点/异训练的模型填单变量消融 |','',
        '以上数字来自当前读取并绑定哈希的原JSON及报告，不是本轮重新推理或重算原始输出。不同批宽的速度不混合，官方故障和FM回归均保留。','',
        '## 本轮已经交付的具体内容','',
        '两个独立草案均复制同一份历史v5-A配置，只改`name`和`fm_expression_condition`，其余每个字段完全相同；科学变量只有一个。配置保持新训练`resume=false`，显式信号避免`auto`对旧权重回落为velocity。未改原配置、检查点、模型或训练器。','',
        '- [x0配置草案](draft_x0_configuration_v1.json)','- [velocity配置草案](draft_velocity_configuration_v1.json)','- [逐字段对照契约](one_factor_expression_signal_contrast_contract_v1.json)','',
        '这是训练方案的可审阅输入，**不是已经就绪的训练作业**。历史5轮、缓存名、batch等仅继承模板，不代表当前数据准入、合理预算或充分训练。本轮没有选择/加载初始化权重，没有训练许可或启动命令。',
        '未来两组必须从同一完整初始化与优化器/RNG状态开始，匹配数据、顺序、训练步数及评价；不能把同一个训练好的x0权重临时切成velocity来冒充训练消融。这个对照只回答干净估计与速度信号差异，不回答无表情条件、detach、双向结构或FM对扩散。','',
        '## 接下来只有一个原任务交付','',
        '仅CPU准备这一个匹配训练pilot协议：绑定已允许数据及统计元信息、说话人/划分角色、初始化与随机流控制、事前质量问题、预算和资源退出规则。上述项未闭合前不启动GPU或训练；不回到停止的五方向修正，不再开无期限诊断链。下一份协议必须让人能直接审阅要训练什么、比较什么、花多少和何时停止。','',
        '**本轮0数组/模型读取、0GPU/AD/新实验/更新，未写论文正文。原质量173/75与全部负结果保持。**','',
        '[主目标边界](original_research_objective_and_stopped_branch_map_v1.json) · [已有基线索引](existing_mainline_baseline_and_efficiency_evidence_index_v1.json) · [缺失消融矩阵](claim_to_missing_control_and_scope_matrix_v1.json) · [配置与源码复核](independent_source_config_and_original_report_review_v1.json) · [下一CPU协议准备范围](next_CPU_matched_signal_protocol_preparation_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    brief='原主线已恢复；官方配对与25/50效率结果复用，交付x0/velocity唯一科学变量的双配置草案'
    notice='> **2026-10-20 E578原主线与消融配置交付完成**：'+brief+'。尚非训练就绪，下一仅CPU一次匹配pilot协议准备；不重跑既有基线、不续五方向诊断、不训练或写正文。见[具体交付]({link})。'
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E578原主线与消融配置交付完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require(b'| E-578 |' not in raw and raw.count(b'| E-577 |')==1,'Fresh evidence row')
    row='| E-578 | 原主线恢复与单变量配置对 | 实际源码/历史配置/官方与效率原JSON | x0/velocity配置仅一科学变量差异，既有基线不重复 | [具体交付](../'+NS+'/result_summary_zh.md) | 未运行训练/消融，不证明创新或优越性 | 下一仅CPU一次匹配pilot协议准备，禁止自动启动 |'
    path.write_bytes(raw.replace(b'| E-577 |',(row+nl).encode('utf8')+b'| E-577 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    checked=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE])
    e.require('broken links     : 0' in update['stdout'],'Zero broken workbench links')
    for b in inputs:e.check(b)
    paths=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE]
    save('post_delivery_check_v1.json',dict(status='PASS_E578_ORIGINAL_TASK_AND_SINGLE_FACTOR_DRAFTS_DELIVERED',bindings=[e.binding(path) for path in paths],
        independent_binding=independent,next_scope_binding=next_scope,scientific_config_difference=['fm_expression_condition'],
        full_config_difference=sorted(differences),new_experiment_started=False,training_admitted=False,
        production_source_config_manuscript_or_default_changed=False,workbench_update=update,workbench_check=checked,diff_check=diff,**ZERO))
    print(json.dumps(dict(status='PASS_E578_DELIVERY',draft_configs=2,scientific_different_fields=1,new_GPU_calls=0,new_experiments=0,training_ready=False,broken_links=0)))


if __name__=='__main__':main()
