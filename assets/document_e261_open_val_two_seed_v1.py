# -*- coding: utf-8 -*-
"""Archive the completed seed replication and qualify the pooled result."""
from pathlib import Path
import ast,base64,hashlib,importlib.util,json,re,subprocess,sys
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e261_runner',ROOT/'assets/probe_e261_open_val_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
NS=r.NS;OUT=r.OUT;RECORD='paper-workbench/records/2026-10-13-open-validation-two-seed-replication.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    a=r.load('actual_outcome_v1.json');p=r.load('protocol_v1.json');s=r.load('two_seed_summary_v1.json');q=r.load('quality_metrics_v1.json')
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and s['complete_expression_bitwise_preserved_both_seeds']
    pairs=s['timing_pairs'];pooled=s['pooled_timing_descriptive'];metrics={x['metric']:x for x in s['metrics']};ref,can=a['results']
    brief=f"新val第二种子复现：本轮采样减{pairs[1]['sampling_cost_reduction_percent']:.2f}%/parent case减{pairs[1]['parent_case_cost_reduction_percent']:.2f}%；两种子合计采样减{pooled['sampling']['cost_reduction_percent']:.2f}%、全部表情逐位保持；合并手臂RMS+{metrics['Arm RMS']['change_percent']:.3f}%、手指jerk+{metrics['Finger jerk / GT']['change_percent']:.3f}%。四片两种子固定顺序，默认50/训练NO_GO。"
    timing=''.join(f"| {x['seed']} | {x['reference_sampling_seconds']:.7f} | {x['candidate_sampling_seconds']:.7f} | {x['sampling_cost_reduction_percent']:.4f}% | {x['reference_parent_case_seconds']:.7f} | {x['candidate_parent_case_seconds']:.7f} | {x['parent_case_cost_reduction_percent']:.4f}% |\n" for x in pairs)
    metric_table=''.join(f"| {x['metric']} | {x['reference']:.9f} | {x['candidate']:.9f} | {x['change_percent']:+.4f}% |\n" for x in s['metrics'])
    perclip=''.join(f"| {x['clip']} | {x['scope']} | {x['arm_RMS_change_percent']:+.3f}% | {x['finger_RMS_change_percent']:+.3f}% | {x['reference_mouth_RMSE']:.8f}（两方法相同） |\n" for x in s['all12_pooled_clip_scope_rows'])
    seeds=[]
    for directory,seed in [('logs/e260_open_val_sampling_20261013',144123),(NS,244123)]:
        quality=json.loads((ROOT/directory/'quality_metrics_v1.json').read_bytes());stats={x['variant']:x['statistics'] for x in quality['aggregate_rows'] if x['scope']=='complete180'};x,y=stats['reference'],stats['candidate']
        change=lambda group,key:100*(y['pose'][group][key]/x['pose'][group][key]-1)
        seeds.append(f"| {seed} | {change('arm','pose_rms_deg'):+.3f}% | {change('finger','pose_rms_deg'):+.3f}% | {change('finger','jerk_over_gt'):+.3f}% | {x['pose']['arm']['amplitude_over_gt']:.5f}→{y['pose']['arm']['amplitude_over_gt']:.5f} | {change('finger','seam_step_max_deg'):+.3f}% |\n")
    body=f'''# 开放验证片段第二种子复现与两种子联合描述

日期：2026-10-13；E-261；D-214；R-2026-10-13-103。

{brief}

## 论文证据的当前结论

固定[E260](2026-10-13-open-validation-branch-cost-quality.md)新val四片、E9 checkpoint、原型和物理指标，在seed244123再次原50→候选，两个新的本地GPU进程均完成16窗自身历史、720提交帧。整个worker函数AST与E260完全一致，只变全局命名空间/协议seed与新原件路径，未调模型/候选、换片、阈值、求解器或资源预算。

两种子都显示采样和parent case收益、完整表情逐位保持，这强化了论文“利用有向模态依赖保留表情计算、降低姿态采样成本”的有限实证。**手臂RMS变化方向不稳健**：第一种子−0.087%，第二种子+0.228%，联合+0.067%。不能把第一种子的微小改善写成稳定动作质量收益、无损加速或正式非劣。

四片来自训练片段之外的val，但仍是相同四个已见说话人，历史val暴露与E9选模未穷举。只作开放开发描述，非独立测试/未见说话人/感知质量或正式泛化证明。两次都reference→candidate，种子复现不与顺序变更混在一起，但也没有独立排除顺序偏差。

## 两次同顺序真实成本

| 种子 | 原50采样秒 | 候选采样秒 | 采样减少 | 原50 parent case秒 | 候选parent case秒 | parent减少 |
|---:|---:|---:|---:|---:|---:|---:|
{timing}

两次采样区间相加194.6373237→151.0030046秒，描述性合计减少{pooled['sampling']['cost_reduction_percent']:.6f}%、比值{pooled['sampling']['reference_over_candidate']:.9f}；parent case相加226.2920797→182.3187600秒，减少{pooled['parent_case']['cost_reduction_percent']:.6f}%、比值{pooled['parent_case']['reference_over_candidate']:.9f}。这是两次配对的总成本比，不是总体期望加速、平均每个独立样本的百分比或置信区间。

同步采样计入噪声、缓存构建/统计/释放和原模块观察开销；parent case为原整数QPC，从Popen之前到退出信号、checked物理关闭、结果读取/校验之后，不含基线交接发布、下一个case或最终共享Job关闭。两次计时口径相同；GPU时刻/运行状态可能变化，不将两次百分比差归因于随机种子的因果效应。

本轮原50完整输出与提交原件在process signal和原Popen8阶段checked关闭之后发布新handoff，candidate请求绑定同owner PID/native出生时间、bank/协议及新50原件SHA/id5。候选只用该原件作比对，不用其历史作条件。首窗zero context/mask，后窗各自上一窗[10,30)20帧历史，无GT前缀、blend/平滑/限速；模型权重、buffer、grad与原调用数全检查。新基线没有旧val replay身份，original_full_chain_bitwise_replayed=false保持。

## 两种子完整180帧联合质量

原两个score函数中的samples/summarize AST直接复用，对四片×两种子重新聚合全部物理误差、jerk、幅度和接缝。原48单例存于两份冻结quality文件并逐行引用，联合文件另外保留6个合并行和12个片段×范围行；没有重复巨量原统计或放宽8MiB预算。两种子的30行独立形式作者复算各自通过；合并arm/finger RMS、jerk RMS、幅度RMS与单种子RMS平方的math.fsum算术一致，嘴/颌RMSE也复核。

| 指标 | 原50 | 表情50/姿态25 | 相对变化 |
|---|---:|---:|---:|
{metric_table}

两种子每个窗口及完整提交的表情分别逐位相同，全部face分组统计一致。手指RMS合并略降，但jerk代理约+1.243%、手臂接缝最大角+2.184%，都保留。接缝max为所有相关序列中最大值，不能取两个种子最大值的均值代替。

| 种子 | 手臂RMS变化 | 手指RMS变化 | 手指jerk变化 | 手臂幅度/GT（原→候选） | 手指最大接缝变化 |
|---:|---:|---:|---:|---|---:|
{''.join(seeds)}

第一种子原手臂幅度/GT约0.586，第二种子约0.896；联合原0.757→候选0.762。上一轮约59%只描述第一种子，不能继续写成所有种子均为59%。明显的种子幅度变化是剩余质量诊断的问题，不是候选已修复幅度的证明。第二种子手指接缝+0.668%，尽管联合最大值主要来自第一种子而下降0.870%；不隐藏这种不同尺度的例外。

原50联合手臂RMS38.015°、手指21.494°、手臂jerk/GT1.624、手指1.486，动作质量仍有明显问题。jerk为局部旋转增量有限差分代理，非协变导数；低动作量或微小相对RMS差不能当自然度已通过。

## 所有片段及冷启动/延续范围保留

| 片段 | 范围 | 联合手臂RMS变化 | 联合手指RMS变化 | 联合嘴/颌RMSE |
|---|---|---:|---:|---|
{perclip}

Solomon完整手臂+0.467%、延续区+0.610%较明显；Scott冷区手臂+0.153%/手指+0.133%，Wayne完整手指+0.008%也保留。这里是两种子合并值，原单种子的较大正负变动仍完整在48单例中，不拿合并替代原例外。

![两次真实配对成本、联合物理误差和全部片段](../../{NS}/two_seed_cost_quality_v1.png)

作者已查看图的排版；不是人类感知质量评分。四片×两种子，每方法8个序列、1440帧槽，唯一GT720帧跨种子和方法复用。窗口、帧及随机种子的复用不变成额外独立片段，没有CI或formal_margin，formal noninferiority=false。

## 资源关闭与下一项

本轮parent PID {a['parent_pid']}，原50/candidate {ref['pid']}/{can['pid']}，whole paired wall {a['outer_elapsed_seconds']:.3f}秒，树RSS峰值{a['peak_tree_rss_bytes']}字节；原4GiB RSS、2GiB CUDA、600秒owner、240秒worker、270秒watchdog、2秒cleanup与8MiB raw+1MiB reserve不变。CUDA allocated峰值原50/候选{ref['whole_worker_cuda_peaks']['allocated']}/{can['whole_worker_cuda_peaks']['allocated']}字节，候选缓存引用storage峰值{can['cache_referenced_storage_peak_bytes']}字节，含已有条件，不是纯新增显存。

本轮实际子模块17632次；两次开放val配对合计35264，不把各3200次joint外层观察重复加总。Popen原8阶段checked物理关闭与共享Job empty/checked close通过，完整encoder SHA/grad保持、更新0；1957份旧原件SHA/id5不变。

下一项转为CPU逐帧/提交块/关节的残余质量诊断，以及全部四片×两种子的原骨架GT/原50/分支候选与原音频预览。固定全部样本、不根据分数只选好例；显示真实动作差异，并解释幅度/jerk/接缝仍存在的问题。按[E252预览契约](2026-10-13-solomon-drift-preview.md)共同固定未建模根/腿关节，不冒充完整走位真实性，表情仅展示原系数，不冒称面网格/口型感知通过。诊断只能解释现象，不能把相关性直接写成根因，不能用val调新参数或新通过门限。

当前下一项只有设计，未渲染视频、未复跑GPU、训练未启动。作者自检，independent_review=false；默认RK4/50、完整梯度科学完成0/2、训练NO_GO，正式论文正文未改。

原件：[第二种子协议](../../{NS}/protocol_v1.json)、[真实GPU结果](../../{NS}/actual_outcome_v1.json)、[第二种子全质量](../../{NS}/quality_metrics_v1.json)、[作者时钟/公式复核](../../{NS}/actual_self_review_v1.json)、[两种子联合统计](../../{NS}/two_seed_summary_v1.json)、[下一项CPU诊断/预览设计](../../{NS}/next_cpu_quality_preview_design_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E261新val两种子复现**：'+brief+'见[R103](records/2026-10-13-open-validation-two-seed-replication.md)。\n\n- [x] P1 第二种子同顺序完整链、原50新原件交接与30行复算、两种子原公式合并和图；保留手臂符号翻转/接缝/幅度变化，下一项CPU残余质量诊断，未调参数。')
    table('paper-workbench/experiments.md','| E-261 | 新val第二种子同顺序复现 | seed244123原50→候选；完整worker AST与E260相同、同四片/指标 | 本轮采样减24.49%，parent减21.10%；两种子总采样减22.42%，全表情保持；手臂联合+0.067%、手指jerk+1.243%、手臂接缝max+2.184% | [R103](records/2026-10-13-open-validation-two-seed-replication.md)、[summary](../'+NS+'/two_seed_summary_v1.json) | 四片两种子同顺序开发描述，非独立测试/正式非劣；手臂改善不稳健 | 完成复现；转CPU残余质量诊断与全部样本骨架预览，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-103 | 2026-10-13 | [新val两种子复现与质量边界](2026-10-13-open-validation-two-seed-replication.md) | E-261；D-214 | 复现成本/全表情保持，保留误差符号翻转与种子幅度差，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-214：成本/表情结果可保留，转残余动作质量诊断\n\n'+brief+' 手臂RMS方向随种子翻转，不把原单种子略降当稳定改善；手臂幅度第一种子约59%、第二约90%、合并约76%，接缝/jerk代价保留。下一项CPU全样本时间/关节诊断与原骨架音频预览，不追加模型调参、val阈值或训练。见[R103](records/2026-10-13-open-validation-two-seed-replication.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E261新val两种子复现**：'+brief+'见[当前记录]('+RECORD+')。')
    plan=dict(status='PROPOSED_CPU_OPEN_VAL_RESIDUAL_QUALITY_DIAGNOSIS_AND_PREVIEW',summary_binding=bind(NS+'/two_seed_summary_v1.json'),frozen_bank_binding=next(x['binding'] for x in p['materials'] if x['role']=='bank'),clips=p['clips'],seeds=[144123,244123],pairs=[dict(namespace=directory,seed=seed,committed_bindings=[row['committed_binding'] for row in json.loads((ROOT/directory/'actual_outcome_v1.json').read_bytes())['results']]) for directory,seed in [('logs/e260_open_val_sampling_20261013',144123),(NS,244123)]],all_samples_required=True,posthoc_analysis=True,checks=['time/frame/commit-block and arm/finger joint residuals against originalGT; retain signed errors','per-seed posture versus movement amplitude and jerk proxies without causal claims','raw BVH hierarchy/channel source and common fixed root/legs for all3 displays','original WAV from100/15 seconds, exactly180 frames at15FPS','all4 clips and2seeds, source/reference/candidate; no good-case-only selection'],existing_render_source_snapshot=r.snapshot('assets/render_e252_solomon_preview_v2.py'),planned_caps=dict(analysis_seconds=30,render_seconds=180,observed_rss_bytes=2<<30,encoded_export_bytes=32<<20,OS_hard_limit_claim=False),runtime_implementation_ready=False,preview_generated=False,GPU_execution_ready=False,authority_issued=False,model_calls=0,cuda_calls=0,optimizer_updates=0,GT_prefix=False,no_new_parameter_or_threshold_selection=True,formal_margin='NOT_SET',training_admission='NO_GO')
    r.save('next_cpu_quality_preview_design_v1.json',plan);print(json.dumps(dict(status='DOCUMENTED_E261_TWO_SEED_VAL_REPLICATION',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e261_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args;result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
def finalize():
    r.framework_free();p=r.load('protocol_v1.json');r.check_sources(p);a=r.load('actual_outcome_v1.json');q=r.load('quality_metrics_v1.json');review=r.load('actual_self_review_v1.json');s=r.load('two_seed_summary_v1.json');preserved=r.load('preservation_v1.json')
    assert len(preserved['protected'])==1957 and a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and not a['errors'] and a['actual_counts']==dict(joint=3200,audio=6416,expression=6416,gesture=4800)
    for row in preserved['protected']+p['sources']+s['input_snapshots']+[s['source_snapshot'],review['source_snapshot']]:r.verify(row)
    assert p['seed']==244123 and p['second_seed_same_order'] and p['worker_AST_identical'] and [x['variant'] for x in a['results']]==['reference','candidate']
    worker=lambda path:ast.dump(next(x for x in ast.parse((ROOT/path).read_bytes()).body if isinstance(x,ast.FunctionDef) and x.name=='worker'),include_attributes=False)
    assert worker('assets/probe_e260_open_val_sampling_v1.py')==worker('assets/probe_e261_open_val_second_seed_v1.py')
    assert review['status']=='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT' and not review['blocking_findings'] and len(review['alternative_formula_rows'])==30 and not review['independent_review']
    assert q['complete_expression_bitwise_equal'] and len(q['case_rows'])==24 and len(q['aggregate_rows'])==6 and q['support']['seeds']==1
    assert s['status']=='COMPLETE_TWO_SEED_SAME_ORDER_OPEN_VAL_SYNTHESIS' and s['complete_expression_bitwise_preserved_both_seeds'] and s['full_face_statistics_identical'] and s['same_order_both_seeds'] and not s['order_bias_elimination_claim'] and s['retained_case_row_count']==48 and len(s['aggregate_rows'])==6 and len(s['all12_pooled_clip_scope_rows'])==12
    assert s['figure_binding']==bind(NS+'/two_seed_cost_quality_v1.png') and s['support']['unique_GT_frames']==720 and s['support']['physical_generated_frames_per_variant']==1440
    for row in s['case_row_references']:assert row['row_indices']==list(range(24)) and bind(row['quality_binding']['path'])==row['quality_binding']
    handoff_snapshot,handoff=r.checked_handoff(p);assert review['reference_handoff_binding']==handoff_snapshot['binding'] and r.load('request_candidate.json')['reference_handoff_binding']==handoff_snapshot['binding']
    assert a['outer_elapsed_seconds']<600 and a['peak_tree_rss_bytes']<4<<30
    for row in a['results']:
        assert row['completed_windows']==16 and row['actual_counts']==p['cases'][row['variant']]['expected_counts'] and row['model_hash_before']==row['model_hash_after']==p['encoder_sha256'] and row['optimizer_updates']==0 and not row['parameter_gradients_present'] and not row['original_full_chain_bitwise_replayed']
        assert row['parent_popen_close']['physical_handle_closed'] and row['parent_popen_close']['primary_failure'] is None and len(row['parent_popen_close']['calls'])==8 and row['parent_case_scope']==p['parent_case_scope']
        st,en=row['parent_case_start_sample'],row['parent_case_end_sample'];assert st['tick']<row['chain_start_sample']['tick']<row['chain_end_sample']['tick']<en['tick']<a['owner_descriptor']['owner_deadline_tick'] and row['parent_case_ticks']==en['tick']-st['tick'] and row['parent_case_seconds']==row['parent_case_ticks']/a['owner_descriptor']['frequency_hz']
        assert row['sampling_ticks']==sum(x['sampling_ticks'] for x in row['window_intervals']) and row['whole_worker_cuda_peaks']['allocated']<2<<30
        for key in ('output_binding','committed_binding'):assert bind(row[key]['path'])==row[key]
    ref,can=a['results'];assert ref['fresh_original50_reference_created'] and not can['fresh_original50_reference_created'] and can['expression_all_windows_bitwise_preserved'] and handoff['reference_parent_case_end_sample']==ref['parent_case_end_sample'] and ref['parent_case_end_sample']['tick']<can['parent_case_start_sample']['tick']
    cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and not cleanup['failure_facts']
    pids=[a['parent_pid']]+[x['pid'] for x in a['results']];assert all(isinstance(x,int) and x>0 for x in pids)
    command='$taskIds=@('+','.join(str(x) for x in pids)+'); $found=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in $taskIds} | Select-Object ProcessId,Name); ConvertTo-Json -InputObject $found -Compress'
    live=subprocess.run(['powershell','-NoProfile','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);assert live.returncode==0 and json.loads(live.stdout)==[]
    exit_binding=r.save('process_exit_observation_v1.json',dict(pids=pids,matching_live_processes=[],returncode=live.returncode,stdout_base64=base64.b64encode(live.stdout).decode('ascii'),stderr_base64=base64.b64encode(live.stderr).decode('ascii'),supplements_original_physical_Popen_and_checked_Job_close=True))
    design=r.load('next_cpu_quality_preview_design_v1.json');assert design['seeds']==[144123,244123] and design['clips']==p['clips'] and design['all_samples_required'] and design['posthoc_analysis'] and not design['preview_generated'] and not design['runtime_implementation_ready'] and not design['authority_issued'] and design['model_calls']==design['cuda_calls']==design['optimizer_updates']==0
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e261_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [x['exit_code'] for x in cli]==[0,0,1] and '27 open / 232 done' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text'] and cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for row in cli:
        assert row['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(row[kind+'_base64'],validate=True);assert len(raw)==row[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==row[kind+'_sha256'] and raw.decode('utf8','replace')==row[kind+'_text']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');text=re.sub(r'(?m)^1\. .*$', '1. CPU分析四片×两种子的残余误差/幅度/jerk和提交块，制作原骨架GT/原50/分支及原音频预览；保留全部样本，不用val调新参数或门限。',text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E261新val两种子复现**：第二种子采样减24.49%，两种子总采样减22.42%，全部表情保持；手臂RMS联合+0.067%、手指jerk+1.243%，手臂幅度跨种子变化大，合并约GT76%。成本复现，动作改善未稳健；默认50/训练NO_GO。见[R103](records/2026-10-13-open-validation-two-seed-replication.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/232完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；CLI原件保留。1957份旧原件SHA/id5保持，CIM补充核对本轮原parent与两worker均已退出；八份最终文档绑定，作者自检非独立评审。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS];wb=r.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=r.save('documentation_self_review_v1.json',dict(status='PASS_TWO_SEED_OPEN_VAL_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,workbench_binding=wb,process_exit_binding=exit_binding,actual_review_binding=bind(NS+'/actual_self_review_v1.json'),same_order_seed_replication_not_order_control_disclosed=True,arm_error_sign_flip_disclosed=True,per_seed_amplitude_and_seam_exceptions_retained=True,all48_case_rows_retained=True,no_independent_test_or_formal_noninferiority_claim=True,figure_author_visually_reviewed=True,formal_margin='NOT_SET',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','run_consumed_v1.json','reference_handoff_v1.json','actual_outcome_v1.json','quality_metrics_v1.json','actual_self_review_v1.json','two_seed_summary_v1.json','two_seed_cost_quality_v1.png','next_cpu_quality_preview_design_v1.json','process_exit_observation_v1.json','workbench_check_v1.json','documentation_self_review_v1.json'}
    for variant in ('reference','candidate'):names|={f'request_{variant}.json',f'worker_{variant}_result.json',f'worker_{variant}_stdout.txt',f'worker_{variant}_stderr.txt',f'generated_{variant}.npy',f'committed_{variant}.npy',f'windows_{variant}.jsonl'}
    assert len(names)==27 and {x.name for x in OUT.iterdir()}==names
    extra=['assets/summarize_e261_open_val_two_seed_v1.py','assets/document_e261_open_val_two_seed_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),path,'exec',dont_inherit=True)
    final=r.save('final_receipt_v1.json',dict(status='COMPLETE_TWO_SEED_OPEN_VAL_BRANCH_ARCHIVE',artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot(path) for path in extra],previous=p['previous'],protected_files=1957,protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,documentation_review_binding=docreview,independent_review=False,actual_counts=a['actual_counts'],real_head_calls_this_pair=17632,real_head_calls_two_val_pairs=35264,optimizer_updates=0,training_authorized=False,complete_own_history_expression_bitwise_preserved_both_seeds=True,same_order_both_seeds=True,order_bias_elimination_claim=False,two_seed_summary_binding=bind(NS+'/two_seed_summary_v1.json'),pooled_descriptive_timing=s['pooled_timing_descriptive'],quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',default_solver='RK4/50',next_CPU_preview_design_only=True))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_TWO_SEED_OPEN_VAL_BRANCH_ARCHIVE',binding=final,members=len(names)+1,protected_files=1957,raw_export_bytes=r.export_bytes())))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    elif sys.argv[1:]==['--finalize']:finalize()
    else:raise ValueError('Explicit document, workbench or finalize mode required')
