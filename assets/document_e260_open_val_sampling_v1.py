# -*- coding: utf-8 -*-
"""Document and close the completed fresh open-development val comparison."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,subprocess,sys
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e260_runner',ROOT/'assets/probe_e260_open_val_sampling_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
NS=r.NS;OUT=r.OUT;RECORD='paper-workbench/records/2026-10-13-open-validation-branch-cost-quality.md'
DOCS=(RECORD,'paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/decisions.md','paper-workbench/records/README.md','paper-workbench/DASHBOARD.md','PROGRESS.md','PAPER_WORKBENCH.md')
def bind(path):return r.snapshot(path)['binding']
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    a=r.load('actual_outcome_v1.json');p=r.load('protocol_v1.json');s=r.load('comparison_summary_v1.json');review=r.load('actual_self_review_v1.json');layout=r.load('figure_layout_v2.json')
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and s['complete_expression_bitwise_equal'] and review['fresh_original50_reference_created']
    ref,can=a['results'];assert ref['variant']=='reference' and can['variant']=='candidate'
    brief=f"新val真实对照完成：采样94.73→75.56秒（减少{s['sampling_cost_reduction_percent']:.2f}%），parent case110.67→91.10秒（减少{s['parent_case_cost_reduction_percent']:.2f}%）；全部表情逐位保持，手臂/手指RMS约−0.087%/−0.223%，手指jerk代理+1.297%。四片一种子开发证据，默认50/训练NO_GO。"
    timing=''.join(f"| {x['variant']} | {x['sampling_seconds']:.7f} | {x['chain_wall_seconds']:.7f} | {x['parent_case_seconds']:.7f} |\n" for x in a['results'])
    metrics=''.join(f"| {x['metric']} | {x['reference']:.9f} | {x['candidate']:.9f} | {x['change_percent']:+.4f}% |\n" for x in s['metrics'])
    clips=''.join(f"| {x['clip']} | {x['reference_arm_RMS_deg']:.6f} | {x['candidate_arm_RMS_deg']:.6f} | {x['arm_change_percent']:+.3f}% | {x['finger_change_percent']:+.3f}% | {x['reference_mouth_RMSE']:.8f}（两方法相同） |\n" for x in s['all12_clip_scope_rows'] if x['scope']=='complete180')
    body=f'''# 开放验证片段的分支采样真实成本与完整自身历史质量

日期：2026-10-13；E-260；D-213；R-2026-10-13-102。

{brief}

## 这次推进了什么论文证据

此前[E256/E257](2026-10-13-branch-second-seed-replication.md)只在四条已见train片段显示表情50/姿态25的成本收益。本轮第一次在[E258选片](2026-10-13-open-validation-input-alignment.md)与[E259 CPU bank](2026-10-13-open-validation-condition-bank.md)冻结的四条不同val片段实际生成与评分，支持“利用模态有向依赖，在保留表情细节时降低姿态采样成本”的实验方向。四个说话人仍在train出现，历史val选模/暴露未穷举，本轮是开放开发评价，不是独立测试、新颖性或正式泛化结论。

没有改候选算法、模型权重、默认求解器、数据选择、随机种、容差或质量公式。代码核对确认：真实context/mask、人物/Mel/HuBERT、随机流、噪声、两算法采样和同步计时部分的AST与E257相同；新代码只增加新val基线的原件交接和相应验证，不再使用E251旧train输出来声称val replay。

## 新原50基线与候选的实际执行

seed144123、固定原50→候选，两算法分别用新的直接GPU进程，四片batch4×16窗，每片180提交帧。首窗zero history/mask；后窗只用自己的前窗[10,30)20帧历史，不用另一方法历史或GT；首窗提交[0,30)，后窗提交[20,30)，无blend、限速或平滑。

原50成功保存整窗与提交数组，真实参数/梯度/调用数及数组字节SHA校验完成，原Popen退出信号和8阶段checked物理关闭通过后，才发布[新基线交接原件](../../{NS}/reference_handoff_v1.json)。候选实际请求绑定该新文件及同一parent PID/native出生时间，验证原输出/提交/result文件SHA/id5与协议/bank身份后加载基线作比较。基线只供输出比对，没有被送入候选生成上下文。

新val原50没有以前生成的完整链可供重放，所以两算法original_full_chain_bitwise_replayed=false；仅原50的fresh_original50_reference_created=true。候选全部16窗的表情输出与新原50逐位相等；完整180帧表情也相等，30行作者另一四元数/math.fsum公式复算通过。没有把“新建基线”写成“已重放旧实验”。

## 当前同一次配对的成本

| 方法 | 同步采样秒数 | chain wall秒数 | parent case秒数 |
|---|---:|---:|---:|
{timing}

采样区间减少{s['sampling_cost_reduction_percent']:.6f}%、原50/候选比值{s['sampling_reference_over_candidate']:.9f}；parent case减少{s['parent_case_cost_reduction_percent']:.6f}%、比值{s['parent_case_reference_over_candidate']:.9f}。采样计入随机噪声、缓存构建/统计/释放和实际模块观察开销，不只计算gesture的100次调用。

parent case原整数QPC从Popen之前到退出信号、checked物理关闭、结果读取及校验之后，包含启动、加载、保存和回收；不含基线交接文件发布、下一case或最后共享Job关闭。口径这次在协议/结果中直接写准确，没有对原端点事后缩短。整个配对包含最终共享Job关闭和旧原件核查耗时{a['outer_elapsed_seconds']:.3f}秒。

收益在这次新val输入中仍出现，但不要把20.23%与之前train约24.36%/24.68%的差值解释为数据域的因果影响；实验时刻与GPU运行状态不同。只有一次、固定执行顺序、未做顺序独立控制，没有总体期望加速或计时置信区间。

## 完整180帧物理质量及全部片段

原物理SO(3)/原系数公式、完整180帧、冷启动30帧与延续150帧均保留；全24单例和6合并行存于[质量原件](../../{NS}/quality_metrics_v1.json)，汇总保存完整12个片段×范围描述，不删退化例。

| 指标 | 原50 | 表情50/姿态25 | 相对变化 |
|---|---:|---:|---:|
{metrics}

全部表情输出字节一致，因此嘴/颌、上脸、眉、jawOpen等分组的误差、幅度和越界数全部相同。手臂与手指合并RMS略降，不等于每片/每范围都改善；手指jerk代理+1.297%，手臂jerk代理+0.063%，手臂提交接缝最大角+0.044%，保留这些代价。

| 完整片段 | 原50手臂RMS° | 候选手臂RMS° | 手臂变化 | 手指RMS变化 | 嘴/颌RMSE |
|---|---:|---:|---:|---:|---|
{clips}

Lawrence完整手臂误差+0.061%，Scott完整手指+0.002%。Scott冷30帧手臂+0.390%、手指+0.330%，Solomon冷30帧手指+0.023%、Lawrence冷30帧手指+0.041%也完整保留，不能用合并略降掩盖冷启动或单例回退。

两方法手臂幅度/GT仅0.58648→0.58522，即约59%；原50手臂RMS仍38.49°、手指19.36°，jerk代理/GT约1.62/1.51。**总体动作保真、幅度和抖动仍有明显问题**；这轮支持成本/表情保持，不证明自然度达标，也不证明采样方案根治模型的动作问题。jerk是局部旋转增量的有限差分代理，不是协变导数；较低运动量不能冒充自然平滑。

![开放开发val的同次成本、完整质量与全部片段](../../{NS}/cost_quality_v2.png)

图v2只修正零高度标签的留白与小差值小数位，作者已查看排版；[原图v1](../../{NS}/cost_quality_v1.png)及首次汇总原件保留，数值未改变，未重跑GPU或评分。

## 资源、证据边界与下一项

本地RTX4070 SUPER，UUID {p['gpu_uuid']}；parent {a['parent_pid']}，原50/candidate PID {ref['pid']}/{can['pid']}。600秒parent/240秒worker/270秒watchdog、2秒cleanup、4GiB树RSS/2GiB CUDA/8MiB raw+1MiB reserve保持。观测树RSS峰值{a['peak_tree_rss_bytes']}字节，CUDA allocated原50/候选{ref['whole_worker_cuda_peaks']['allocated']}/{can['whole_worker_cuda_peaks']['allocated']}字节。候选引用的唯一tensor storage峰值{can['cache_referenced_storage_peak_bytes']}字节，包括已有条件，不是纯新增显存。

实际音频/表情/姿态为原50各3200、候选3216/3216/1600，合计17632子模块调用；joint3200为外层观察，不再重复加总。完整encoder参数/buffer SHA前后不变、grad=None、优化器更新0。两个Popen原物理关闭以及共享Job empty/checked close全部通过，旧1919份原件SHA/id5不变。

四片×一种子×每方法720帧槽，唯一GT720帧跨方法复用；windows/frames不是独立样本，未核片段间录音会话独立性，formal_margin=NOT_SET，正式非劣=false。作者自检、independent_review=false；默认RK4/50、梯度科学完成0/2、训练NO_GO，正式论文正文未改。

下一项固定同一四片/bank/候选，在seed244123按相同原50→候选顺序新建第二种子基线并复现，完整保留冷启动/延续及全部单例。它检验种子稳健性，不把种子与执行顺序同时改变，也不声称排除了顺序偏差。下一项仅设计，须新协议/新输出目录与原件交接，本轮未扩样本、调候选或自动运行第二种子。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[真实完整结果](../../{NS}/actual_outcome_v1.json)、[新基线交接](../../{NS}/reference_handoff_v1.json)、[作者公式与时钟复核](../../{NS}/actual_self_review_v1.json)、[单种子汇总](../../{NS}/comparison_summary_v1.json)、[第二种子设计](../../{NS}/next_second_seed_design_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E260新val真实完整对照**：'+brief+'见[R102](records/2026-10-13-open-validation-branch-cost-quality.md)。\n\n- [x] P1 完成新val原50基线与关闭后的SHA/id5交接、分支自身历史完整16窗、真实成本和24单例/6合并质量、30行复算及图；保留幅度不足/单例回退，未改默认或训练。')
    table('paper-workbench/experiments.md','| E-260 | 新val分支真实成本/质量 | seed144123原50→候选；四片16窗自身历史，新基线关闭后绑定 | 采样减20.23%，parent case减17.69%；全表情逐位保持，合并手臂/手指RMS−0.087%/−0.223%；手指jerk+1.297%，幅度约GT59% | [R102](records/2026-10-13-open-validation-branch-cost-quality.md)、[summary](../'+NS+'/comparison_summary_v1.json) | 四片一种子固定顺序开发描述，非独立测试/正式非劣；动作质量未达标 | 完整对照完成；下一项固定同顺序第二种子，默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-102 | 2026-10-13 | [开放val分支真实成本与自身历史质量](2026-10-13-open-validation-branch-cost-quality.md) | E-260；D-213 | 成本收益延续到不同val片段，全表情保持、抖动/幅度问题保留，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-213：保留分支候选并复现新val第二种子\n\n'+brief+' 不把微小RMS改善或表情相同解释为动作质量达标；幅度约GT59%、手指jerk和冷启动单例回退保留。下一项同四片/候选/指标，seed244123相同顺序新原50基线后候选，检验种子稳健性，不作顺序因果或正式非劣结论。见[R102](records/2026-10-13-open-validation-branch-cost-quality.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E260新val真实完整对照**：'+brief+'见[当前记录]('+RECORD+')。')
    plan=dict(status='PROPOSED_FIXED_OPEN_VAL_SECOND_SEED_REPLICATION',seed=244123,order=['reference','candidate'],bank_binding=next(x['binding'] for x in p['materials'] if x['role']=='bank'),clips=p['clips'],prototype_snapshot=r.snapshot('assets/directed_branch_rk4_prototype_v1.py'),completed_first_pair_binding=bind(NS+'/actual_outcome_v1.json'),comparison_summary_binding=bind(NS+'/comparison_summary_v1.json'),candidate_implementation_changed=False,clip_or_metric_selection_changed=False,fresh_original50_reference_required=True,physical_close_and_SHA_id5_handoff_required=True,GT_prefix=False,postprocessing=False,scopes=['complete180','cold30','continuation150'],same_order_to_separate_seed_replication_from_order_change=True,order_bias_elimination_claim=False,formal_margin='NOT_SET',runtime_implementation_ready=False,GPU_execution_ready=False,authority_issued=False,optimizer_updates=0,training_admission='NO_GO')
    r.save('next_second_seed_design_v1.json',plan);print(json.dumps(dict(status='DOCUMENTED_E260_OPEN_VAL_PAIR',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e260_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args;result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
def finalize():
    r.framework_free();p=r.load('protocol_v1.json');r.check_sources(p);a=r.load('actual_outcome_v1.json');q=r.load('quality_metrics_v1.json');review=r.load('actual_self_review_v1.json');s=r.load('comparison_summary_v1.json');layout=r.load('figure_layout_v2.json');preserved=r.load('preservation_v1.json')
    assert len(preserved['protected'])==1919 and a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and a['errors']==[] and a['actual_counts']==dict(joint=3200,audio=6416,expression=6416,gesture=4800)
    for x in preserved['protected']+p['sources']+s['input_snapshots']+[s['source_snapshot'],layout['source_snapshot'],layout['summary_snapshot'],review['source_snapshot']]:r.verify(x)
    assert s['figure_binding']==bind(NS+'/cost_quality_v1.png') and layout['figure_binding']==bind(NS+'/cost_quality_v2.png') and not layout['quality_metrics_changed']
    assert review['status']=='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT' and review['blocking_findings']==[] and len(review['alternative_formula_rows'])==30 and review['sampling_core_AST_unchanged'] and review['fresh_original50_reference_created'] and not review['old_train_replay_used'] and not review['independent_review']
    assert q['complete_expression_bitwise_equal'] and len(q['case_rows'])==24 and len(q['aggregate_rows'])==6 and q['support']['seeds']==1 and s['full_face_statistics_identical'] and len(s['all12_clip_scope_rows'])==12
    handoff_snapshot,handoff=r.checked_handoff(p);assert review['reference_handoff_binding']==handoff_snapshot['binding'] and r.load('request_candidate.json')['reference_handoff_binding']==handoff_snapshot['binding']
    assert [x['variant'] for x in a['results']]==['reference','candidate'];ref,can=a['results']
    assert ref['fresh_original50_reference_created'] and not can['fresh_original50_reference_created'] and not ref['expression_all_windows_bitwise_preserved'] and can['expression_all_windows_bitwise_preserved'] and not any(x['original_full_chain_bitwise_replayed'] for x in a['results'])
    assert a['outer_elapsed_seconds']<600 and a['peak_tree_rss_bytes']<4<<30
    for row in a['results']:
        assert row['completed_windows']==16 and row['actual_counts']==p['cases'][row['variant']]['expected_counts'] and row['model_hash_before']==row['model_hash_after']==p['encoder_sha256'] and row['optimizer_updates']==0 and not row['parameter_gradients_present']
        assert row['parent_popen_close']['physical_handle_closed'] and row['parent_popen_close']['primary_failure'] is None and len(row['parent_popen_close']['calls'])==8 and row['parent_case_scope']==p['parent_case_scope']
        st,en=row['parent_case_start_sample'],row['parent_case_end_sample'];assert st['tick']<row['chain_start_sample']['tick']<row['chain_end_sample']['tick']<en['tick']<a['owner_descriptor']['owner_deadline_tick']
        assert row['parent_case_ticks']==en['tick']-st['tick'] and row['parent_case_seconds']==row['parent_case_ticks']/a['owner_descriptor']['frequency_hz']
        assert row['sampling_ticks']==sum(x['sampling_ticks'] for x in row['window_intervals']) and row['whole_worker_cuda_peaks']['allocated']<2<<30
        for key in ('output_binding','committed_binding'):assert bind(row[key]['path'])==row[key]
    assert handoff['reference_parent_case_end_sample']==ref['parent_case_end_sample'] and ref['parent_case_end_sample']['tick']<can['parent_case_start_sample']['tick'] and handoff['parent_pid']==a['parent_pid']
    cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[]
    pids=[a['parent_pid']]+[x['pid'] for x in a['results']];assert all(isinstance(x,int) and x>0 for x in pids)
    command='$taskIds=@('+','.join(str(x) for x in pids)+'); $found=@(Get-CimInstance Win32_Process | Where-Object {$_.ProcessId -in $taskIds} | Select-Object ProcessId,Name); ConvertTo-Json -InputObject $found -Compress'
    live=subprocess.run(['powershell','-NoProfile','-Command',command],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);assert live.returncode==0 and json.loads(live.stdout)==[]
    exit_binding=r.save('process_exit_observation_v1.json',dict(pids=pids,matching_live_processes=[],returncode=live.returncode,stdout_base64=base64.b64encode(live.stdout).decode('ascii'),stderr_base64=base64.b64encode(live.stderr).decode('ascii'),supplements_original_physical_Popen_and_checked_Job_close=True))
    design=r.load('next_second_seed_design_v1.json');assert design['seed']==244123 and design['order']==['reference','candidate'] and not design['candidate_implementation_changed'] and not design['authority_issued'] and not design['GPU_execution_ready']
    thesis=bind('article/thesis_draft.md');assert thesis['bytes']==88504 and thesis['sha256']=='35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a'
    cli_path='logs/e260_workbench_cli_raw_20261013.json';cli=json.loads((ROOT/cli_path).read_bytes());assert [x['exit_code'] for x in cli]==[0,0,1] and '27 open / 231 done' in cli[1]['stdout_text'] and 'manuscript flags : 0' in cli[1]['stdout_text'] and 'broken links     : 0' in cli[1]['stdout_text']
    assert cli[2]['stdout_text'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks']
    for row in cli:
        assert row['attempts']==1
        for kind in ('stdout','stderr'):
            raw=base64.b64decode(row[kind+'_base64'],validate=True);assert len(raw)==row[kind+'_bytes'] and hashlib.sha256(raw).hexdigest()==row[kind+'_sha256'] and raw.decode('utf8','replace')==row[kind+'_text']
    dash=ROOT/'paper-workbench/DASHBOARD.md';text=dash.read_text('utf8');text=re.sub(r'(?m)^1\. .*$', '1. 固定新val四片/候选/指标，seed244123同顺序新原50基线→候选，复现成本和全质量；保留全部单例，不改默认或训练。',text,count=1);i=text.index('\n')+1
    text=text[:i]+'\n> **当前E260新val真实成本/质量**：采样94.73→75.56秒（减少20.23%），parent case减17.69%；全部表情逐位保持，合并手臂/手指误差略降，手指jerk+1.297%、幅度仅约GT59%。四片一种子固定顺序开发描述，默认50/训练NO_GO。见[R102](records/2026-10-13-open-validation-branch-cost-quality.md)。\n'+text[i:];dash.write_bytes(text.encode('utf8'))
    with (ROOT/RECORD).open('ab') as f:f.write('\n\n工作台update/status/check --strict各一次，退出码0/0/1；27开放/231完成、正文标记0、断链0。strict仅现有缺致谢与开放任务；CLI原stdout/stderr、Base64和SHA保留。1919份旧原件SHA/id5保持；CIM补充核对原parent与两worker均已退出，八份最终文档绑定，作者自检非独立评审。\n'.encode('utf8'))
    docs=[bind(path) for path in DOCS];wb=r.save('workbench_check_v1.json',dict(commands=cli,command_evidence_binding=bind(cli_path),documentation_bindings=docs,independent_review=False))
    docreview=r.save('documentation_self_review_v1.json',dict(status='PASS_FRESH_OPEN_VAL_PAIR_DOCUMENTATION',author_is_reviewer=True,independent_review=False,blocking_findings=[],documentation_bindings=docs,workbench_binding=wb,process_exit_binding=exit_binding,actual_review_binding=bind(NS+'/actual_self_review_v1.json'),fresh_reference_creation_not_old_replay_disclosed=True,GT_prefix_not_used=True,parent_case_includes_read_and_validation=True,all_clip_and_cold_start_regressions_retained=True,low_arm_amplitude_disclosed=True,no_independent_test_or_formal_noninferiority_claim=True,figure_v2_author_visually_reviewed=True,first_plot_and_scores_unchanged=True,formal_margin='NOT_SET',training_admission='NO_GO'))
    names={'preservation_v1.json','protocol_v1.json','run_consumed_v1.json','reference_handoff_v1.json','actual_outcome_v1.json','quality_metrics_v1.json','actual_self_review_v1.json','comparison_summary_v1.json','cost_quality_v1.png','cost_quality_v2.png','figure_layout_v2.json','next_second_seed_design_v1.json','process_exit_observation_v1.json','workbench_check_v1.json','documentation_self_review_v1.json'}
    for variant in ('reference','candidate'):names|={f'request_{variant}.json',f'worker_{variant}_result.json',f'worker_{variant}_stdout.txt',f'worker_{variant}_stderr.txt',f'generated_{variant}.npy',f'committed_{variant}.npy',f'windows_{variant}.jsonl'}
    assert len(names)==29 and {x.name for x in OUT.iterdir()}==names
    extra=['assets/summarize_e260_open_val_sampling_v1.py','assets/render_e260_cost_quality_v2.py','assets/document_e260_open_val_sampling_v1.py']
    for path in extra:compile((ROOT/path).read_bytes(),path,'exec',dont_inherit=True)
    final=r.save('final_receipt_v1.json',dict(status='COMPLETE_FRESH_OPEN_VAL_BRANCH_COST_QUALITY_ARCHIVE',artifact_bindings=[bind(x.relative_to(ROOT).as_posix()) for x in sorted(OUT.iterdir())],documentation_bindings=docs,source_snapshots=p['sources']+[r.snapshot(path) for path in extra],previous=p['previous'],protected_files=1919,protected_raw_and_id5_unchanged=True,formal_thesis_body=thesis,documentation_review_binding=docreview,independent_review=False,actual_counts=a['actual_counts'],real_head_calls=17632,optimizer_updates=0,training_authorized=False,fresh_original50_reference_created=True,old_train_replay_used=False,complete_own_history_expression_bitwise_preserved=True,sampling_cost_reduction_percent=s['sampling_cost_reduction_percent'],parent_case_cost_reduction_percent=s['parent_case_cost_reduction_percent'],quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO',default_solver='RK4/50',second_seed_pending=True,next_design_only=True))
    assert {x.name for x in OUT.iterdir()}==names|{'final_receipt_v1.json'}
    print(json.dumps(dict(status='COMPLETE_FRESH_OPEN_VAL_BRANCH_COST_QUALITY_ARCHIVE',final_binding=final,members=len(names)+1,protected_files=1919,raw_export_bytes=r.export_bytes())))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    elif sys.argv[1:]==['--finalize']:finalize()
    else:raise ValueError('Explicit document, workbench or finalize mode required')
