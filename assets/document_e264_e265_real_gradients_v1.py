# -*- coding: utf-8 -*-
"""Author audit and archive real full-CFM gradients and isolated BN replay."""
from pathlib import Path
import base64,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
NAIVE='logs/e264_real_cfm_gradient_pair_20261013_r2'
SAFE='logs/e265_state_safe_cfm_gradient_pair_20261013'
RECORD='paper-workbench/records/2026-10-13-real-joint-cfm-gradients-and-bn-safe-replay.md'


def bind(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    path=ROOT/SAFE/name;assert not path.exists()
    path.write_text(json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def insert(path,text,table=False):
    target=ROOT/path;lines=target.read_text(encoding='utf8').splitlines(True)
    index=next(i+1 for i,line in enumerate(lines) if line.startswith('|---')) if table else 1
    lines.insert(index,text if table else '\n'+text+'\n');target.write_bytes(''.join(lines).encode('utf8'))


def audit():
    reports=[]
    for namespace,counts in [(NAIVE,[1,2]),(SAFE,[1,1])]:
        p=json.loads((ROOT/namespace/'protocol_v1.json').read_bytes())
        a=json.loads((ROOT/namespace/'actual_outcome_v1.json').read_bytes())
        assert a['status']=='PASS_TWO_CASE_REAL_FULL_CFM_GRADIENT_REVIEW' and not a['errors']
        assert [r['case'] for r in a['results']]==['cold','known20']
        assert a['owned_cleanup']['job_empty'] and a['owned_cleanup']['job_close']['closed'] and not a['owned_cleanup']['failure_facts']
        for row in p['sources']+p['materials']+p['protected']:assert bind(row['binding']['path'])==row['binding']
        cases=[]
        for case in a['results']:
            raw=json.loads((ROOT/namespace/f"worker_{case['case']}_result.json").read_bytes())
            for key,value in raw.items():assert case[key]==value
            assert case['parent_popen_close']['physical_handle_closed'] and case['parent_popen_close']['primary_failure'] is None
            assert case['state_hash_before']==case['state_hash_after']==p['encoder_sha256']
            assert case['actual_counts']==dict(joint=3,audio=3,expression=3,gesture=3)
            assert case['parameter_tensor_count']==case['finite_parameter_gradient_count']==case['bitwise_equal_parameter_gradient_count']==552
            rows=case['per_parameter_comparisons'];assert len(rows)==552 and len({r['name'] for r in rows})==552
            assert all(not r['both_None'] and r['max_abs_diff']==0 and r['bitwise_equal'] for r in rows)
            zero={r['name'] for r in rows if r['both_zero']}
            expected={'encoder_exp.prefix_context_embed.0.weight','encoder_ges.prefix_context_embed.0.weight'} if case['case']=='cold' else set()
            assert zero==expected
            assert case['nonzero_parameter_gradient_count']==552-len(expected)
            assert case['records'][0]['losses']==case['records'][1]['losses']
            assert case['records'][0]['flow_times']==case['records'][1]['flow_times']
            assert case['BN_buffers_naturally_equal']==(namespace==SAFE) and case['BN_buffers_explicitly_restored']
            for row,count in zip(case['records'],counts):
                counter=[x['counter_increment'] for x in row['BN_buffer_changes'] if x['counter_increment'] is not None]
                assert counter==[count,count]
                delta=1 if row['mode']=='eager' else 2
                assert row['actual_counts']==dict(joint=delta,audio=delta,expression=delta,gesture=delta)
                start,end=row['forward_and_grad_start'],row['forward_and_grad_end']
                assert start['frequency_hz']==end['frequency_hz'] and end['tick']>start['tick']
                assert abs((end['tick']-start['tick'])/end['frequency_hz']-row['forward_and_grad_seconds'])<1e-12
                assert row['cuda_peak_allocated_bytes']<=p['cuda_allocated_bytes']
            cases.append(dict(case=case['case'],parameters=552,finite=552,nonzero=552-len(expected),bitwise_equal=552,
                maximum_abs_difference=0.,BN_counter_increments=counts,zero_parameter_names=sorted(zero),
                state_restored=True,prefix_gradient_max_abs=case['records'][0]['prefix_gradient_max_abs'],
                costs=[{k:r[k] for k in ('mode','forward_and_grad_seconds','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes')} for r in case['records']]))
        reports.append(dict(namespace=namespace,outcome_binding=bind(namespace+'/actual_outcome_v1.json'),cases=cases,
            outer_elapsed_seconds=a['outer_elapsed_seconds'],peak_tree_RSS_bytes=a['peak_tree_RSS_bytes'],owned_resources_closed=True))
    # Cold failure preceded model loading; keep original log and cleanup evidence.
    failed='logs/e264_real_cfm_gradient_pair_20261013'
    failure=json.loads((ROOT/failed/'actual_outcome_v1.json').read_bytes())
    assert failure['status'].startswith('FAIL') and failure['owned_cleanup']['job_empty'] and failure['owned_cleanup']['job_close']['closed']
    stderr=(ROOT/failed/'cold_stderr.txt').read_text(encoding='utf8')
    assert 'datasets.__spec__ is None' in stderr
    result=dict(status='PASS_AUTHOR_REAL_CFM_AND_STATE_SAFE_REPLAY_RECEIPT_AUDIT',reports=reports,
        failure_bindings=[bind(failed+'/'+name) for name in ('protocol_v1.json','actual_outcome_v1.json','cold_stderr.txt','cold_stdout.txt')],
        author_review_only=True,independent_review=False,raw_gradient_arrays_exported=False,
        numerical_equality_scope='Actual worker tensor comparisons; author review rechecks complete552-name metrics and bound executed source; does not independently rerun gradients',
        optimizer_updates=0,complete_RK4_graph_gradient_gates='0/2 unchanged',quality='NOT_EVALUATED',training_authorized=False)
    save('author_review_v1.json',result)
    print('PASS_AUTHOR_REAL_CFM_AND_BN_SAFE_REPLAY_AUDIT')


def document():
    review=json.loads((ROOT/SAFE/'author_review_v1.json').read_bytes());old,safe=review['reports']
    sourcepaths=['utils/rollout_combination_gpu_runtime.py','assets/run_v5_rollout_stage0.py','utils/rollout_stage0_optimized.py','utils/rollout_stage0_runtime.py',
        'utils/rollout_objectives.py','assets/probe_e265_state_safe_cfm_gradients_v1.py','trainers/ddpm_beat_trainer.py']
    save('next_rollout_gradient_bridge_design_v1.json',dict(status='PROPOSED_CPU_BRIDGE_REVIEW_TO_ORIGINAL_ROLLING_GRADIENT_GATES',
        prerequisite_binding=bind(SAFE+'/author_review_v1.json'),sources=[bind(x) for x in sourcepaths],
        completed='Real full CFM training branch eager/recompute gradients and train-mode state isolation, each cold/known20 pair',
        checks=['Audit unchanged original train-branch cfm_diagnostic_losses input selection/mixed prefix RNG against full trainer objective; retain actual sem.',
            'Reconcile new fixed4-source train bank with original frozen Scott cold_start/self_history four-active-window protocol; no silent substitution.',
            'Use original original_total train VJP followed by restored-B0 eval-mode RK4/50 four-window VJP; verify complete Adam/model/buffer/RNG identities.',
            'Retain original engineering_uniform_eighth_v1 only as engineering equivalence recipe; no lambda/threshold selection from these gradients.',
            'Localize original E161/E163 rejected coordinate/None/output/B1 joint gate and determine a bounded genuine-graph next check before fresh execution.'],
        genuine_RK4_graph_cases_complete='0/2',cpu_bridge_execution_ready=False,new_model_run_authorized_by_this_design=False,
        runtime_implementation_ready=False,training_authorized=False,quality='NOT_EVALUATED',independent_review=False))
    cost_rows=[]
    for report in review['reports']:
        for case in report['cases']:
            for row in case['costs']:
                cost_rows.append('| '+('原重算' if report['namespace']==NAIVE else '隔离buffer重算')+' | '+case['case']+' | '+row['mode']+' | '+f"{row['forward_and_grad_seconds']:.6f}"+' | '+f"{row['cuda_peak_allocated_bytes']/2**20:.3f}"+' |')
    brief='真实完整联合CFM冷/known20两例、普通/重算的552参数梯度均逐位一致；已修复复核执行器的BN重复更新，隔离重算buffer后主模型计数与普通图同为1。4个成功GPU worker状态/所属资源均恢复关闭，更新0；原完整滚动梯度门槛仍0/2，训练NO_GO。'
    text=f'''# R-2026-10-13-106：真实联合CFM梯度与BN安全重算

关联 **E-264 / E-265 / D-217**，承接[E263真实训练字段补齐](2026-10-13-training-inference-contract-and-real-train-fields.md)。本轮已运行真实E9模型、正式联合训练损失和GPU参数梯度；没有优化器更新、长训练或封存输出读取。状态：**两例完整CFM梯度复核PASS；重算buffer隔离PASS；原完整RK4/滚动组合梯度门槛仍0/2**。这是作者自检，不是独立复核或动画质量准入。

## 真实检查的范围与结果

固定E175四个训练来源（Wayne114、Scott104、Solomon81、Lawrence87）的第一窗，batch4×34×192，seed263123。E9权重完整文件SHA、encoder内容哈希和源闭包重新核验。cold和known20各在独立GPU进程中执行普通图与nonreentrant重算图，使用同一条件、连续随机flow time、噪声目标、Dropout随机状态和初始BN buffer；train模式开启。known20使用原0.02标准化GT前缀增强，这个oracle诊断条件不能作为正式推理条件或真实自历史验证。

直接调用原`DDPMTrainer_beat.forward`与`backward_G`，保留向量场、手势速度/加速度/jerk/topk尾部、全表达速度/加速度/jerk和使用实际sem的x0 Huber项，全部9项生效。用原类`__new__`初始化这些方法实际读取的属性，避免构造WandB/优化器；没有替换网络、损失或编码器，没有调用update、裁剪或赋值参数.grad。

| 条件 | 比较参数张量 | 有限梯度 | 非零梯度 | 普通/重算逐位一致 | 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| cold | 552 | 552 | 550 | 552 | 0 |
| known20 | 552 | 552 | 552 | 552 | 0 |

上表在原重算与隔离buffer重算两轮均成立；每轮内部比较的是实际梯度数组，不是仅比较范数。完整预测、原CFM随机目标与flow time、9项损失也逐位/逐值一致。两轮之间不宣称导出的完整原始梯度数组可重新比较，因为原始梯度未导出，只保存逐参数检查结果和执行源码身份。

cold的两个零梯度张量正是表达/姿态`prefix_context_embed.0.weight`：前缀context和known标记均为零，第一层权重无有效输入，因此零梯度符合契约。prefix张量cold梯度也为0；known20参数均非零。不能把所有条件下“每个参数必须非零”作为统一门槛，更不能从梯度非零推导模型质量达标。

每case普通图实际joint/audio/expression/gesture各1次，重算图各2次；每个worker共3次真实联合网络调用。四个成功worker合计12次联合调用，没有用合成计数替代forward hook观测。

## 实测发现并修复了BN重算状态问题

E264普通train图使表达和姿态两支HuBERT编码器的BN counter各+1；直接checkpoint重算使各+2，running_mean/var也额外变化。尽管参数梯度完全相同，模型运行状态并不相同。诊断结束时恢复B0能保证本轮零更新，却不能作为正式训练重算的buffer等价实现。

E265在复核执行器中修复：只在真实重算阶段使用公开`torch.func.functional_call`，同一真实模型、同一参数对象和前向实现，配以独立克隆的起始buffer。重算更新发生在临时buffer上，返回后真实模块仍保留首次前向的主buffer。重算上下文使用finally恢复标志；源模型/训练器源码及默认生产路径未改。

真实GPU两例复核确认，修复后主模型BN counter都只+1，**所有主buffer的数值与普通图逐位相同**，552参数梯度继续逐位一致。每次诊断最后再恢复原B0，完整参数+buffer哈希回到`47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5`。这个实现目前仅用于本轮复核执行器，尚未接入正式训练或原滚动组合运行链。

## 成本与资源事实

| 实现 | 条件 | 图 | 同步前向+损失+梯度秒 | 该pass峰值allocated MiB |
|---|---|---|---:|---:|
{chr(10).join(cost_rows)}

计时包含真实trainer.forward/backward_G和functional autograd.grad，排除权重加载/哈希、CPU梯度复制、数值比较与清理。每case先普通图后重算，普通图含首调用内核开销；重算数值更短不能证明重算加速，不能用这些数值宣称公平吞吐或长期显存收益。普通峰值约1284.324MiB，安全重算约1289.682MiB；保留实际额外buffer成本，不宣称显存下降。

E264两worker外层{old['outer_elapsed_seconds']:.3f}秒，树RSS峰值{old['peak_tree_RSS_bytes']}字节；E265两worker外层{safe['outer_elapsed_seconds']:.3f}秒，峰值{safe['peak_tree_RSS_bytes']}字节。每轮预冻结owner600秒、worker180秒、watchdog200秒、RSS6GiB、CUDA allocator6GiB、输出32MiB。沿用真实Windows Job归属、父QPC墙钟/树RSS轮询、STOP与kill/cleanup机制，Popen原句柄及Job均物理关闭，Job为空。CUDA为allocator限制，RSS为父轮询检查，不冒称OS硬物理显存/内存隔离。

初次E264在导入阶段因空项目namespace缺`__spec__`而失败，尚未加载网络权重/forward；原日志和失败终态保留。r2仅补正常包spec元数据，继续使用完整真实源码；未改损失/容差/预算。首次失败所属进程/Job也已回收。E265是针对已观测BN差异的新修复验证，不是覆盖E264成功结果或自动重试旧失败。

## 对论文与后续的意义

这一步证实在完整实际训练输入上，核心联合CFM损失的真实参数梯度可稳定复算，同时消除了复核执行器中一个真实的BN状态副作用。它不能说明GT姿态/接缝抖动根因已经定位，也不证明稀疏滚动辅助目标有效。

原E161/E163任务要求original train VJP与完整RK4/50四活动窗eval rollout VJP的工程组合，并与独立8终点梯度参照核验；本轮cold/known20不是该任务的cold_start/self_history滚动两例。原失败、0/2、engineering_uniform_eighth_v1仅工程配方等边界保持。下一项先CPU核对本轮完整CFM与原组合器train分支的输入/RNG/恢复契约，定位旧联合等价门的实际分项后再冻结真滚动图检查；不从梯度范数、已有val分数选lambda或正式训练容差。

默认RK4/50、训练NO_GO、质量NOT_EVALUATED、formal_margin=NOT_SET，论文正文未改。原件：[E264原重算真实终态](../../{NAIVE}/actual_outcome_v1.json)、[E265隔离buffer真实终态](../../{SAFE}/actual_outcome_v1.json)、[作者回执复核](../../{SAFE}/author_review_v1.json)、[安全重算执行器](../../assets/probe_e265_state_safe_cfm_gradients_v1.py)、[下一项滚动图桥接设计](../../{SAFE}/next_rollout_gradient_bridge_design_v1.json)、[初次失败终态](../../logs/e264_real_cfm_gradient_pair_20261013/actual_outcome_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_text(text,encoding='utf8')
    link='records/'+Path(RECORD).name
    insert('paper-workbench/tasks.md','> **2026-10-13 E264/E265真实梯度与状态修复**：'+brief+'见[R106]('+link+')。\n\n- [x] P1 真实完整联合CFM冷/known20两例普通/重算552参数逐位等价，实际sem/9项损失、模型状态与所属资源复核完成。\n- [x] P1 用真实模型验证重算临时buffer隔离；主BN更新由2次修复为1次，与普通图完整buffer/梯度等价，原生产路径未改。')
    insert('paper-workbench/experiments.md','| E-265 | 真网络安全重算buffer | 两独立GPU worker；原四train来源/完整CFM；公开functional_call隔离replay buffer | 两例552梯度逐位等价；所有主buffer与eager相同，BN counter1/1；状态/所属资源恢复关闭 | [R106]('+link+')、[outcome](../'+SAFE+'/actual_outcome_v1.json) | 仅执行器实现，非正式训练或原RK4组合梯度准入；固定先eager计时不可宣称加速 | 状态副作用修复通过，默认50/训练NO_GO |\n| E-264 | 真网络完整CFM梯度 | 两独立GPU worker；cold/known20正式9项loss+实际sem | 两例552梯度逐位一致，cold550/known552非零；直接重算BN1/2差异实际观测；状态/所属资源恢复 | [R106]('+link+')、[outcome](../'+NAIVE+'/actual_outcome_v1.json) | 未替代完整四窗RK4组合门槛；初次namespace spec导入失败保留 | CFM训练图完成，重算BN副作用由E265补齐 |\n',True)
    insert('paper-workbench/records/README.md','| R-2026-10-13-106 | 2026-10-13 | [真实完整CFM梯度与BN安全重算]('+Path(RECORD).name+') | E-264；E-265；D-217 | 552参数逐位等价及主buffer一致，真实GPU4worker，作者自检 |\n',True)
    insert('paper-workbench/decisions.md','## 2026-10-13 D-217：区分真实CFM等价、重算状态修复与完整滚动梯度准入\n\n'+brief+' 不能把“梯度相同”写成“train BN状态相同”；安全重算已在执行器隔离临时buffer。固定顺序计时不作加速结论，cold前缀两weight零梯度符合输入契约。下一项桥接原组合器，原失败不覆盖。见[R106]('+link+')。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):insert(path,'> **2026-10-13 E264/E265真实梯度与状态修复**：'+brief+'见[当前记录]('+RECORD+')。')
    print('DOCUMENTED_E264_E265_REAL_GRADIENT_AND_BN_SAFE_REPLAY')


def finalize():
    rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        r=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        rows.append(dict(command=command,exit_code=r.returncode,stdout=r.stdout.decode('utf8','replace'),stderr=r.stderr.decode('utf8','replace'),
            stdout_base64=base64.b64encode(r.stdout).decode('ascii'),stderr_base64=base64.b64encode(r.stderr).decode('ascii')))
    save('workbench_check_v1.json',dict(rows=rows))
    assert [r['exit_code'] for r in rows]==[0,0,1]
    assert '27 open / 236 done' in rows[1]['stdout'] and 'broken links     : 0' in rows[1]['stdout'] and 'manuscript flags : 0' in rows[1]['stdout']
    assert [x.strip() for x in rows[2]['stdout'].splitlines() if x.strip().startswith('- ')]==['- missing chapter: 致谢','- task board contains 27 open tasks']
    for namespace in (NAIVE,SAFE):
        p=json.loads((ROOT/namespace/'protocol_v1.json').read_bytes())
        for row in p['sources']+p['protected']:assert bind(row['binding']['path'])==row['binding']
    query=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=10)
    assert query.returncode==0
    observed=[]
    for line in query.stdout.decode('utf8','replace').splitlines():
        lead=line.split(',')[0].strip()
        if lead.isdigit():observed.append(int(lead))
    worker_pids=[]
    for namespace in (NAIVE,SAFE,'logs/e264_real_cfm_gradient_pair_20261013'):
        worker_pids += [json.loads(x.read_bytes())['worker_pid'] for x in (ROOT/namespace).glob('request_*.json')]
    assert not set(worker_pids)&set(observed)
    save('post_GPU_process_inventory_v1.json',dict(command=query.args,stdout=query.stdout.decode('utf8','replace'),stderr=query.stderr.decode('utf8','replace'),
        exit_code=query.returncode,original_worker_pids=worker_pids,all_original_workers_absent=True))
    target=ROOT/'paper-workbench/DASHBOARD.md';text=target.read_text(encoding='utf8')
    target.write_text(text.replace('# 论文动态总览\n','# 论文动态总览\n\n> **当前E264/E265真实联合CFM梯度与状态修复完成**：冷/known20两例552梯度逐位等价；安全replay buffer使主BN与普通图同为1次、完整buffer相同。4成功worker状态及资源恢复关闭，更新0；原滚动梯度门槛0/2、默认50/训练NO_GO。见[R106](records/'+Path(RECORD).name+')。\n',1),encoding='utf8')
    save('final_receipt_v1.json',dict(status='COMPLETE_REAL_CFM_GRADIENT_AND_STATE_SAFE_REPLAY_ARCHIVE',
        members=[bind(x.relative_to(ROOT).as_posix()) for x in sorted((ROOT/SAFE).iterdir()) if x.is_file()],
        naive_real_outcome_binding=bind(NAIVE+'/actual_outcome_v1.json'),document_binding=bind(RECORD),documenter_binding=bind('assets/document_e264_e265_real_gradients_v1.py'),
        real_CFM_cases_completed=2,state_safe_real_cases_completed=2,successful_GPU_workers=4,initial_failed_import_worker_preserved=True,
        scientific_RK4_graph_gate_completion='0/2 unchanged',optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',
        workbench_open=27,workbench_done=236,broken_links=0,thesis_unchanged=True,independent_review=False))
    print(json.dumps(dict(status='COMPLETE_E264_E265_REAL_GRADIENT_ARCHIVE',final=bind(SAFE+'/final_receipt_v1.json')),ensure_ascii=False))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--audit','--document','--finalize')
    {'--audit':audit,'--document':document,'--finalize':finalize}[sys.argv[1]]()
