# -*- coding: utf-8 -*-
"""Read back the actual full-route ablation, retaining all cases and adverse results."""
from pathlib import Path
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.e583_pipeline_contract_v1 import p
SELF='assets/finalize_e583_single_arm_v1.py'


def main():
    p.c.framework_free();folder=ROOT/p.NS
    outcome=p.read(p.RUN+'/actual_outcome_v1.json')
    p.require(not outcome['errors'] and outcome['status']!='STOP_INCOMPLETE','Completed actual fixed experiment')
    gpu=p.read(p.RUN+'/GPU_result_v1.json');score=p.read(p.RUN+'/CPU_score_result_v1.json');plan=p.read(p.PLAN)
    p.require(gpu['counts']==dict(forwards=3443,updates=241,smoke_updates=1,pilot_updates=240),'Exact genuine new-arm counts')
    p.require(score['cases']==64 and score['new_cases']==score['reused_reference_cases']==32 and score['status']==outcome['status'],'All existing32 and new32 scores')
    p.require(score['comparison_orientation']=='enabled_velocity_over_zero_input','Correct comparison orientation')
    p.require(gpu['common_initial_hash']==plan['reference']['common_initial_tensor_hash'],'Exact original model-state bytes')
    exits=[]
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    for phase in ('GPU','CPU'):
        row=p.read(p.RUN+'/'+phase+'_owned_outcome_v1.json')
        p.require(not row['errors'] and row['resources_closed'],'All original phase resources closed')
        member=row['owned_cleanup']['popen_close']['original_process']
        exits.append(dict(phase=phase,exit=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))))
    for binding in score['case_bindings']:p.check(binding)
    records=[p.read(b['path']) for b in score['case_bindings']]
    p.require(len({(r['recipe'],r['step'],r['seed'],r['source_index']) for r in records})==64,'No duplicated or excluded cases')
    p.require(all(len(r['native173'])==173 and len(r['physical5985'])==5985 for r in records),'Every original metric retained')
    reference_paths={b['path'] for b in plan['reference']['all_32_score_bindings']}
    p.require({b['path'] for b in score['case_bindings'] if b['path'] in reference_paths}==reference_paths,'No reference relabeling or rewriting')
    finals={r['recipe']:r for r in score['source_equal_weight_summaries'] if r['step']==240}
    for recipe in ('velocity','zero'):
        for key,field in (('pose','pose_RMS_radians'),('face','face_RMSE_coefficients')):
            values=[]
            for source in range(8):
                cases=[r for r in records if (r['recipe'],r['step'],r['source_index'])==(recipe,240,source)]
                p.require(len(cases)==2,'Exactly two nested seeds')
                values.append(math.fsum(r[field] for r in cases)/2)
            p.require(math.fsum(values)/8==finals[recipe][key],'Independent equal-source aggregation')
    ratios=score['prospective_ratios'];source_rows=[]
    for a,b in zip(finals['velocity']['sources'],finals['zero']['sources']):
        p.require(a['clip']==b['clip'],'Original source order')
        source_rows.append(dict(clip=a['clip'],pose_enabled_over_zero=a['pose']/b['pose'],face_enabled_over_zero=a['face']/b['face']))
    if score['status']=='PILOT_PROMISING_DEVELOPMENT_ONLY':
        decision='This fixed development screen supports a useful existing velocity-expression input versus this zero-input control. Retain the result for independent confirmation; it does not establish x0, detach, direction or generalization. No automatic training enlargement.'
        zh='这次固定开发短筛支持现有velocity表情输入相对置零输入的收益；保留为后续隔离确认的依据，不自动扩训。它不能证明x0公式、detach、方向结构或泛化。'
    elif score['status']=='PILOT_UNRESOLVED':
        decision='The fixed development screen is unresolved. Preserve all failed learning/activity gates; do not enlarge training or revise thresholds.'
        zh='这次固定开发短筛仍未解决；保留学习检查或活动量的未解决项，不扩训或改门槛。'
    else:
        decision='This fixed development screen does not support the predeclared useful-conditioning claim. Stop enlarging this whole-route ablation; do not infer universal uselessness from one short development run.'
        zh='这次固定开发短筛不支持预定的条件通路收益主张，停止扩大这项对照；不能由一次开发短训宣布表情信息普遍无用。'
    def n(x):return 'UNRESOLVED' if x is None else format(x,'.9g')
    lines=['# E583：无表情输入单新臂真实短训与完整对照','',
        '**状态：`'+score['status']+'`。新增一臂240步正式更新加1步丢弃smoke，共241次真实更新、3443次完整网络前向；原velocity参考未重训。原32例＋新32例已全部评分，每例173指标及5985物理量保持。**','',
        '## 真实结果','',
        '本次比值方向始终是“启用velocity通路 / 关闭表情输入”。误差或活动距离的比值小于1表示启用通路更好，不是把较差的候选换名字。','',
        '| 固定终点、等源片指标 | 启用通路 velocity | 关闭输入 zero | 启用 / 关闭 |','|---|---:|---:|---:|',
        '| 全47关节姿态RMS（弧度） | '+n(finals['velocity']['pose'])+' | '+n(finals['zero']['pose'])+' | '+n(ratios['pose'])+' |',
        '| 全51通道脸部RMSE（原系数） | '+n(finals['velocity']['face'])+' | '+n(finals['zero']['face'])+' | '+n(ratios['face'])+' |']
    for group,ratio in ratios['activity'].items():
        lines.append('| '+group+'幅度对GT的绝对log距离 | '+n(finals['velocity']['activity'][group])+' | '+n(finals['zero']['activity'][group])+' | '+n(ratio)+' |')
    lines+=['','预定要求：启用/关闭姿态RMS≤0.95、脸部≤1.02、四组活动距离各≤1.05，且两臂学习检查通过；数值不可分辨记未解决，不用epsilon强行通过。','',zh,'',
        '## 学习与逐源片','']
    for row in score['learning_gate']:
        lines.append('- '+row['recipe']+'固定主FM探针：'+n(row['initial'])+' → '+n(row['terminal'])+'；检查'+('通过' if row['passed'] else '未通过')+'。')
    lines+=['','| 全部固定监控源片 | 姿态 启用/关闭 | 脸部 启用/关闭 |','|---|---:|---:|']
    for row in source_rows:lines.append('| '+row['clip']+' | '+n(row['pose_enabled_over_zero'])+' | '+n(row['face_enabled_over_zero'])+' |')
    lines+=['','每源两个种子先平均、8源等权；不把重叠帧或种子当独立源，不剔除不利片段。16对终点全部173项正负差异均保留在原评分JSON中。','',
        '## 匹配性、成本与退出','',
        '新臂从与E580逐字节相同的完整初态开始，使用空Adam；不是从velocity终态接着训练。丢弃smoke后恢复初态。241次更新前均精确核验原velocity的训练记录索引、输入哈希、CPU/CUDA随机状态、时间/噪声/前缀哈希；CPU评分再独立逐项复核。实际网络仍为156,042,224参数，只将直接送入手势的51表情条件输入在所有帧置零；音频、各自前缀、表情分支和原目标保留。','',
        '总owner耗时'+n(outcome['owner_seconds'])+'秒，原1200秒绝对截止未更改。GPU allocated/reserved峰值'+n(gpu['peak_GPU_allocated_bytes']/(1<<30))+'/'+n(gpu['peak_GPU_reserved_bytes']/(1<<30))+'GiB，GPU worker主存峰值'+n(gpu['peak_RSS_bytes']/(1<<30))+'GiB。GPU退出并核对PID/创建时间后才开始CPU评分；两个阶段原Job/Popen句柄均关闭，独立再次核对原进程退出。未自动追加批次或推广默认。','',
        '## 解释边界','',
        '这是在已观察E580后选择的后续开发问题，复用参考组而非重新并行训练。它测试整条直接表情输入，包括已知前缀的跨模态表情信息；虽然总参数数量相同，不能称有效容量或优化梯度相同。它不隔离未来表情信号公式、detach、方向结构，也不证明首创。24训练源和8监控源均已曝光；不是未见确认集、统计显著性、感知自然度或音唇同步评估。','',
        'E580的x0/velocity短筛未通过结论保持，不用本次结果覆盖原负结果。','',
        '[实际执行终态](../'+Path(p.RUN).name+'/actual_outcome_v1.json) · [GPU计数及状态](../'+Path(p.RUN).name+'/GPU_result_v1.json) · [全部64例评分](../'+Path(p.RUN).name+'/CPU_score_result_v1.json) · [固定启动计划](launch_plan_v1.json)','']
    with (folder/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    summary=p.bind(p.NS+'/result_summary_zh.md')
    p.save(folder,'sourcewise_actual_tradeoff_v1.json',dict(rows=source_rows,score_binding=p.bind(p.RUN+'/CPU_score_result_v1.json'),scientific_status=score['status']))
    p.save(folder,'current_handoff_and_result_v1.json',dict(status='COMPLETED_SINGLE_NEW_ARM_COMPARISON_ALL_RESOURCES_CLOSED',scientific_status=score['status'],
        summary_binding=summary,score_binding=p.bind(p.RUN+'/CPU_score_result_v1.json'),actual_outcome_binding=p.bind(p.RUN+'/actual_outcome_v1.json'),
        exact_new_counts=gpu['counts'],new_cases=32,reused_reference_cases=32,reference_training_repeated=False,
        original_process_exits=exits,all_resources_closed=True,next_action=decision,automatic_extension=False,default_promotion=False))
    notice='> **2026-10-21 E583无表情输入单新臂短训完成**：新增241更新/3443前向，原velocity未重训，原32＋新32例完整173/5985评分；结果`'+score['status']+'`，启用/关闭姿态比'+n(ratios['pose'])+'、脸部比'+n(ratios['face'])+'；资源闭，不自动扩训。见[真实结果]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md').encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/tasks.md';raw=path.read_bytes()
    old='- E580短训已结束，不重启或延长。E582已真实CPU验证无表情输入对照；当前唯一下一项是合并补齐该单新臂训练/生成、原32+新32评分和停止接线，尚未启动GPU或训练。下方历史“下一步”不作为新的执行队列。'
    new='- E580和E583短训均已结束，原参考未重训。E583已完成无表情输入新臂及原32+新32评分，当前没有已排队的新GPU/训练任务；下方历史“下一步”不作为新的执行队列。'
    p.require(raw.count(old.encode())==1,'Update exact current execution state')
    raw=raw.replace(old.encode(),new.encode(),1)
    prior_gap='- 主线尚缺独立的“无表情条件”对照、方向和detach消融，以及前缀处理一致的信号公式比较；当前结果只回答两种现有完整配方的开发短筛，不将其勾成整个联合FM消融已完成。'
    current_gap='- E583已完成完整直接表情输入的启用/置零对照（复用匹配velocity参考），其实际结论以上方最新记录为准。方向、detach和前缀处理一致的信号公式效应仍未回答，整个联合FM消融保持开放。'
    p.require(raw.count(prior_gap.encode())==1,'Update exact remaining research gap')
    raw=raw.replace(prior_gap.encode(),current_gap.encode(),1)
    old_task='本项保持开放，不自动启动其余变体。'
    new_task='E583已完成直接表情输入启用/置零的单新臂对照（原velocity参考复用），结论见[真实结果](../'+p.NS+'/result_summary_zh.md)。本项保持开放，不自动启动其余变体。'
    p.require(raw.count(old_task.encode())==1,'One incomplete broad ablation task')
    path.write_bytes(raw.replace(old_task.encode(),new_task.encode(),1))
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    row='| E-583 | 关闭表情输入单新臂真实对照 | 同初态/240步/固定24训练8监控/原velocity参考复用 | 新增241更新3443前向；64例完整评分，'+score['status']+' | [全部真实结果](../'+p.NS+'/result_summary_zh.md) | 完整直接输入消融；非公式/方向/首创/泛化证明 | 已完成，资源闭，不自动扩训 |'
    p.require(b'| E-583 |' not in raw,'One actual experiment ledger row')
    path.write_bytes(raw.replace(b'| E-582 |',row.encode()+nl+b'| E-582 |',1))
    p.save(folder,'publication_v1.json',dict(status='PUBLISHED_E583_ACTUAL_SINGLE_ARM_RESULT',source_binding=p.bind(SELF),summary_binding=summary,
        handoff_binding=p.bind(p.NS+'/current_handoff_and_result_v1.json'),old_E580_scientific_status='PILOT_NOT_PROMISING'))
    p.c.framework_free();print(json.dumps(dict(status=score['status'],counts=gpu['counts'],ratios=ratios,seconds=outcome['owner_seconds'],resources_closed=True),ensure_ascii=False))


if __name__=='__main__':main()
