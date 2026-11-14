# -*- coding: utf-8 -*-
"""Read existing actual loss receipts, separate learning from convergence and quality."""
from pathlib import Path
import ast
import hashlib
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
NS='logs/e585_saved_learning_budget_20261021'
SELF='assets/audit_e585_saved_learning_budget_v1.py'
START=time.monotonic()


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def read(path):return json.loads((ROOT/path).read_text(encoding='utf8'))


def bind(path):
    require(time.monotonic()-START<60,'60-second CPU-only audit cap')
    data=(ROOT/path).read_bytes();require(len(data)<2<<20,'Small JSON/source only')
    return dict(path=path,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def check(b):require(bind(b['path'])==b,'Exact saved input '+b['path'])


def save(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8') as stream:json.dump(obj,stream,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return bind(NS+'/'+name)


def mean(values):return math.fsum(values)/len(values)


def main():
    out=ROOT/NS;out.mkdir(exist_ok=False)
    integrated_path='logs/e584_existing_three_arm_comparison_20261021/three_arm_descriptive_comparison_v1.json'
    ih=read('logs/e584_existing_three_arm_comparison_20261021/current_handoff_and_result_v1.json');check(ih['audit_binding'])
    integrated=read(integrated_path)
    launch=read('logs/e583_zero_expression_pipeline_20261021/launch_plan_v1.json')
    check(launch['schedule_binding']);schedule=read(launch['schedule_binding']['path'])
    require(len(schedule['rows'])==240 and schedule['epochs']==5,'Original fixed five-pass schedule')
    records={name:[] for name in ('x0','velocity','zero')}
    # The first group contains discarded smoke; exclude it from every training curve.
    for step,triplet in enumerate(integrated['three_way_update_receipt_bindings'][1:]):
        for binding in triplet:
            check(binding);r=read(binding['path'])
            require(not r['smoke'] and r['step']==step and r['indices']==schedule['rows'][step]['indices'],'Actual non-smoke receipt and fixed step')
            require(all(math.isfinite(v) for v in r['losses'].values()),'Finite logged objectives')
            records[r['recipe']].append(r)
    require(all(len(rows)==240 for rows in records.values()),'All720 actual formal updates')
    canonical=None
    for epoch in range(5):
        indexes=[i for row in schedule['rows'] if row['epoch']==epoch for i in row['indices']]
        require(len(indexes)==len(set(indexes))==384,'Every epoch sees all384 unique windows exactly once')
        if canonical is None:canonical=set(indexes)
        else:require(set(indexes)==canonical,'Same384-window data coverage each epoch')
    probe_bindings=[bind('logs/e580_matched_recipe_pilot_retry1_20261020/GPU_result_v1.json'),bind('logs/e583_zero_expression_single_arm_20261021/GPU_result_v1.json')]
    probes={}
    for binding in probe_bindings:
        for row in read(binding['path'])['probes']:
            key=(row['recipe'],row['step'])
            if key in probes:require(probes[key]==row,'Unchanged reused velocity probes')
            probes[key]=row
    require(set(probes)=={(a,t) for a in records for t in (0,240)},'Only two fixed probe endpoints per arm are saved')
    summaries={}
    for recipe,rows in records.items():
        fields=set(rows[0]['losses'])
        require(all(set(row['losses'])==fields for row in rows),'Same logged loss fields')
        epochs=[]
        for epoch in range(5):
            subset=[row for row in rows if schedule['rows'][row['step']]['epoch']==epoch]
            require(len(subset)==48,'Exactly48 updates per epoch')
            means={field:mean([row['losses'][field] for row in subset]) for field in sorted(fields)}
            epochs.append(dict(epoch_index=epoch,updates=48,unique_training_windows=384,mean_pre_update_logged_losses=means))
        initial,terminal=(probes[(recipe,t)] for t in (0,240))
        require(initial['pairing']==terminal['pairing'],'Truly fixed first-training-batch probe draws')
        summaries[recipe]=dict(epoch_summaries=epochs,
            last_epoch_main_loss_relative_to_previous=epochs[4]['mean_pre_update_logged_losses']['loss_model_pred']/epochs[3]['mean_pre_update_logged_losses']['loss_model_pred']-1,
            fixed_training_probe_initial=initial['loss_model_pred'],fixed_training_probe_terminal=terminal['loss_model_pred'],
            fixed_training_probe_reduction_fraction=1-terminal['loss_model_pred']/initial['loss_model_pred'],
            fixed_training_probe_is_validation=False,fixed_training_probe_batch_size=8,
            terminal_pose_RMS_radians=integrated['all_arms'][recipe]['240']['pose'],terminal_face_RMSE_coefficients=integrated['all_arms'][recipe]['240']['face'])
    # Bind the actual primary-loss semantics; no derivative-norm interpretation of scalar losses.
    tree=ast.parse((ROOT/'trainers/ddpm_beat_trainer.py').read_text('utf8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DDPMTrainer_beat')
    backward=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='backward_G')
    code=ast.unparse(backward)
    require('self.loss_model_pred = 1000 * loss_model_pred' in code and 'self.final_loss = self.loss_model_pred.clone()' in code,'Separate weighted main FM and total objective records')
    require(len({row['rng_before'] for row in records['velocity']})==240,'Changing training random draws, not a fixed probe trajectory')
    require(not any(k in sys.modules for k in ('torch','numpy','models','trainers','scipy')),'Framework-free existing-log audit')
    facts=dict(status='PASS_EXISTING_LEARNING_LOG_BUDGET_QUALIFICATION',
        integrated_result_binding=bind(integrated_path),schedule_binding=launch['schedule_binding'],
        all_formal_step_bindings=integrated['three_way_update_receipt_bindings'][1:],probe_result_bindings=probe_bindings,
        actual_formal_update_records=720,smoke_records_excluded=3,per_arm_formal_updates=240,epochs=5,training_windows_per_epoch=384,
        logged_main_loss_definition='1000 times expression-weighted, frame-masked vector-field prediction MSE; not the total objective, rollout metric or gradient-norm share.',
        summaries=summaries,fixed_probe_checkpoints=[0,240],fixed_probe_training_batch_not_monitor=True,
        convergence_status='NOT_MEASURED: no repeated intermediate fixed held-out loss, plateau/stationarity design or independently chosen convergence criterion.',
        sufficiency_status='Cannot establish that240 updates are sufficient, nor that a larger budget would reverse the negative screens.',
        original_screen_statuses_unchanged={'E580':'PILOT_NOT_PROMISING','E583':'PILOT_NOT_PROMISING'},
        next_action='Keep these as fixed-budget development negative results. No automatic extension, loss reweighting, new checkpoint selection or convergence claim.',
        new_GPU_calls=0,new_updates=0,new_generation=0,default_promotion=False,manuscript_edited=False,
        source_bindings=[bind(SELF),bind('trainers/ddpm_beat_trainer.py')],CPU_seconds=time.monotonic()-START)
    facts_binding=save('learning_budget_qualification_v1.json',facts)
    n=lambda x:format(x,'.8g')
    lines=['# E585：现有短训是否足以判断——学习与收敛边界','',
        '**已核验720条正式更新日志，排除3条丢弃smoke；本轮0GPU/更新/生成。结论：三组确实学习，但现有记录没有测量收敛，也不能保证加训会逆转负结果。两次原固定短筛未通过的结论保持。**','',
        '## 已经知道什么','',
        '| 组别 | 第1轮FM均值 | 第2轮 | 第3轮 | 第4轮 | 第5轮 | 第5轮相对第4轮 |','|---|---:|---:|---:|---:|---:|---:|']
    for recipe,s in summaries.items():
        lines.append('| '+recipe+' | '+' | '.join(n(e['mean_pre_update_logged_losses']['loss_model_pred']) for e in s['epoch_summaries'])+' | '+format(100*s['last_epoch_main_loss_relative_to_previous'],'+.2f')+'% |')
    lines+=['','每轮48步，384个真实训练窗口恰好各出现一次，三组批次顺序及每步随机记录匹配。但每个更新前损失来自当步训练批次，时间/噪声随机流随步改变；跨轮均值下降只是描述性学习趋势，不是相同输入上的固定验证曲线。没有因看到这些曲线而改变终点或选择最佳checkpoint。','',
        '日志`loss_model_pred`是加权并经帧掩码后的FM向量场预测MSE乘1000；`final_loss`另加重建和时序项，主项通过clone保持独立。标量占比不能当作参数梯度贡献，更不能直接当生成质量。完整10个已记录loss字段的逐轮均值都在JSON中保留。','',
        '| 组别 | 固定训练批次起点 | 固定训练批次240步 | 下降幅度 | 终点姿态RMS | 终点脸部RMSE |','|---|---:|---:|---:|---:|---:|']
    for recipe,s in summaries.items():
        lines.append('| '+recipe+' | '+n(s['fixed_training_probe_initial'])+' | '+n(s['fixed_training_probe_terminal'])+' | '+format(100*s['fixed_training_probe_reduction_fraction'],'.2f')+'% | '+n(s['terminal_pose_RMS_radians'])+' | '+n(s['terminal_face_RMSE_coefficients'])+' |')
    lines+=['','固定探针严格复用同一首个训练batch（8窗）的输入、时间/噪声和前缀随机记录，只有0与240两个状态；它不是监控源片验证损失，更不是三次独立训练。三组通过原学习检查，说明短筛不是未发生更新；不说明已收敛。','',
        'x0固定训练FM损失最低，但其终点姿态误差高于另两组。这是“训练标量更低不保证自历史生成质量更好”的现有反例；它不能单独定位为过拟合、前缀分布偏差、损失权重或某个网络模块的根因。','',
        '## 不能由这些记录推出什么','',
        '- 不能确认240步已经充分训练。没有中间固定验证探针、预先定义的收敛/平台标准或独立训练初始化重复。',
        '- 也不能把最后一轮仍下降解释为“加训必然更好”，或将原短筛失败改标为预算不足。不同配方可能有不同学习速度，但当前只有同预算端点，没有学习速度归一化的质量曲线。',
        '- 不能利用已曝光8源片反复选新步数或最佳checkpoint，再称为独立验证。原0/240终点和质量门不变。','',
        '## 当前主线决定','',
        '保留三组作为**这一个固定240步预算、单训练初始化下的开发负结果及取舍**；不把它升级为架构无效或普遍有害结论，也不以收敛未知为由自动扩训、调权重或重启诊断。当前没有已排队的新GPU/训练任务。若未来另设计确认实验，训练预算/中间独立探针/停止标准及来源隔离须在新输出前明确，不能把本轮事后观察当作已执行的新方案。','',
        '这是一次现有JSON/源码的CPU核验，不重算已有输出，不读取原始数组、模型或封存数据，不写论文正文。', '',
        '[全部loss与输入绑定](learning_budget_qualification_v1.json) · [原三组直接质量结果](../e584_existing_three_arm_comparison_20261021/result_summary_zh.md)','']
    with (out/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    summary=bind(NS+'/result_summary_zh.md')
    notice='> **2026-10-21 E585学习预算边界核验完成**：720条正式更新/3条smoke分离，每轮384窗完整；三组末轮FM均值仍降约10%，但仅有0/240的首训练batch固定探针，收敛与240步充分性未测。原短筛失败不改判，不据此扩训或归因。见[学习与收敛边界]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md').encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    require(b'| E-585 |' not in raw,'Unique existing-log record')
    row='| E-585 | 三组已有训练日志预算核验 | 720正式更新日志/5轮同384窗/0与240固定训练batch探针 | 确有学习，收敛及预算充分性未测；低训练FM不保证低生成姿态误差 | [预算边界](../'+NS+'/result_summary_zh.md) | 非新增训练/收敛证明/扩训放行，不改原负结果 | CPU完成，0GPU/更新，无后续训练队列 |'
    path.write_bytes(raw.replace(b'| E-584 |',row.encode()+nl+b'| E-584 |',1))
    handoff=dict(status='COMPLETE_SAVED_LEARNING_BUDGET_QUALIFICATION',summary_binding=summary,audit_binding=facts_binding,
        original_screens_unchanged=True,convergence_measured=False,training_budget_sufficiency_established=False,
        actual_formal_update_records=720,new_GPU_calls=0,new_updates=0,next_action=facts['next_action'],automatic_extension=False,default_promotion=False)
    save('current_handoff_and_result_v1.json',handoff)
    save('publication_v1.json',dict(source_binding=bind(SELF),summary_binding=summary,handoff_binding=bind(NS+'/current_handoff_and_result_v1.json')))
    print(json.dumps(dict(status=handoff['status'],seconds=facts['CPU_seconds'],epochs_last_change={k:s['last_epoch_main_loss_relative_to_previous'] for k,s in summaries.items()},summary=summary),ensure_ascii=False))


if __name__=='__main__':main()
