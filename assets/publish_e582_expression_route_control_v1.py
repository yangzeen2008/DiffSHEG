# -*- coding: utf-8 -*-
"""Publish a real CPU control validation and one non-runnable matched next protocol."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as old
p=old.p
NS='logs/e582_expression_route_CPU_20261021'
SELF='assets/publish_e582_expression_route_control_v1.py'


def main():
    p.c.framework_free()
    handoff=p.read(NS+'/completed_CPU_handoff_v1.json')
    p.check(handoff['result_binding']);p.check(handoff['owned_outcome_binding'])
    result=p.read(handoff['result_binding']['path']);owned=p.read(handoff['owned_outcome_binding']['path'])
    p.require(result['status']=='PASS_REAL_FULL_NETWORK_CPU_EXPRESSION_INPUT_ABLATION' and owned['resources_closed'] and not owned['errors'],'Actual full CPU pass and closure')
    p.require(result['parameters']==156042224 and result['real_network_forwards']==15 and result['optimizer_updates']==0,'Full real network with no updates')
    prior=p.read(p.PLAN);gpu=p.read(p.RUN+'/GPU_result_v1.json');score=p.read(p.RUN+'/CPU_score_result_v1.json')
    p.require(result['full_state_hash_before']==result['full_state_hash_after']==gpu['common_initial_hash'],'Exact common model-state bytes with completed E580')
    baseline=[]
    for b in score['case_bindings']:
        row=p.read(b['path'])
        if row['recipe']=='velocity':
            p.check(b);baseline.append(b)
    p.require(len(baseline)==32,'Reuse every velocity source/seed/endpoint score')
    # The live production files, not the experimental module, remain the original E580 versions.
    production_paths=('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py',
                      'utils/prefix_conditioning.py','utils/temporal_training.py','utils/training_safety.py')
    original={b['path']:b for b in prior['source_bindings']+prior['input_bindings']}
    for name in production_paths:
        p.require(name in original,'Original source is bound '+name);p.check(original[name])
    protocol=dict(status='FROZEN_SINGLE_NEW_ARM_RESEARCH_PROTOCOL_NOT_RUNNABLE',
        research_question='At this fixed exposed-development training budget, does the existing detached velocity expression input improve gesture quality over removing all51 expression-to-gesture input lanes?',
        selection_history='Question and velocity reference selected after observing E580/E581; not an untouched confirmatory test or preregistration of the already observed velocity outcomes.',
        treatment=dict(reference='enabled',candidate='zero',base_recipe='velocity',
                       intervention='Zero all51 direct expression condition inputs at all34 frames immediately before gesture conditioning concatenation. Leave real expression output computation, original audio, own-modality prefix context, all parameter tensors and trainer objectives present.',
                       own_face_prefix_preserved=True,own_gesture_prefix_preserved=True,
                       expression_to_gesture_known_prefix_information_removed=True,
                       limitations='Controls the whole direct expression input, including known-prefix expression information. It does not isolate only unknown future expression, signal formula, directional architecture, detach or parameter-count/effective-capacity equivalence.'),
        parameters=156042224,original_production_source_bindings=[original[n] for n in production_paths],
        experimental_source_binding=p.bind('assets/e582_expression_input_ablation_v1.py'),
        CPU_validation_binding=p.bind(NS+'/CPU_result_v1.json'),
        reference=dict(recipe='velocity',GPU_result_binding=p.bind(p.RUN+'/GPU_result_v1.json'),
                       original_score_binding=p.bind(p.RUN+'/CPU_score_result_v1.json'),all_32_score_bindings=baseline,
                       common_initial_state_binding=gpu['common_initial_state'],common_initial_tensor_hash=gpu['common_initial_hash'],
                       reuse_reason='Production sources unchanged; experimental enabled path bitwise identical on CPU; same full initial tensor-state hash. GPU first-input/RNG/optimizer setup equivalence remains mandatory before accepting reuse.'),
        existing_training_bank_binding=prior['banks']['training'],existing_generation_bank_binding=prior['banks']['monitor_generation'],
        existing_scoring_bank_binding=prior['banks']['monitor_scoring'],schedule_binding=prior['schedule_binding'],
        base_configuration_binding=prior['variant_bindings'][1],source_roles='Same24 exposed training sources and8 fixed exposed development monitor sources. No new reserved/test/holdout data.',
        training=dict(new_arm='zero',initialization='Exact original common initial model state; empty fresh Adam, no terminal checkpoint continuation',
                      step_seeds='100000+step',initialization_seed=2468,steps=240,batch_size=8,discarded_smoke_updates=1,
                      new_optimizer_updates_including_smoke=241,epochs=5,
                      all_other_objectives_and_order_unchanged=True,first_real_draw_receipts_must_match_original_reference=True),
        generation=dict(endpoints=[0,240],seed_bases=[144123,244123],clips=8,window_count=4,window_frames=34,
                        own_history_frames=20,committed_frames=60,solver='RK4',steps=50,
                        new_cases=32,new_full_network_forwards_including_training_probes_and_smoke=3443,
                        GT_history=False,smoothing=False,postprocessing=False),
        evaluation=dict(new_cases=32,reused_reference_cases=32,all_native_metrics_per_case=173,all_physical_values_per_case=5985,
                        averaging='Two seeds nested within source, then equal eight-source averaging; no source/seed selection',
                        primary='Enabled/zero terminal pose RMS ratio <=0.95 to support a useful conditioning advantage in this development short screen',
                        guards='Enabled/zero face RMSE <=1.02 and each of four physical activity log-distance ratios <=1.05; numerical zeros unresolved rather than epsilon-passed',
                        learning='New zero arm finite nonzero updates and lower fixed training probe at step240 vs step0; existing velocity learning gate retained',
                        stopping='A fail or inconclusive result does not trigger larger training, a new threshold, clip exclusion or a different winning endpoint.',
                        no_causal_scope_beyond_controlled_full_route=True,no_generalization_or_significance_claim=True),
        proposed_resource_budget=dict(owner_seconds=1200,GPU_phase_seconds=900,CPU_seconds=180,cleanup_reserve_seconds=120,
                                      hard_new_forward_cap=3500,host_available_before_model_bytes=10<<30,GPU_free_before_model_bytes=9<<30,
                                      worker_host_RSS_cap_bytes=8<<30,GPU_allocated_cap_bytes=6<<30,GPU_reserved_cap_bytes=8<<30,export_cap_bytes=2<<30),
        readiness=dict(implementation_CPU_verified=True,GPU_equivalence_checked=False,new_training_driver_ready=False,new_64_case_comparison_scorer_ready=False,
                       owned_executor_preflight_for_this_protocol=False,training_ready=False,launch_command=None),
        next_task='Implement the one-new-arm GPU training/capture and existing32+new32 scorer together, with bounded owner/STOP/cleanup checks; then resource-admit this fixed experiment, without asking again about duration.',
        current_new_GPU_calls=0,current_new_training_updates=0,default_promotion=False)
    protocol_binding=p.save(ROOT/NS,'single_new_arm_no_expression_protocol_v1.json',protocol)
    lines=['# E582：真实“无表情条件”对照入口已通过CPU验证','',
        '**完整原网络156,042,224参数、真实训练记录、15次CPU前向已完成，耗时'+format(owned['owner_seconds'],'.3g')+'秒，worker主存峰值'+format(result['peak_RSS_bytes']/(1<<30),'.3f')+'GiB。GPU调用、参数反传、优化器更新均为0；原进程、Job和句柄已清理并独立核对退出。**','',
        '## 已落实的对照','',
        '新增独立实验类，严格绑定原`models/transformer.py`的SHA，只在表情条件拼接进手势分支前插入一个51通道置零分支。未修改生产模型、训练器、默认配置或旧冻结证据；继承原初始化和模式恢复的完整forward。启用或置零必须显式选择，DDPM路径不在本实验支持范围。','',
        '| 真实CPU检查 | 结果 |','|---|---|',
        '| x0/velocity × 冷启动/20帧前缀四组合，启用实验入口与原生产方法 | 全输出和手势实际收到的表情条件逐位一致 |',
        '| 关闭通路 | 手势实际收到的51通道全为0，包括前缀 |',
        '| 改变表情状态及表情自己的已知前缀 | 关闭时手势输出逐位不变，表情分支仍响应；启用时手势仍响应 |',
        '| 改变真实音频及预训练音频特征 | 关闭时手势仍响应，未把网络整体变成常数输出 |',
        '| 两种公式均置零 | 输出逐位一致 |',
        '| 完整参数/缓冲区、梯度、CUDA | 前后state哈希相同；全部参数grad为空；CUDA未初始化 |','',
        '观测钩子只读取真实手势模块的输入，没有替代模块、伪造回调输出或缩小网络。这里的表情/音频扰动仅用于验证接线隔离，不能当作真实生成质量干预结果。','',
        '参数数量保持相同，但不能声称有效容量和梯度相同：置零后该输入不能携带样本信息，相应权重收到的输入梯度路径会变化，这正是本对照的一部分。表情自己的前缀、手势自己的前缀仍保留；被移除的是**整条直接跨模态输入**，包含已知前缀的表情信息。','',
        '## 接下来的一个具体实验','',
        '问题改为：固定训练预算下，现有velocity表情条件通路是否优于不提供这条输入？这与已完成的x0/velocity完整配方短筛不同，不把其负结果重新标成通过。','',
        'CPU核对发现本次全新初始化的完整tensor-state哈希与E580初态精确一致，且原生产模型/FM/训练器/目标源码未改变。因此协议优先复用E580已完成的velocity参考32例及初态，只新增zero一臂：240步正式更新加1步丢弃smoke，共241更新；预期3443次完整前向，新增32例生成/评分，原参考32例全部保留。未来执行还必须核对真实GPU起点、第一批输入/RNG和空Adam状态；有任何不匹配就停止，不能冒充匹配对照。','',
        '仍用同24训练源片、8监控源片、两个种子、同固定顺序/目标/终点、自历史RK4/50，无后处理。质量要求事前固定为enabled/zero姿态RMS≤0.95，脸部≤1.02、四组活动距离各≤1.05；它只是该已曝光开发集上的短筛。源片、随机种、终点不重新挑选。新的总owner拟定1200秒，GPU900秒、CPU180秒、清理120秒；实际成本未知，不作加速结论。','',
        '**现在通过的是独立入口的真实CPU接线验证，尚不是训练就绪。** 新单臂训练/生成执行器、复用32+新32的评分接线及本协议的现场停止准入尚待一次性补齐；本轮未启动新GPU或训练。下一步将这些接线合并完成，不重复旧配方训练，也不再询问启动时长。','',
        '该假设及velocity参考是在看过E580结果之后选择的，属于后续开发探索；8源片已曝光，不能称独立确认集。该对照将来即使通过，也仅支持这一完整输入通路的收益，不证明x0公式、detach、方向结构或首创性。','',
        '[真实CPU结果](CPU_result_v1.json) · [执行与清理](CPU_owned_outcome_v1.json) · [单新臂协议](single_new_arm_no_expression_protocol_v1.json) · [原短筛结果](../e581_saved_pilot_tradeoff_20261020/result_summary_zh_v2.md)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as stream:stream.write('\n'.join(lines))
    summary=p.bind(NS+'/result_summary_zh.md')
    notice='> **2026-10-21 E582无表情输入对照CPU实跑通过**：完整1.56亿参数、真实记录15前向、7.5秒/约0.98GiB，启用与原模型逐位一致，置零确实隔离表情→手势且音频/表情分支仍活跃；0GPU/反传/更新、资源闭。下一合并补齐单新臂训练/32+32评分与停止接线；旧velocity参考复用，尚未训练就绪。见[真实实现与协议]({link})。'
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
        line=notice.format(link=('../' if name.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md').encode()+nl+nl
        if name=='PROGRESS.md':raw=line+raw
        else:
            cut=raw.index(nl)+len(nl);raw=raw[:cut]+nl+line+raw[cut:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/tasks.md';raw=path.read_bytes()
    stale='- 当前执行队列为空：不重启E580，不延长本次短训，不回到已停止的局部扩方向路线。以下带日期的进展提示均保留为历史记录，不是仍待执行的指令。'
    current='- E580短训已结束，不重启或延长。E582已真实CPU验证无表情输入对照；当前唯一下一项是合并补齐该单新臂训练/生成、原32+新32评分和停止接线，尚未启动GPU或训练。下方历史“下一步”不作为新的执行队列。'
    p.require(raw.count(stale.encode())==1,'Replace exactly the previous current queue statement')
    path.write_bytes(raw.replace(stale.encode(),current.encode(),1))
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl=b'\r\n' if b'\r\n' in raw else b'\n'
    p.require(b'| E-582 |' not in raw,'Unique CPU implementation record')
    row='| E-582 | 无表情输入对照真实CPU验证 | 完整原模型/真实记录/仅跨模态51通道置零/15前向 | 全部接线隔离通过、同156042224参数、0GPU/反传/更新、资源闭 | [实现与单新臂协议](../'+NS+'/result_summary_zh.md) | 工程接线非生成质量；未证明条件通路有效或公式收益 | CPU完成；下一合并新单臂与32+32评分接线，未训练就绪 |'
    path.write_bytes(raw.replace(b'| E-581 |',row.encode()+nl+b'| E-581 |',1))
    p.save(ROOT/NS,'current_handoff_and_result_v2.json',dict(status='CPU_CONTROL_VERIFIED_NEXT_SINGLE_NEW_ARM_PIPELINE',
        summary_binding=summary,protocol_binding=protocol_binding,CPU_result_binding=handoff['result_binding'],
        original_worker_exit=handoff['original_worker_exit'],resources_closed=True,training_ready=False,
        next_task=protocol['next_task'],new_GPU_calls=0,new_training_updates=0,default_promotion=False,
        original_E580_scientific_status='PILOT_NOT_PROMISING'))
    p.save(ROOT/NS,'publication_v1.json',dict(status='PUBLISHED_E582_REAL_CPU_CONTROL',source_binding=p.bind(SELF),summary_binding=summary,
        handoff_binding=p.bind(NS+'/current_handoff_and_result_v2.json'),protocol_binding=protocol_binding))
    p.c.framework_free();print(json.dumps(dict(status='PUBLISHED_E582_REAL_CPU_CONTROL',summary=summary),ensure_ascii=False))


if __name__=='__main__':main()
