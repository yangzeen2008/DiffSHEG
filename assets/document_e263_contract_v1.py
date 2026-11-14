# -*- coding: utf-8 -*-
"""Archive the CPU contract audit and original training-field recovery."""
from pathlib import Path
import base64
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
NS='logs/e263_training_inference_contract_20261013_r2'
RECORD='paper-workbench/records/2026-10-13-training-inference-contract-and-real-train-fields.md'


def bind(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,data):
    target=ROOT/NS/name
    assert not target.exists()
    target.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def insert(path,text,table=False):
    target=ROOT/path
    lines=target.read_text(encoding='utf8').splitlines(True)
    index=next(i+1 for i,line in enumerate(lines) if line.startswith('|---')) if table else 1
    lines.insert(index,text if table else '\n'+text+'\n')
    target.write_bytes(''.join(lines).encode('utf8'))


def document():
    a=json.loads((ROOT/NS/'audit_v1.json').read_bytes())
    t=json.loads((ROOT/NS/'train_fields_receipt_v1.json').read_bytes())
    assert a['status'].startswith('PASS_CPU_') and t['status']=='PASS_EXACT64_ORIGINAL_TRAIN_FIELDS_RECOVERED'
    old=json.loads((ROOT/'logs/e261_open_val_second_seed_20261013/protocol_v1.json').read_bytes())
    checkpoint=next(r['binding'] for r in old['materials'] if r['role']=='checkpoint')
    sources=[bind(x) for x in ('models/flow_matching.py','models/transformer.py','trainers/ddpm_beat_trainer.py',
        'utils/prefix_conditioning.py','utils/temporal_training.py','utils/rotation_contract.py','utils/training_safety.py','datasets/beat.py')]
    plan=dict(status='PROPOSED_REAL_NETWORK_ZERO_UPDATE_GRADIENT_REVIEW_INPUTS_COMPLETE',
        predecessor=bind(NS+'/audit_v1.json'),input_recovery=bind(NS+'/train_fields_receipt_v1.json'),
        original_train_bank=json.loads((ROOT/'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json').read_bytes())['bank'],
        supplement=t['supplement_binding'],sources=sources,checkpoint_expected_historical_binding=checkpoint,
        checkpoint_revalidated_this_turn=False, fixed_seed=263123, fixed_sources='Same E175 four train clips and64 rows; no val-selected windows',
        first_batch=dict(source_indices=[0,1,2,3],window_index=0,target_shape=[4,34,192],sem_shape=[4,34]),
        cases=['cold all-false prefix','GT-known20 diagnostic prefix with original0.02 normalized augmentation'],
        original_training_mix_probability=.2,extreme_prefix_cases_are_diagnostics_not_training_parameter_changes=True,
        objective='Original FlowMatching.training_losses and trainer.backward_G complete joint total with original sem; not an endpoint proxy',
        complete_inputs=['pose from supplement','pose_axis_angle=target[:141]','facial=target[141:]','audio','mel','word from supplement','emo from supplement','sem from supplement','id=speaker','pretrain_aud_feat=hubert'],
        requirements=[
            'Load real checkpoint full encoder strictly with bound original normalization; do not deserialize/run in this CPU audit.',
            'Freeze CPU/CUDA RNG and all condition/noise/time tensors before paired real eager vs recompute replay.',
            'Record train/eval and dropout explicitly. Train-mode BN uses same starting buffers for both branches; snapshot, compare and restore all running buffers after each replay.',
            'Use actual trainer.forward then backward_G for full objective; do not call update with default step_optimizer=True; no optimizer step or gradient clipping before gradient comparison.',
            'Check loss/prediction/tensor gradients and every named parameter gradient for finite status, None/zero and differences. Gesture-only expression gradient zero is expected from detach; joint expression loss supplies its own branch supervision.',
            'Report prefix tensor Jacobian separately from network parameter gradients. This CPU pass does not complete original gradient gates.',
            'Reuse prior actual native owner/watchdog/resource-stop and hash guards; declare bounded runtime/RSS/VRAM before execution, then verify owned processes and handles closed.',
            'One-forward CFM diagnostic is distinct from the existing complete RK4/rolling graph gradient gates; no substitution or automatic training admission.'
        ],runtime_implementation_ready=False,execution_ready=False,authority_issued=False,
        model_calls=0,optimizer_updates=0,training_authorized=False,training_admission='NO_GO',default_solver='RK4/50',
        scientific_gradient_gates='0/2 unchanged',val_tuning=False,formal_margin='NOT_SET')
    save('next_real_gradient_review_design_v1.json',plan)
    brief='固定train64窗的真实前缀/损失支持与归一化复核完成；原缓存语义等缺失字段已补齐，2176帧sem全非零、重建乘数1.1–2.0。GT前缀与自身历史、14帧监督与10帧提交的差距保留为假设，未证根因；网络梯度0/2、默认50/训练NO_GO。'
    body=f'''# R-2026-10-13-105：训练/推理契约与真实训练字段补齐

关联 **E-263 / D-216**，承接[E262残余动作与预览](2026-10-13-open-validation-residuals-and-previews.md)。本轮在CPU执行真实生产前缀、时间权重和旋转统计函数，读取原固定64条train缓存；没有调用学习网络、加载研究权重、GPU计算或优化器更新，没有读取封存预测。本记录是作者自检，不是独立复核或质量准入。

## 实际结论

没有发现CFM时间方向、首窗可见GT或训练归一化的明显错位。训练目标为noise−data，RK4从t=1向0积分，二者时间嵌入均乘1000。对实际训练bank的64窗，动作/面部标准化来源与当前E9配置一致；反归一化最大元素误差分别{a['physical_roundtrip_max_abs']['aa']:.12g}和{a['physical_roundtrip_max_abs']['face']:.12g}，远低于预先规定的1e−6数值容差。它们是输入/算式检查，不是网络学习效果证明。

真实生产函数`make_training_prefix_condition`、`prediction_frame_mask`、`future_derivative_mask`、`anchor_known_prefix`在64条实际train目标上执行。固定seed263123下，原0.2无历史概率的混合样本恰有12条cold、52条conditional；这是一次随机实现，不要求恰等于期望比例，也不据此修改概率。另以p=1/p=0覆盖冷/有前缀两种极端，作为诊断条件，不修改生产配置。

| 契约 | 冷首窗 | 有20帧前缀 |
|---|---|---|
| 模型可见前缀 | 全零、全假mask；训练和推理一致 | 0–19帧的GT加0.02标准化噪声；未来GT不可见 |
| 向量场/x0直接预测监督 | 全34帧 | 20–33，共14帧 |
| 1/2/3阶导数支持 | 33/32/31个stencil | 各14个，以生成端点为准，包含1/2/3个跨边界stencil |
| 本轮实际anchor Jacobian | 自由通道为1 | 已知通道为0、自由通道为1 |
| 连续推理提交 | 第一窗0–29，共30帧 | 20–29，共10帧；下一历史取10–29 |

anchor Jacobian只针对前缀张量工具函数，不是学习网络参数梯度。代码直接调用原函数，没有模拟编码器/采样器或回调替代真实网络。学习网络本轮没有运行，因此真实梯度科学复核仍为0/2。

## 两个明确的训练/推理差距

原训练条件为80% GT-known20（加0.02归一化噪声）和20% cold；实际16窗推理链为1窗cold与15窗自身生成历史。这不仅是cold出现频率20%与6.25%的差异，更涉及条件噪声分布和历史累积误差；不能用这两个比例推导故障率或因果贡献。原函数保证未知未来标签不进入可见prefix，但不保证训练GT历史能覆盖推理自生成历史。

conditional直接监督14帧，其中4帧lookahead占等权预测帧4/14=28.57%；推理不直接提交这些帧，但网络使用整34帧条件，lookahead仍可能影响提交帧。按当前时间权重，条件导数支持的前3个stencil权重8、其余11个权重2，总46；末4帧端点权重8，占8/46=17.39%。这只是conditional时间权重份额，不能称为全部最终损失/梯度占比；关节权重、topk尾部项、样本归一化及损失系数另有作用。cold时间权重仍使用原配置的固定第20帧邻域；未把conditional份额冒充cold或整批份额。

这些配置差距是已有设计，不是本轮确认的新bug。当前证据不足以更改lookahead、历史概率、损失系数或采样步数，更不能按已见val误差挑新的参数。

## 发现并补齐了实际输入缺口

之前的16字段输入包用于推理，缺少正式训练loader原9字段中的pose/word/emo/sem等。当前配置`sem_rep=sem`，trainer的x0 Huber项把target/prediction乘`in_sem+1`；若直接用旧输入包复核完整训练损失，会遗漏该条件。

本轮按E175已经冻结的四来源和64个原cache索引，只读原train LMDB。每条原始payload的SHA/字节数在pickle读取前与旧data card核对，九字段原dtype/shape核对；动作、面部、audio/Mel与speaker转成原loader类型后，与旧bank逐位相同。额外字段单独发布，不改旧NPZ，随后重新读取64条原payload核对全部四个补充字段。不是重建数据集或伪造零sem。

| 新补充字段 | 形状 | 类型 |
|---|---|---|
| pose | 4×16×34×141 | float32 |
| word | 4×16×1 | int32 |
| emo | 4×16×1 | int32 |
| sem | 4×16×34 | float32 |

实际sem全2176帧非零，范围{t['sem_min']:.9f}–{t['sem_max']:.9f}，故x0项中的乘数约1.1–2.0。这里证明选定原缓存字段身份，未从原语义文本重新推导注释正确性；9.77GB完整数据库没有重新做整文件SHA，身份范围为旧manifest+稳定stat/事务号+指定64条payload SHA。数据包缺项已解决，完整网络损失尚未执行，不能把输入完备写成梯度通过。

## 下一项真实网络复核要保留的规则

真实联合模型将表达状态重构后`detach`再条件化姿态。纯姿态目标到表达支路参数的梯度可以为零；联合目标中的表达分支需靠自身损失复核。不能把“所有参数都必须非零”当统一验收标准。

模型含BatchNorm与Dropout。没有optimizer.step仍可能改变train-mode BN运行buffer；真实配对复核必须明确模式、固定RNG，从同一buffer起点运行普通图与重算图，记录并恢复所有buffer。`trainer.update`默认会step，后续诊断应直接调用forward/backward_G并提取梯度，不能误用默认update。

[下一项设计](../../{NS}/next_real_gradient_review_design_v1.json)已绑定源码、原bank及补充字段，先覆盖四来源第一窗的cold/known20完整联合CFM目标。真实权重需要重新核验，运行实现与预算仍未准入；单次CFM诊断也不能替代原完整RK4/滚动图梯度门槛。当前默认RK4/50、训练NO_GO、formal_margin=NOT_SET。

## 执行记录与失败保留

CPU契约审计{a['elapsed_seconds']:.3f}秒，观测峰值RSS{a['peak_observed_RSS_bytes']}字节；字段恢复与二次源复核{t['elapsed_seconds']:.3f}秒。时间/RSS为观测预算检查，非OS硬限制保证。

初版在AST源定位时匹配了trainer和AverageMeter两个`update`，未发布audit；原脚本/冻结协议保留于[E263初次失败记录](../../logs/e263_training_inference_contract_20261013/failed_attempt_v1.json)。r2指定DDPMTrainer_beat类，并直接加载真实BVH layout叶模块，避免dataset包初始化触发无关重依赖。r2实际完成全部数值检查；生产模型/训练器/工具源码未修改。

原件：[冻结CPU协议](../../{NS}/protocol_v1.json)、[真实工具函数审计](../../{NS}/audit_v1.json)、[源函数与行号](../../{NS}/source_evidence_v1.json)、[字段恢复协议](../../{NS}/train_fields_protocol_v1.json)、[64条原字段回执](../../{NS}/train_fields_receipt_v1.json)、[补充输入NPZ](../../{NS}/train_supplement_v1.npz)。
'''
    target=ROOT/RECORD
    assert not target.exists()
    target.write_text(body,encoding='utf8')
    link='records/'+Path(RECORD).name
    insert('paper-workbench/tasks.md','> **2026-10-13 E263训练推理契约/字段补齐**：'+brief+'见[R105]('+link+')。\n\n- [x] P1 执行固定64 train窗真实生产prefix/损失支持/统计一致性审计，并按原64 payload补齐pose/word/emo/sem，完成二次源回读；不把工具张量Jacobian当网络梯度。')
    insert('paper-workbench/experiments.md','| E-263 | 训练/推理契约与原训练字段 | CPU固定64train窗、真实prefix/权重/统计函数；原9字段哈希 | 支持/统计PASS；补充4字段逐位回读，2176帧sem全非零；未运行网络 | [R105]('+link+')、[audit](../'+NS+'/audit_v1.json) | GT/自身历史与14监督/10提交差距是待验假设，非根因；网络梯度0/2 | 输入缺项补齐，下一项真实联合梯度复核，默认50/训练NO_GO |\n',True)
    insert('paper-workbench/records/README.md','| R-2026-10-13-105 | 2026-10-13 | [训练推理契约与真实字段补齐]('+Path(RECORD).name+') | E-263；D-216 | CPU工具检查与原字段完成，实际网络梯度未运行，作者自检 |\n',True)
    insert('paper-workbench/decisions.md','## 2026-10-13 D-216：补齐原训练输入后再复核完整网络梯度\n\n'+brief+' 不用零sem省略正式x0权重，不要求纯姿态目标对表达参数全部非零；真实配对必须固定RNG与BN/dropout模式及buffer起点。单次CFM工具检查不替代RK4梯度门槛。见[R105]('+link+')。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):
        insert(path,'> **2026-10-13 E263训练推理契约/字段补齐**：'+brief+'见[当前记录]('+RECORD+')。')
    print('DOCUMENTED_E263_CONTRACT_AND_ORIGINAL_TRAIN_FIELDS')


def finalize():
    rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        r=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        rows.append(dict(command=command,exit_code=r.returncode,stdout=r.stdout.decode('utf8','replace'),
            stderr=r.stderr.decode('utf8','replace'),stdout_base64=base64.b64encode(r.stdout).decode('ascii'),
            stderr_base64=base64.b64encode(r.stderr).decode('ascii')))
    save('workbench_check_v1.json',dict(rows=rows))
    assert [r['exit_code'] for r in rows]==[0,0,1]
    assert '27 open / 234 done' in rows[1]['stdout'] and 'broken links     : 0' in rows[1]['stdout']
    issues=[x.strip() for x in rows[2]['stdout'].splitlines() if x.strip().startswith('- ')]
    assert issues==['- missing chapter: 致谢','- task board contains 27 open tasks']
    for name in ('protocol_v1.json','train_fields_protocol_v1.json'):
        p=json.loads((ROOT/NS/name).read_bytes())
        for row in p['materials']+p.get('protected',[]): assert bind(row['path'])==row
    t=json.loads((ROOT/NS/'train_fields_receipt_v1.json').read_bytes())
    assert bind(t['supplement_binding']['path'])==t['supplement_binding']
    assert len(t['rows'])==64 and t['second_source_read_all4_fields_bitwise_equal']
    a=json.loads((ROOT/NS/'audit_v1.json').read_bytes())
    assert a['target_windows']==64 and a['learned_network_forward_calls']==0
    assert len(a['support_checks'])==3 and all(x['anchor_Jacobian_exact'] for x in a['support_checks'])
    plan=json.loads((ROOT/NS/'next_real_gradient_review_design_v1.json').read_bytes())
    assert not plan['execution_ready'] and not plan['training_authorized']
    dashboard=ROOT/'paper-workbench/DASHBOARD.md'
    text=dashboard.read_text(encoding='utf8')
    dashboard.write_text(text.replace('# 论文动态总览\n','# 论文动态总览\n\n> **当前E263训练输入字段补齐**：固定64train窗的真实前缀/损失支持与统计核对通过；原sem全2176帧非零、乘数1.1–2.0，已按原payload补齐。训练/推理差距非已证根因；真实网络梯度0/2、默认50/训练NO_GO。见[R105](records/'+Path(RECORD).name+')。\n',1),encoding='utf8')
    save('final_receipt_v1.json',dict(status='COMPLETE_CPU_CONTRACT_AND_REAL_TRAIN_INPUT_RECOVERY',
        members=[bind(p.relative_to(ROOT).as_posix()) for p in sorted((ROOT/NS).iterdir()) if p.is_file()],
        document_binding=bind(RECORD),documenter_binding=bind('assets/document_e263_contract_v1.py'),
        initial_failed_attempt=bind('logs/e263_training_inference_contract_20261013/failed_attempt_v1.json'),
        workbench_open_tasks=27,workbench_done_tasks=234,broken_links=0,manuscript_flags=0,
        thesis_unchanged=True,full_training_fields_recovered=True,model_calls=0,cuda_calls=0,optimizer_updates=0,
        learned_network_parameter_gradients_measured=False,scientific_gradient_completion='0/2 unchanged',
        training_authorized=False,training_admission='NO_GO',independent_review=False))
    print(json.dumps(dict(status='COMPLETE_E263_CPU_AUDIT_FIELD_RECOVERY_ARCHIVE',final=bind(NS+'/final_receipt_v1.json')),ensure_ascii=False))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--document','--finalize')
    document() if sys.argv[1]=='--document' else finalize()
