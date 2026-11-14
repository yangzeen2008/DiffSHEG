# -*- coding: utf-8 -*-
"""Publish scalar rounding proof and a bounded actual-point pipeline design."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e513_serialized_affine_witness_preparation_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def binding(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        f.write(obj if isinstance(obj,str) else json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    return binding(NS+'/'+name)


def main():
    result=read(NS+'/CPU_result_v1.json');contract=read(result['serialized_coefficient_contract_binding']['path'])
    audit=read(NS+'/independent_serialization_construction_readback_v1.json');out=read(NS+'/CPU_owned_outcome_v1.json')
    accepted=read('logs/e512_independent_saved_affine_witness_20261020/next_CPU_fixed_witness_finite_validation_preparation_scope_v1.json')
    original=read(accepted['original_execution_plan_binding']['path'])
    gpu=read('logs/e509_same_point_direction03_20261020/GPU_worker_result_v1.json')
    assert contract['serialized_affine_contract_passed'] and audit['full_serialized_affine_contract_passed'] and not out['errors']
    design=write('one_fixed_correction_forward_design_v1.json',dict(
        status='CPU_REVIEWED_CONSTRUCTION_DESIGN_NOT_A_RUNNABLE_GPU_EXECUTOR',
        exact_E470_base_construction_binding=gpu['construction_binding'],
        base_output_reference_binding=binding('logs/e470_real_fixed_point_20261020_v2/finite_point_outputs_v1.npz'),
        serialized_coefficient_contract_binding=result['serialized_coefficient_contract_binding'],
        helper_binding=audit['helper_source_binding'],current_direction_catalog_binding=accepted['catalog_binding'],
        current_registry_binding=accepted['current_thirteen_column_registry_binding'],
        original_execution_plan_binding=accepted['original_execution_plan_binding'],
        original_runtime_protocol_binding=original['original_runtime_protocol_binding'],
        physical_plan_binding=original['physical_plan_binding'],worker_environment_contract_binding=original['worker_environment_contract_binding'],
        construction='Reconstruct original E470 via unchanged original23 construction, verify original receipt and actual named tensor digest, then add fixed13 binary64 products/sums to those E470 bytes. Keep all8 B1 buffers unchanged. No updated old E461 coefficient vector.',
        existing_direction_indices=contract['current_existing_direction_indices'],existing_orientation=1,
        preserve_each_catalog_raw_normalization_sign=True,fixed_coefficient_bytes_sha256=contract['coefficient_bytes_sha256'],
        raw_and_normalized_direction_full_hashes_required=True,
        source_model_objects_values_versions_execution_state_restoration_required=True,
        maximum_new_unique_parameter_points=1,existing_E470_parameter_reconstructions=1,
        fresh_baseline_forward=False,maximum_corrected_point_rollouts=1,maximum_field_calls_per_network=800,
        maximum_new_JVP_calls=0,maximum_new_VJP_calls=0,optimizer_updates=0,
        mandatory_actual_review=dict(native_metrics=173,canonical_regions=42,original_floors=1440,
            physical_primitives=5985,original_conjunctive_sides=11970,OR_groups=7,OR_alternatives=13680),
        require_actual_original_bounds_without_relaxation=True,
        preserve_comparison_to_E470_and_all_original_gains_and_regressions=True,
        no_proxy_prediction_substitutes_for_actual_native_acceptance=True,
        durable_raw_capture_before_expensive_post_hashes=True,
        owner_seconds=2100,GPU_worker_seconds=1800,GPU_watchdog_seconds=1860,CPU_review_seconds=120,
        minimum_GPU_free_MiB=10240,minimum_host_available_GiB=16,
        STOP_and_owned_distinct_GPU_CPU_Jobs_required=True,automatic_retries=0,
        actual_GPU_executor_generated=False,actual_point_materialized=False,actual_point_quality_evaluated=False,
        scalar_rounding_bound_is_not_parameter_accumulation_or_network_error_bound=True,
        source_only_construction_not_runtime_verified=True,training_authorized=False,
        checkpoint_promotion_authorized=False,sealed_holdout_read=False,
        original_user_time_authorization_retained=True))
    write('next_CPU_owned_fixed_correction_pipeline_scope_v1.json',dict(
        status='PREPARE_ONE_OWNED_FIXED_CORRECTION_FORWARD_AND_NATIVE_CPU_REVIEW',
        scope='Build/review the complete owned single-forward executor and original173/42/1440/11970/OR CPU review from the fixed E513 binary64 coefficients and reviewed E470-start helper. Retain the original runtime/bootstrap/environment and source restoration. Verify actual construction, predicted-output references and native gate wiring; no new scalar solve, step choice, gradient or training. This CPU preparation does not call the model or materialize a parameter point. After complete readiness, one independently accounted actual GPU point may proceed under existing time authorization and fresh resource gates; do not ask time permission again or automatically retry a consumed attempt.',
        input_bindings=[design,result['serialized_coefficient_contract_binding'],binding(NS+'/independent_serialization_construction_readback_v1.json'),
            binding(NS+'/CPU_owned_outcome_v1.json'),accepted['original_execution_plan_binding'],audit['helper_source_binding']],
        construction_design_binding=design,serialized_coefficients_fixed=True,new_GPU_calls=0,new_parameter_points=0))
    report=f'''# E513：固定系数Float64序列化通过，实际点构造方案已固定

E512的13个精确系数已按原Double执行链路序列化为 **Float64 / IEEE754 binary64**，JSON往返后104个系数字节完全相同。用这组固定序列化系数重新检查 **11970/11970原合取侧和7/7 OR组（逐项遍历13680备选）**，全部通过，未重求系数或放宽原条件。

独立程序从IEEE符号位、指数和尾数直接解码精确分数，以“原精确预测＋系数舍入扰动”复算，与主程序直接代入序列化系数得到的逐项哈希完全一致。

## 严格系数舍入预算

设精确系数为a、实际序列化系数为â，对每个原侧使用精确界：`|G·(â−a)|≤Σ|G_j|·|â_j−a_j|`，再除以原固定行缩放。

- 最大缩放系数舍入损失上界：**{contract['maximum_scaled_rounding_loss_bound_float']:.15g}**。
- 保证剩余的统一缩放余量：**{contract['guaranteed_retained_scaled_margin_float']:.15g}>0**。
- 全部原侧的实际最小缩放余量：**{contract['actual_minimum_scaled_slack_float']:.15g}**，不小于上述保证值。
- 固定104字节系数SHA：`{contract['coefficient_bytes_sha256']}`。

该界只覆盖13个标量系数的Float64序列化，**不覆盖参数逐项乘法、累加、最后加法或真实网络非线性误差**。它不是新的科学容差，也不是质量分数；不能凭这个界接受实际参数点。

| 原OR组 | 满足备选数 | 全部备选数 |
|---|---:|---:|
'''
    for group in contract['OR_groups']:
        report+='| {} | {} | {} |\n'.format(group['metric'],group['satisfied_count'],group['candidate_count'])
    report+=f'''
## 实际修正点的构造方案

新增构造源码 `assets/fixed_E470_affine_correction_e513_v1.py` 已编译并完成独立源码复核；**本轮没有调用构造函数，尚非完整可运行GPU执行器**。

1. 用未改动的原23方向顺序构造重建E470，核对原构造收据及实际GPU参数命名摘要，确认起点参数字节。
2. 保持原始方向归一化符号，按固定当前列顺序 `[6,21,9,20,1,13,2,10,4,22,0,16,3]` 计算各Float64系数乘积与顺序累加，最后加到已验证的E470参数字节。不得改写旧E461系数来替代这个起点。
3. 逐项核验13个原始梯度图的完整SHA、命名摘要、归一化摘要、文件身份与EOF，保留全部8个B1缓冲区；临时新参数摘要独立读回，不写检查点或更新源模型。
4. 后续只允许一个实际修正点的完整前向，复用已核验E470起点输出，不重跑起点；每网络800场求值，无新JVP/VJP、优化器或自动重试。
5. 实际输出落盘后，以原173指标、42区域、1440下限、5985物理量、11970原侧及7组OR/13680备选完整复核，并核验源状态恢复与GPU/CPU原进程、Job、句柄释放。

源码准备保留了参数乘加损失和丢失微小增量的诊断字段，但不会将这些浮点诊断写成严格参数误差证书。

## 进度与下一步

CPU主复核{result['CPU_seconds']:.3f}秒，守护全程{out['owner_seconds']:.3f}秒，峰值主存{out['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job和物理句柄均已核验关闭。独立审核未启动模型、GPU或子进程。

本轮没有新参数点、系数求解、参数微分或训练。真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，原增益和退化保留；未编辑论文正文、默认推理、检查点，未读 sealed holdout。

下一步将已有构造函数接入完整的单点前向执行器和原生指标复核链路，完成CPU启动前检查后，在资源达标时执行独立实际单例。用户既有时间授权继续有效，无需再次询问分钟数。本轮完成的是系数舍入验收和构造方案，没有宣称实际修正点已通过或完整执行器已就绪。

证据：[固定序列化系数与逐项界](serialized_coefficient_contract_v1.json)、[独立IEEE与原界复算](independent_serialization_construction_readback_v1.json)、[冻结CPU方案](CPU_plan_v1.json)、[单个实际前向设计](one_fixed_correction_forward_design_v1.json)、[下一CPU接线范围](next_CPU_owned_fixed_correction_pipeline_scope_v1.json)、[CPU资源清理](CPU_owned_outcome_v1.json)。
'''
    write('result_summary_zh.md',report)
    notice=('> **2026-10-20 E513固定13系数Float64序列化验收完成**：JSON往返104字节不变，独立IEEE解码与精确扰动复算11970原侧及7组OR/13680备选全部通过；'
        f'系数舍入损失上界{contract["maximum_scaled_rounding_loss_bound_float"]:.6g}、保证缩放余量{contract["guaranteed_retained_scaled_margin_float"]:.9g}>0。'
        '已固定从E470实际参数字节叠加修正的构造源码与单前向方案；源码未运行、完整GPU执行器未就绪。'
        '全CPU资源闭，真实163/173不变，无新点/求解/训练；下一CPU接入完整执行器及原生复核。'
        '见[系数舍入与实际构造边界]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E513固定13系数Float64序列化验收完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-513 |' not in raw and raw.count(b'| E-512 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-513 | 固定13系数Float64序列化及实际点构造准备 | IEEE字节独立解码、精确系数扰动界、全部原侧和OR | 11970/11970与7/7通过，系数舍入缩放损失≤1.731e-18 | '
        '[舍入验收与构造方案](../'+NS+'/result_summary_zh.md) | 未覆盖参数累加或网络误差，未构造真实点，实际163/173不变 | 资源闭；下一CPU接入完整单前向执行器 |')
    path.write_bytes(raw.replace(b'| E-512 |',(row+nl).encode('utf8')+b'| E-512 |',1))
    print('Published E513 scalar rounding certificate and fixed E470-start construction design')


if __name__=='__main__':main()
