# -*- coding: utf-8 -*-
"""Publish exact stored-model feasibility and the finite-validation CPU scope."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
SEARCH='logs/e510_thirteen_current_column_feasibility_20261020'
EXTRACT='logs/e511_exact_thirteen_column_affine_witness_20261020'
NS='logs/e512_independent_saved_affine_witness_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def binding(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(path,text):
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)


def main():
    result=read(NS+'/independent_exact_witness_readback_v1.json')
    w=read(EXTRACT+'/exact_affine_coefficient_witness_v1.json')
    search=read(SEARCH+'/CPU_plan_v1.json');discovery=read(SEARCH+'/one_full_conjunction_dual_discovery_v1.json')
    assert result['full_original_primitive_affine_contract_satisfied'] and result['strict_uniform_conjunction_witness']
    assert result['all_seven_original_OR_groups_satisfied'] and not result['failed_original_side_indices']
    scope=dict(status='CPU_PREPARE_SERIALIZED_AFFINE_WITNESS_AND_ONE_FINITE_POINT_VALIDATION_PROTOCOL',
        scope='CPU-only next stage: round the fixed exact witness to the intended coefficient serialization and recheck every original affine side and OR alternative without re-solving; quantify scalar rounding margins; review a single bounded finite-validation construction from the audited E470 parameter bytes plus the fixed thirteen existing directions. Preserve per-direction original raw normalization sign and positive existing orientation. Do not fold the correction into old E461 coefficients as a replacement for starting from the exact E470 bytes. No actual parameter point construction/application, model/GPU call, new gradient, new optimizer, training/default/holdout change or automatic retry in this CPU stage. Any later actual finite point is independently accounted after immutable protocol and resource readiness; existing user time authorization persists.',
        existing_coefficient_binding=binding(EXTRACT+'/exact_affine_coefficient_witness_v1.json'),
        exact_readback_binding=binding(NS+'/independent_exact_witness_readback_v1.json'),
        current_thirteen_column_registry_binding=search['registry_binding'],
        original_execution_plan_binding=search['original_execution_plan_binding'],
        catalog_binding=search['catalog_binding'],current_existing_direction_indices=w['current_existing_direction_indices'],
        current_derivative_error_bounds_certified=False,finite_nonlinear_feasibility_certified=False,
        no_coefficient_resolve=True,new_GPU_calls=0,new_parameter_points=0,optimizer_updates=0)
    write(NS+'/next_CPU_fixed_witness_finite_validation_preparation_scope_v1.json',json.dumps(scope,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    report=f'''# E510–E512：十三方向保存模型已有精确可行系数

同一 E470 点的十三个实测方向 **[6,21,9,20,1,13,2,10,4,22,0,16,3]**，现已找到一组满足保存的原始物理量一阶约束模型的精确系数。独立程序逐项核验 **11970/11970原合取侧、7/7原OR组及其13680个备选**，全部通过，未放宽原界或容差。

这是保存的十三列 Float64 导数模型内的可行性结果，尚非真实网络修正效果。未构造或应用真实参数点；实际质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**。不能将线性模型通过写成真实173/173或质量改善。

## 从数值发现到精确验收

E510按执行前固定的协议，仅调用一次全11970侧 HiGHS 证明乘子LP。它成功结束，数值最优值 **{discovery['objective_float']:.15g}>0**，因此没有输出负余量不可行证明，原阶段如实保留为“未决”，未从数值正值直接推断可行。

E511作为独立后续CPU阶段，使用已保存的14个正支持行，以精确分数消元解一个14维方程组，得到13个仿射系数 a 和统一缩放余量 t：

`s_i + G_i·a = row_scale_i·t`（14个已保存支持行）。

这里的 a 是保存模型的参数方向系数，确实计算了系数；不是损失权重，也没有应用到任何网络参数。该阶段没有第二次LP或重新搜索支持集。

E511保存系数后，逐行完整大分数表超过预设12 MiB单文件上限，按协议停止；这次导出未完成，不作为完整验收。原进程和资源已关闭。E512仅读取已经保存的系数，用独立的“原始界减去仿射物理量”路径重建全部条件，未重新求系数、重跑LP或修改旧记录；逐项精确检查通过后，只导出计数、最差项和流式哈希。

## 完整原界检查结果

精确统一缩放余量 **t≈{result['uniform_scaled_margin_float']:.15g}>0**。全部11970侧满足 `s_i+G_i·a≥row_scale_i·t>0`，最小余量残差精确为0，对应活动等式；14个原始活动等式逐项独立核对一致。

各侧单位不同，这个缩放余量不是动作质量分数、真实参数距离或真实非线性误差预算。它不能直接用于决定步长或宣称有限步安全。

| 当前失败的原侧 | 原条件 | 该保存模型见证的余量（近似） |
|---|---|---:|
'''
    for row in result['all_eleven_current_failed_side_responses']:
        report+='| {} | {} | {:.12g} |\n'.format(row['original_side_index'],row['key'],row['affine_slack_float'])
    report+='''
表内只是保存模型的预测余量，当前真实点的11项失败没有因此消失。六项此前冲突证明中的已通过保护，包括嘴部内部重建精度，也继续作为原约束参与此次完整验收，未被删除。

| 原OR条件 | 满足的备选数 | 全部备选数 | 保存模型判定 |
|---|---:|---:|---|
'''
    for group in result['OR_groups']:
        report+='| {} | {} | {} | 通过 |\n'.format(group['metric'],group['satisfied_alternative_count'],group['candidate_count'])
    report+='''
系数提取没有选择或固定新的 OR 见证。事后遍历每一备选，确认每组至少一个满足原精确条件；并未要求13680个备选同时成立。

## 保存的方向系数

下表仅用于复核，精确值以已绑定的分数文件为准；尚未验收写入Float64/Float32或实际网络参数后的误差。

| 既有方向索引 | 系数近似值（沿既有正朝向） |
|---|---:|
'''
    for index,value in zip(w['current_existing_direction_indices'],w['coefficient_floats']):
        report+='| {} | {:.15g} |\n'.format(index,value)
    report+='''
## 下一步：转入实际修正验证的CPU准备

不再按“没有可行系数”继续补测其余方向。下一CPU阶段先检查固定系数的序列化舍入后，全部原约束和OR是否仍通过，再准备单个实际修正点的构造与验收协议。

后续实际点必须从已核验的 E470 参数字节出发叠加固定13方向，并分别保留原始归一化符号与方向朝向；不能用简单修改旧 E461 构造系数来替代同一起点。需要核验实际参数构造误差和完整原生指标，而非只依赖当前线性预测。

本轮没有GPU、模型、参数微分、实际新参数点或训练；没有修改默认推理、推广检查点、论文正文或读取 sealed holdout。尚未认证真实导数误差，尚未量化有限步非线性及参数舍入误差，没有完整23列当前矩阵。

## 资源与可复查证据

'''
    for stage,ns in (('E510',SEARCH),('E511',EXTRACT),('E512',NS)):
        o=read(ns+'/CPU_owned_outcome_v1.json')
        report+='{}守护全程{:.3f}秒、峰值主存{:.2f} MiB，资源已关闭；{}。\n\n'.format(
            stage,o['owner_seconds'],o['peak_RSS_bytes']/(1<<20),'导出上限停止保留' if o['errors'] else '执行完成')
    report+=f'''本轮总计1次数值证明LP、1次精确线性方程组求解、1次不求解的独立完整验收；三者均单次执行，未自动重跑。

全11970侧检查哈希：`{result['conjunction_exact_check_sha256']}`；全13680个OR备选检查哈希：`{result['OR_exact_check_sha256']}`。记录保存了明确的串行化顺序和格式，可由冻结源码、原界、当前矩阵及已有系数逐项复算。

证据：[E510唯一数值发现](../e510_thirteen_current_column_feasibility_20261020/one_full_conjunction_dual_discovery_v1.json)、[E510未决分类独立核验](../e510_thirteen_current_column_feasibility_20261020/independent_search_classification_v1.json)、[已有精确系数](../e511_exact_thirteen_column_affine_witness_20261020/exact_affine_coefficient_witness_v1.json)、[E511导出停止与清理](../e511_exact_thirteen_column_affine_witness_20261020/CPU_owned_outcome_v1.json)、[完整精确验收](independent_exact_witness_readback_v1.json)、[E512冻结协议](CPU_plan_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一CPU准备范围](next_CPU_fixed_witness_finite_validation_preparation_scope_v1.json)。
'''
    write(NS+'/result_summary_zh.md',report)
    write(SEARCH+'/result_summary_zh.md','# E510：十三方向数值搜索完成，未输出负余量证明\n\n唯一证明LP的数值最优值为正，原阶段保持未决。后续E511提取已保存支持行的精确系数，E512独立完整原界与OR验收通过。见[完整结果及边界](../e512_independent_saved_affine_witness_20261020/result_summary_zh.md)。\n')
    write(EXTRACT+'/result_summary_zh.md','# E511：精确系数保存，逐行导出触发上限停止\n\n一个14维精确方程组已解出13个保存模型的方向系数及正余量。逐行大分数表超过12 MiB上限，原阶段停止并清理，未完整验收。E512仅对已有系数独立检查，没有重算系数或重跑LP。见[后续完整原界验收](../e512_independent_saved_affine_witness_20261020/result_summary_zh.md)。\n')
    notice=('> **2026-10-20 E510–E512十三方向保存模型精确可行见证通过**：已有13系数满足全部11970原合取侧及7组OR/13680备选，'
        f'统一缩放余量约{result["uniform_scaled_margin_float"]:.9g}>0；未放宽原界。'
        '本轮1次证明LP、1次精确方程组，E511大分数导出超12MiB停止后，E512只核验已有系数并通过，未重新求解。'
        '全CPU、资源闭，无真实新点/模型/训练，实际163/173不变；下一CPU准备系数序列化与单点实际验证，不再以缺少可行系数为由补方向。'
        '见[精确可行见证与实际验证边界]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E510–E512十三方向保存模型精确可行见证通过' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes()
    assert b'| E-512 |' not in raw and raw.count(b'| E-509 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[
        '| E-512 | 已有十三系数独立精确验收 | 不重算系数，11970原合取侧、7组OR及13680备选 | 保存物理量一阶模型精确可行，正缩放余量2.916963e-7 | [完整原界可行见证](../'+NS+'/result_summary_zh.md) | 非真实参数点或质量改善，实际163/173不变 | 资源闭，下一CPU准备序列化与单点真实验证 |',
        '| E-511 | 已保存14支持行精确提取 | 一个14维分数方程组，13系数和正余量 | 系数已保存；逐行大分数表超12MiB上限停止，未完整验收 | [保存与停止边界](../'+EXTRACT+'/result_summary_zh.md) | 原阶段不能宣称完整通过 | 资源闭，E512只对已有文件独立验收 |',
        '| E-510 | 十三实测列全原界证明搜索 | 一次固定HiGHS证明LP，无参数坐标变量 | 数值最优值为正，无负余量证书，保留未决 | [数值发现与分类](../'+SEARCH+'/result_summary_zh.md) | 正数值结果不直接证明可行 | 资源闭；后续独立精确见证检查 |']
    path.write_bytes(raw.replace(b'| E-509 |',(nl.join(rows)+nl).encode('utf8')+b'| E-509 |',1))
    print('Published E510-E512 exact saved-model feasible witness and next finite-validation CPU preparation')


if __name__=='__main__':main()
