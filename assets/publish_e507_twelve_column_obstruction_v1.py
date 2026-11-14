# -*- coding: utf-8 -*-
"""Publish the verified twelve-column CPU obstruction and original lineages."""
from pathlib import Path
from fractions import Fraction as F
import json

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e507_twelve_current_column_feasibility_20261020'


def main():
    read = lambda n: json.loads((ROOT / NS / n).read_bytes())
    result = read('CPU_result_v1.json')
    proof = read('exact_full_conjunction_twelve_current_columns_obstruction_v1.json')
    audit = read('independent_full_conjunction_certificate_readback_v1.json')
    outcome = read('CPU_owned_outcome_v1.json')
    scope = read('next_CPU_existing_direction_preparation_scope_v1.json')
    assert result['new_solver_calls'] == 1 and not outcome['errors'] and outcome['resources_closed']
    assert audit['exact_column_residuals'] == ['0'] * 12
    assert audit['currently_passed_sides_in_proof'] == [14,29,72,98,111,156]
    assert result['next_existing_direction_index'] == 3 and scope['selected_existing_direction']['direction_sign'] == 1
    labels = {14:'0–10帧右指能量上限',19:'10–20帧嘴部能量下限',25:'10–20帧左臂能量下限',
        29:'10–20帧右臂能量下限',33:'20–30帧整体面部能量下限',60:'30–40帧右臂能量上限',
        72:'40–50帧左臂能量上限',98:'0–60帧嘴部整段能量上限',111:'0–60帧右指整段能量下限',
        156:'嘴部内部面部重建MSE上限',258:'左指内部姿态MSE上限',262:'右指内部姿态MSE上限',
        8627:'第27帧eyeLookDownRight原坐标下限（零基索引）'}
    report = '''# E507：十二方向模型仍不可行，嘴部重建保护参与十三侧冲突

同一 E470 参数点的十二个实测方向 **[6,21,9,20,1,13,2,10,4,22,0,16]**，在保存的一阶模型内仍不能同时满足全部原条件。一次完整原合取条件 CPU 证明搜索得到十三侧精确冲突，独立整数余子式和六项原生指标来源复核通过。

证明包含七项当前失败条件和六项已通过保护，其中包含嘴部内部面部重建 MSE。若将所列七项失败条件的仿射余量全部修复为非负，所列六项已通过保护至少一项必须失效。未指定哪一项，也不表示六项都会退化。这将重建精度与动作幅度同时纳入局部可行性约束，尚不能认定嘴部重建是唯一障碍。

## 原条件覆盖与证明

全部173原生指标、5985物理量、11970精确保护侧以及7组 OR / 13680备选，均从十二次真实采集文件读回并核对原界、当前值和响应。未用旧锚点的未测方向填充当前矩阵，没有修改原保护界或改选 OR 见证。

本轮仅调用一次预先固定的 CPU 线性规划，搜索非负证明乘子；参数坐标变量为0。数值支持集在原未缩放条件上经 Fraction 精确消元细化。实际计数：**1次证明求解、0个新参数点、0次训练更新**。

| 原侧编号 | 原保护项 | 当前状态 | 证明乘子（近似） | 当前原侧余量 |
|---|---|---|---:|---:|
'''
    for row in proof['rows']:
        side = row['original_side_index']
        report += '| {} | {} | {} | {:.12g} | {:.12g} |\n'.format(side, labels[side],
            '失败' if row['failed'] else '通过', row['proof_multiplier_float'], float(F(row['current_exact_slack'])))
    report += f'''
十三个乘子严格为正且精确和为1；十二列加权导数精确全为0，加权基准余量为 **{proof['weighted_base_slack_float']:.15g}<0**。因此十三项仿射余量不可能同时非负。原合取条件的这个必要子集已经矛盾，任何 OR 扩展也不能消除矛盾；本证明未使用人为参数系数半径。

证明乘子不是损失权重、修正系数或推荐步长。各侧单位不同，加权值不是质量分数；不同轮次证明的乘子、负余量大小和保护项数量不能用于比较质量改善。

## 六项已通过保护的原生来源

| 原侧 | 原保护项 | 当前原生值 | 原上限 | 当前原生余量 |
|---|---|---:|---:|---:|
'''
    for row in audit['passed_native_lineages']:
        side = row['original_side_index']
        report += '| {} | {} | {:.17g} | {:.17g} | {:.12g} |\n'.format(side, labels[side],
            row['current_native_value'], row['original_native_cap'], row['current_native_margin'])
    report += '''
14、72、98的能量上限来自原幅度上限的精确平方；29、111的能量下限来自原幅度下限的精确平方。156直接来自嘴部内部面部重建 MSE 的原上限，当前值也与原生指标一致。六项原生上限均未改变。

若所列七个失败侧的仿射余量均修复为非负，六项已通过侧的加权仿射余量之和必须不大于上述严格负值，因此至少一项变负。不能指定某项必然失效；混合单位的加权值也不是任何单项真实退化下界。当前通过的嘴部重建保护被纳入联合证明，不表示它必然受损。

## 独立复核与资源

独立程序从原界和当前值重建十三行十二列矩阵，正向清除行分母，以整数 Bareiss 算法计算十三个12×12有符号余子式并逐次检查精确整除；恢复缩放和归一化后，乘子与主程序完全一致，十二列精确零残差和严格负基准余量成立。五项幅度来源、一个直接重建 MSE 来源及23个旧方向优先级也独立复核通过。

执行前固定的数值发现协议：SciPy1.13.1 / HiGHS双单纯形，20秒/10000迭代上限，原始及对偶容差1e−9，最多一次调用。数值容差只用于发现支持集，最终结论依靠原精确条件。
'''
    report += f'''
CPU工作进程{result['CPU_seconds']:.3f}秒，守护全程{outcome['owner_seconds']:.3f}秒，峰值主存{outcome['peak_RSS_bytes']/(1<<20):.2f} MiB。原CPU进程、Job及物理句柄已独立复核关闭；本轮无GPU、模型调用或新参数微分。

## 下一步与证据边界

剩余11个既有方向中，按新证明的旧锚点绝对投影，优先准备 **第3方向：嘴部接缝面部重建梯度**（`component_mse/face_reconstruction/seam/mouth_jaw`）。原始归一化符号及已有方向朝向均为+1，归一化常数0.21668186070791912；[下一CPU准备范围](next_CPU_existing_direction_preparation_scope_v1.json)已固定。旧投影只用于测量排序，当前响应未知，不能保证打破新冲突或使全部条件可行。本轮未执行下一准备或GPU任务。

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧及既有增益和退化均保留，没有新点质量改善。精确性只针对保存的 Float64 十二列导数和原精确界；尚未认证真实导数误差，也未取得全部23个方向的当前矩阵。本结果不代表真实非线性网络全局或有限步无解。

未修改默认推理、检查点、论文正文，未读取 sealed holdout。

证据：[十三侧精确证明](exact_full_conjunction_twelve_current_columns_obstruction_v1.json)、[独立余子式与六项原生来源](independent_full_conjunction_certificate_readback_v1.json)、[冻结CPU协议](CPU_plan_v1.json)、[唯一数值搜索](one_full_conjunction_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[剩余方向排序](remaining11_old_projection_measurement_selection_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:
        f.write(report)
    notice = ('> **2026-10-20 E507十二方向完整原保护CPU分析完成**：一次全11970侧证明乘子LP、独立整数余子式和六项原生来源复核，'
        '得到十三侧精确冲突；十二列加权导数全0、余量−3.131242e−6。修复所列七失败侧，六项已通过保护至少一项在存储一阶模型内失败，含嘴部内部重建MSE；未指定单项，非全局或有限步无解。'
        'CPU3.328秒、资源闭，真实163/173不变；1次证明求解，无GPU/新点/训练。下一CPU准备第3方向（嘴部接缝面部重建梯度）。'
        '见[十三侧证明与六项原保护]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file; raw=path.read_bytes()
        assert 'E507十二方向完整原保护CPU分析完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n'
        link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md': raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes()
    assert b'| E-507 |' not in raw and raw.count(b'| E-506 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-507 | E470当前十二列完整原界CPU分析 | 一次全11970侧证明乘子LP、独立整数余子式和五幅度/一重建MSE来源 | '
        '十三侧精确冲突：修复七失败侧，六项已通过保护至少一项在存储模型内失败，含嘴部内部重建MSE | '
        '[十三侧证明与六项原保护](../'+NS+'/result_summary_zh.md) | '
        '非真实网络全局或有限步无解，163/173不变 | 资源闭，1次证明求解，无GPU/新点/训练；下一CPU准备第3方向 |')
    path.write_bytes(raw.replace(b'| E-506 |',(row+nl).encode('utf8')+b'| E-506 |',1))
    print('Published E507 exact twelve-column obstruction and six original passed guards')


if __name__ == '__main__':
    main()
