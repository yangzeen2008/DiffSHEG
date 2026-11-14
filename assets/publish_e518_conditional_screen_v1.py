# -*- coding: utf-8 -*-
"""Publish one conditional CPU screen and prepare, but never execute, E519."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e518_empirical_reserve_screen_v1 as p
from assets.finalize_e431_screen23_v1 import closed
NEXT='assets/execute_e519_exact_reserve_witness_v1.py'
FUTURE='logs/e519_exact_empirical_reserve_witness_20261020'


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_positive_support_readback_v1.json');out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    discovery=p.read(result['discovery_binding']['path'])
    for b in plan['input_bindings']:p.p.verify(b)
    p.c.require(result['status']=='UNDECIDED_NO_EXACT_CONDITIONAL_PROOF' and result['certificate_binding'] is None
                and audit['positive_dual_feasible_value_is_only_upper_bound_on_minimum']
                and not audit['conditional_affine_feasibility_certified'] and not audit['parameter_coefficients_computed']
                and not out['errors'] and closed(out['owned_cleanup']) and not (ROOT/FUTURE).exists(),
                'One screen concluded without feasibility or new coefficients; future stage not run')
    tree=ast.parse((ROOT/NEXT).read_text(encoding='utf8'));compile(tree,NEXT,'exec')
    calls=[n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    p.c.require(calls.count('solve')==1 and 'linprog' not in calls,'Future one exact system and no numerical LP')
    bind=lambda path:p.c.snapshot(path)['binding']
    more=[p.NS+'/'+n for n in ('CPU_plan_v1.json','CPU_result_v1.json','CPU_owned_outcome_v1.json',
          'one_conditional_reserve_dual_discovery_v1.json','independent_positive_support_readback_v1.json')]
    more += [NEXT,'assets/verify_e511_exact_affine_witness_v1.py','assets/audit_e518_positive_conditional_screen_v1.py']
    inputs={b['path']:b for b in plan['input_bindings']}
    for path in more:inputs[path]=bind(path)
    future=dict(status='PREPARED_ONE_EXACT_CONDITIONAL_AFFINE_COEFFICIENT_PROPOSAL_NOT_EXECUTED',
        input_bindings=list(inputs.values()),source_binding=bind(NEXT),screen_plan_binding=bind(p.NS+'/CPU_plan_v1.json'),
        discovery_binding=result['discovery_binding'],positive_support_binding=bind(p.NS+'/independent_positive_support_readback_v1.json'),
        CPU_readiness_outcome_binding=bind(p.NS+'/CPU_owned_outcome_v1.json'),
        original_execution_plan_binding=plan['original_execution_plan_binding'],
        fixed_support_indices=discovery['support_indices'],CPU_worker_seconds=90,CPU_owner_seconds=110,
        CPU_RSS_cap_bytes=1<<30,automatic_retries=0,exact_linear_systems=1,coefficient_proposals=1,
        numerical_solver_calls=0,GPU_calls=0,model_calls=0,actual_parameter_points=0,actual_output_points=0,optimizer_updates=0,
        empirical_reserve_error_bound_certified=False,actual_network_feasibility_claim=False,
        protocol=dict(unknowns='13 coefficients and one common scaled conditional slack',
            equations='fixed fourteen rows: reserved_base+G*a-original_row_scale*t=0',
            exact_solver='stdlib Fraction Gauss-Jordan with all active equalities read back exactly',
            acceptance='all11970 conditional sides and all7 OR groups with13680 alternatives at exact and serialized coefficients',
            serialization='one JSON Float64 vector packed as little-endian13d; rigorous exact scalar-rounding loss bound',
            exclusions='no LP, support change, line search, rescale, parameter construction, model or derivative calls',
            independent_review='required before any candidate admission; a conditional witness is not actual-network success'))
    fb=p.save('prepared_one_CPU_exact_reserve_witness_plan_v1.json',future)
    p.save('next_one_CPU_exact_reserve_witness_scope_v1.json',dict(
        status='NEXT_STAGE_PREPARED_NOT_EXECUTED',prepared_plan_binding=fb,
        input_bindings=[fb]+list(inputs.values()),
        execution='Explicit future --run only; not called by publication or this screen',
        new_numerical_solver_calls=0,exact_linear_systems=1,coefficient_proposals=1,
        actual_parameter_points=0,actual_output_points=0,GPU_calls=0,model_calls=0,optimizer_updates=0,automatic_retries=0))
    report='''# E518：经验储备条件模型的单次CPU检查完成，完整可行性仍未决

一次数值证明乘子搜索得到正目标值 **{objective:.16g}**，没有发现严格负的精确冲突证明。独立整数余子式复核确认保存的14行支持能给出严格正、归一化的乘子，13列加权导数精确为零。

**这不是可行性证明。** 该正值只是一个对偶可行解的目标值，是最小目标的上界；本轮没有精确认证全局最优，也没有构造参数系数。加入储备后的全部约束是否存在共同满足的系数，仍然未决。

实际网络质量仍为 **169/173、40/42、1440/1440、7/7 OR**，剩余4个物理失败侧。此次CPU分析没有产生新的实际输出。

## 本轮执行与独立复核

- 原E470十三列、11970个原合取侧、E517固定逐侧经验储备与原行缩放全部保留。
- 只调用一次SciPy1.13.1/HiGHS双单纯形，{iterations}次迭代，数值运行{solver_seconds:.4f}秒，正常退出；未重试或重新求解。
- 保存的原侧索引为 `{support}`。
- 独立程序用14个带符号13×13整数Bareiss余子式，精确除法和正分母清除，重建证明乘子；全部严格正、和为1，全部13列精确残差为0。
- 加储备前的加权基准余量大于加储备后的值，且两者均为正；独立精确目标转为Float64约为 **{exact_objective:.16g}**，与数值发现一致。
- 未得到负证书，因此结果为 `UNDECIDED_NO_EXACT_CONDITIONAL_PROOF`。未对原模型或真实网络宣称有解或无解。

## 下一步：从固定支持提取一个候选，再检查全约束

已固定E519的CPU源码和输入，但**本轮未执行**。下一步不再调用LP：仅以保存的14行建立一个14维精确线性方程组，提取13个修正系数及共同余量。随后对全部11970侧和13680个OR备选逐项检查，检查原始模型和额外收紧模型，并对同一系数向量的JSON/Float64序列化作精确舍入损失复核。

若全量检查失败，候选不得进入下一阶段；通过也只表示保存的条件仿射模型存在一个候选，仍须独立复核。系数不会自动加到参数，不产生真实网络点，也不自动启动GPU。

执行器限定一次精确方程组、一个系数提案；CPU工作90秒、守护110秒、主存1 GiB，支持STOP和原进程/Job/句柄清理，不自动重试。大型逐侧分数只保存完整顺序的摘要及失败项，避免重复E511的大文件导出问题。

## 科学边界

经验储备取自E515这一个已有实际点的逐侧不利预测误差，不是其他系数上的误差上界。E470导数不是E515导数；本方案也未认证网络非线性或参数加法舍入。原科学上限和容差保持不变。

不加经验储备的原十三列模型已有E512精确线性可行见证；本轮没有推翻它。当前169项实际通过、相对E470新增6项通过、剩余4项失败及所有数值退化继续保留。单个开发样本仍不代表跨样本质量或训练准入。

## 资源与证据

CPU工作{cpu_seconds:.3f}秒，守护全程{owner_seconds:.3f}秒，峰值主存{rss:.2f} MiB；原CPU进程、Job、物理句柄均已关闭并独立读回。独立复核没有再次调用求解器。

本轮1次证明乘子LP、0个新参数系数、0次GPU/模型/AD、0个参数或输出点、0次训练更新。原模型、训练器、论文正文、默认推理和固定输入均保持原样，没有读取sealed holdout。

证据：[数值发现](one_conditional_reserve_dual_discovery_v1.json)、[CPU结果](CPU_result_v1.json)、[独立精确支持复核](independent_positive_support_readback_v1.json)、[资源清理](CPU_owned_outcome_v1.json)、[下一次精确构造计划](prepared_one_CPU_exact_reserve_witness_plan_v1.json)、[下一执行范围](next_one_CPU_exact_reserve_witness_scope_v1.json)。
'''.format(objective=discovery['objective_float'],iterations=discovery['iterations'],solver_seconds=discovery['solver_seconds'],
        support=discovery['support_indices'],exact_objective=audit['positive_dual_feasible_objective_float'],
        cpu_seconds=result['CPU_seconds'],owner_seconds=out['owner_seconds'],rss=out['peak_RSS_bytes']/(1<<20))
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E518经验储备条件模型CPU检查完成**：一次LP正目标2.7441578428520393e−7，'
        '14行支持的独立整数余子式复核通过，13列精确零残差；未得到负证书，完整条件可行性仍未决，正对偶可行值不是可行性证明。'
        'E519固定支持的一次精确系数提取与全约束/序列化复核已准备，尚未运行。'
        '本轮资源闭，0新系数/GPU/新点/训练，实际169/173不变。见[条件模型检查]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E518经验储备条件模型CPU检查完成' not in raw.decode('utf8'),'Fresh operational notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();p.c.require(b'| E-518 |' not in raw and raw.count(b'| E-517 |')==1,'Fresh experiment row')
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-518 | 经验储备条件模型单次CPU检查 | 一次LP、14行支持整数余子式独立复核 | 正目标2.74416e−7，13列精确零残差；无负证书，完整可行性未决 | '
         '[条件模型检查](../'+p.NS+'/result_summary_zh.md) | 正对偶可行值非可行性证明，169/173不变 | 资源闭；下一E519固定支持精确系数与全约束复核，未执行 |')
    path.write_bytes(raw.replace(b'| E-517 |',(row+nl).encode('utf8')+b'| E-517 |',1))
    print('Published E518 undecided screen and unexecuted E519 exact proposal plan')


if __name__=='__main__':main()
