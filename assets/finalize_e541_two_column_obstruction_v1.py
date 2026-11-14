"""Independently admit and explain the actual saved-local-model obstruction."""
from pathlib import Path
from fractions import Fraction as F
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e541_two_column_obstruction_v1 as p
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.two_column_affine_proof_e540_v1 import refine_weights,verify_obstruction
NS=p.NS
SOURCE='assets/finalize_e541_two_column_obstruction_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/execution_plan_v1.json')
    for b in plan['input_bindings']:p.check(b)
    token=p.read(NS+'/run_consumed_v1.json');p.check(token['plan_binding'])
    owned=p.read(NS+'/CPU_owned_outcome_v1.json')
    e.require(not out['errors'] and out['resources_closed'] and owned['resources_closed'] and p.closed(owned['owned_cleanup'])
        and out['new_solver_calls']==1 and out['new_coefficients']==0 and out['new_GPU_calls']==0,'One completed CPU proof call and original resources closed')
    proc=owned['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    worker=p.read(NS+'/CPU_worker_result_v1.json');p.check(worker['numerical_discovery_binding'])
    bank=p.read(plan['exact_contract_binding']['path']);proof=None;proof_binding=None;support=[];independent=None;details=[]
    complete=out['status']=='EXACT_SAVED_LOCAL_MODEL_OBSTRUCTION'
    save=lambda name,value:p.save(ROOT/NS,name,value)
    if complete:
        e.require(worker['exact_proof_binding'] is not None,'Actual exact proof saved')
        proof_binding=worker['exact_proof_binding'];p.check(proof_binding);proof=p.read(proof_binding['path'])
        support=[bank['conjunction_rows'][i] for i in proof['support_indices']]
        e.require(support==proof['support_rows'] and len(support)==3,'Exact original three-row support')
        admitted=verify_obstruction(support,proof['proof_weights_exact'])
        e.require(all(proof[k]==v for k,v in admitted.items()),'Independent exact original multiplier arithmetic')
        review=p.read('logs/e539_two_current_direction_information_20261020/two_current_direction_information_review_v1.json')
        data=[]
        for b in review['all_two_column_row_bindings']:p.check(b);data.append(p.read(b['path']))
        independent_rows=[]
        for row,weight in zip(support,proof['proof_weights_exact']):
            e.require(row['kind']=='native' and row['case_index']==1,'This actual support consists of Wayne native conditions')
            original=next(r for r in data[1]['native_rows'] if r['metric']==row['metric'])
            e.require(F(row['constant_exact'])==F(original['cap'])-F(original['value'])
                and list(map(F,row['slack_derivatives_exact']))==[-F(original['plus_direction00']),-F(original['plus_direction01'])], 'Support values and slopes match original saved responses')
            independent_rows.append(dict(row,slack_derivatives_exact=[str(-F(original[k])) for k in ('independent_plus_direction00','independent_plus_direction01')]))
            details.append(dict(row_id=row['row_id'],metric=row['metric'],value=original['value'],cap=original['cap'],
                exact_slack=row['constant_exact'],slack_float=float(F(row['constant_exact'])),
                proof_weight_exact=weight,proof_weight_float=float(F(weight)),
                direction00_slack_derivative=float(F(row['slack_derivatives_exact'][0])),
                direction01_slack_derivative=float(F(row['slack_derivatives_exact'][1]))))
        alternative=verify_obstruction(independent_rows,refine_weights(independent_rows))
        independent=save('independent_original_and_output_geometry_proof_readback_v1.json',dict(
            status='PASS_E541_EXACT_FROZEN_MODEL_OBSTRUCTION_READBACK',actual_proof_binding=proof_binding,
            original_rows=admitted,independent_output_geometry_formula_rows=alternative,independent_formula_support_rows=independent_rows,
            all_three_conditions_within_Wayne_only=True,support_details=details,
            true_network_derivative_error_not_bounded=True,no_finite_or_full_space_impossibility_claim=True,
            original_native_physical_floor_local_and_OR_contract_preserved=True,new_numerical_solver_calls=0,
            parameter_coefficients_computed=False,original_process_exit_fact=exit_fact))
    else:
        e.require(out['status']=='UNDECIDED_NO_EXACT_OBSTRUCTION','Only exact obstruction or undecided admitted')
        independent=save('independent_undecided_readback_v1.json',dict(status='E541_NO_EXACT_OBSTRUCTION_ADMITTED',
            actual_outcome_binding=p.bind(NS+'/actual_outcome_v1.json'),not_a_feasibility_claim=True,original_process_exit_fact=exit_fact))
    next_inputs=[p.bind(NS+'/actual_outcome_v1.json'),independent,plan['exact_contract_binding']]
    if proof_binding:next_inputs.append(proof_binding)
    next_scope=save('next_CPU_obstruction_attribution_and_information_scope_v1.json',dict(status='CPU_ONLY_SAVED_OBSTRUCTION_ATTRIBUTION_AND_NEXT_INFORMATION_DESIGN',
        input_bindings=next_inputs,scope=('Analyze the three actual Wayne support conditions, original semantic/physical correspondence and numerical boundaries. Use metadata of existing directions and any strictly same-anchor evidence to define a minimal next information requirement; old-anchor slopes cannot break a current certificate by assumption. Compare existing-direction measurement versus a future current-certificate parameter-gradient measurement only as CPU designs, with costs and full Scott/Wayne protections retained. Do not launch GPU/AD, make new directions, run another solver, fit parameter coefficients, generate finite points, train or execute other cases.' if complete else
            'Inspect the one saved undecided CPU discovery and exact-admission limits without treating it as feasibility. No solver retry, GPU, parameter fitting, new directions, cases or training.'),
        current_two_column_saved_local_model='INFEASIBLE_BY_EXACT_THREE_ROW_CERTIFICATE' if complete else 'UNDECIDED',
        automatic_GPU_execution=False,automatic_solver_retry=False,new_GPU_calls=0,new_solver_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    report=['# E541：双方向保存一阶模型的必要条件矛盾', '']
    if complete:
        report += ['**找到精确的三行矛盾证据：当前两方向的保存一阶模型无法同时满足Wayne自身三项条件。** 数值发现只调用一次LP，之后用原始未缩放有理数独立复核；没有求修正系数。', '',
            '| Wayne原生条件 | 当前值 | 原上界 | 当前负余量 | 证明乘子约值 |', '|---|---:|---:|---:|---:|']
        for r in details:report.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(r['metric'],r['value'],r['cap'],r['slack_float'],r['proof_weight_float']))
        report += ['', '三个非负乘子的精确和为1；对方向0和1的加权余量导数都严格为0，但加权当前余量为{:.12g}，严格小于0。因此无论这两个抽象坐标取何值，该加权和都不可能非负，三个必要条件无法在这一保存的仿射模型内同时成立。'.format(float(F(proof['weighted_constant_exact']))), '',
            '独立输出几何公式保存的响应也在同一三行上重新得到非负精确乘子、零列残差和严格负常数。这排除了仅依赖一套输出几何算式的复核缺口，但它仍不是独立网络参数VJP或真实导数误差证书。', '',
            '三行证据全部来自Wayne自身；全合同27,168条AND和14组OR/27,360备选保持。必要条件已经矛盾，任何OR见证选择都不能让此保存的双列模型通过。没有把OR删掉后宣称完整可行。', '',
            '## 结论边界与下一步', '',
            '这个结果仅排除当前E521点、方向0和1、按已保存数值响应定义的一阶仿射模型。不能扩展为真实非线性网络、有限移动、其他方向、完整参数空间或方法整体无效。数值一致性限没有被当成真实网络导数误差界。', '',
            '下一步先CPU分析三项矛盾对应的动作/面部条件，并设计最小必要新信息。可比较继续测既有方向与针对当前矛盾采集参数梯度的成本及证据价值；本轮不自动启动这两条路线，也不再调方向0/1的修正系数。', '',
            '[精确原始证据](exact_necessary_conjunction_obstruction_v1.json) · [独立双公式复核](independent_original_and_output_geometry_proof_readback_v1.json)', '']
        brief='Wayne自身3条件构成保存双列模型精确矛盾，独立输出公式同支持复核通过'
    else:
        report += ['**本次未得到准入的精确矛盾证据，结果保持未定。** 未定不等于可行；没有重试求解器、拟合参数或启动GPU。','']
        brief='单次CPU搜索未得到精确证据，保持未定，不宣称可行'
    report += ['## 实际成本', '',
        '共享owner用时{:.3f}秒，数值LP调用1次；工作进程用时{:.3f}秒、峰值主存{:.2f}MiB。原进程、Job、物理句柄均已核验关闭。GPU调用0、参数更新0、新参数点0。Scott173/173、Wayne75/173的实际质量保持。'.format(out['owner_seconds'],worker['CPU_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20)), '',
        '[实际结果](actual_outcome_v1.json) · [下一CPU范围](next_CPU_obstruction_attribution_and_information_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E541单次CPU必要条件检查完成**：'+brief+'；一次LP/原始有理数复核，0GPU/0参数点/原资源闭。'
        '只限保存的一阶双方向模型，非有限步或全参数空间不可能。下一仅CPU归因与信息设计，不自动重试/新GPU。见[精确检查](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E541单次CPU必要条件检查完成' not in raw.decode('utf8'),'Fresh E541 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-541 |' not in raw and raw.count(b'| E-540 |')==1,'Fresh E541 row')
    row=('| E-541 | 双列必要条件精确矛盾检查 | 一次全27168行CPU证明乘子LP、至多3行原始精确复核 | '+brief+' | '
        '[实际证据](../'+NS+'/result_summary_zh.md) | 只排除保存双列局部模型，非有限步/全空间或方法失败 | 下一CPU三条件归因与最小新信息，不自动LP/GPU |')
    path.write_bytes(raw.replace(b'| E-540 |',(row+nl).encode('utf8')+b'| E-540 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in plan['input_bindings']:p.check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).rglob('*')) if x.is_file()]+[SOURCE,p.SOURCE]+DOCS
    save('post_delivery_check_v1.json',dict(status='PASS_E541_ACTUAL_CPU_PROOF_DELIVERED',bindings=[p.bind(x) for x in paths],
        independent_binding=independent,next_scope_binding=next_scope,exact_obstruction_admitted=complete,
        original_process_exit_fact=exit_fact,new_solver_calls=1,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,
        optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E541_DELIVERY',exact_saved_local_obstruction=complete,new_solver_calls=1,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
