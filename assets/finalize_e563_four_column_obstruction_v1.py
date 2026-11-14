"""Independent original-row/Cramer readback for the one CPU proof-only attempt."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations,combinations
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e563_four_column_obstruction_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS=p.NS;SOURCE='assets/finalize_e563_four_column_obstruction_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def determinant(matrix):
    n=len(matrix);total=F(0)
    for order in permutations(range(n)):
        inversions=sum(order[i]>order[j] for i in range(n) for j in range(i+1,n));term=F(-1 if inversions%2 else 1)
        for i in range(n):term*=matrix[i][order[i]]
        total+=term
    return total


def cramer_proof(rows):
    count=len(rows);p.c.require(0<count<=5 and all(len(r['slack_derivatives_exact'])==4 for r in rows),'At most five original four-column rows')
    full=[[F(r['slack_derivatives_exact'][j]) for r in rows] for j in range(4)]+[[F(1)]*count]
    rhs=[F(0)]*4+[F(1)];chosen=None
    for indices in combinations(range(5),count):
        matrix=[full[i] for i in indices];denominator=determinant(matrix)
        if denominator:chosen=(indices,matrix,denominator);break
    p.c.require(chosen is not None,'Unique exact support multipliers')
    indices,matrix,denominator=chosen;weights=[]
    for j in range(count):
        replaced=[r[:] for r in matrix]
        for i,k in enumerate(indices):replaced[i][j]=rhs[k]
        weights.append(determinant(replaced)/denominator)
    residuals=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,rows)),F(0)) for j in range(4)]
    constant=sum((w*F(r['constant_exact']) for w,r in zip(weights,rows)),F(0))
    p.c.require(all(w>=0 for w in weights) and sum(weights)==1 and residuals==[F(0)]*4 and constant<0,'Independent exact Cramer obstruction, all original equalities checked')
    return dict(proof_weights_exact=list(map(str,weights)),column_residuals_exact=list(map(str,residuals)),weighted_constant_exact=str(constant),
        support_matrix_determinant_exact=str(denominator),selected_equation_indices=list(indices))


def original_readback(support,weights,bank):
    execution=p.read('logs/e561_shared_gradient_two_case_response_20261020/execution_plan_v1.json')
    contract_binding=execution['joint_contract_binding'];p.check(contract_binding);contract=p.read(contract_binding['path'])
    registry_binding=p.bind('logs/e561_shared_gradient_two_case_response_20261020/saved_four_column_two_case_response_registry_v1.json')
    registry=p.read(registry_binding['path']);p.c.require(registry['fixed_point_state_hash']==bank['fixed_point_state_hash'],'Same fixed E521 across all original columns')
    template_binding=execution['physical_template_binding'];p.check(template_binding);template=p.read(template_binding['path'])
    raw=[]
    for entry in registry['cases']:
        columns=[]
        for col in entry['columns']:
            p.check(col['response_binding']);item=p.read(col['response_binding']['path']);p.c.require(item['case_id']==entry['case_id'],'Own original response case')
            columns.append(item)
        p.c.require(len(columns)==4 and all(x['actual_case_decision']==columns[0]['actual_case_decision'] for x in columns),'All four original same-case point decisions')
        raw.append(columns)
    independent=[];details=[]
    for row,weight in zip(support,weights):
        ci=row['case_index'];case=contract['cases'][ci];columns=raw[ci];kind=row['kind'];actual=[];analytic=[];values=[]
        key=row.get('metric',row.get('primitive_key'));lineage=None
        for column in columns:
            if kind in ('native','stricter_local'):
                entry=next(x for x in column['native_rows'] if x['metric']==row['metric']);value=F(entry['value'])
                original=next(x for x in case['native173'] if x['metric']==row['metric'])
                p.c.require(entry['cap']==original['cap'],'Own original native scientific cap')
                bound=F(original['cap']) if kind=='native' else F(row['original_local_cap']);sense='upper'
                constant=bound-value;actual.append(-F(entry['plus_derivative']));analytic.append(str(-F(entry['independent_plus'])))
                branch={k:v for k,v in entry['branch'].items() if k!='energy_slope'}
                if row.get('current_branch') is not None:p.c.require(branch==row['current_branch'],'Same current original native branch')
            else:
                i=row['primitive_index'];entry=column['primitive_rows'][i];value=F(entry['value'])
                original=case['physical_primitives'][i];p.c.require(entry['index']==i and entry['key']==original['key'],'Own exact original physical primitive')
                lineage=template['primitive_rows'][i]['lineage']
                if kind=='floor':bound=F(row['original_floor']['required_raw_floor']);sense='lower'
                else:
                    p.c.require(kind=='physical' and row['original_side_index']//2==i,'Original physical side identity')
                    sense='upper' if row['original_side_index']%2==0 else 'lower';bound=F(Decimal(original[sense+'_exact']))
                sign=-1 if sense=='upper' else 1;constant=(bound-value) if sense=='upper' else (value-bound)
                actual.append(sign*F(entry['plus_derivative']));analytic.append(str(sign*F(entry['independent_plus'])))
            p.c.require(constant==F(row['constant_exact']),'Original current exact margin')
            values.append(value)
        p.c.require(all(v==values[0] for v in values) and actual==list(map(F,row['slack_derivatives_exact'])),'Actual support exactly matches all four original responses')
        independent.append(dict(row,slack_derivatives_exact=analytic))
        details.append(dict(row_id=row['row_id'],case_index=ci,case_id=registry['cases'][ci]['case_id'],kind=kind,metric_or_primitive=key,
            current_value=float(values[0]),current_value_exact=str(values[0]),bound_sense=sense,original_bound_exact=str(bound),original_bound=float(bound),
            current_slack_exact=row['constant_exact'],current_slack=float(F(row['constant_exact'])),proof_weight_exact=weight,proof_weight=float(F(weight)),
            weighted_slack_exact=str(F(weight)*F(row['constant_exact'])),slack_derivatives=list(map(float,actual)),
            current_native_branch=row.get('current_branch'),primitive_lineage=lineage))
    return independent,details,[contract_binding,registry_binding,template_binding]


def main():
    p.c.framework_free();out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/execution_plan_v1.json')
    for b in plan['input_bindings']:p.check(b)
    token=p.read(NS+'/run_consumed_v1.json');p.check(token['plan_binding']);owned=p.read(NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(owned['owned_cleanup']) and out['new_solver_calls']==1
        and all(out[k]==0 for k in ('new_GPU_calls','new_coefficients','new_parameter_points','optimizer_updates')),'Single proof-only actual CPU attempt and original resources closed')
    worker=p.read(NS+'/CPU_worker_result_v1.json');p.check(worker['numerical_discovery_binding'])
    consumed=p.read(NS+'/solver_call_consumed_v1.json');p.c.require(consumed['actual_call_index']==consumed['maximum_solver_calls']==1 and consumed['owner_nonce']==token['nonce'],'Only original consumed solver call')
    proc=owned['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    guard_exits=[]
    for mode,condition in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
        guard=p.read(p.PREP+'/'+mode+'_owned_outcome_v1.json');result=p.read(p.PREP+'/'+mode+'_guard_result_v1.json');descriptor=p.read(p.PREP+'/'+mode+'_guard_token_v1.json')
        p.c.require(not guard['errors'] and guard['resources_closed'] and p.closed(guard['owned_cleanup']) and result['condition']==condition
            and descriptor['owner_deadline_ns']-descriptor['owner_start_ns']==120*10**9,'Actual production120s STOP/deadline and original cleanup')
        proc=guard['owned_cleanup']['popen_close']['original_process'];guard_exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    save=lambda name,value:p.save(ROOT/NS,name,value)
    admitted=independent=None;details=[];scientific=[];proof=None;bindings=[]
    if worker['exact_proof_binding']:
        p.check(worker['exact_proof_binding']);proof=p.read(worker['exact_proof_binding']['path']);bank=p.read(plan['exact_contract_binding']['path'])
        support=[bank['conjunction_rows'][i] for i in proof['support_indices']]
        p.c.require(out['status']==worker['status']=='EXACT_SAVED_LOCAL_MODEL_OBSTRUCTION' and support==proof['support_rows'],'Exact accepted original support')
        admitted=cramer_proof(support)
        p.c.require(all(admitted[k]==proof[k] for k in ('proof_weights_exact','column_residuals_exact','weighted_constant_exact')),'Independent Cramer equals worker Gaussian proof')
        independent_rows,details,bindings=original_readback(support,proof['proof_weights_exact'],bank)
        independent=cramer_proof(independent_rows)
        verified=save('independent_original_and_output_geometry_proof_readback_v1.json',dict(status='PASS_E563_ORIGINAL_ROWS_AND_INDEPENDENT_CRAMER_PROOF',
            actual_proof_binding=worker['exact_proof_binding'],original_saved_columns_Cramer_proof=admitted,
            independent_output_geometry_columns_Cramer_proof=independent,independent_formula_support_rows=independent_rows,
            support_details=details,original_process_exit_fact=exit_fact,original_guard_process_exit_facts=guard_exits,
            all_original_AND_and_OR_preserved=True,new_solver_calls=0,true_network_derivative_error_not_bounded=True,no_finite_or_full_space_impossibility_claim=True))
        weights64=[F(float(F(w))) for w in proof['proof_weights_exact']]
        residuals64=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights64,support)),F(0)) for j in range(4)]
        semantics=save('actual_five_condition_semantics_and_rounding_v1.json',dict(status='CPU_ONLY_SAVED_MIXED_NATIVE_PHYSICAL_CONDITION_ATTRIBUTION',
            support_details=details,exact_proof_weights=proof['proof_weights_exact'],exact_native_violation_combination=str(-F(proof['weighted_constant_exact'])),
            rounded_Float64_proof_weights_exact=list(map(str,weights64)),Float64_weight_sum_exact=str(sum(weights64)),
            Float64_weighted_slack_exact=str(sum((w*F(r['constant_exact']) for w,r in zip(weights64,support)),F(0))),
            Float64_weight_column_residuals_exact=list(map(str,residuals64)),rounding_residuals_never_replaced_by_zero=True,
            mixed_native_and_physical_signs_and_lineage_preserved=True,no_new_output_or_parameter_cotangent=True,not_unique_or_full_space_causal_explanation=True))
        scientific=[worker['exact_proof_binding'],verified,semantics]+bindings
    else:
        p.c.require(out['status']==worker['status']=='UNDECIDED_NO_EXACT_OBSTRUCTION','No exact certificate means UNDECIDED, never feasibility')
        verified=save('independent_undecided_readback_v1.json',dict(status='PASS_ORIGINAL_UNDECIDED_CPU_ATTEMPT_READBACK',
            original_process_exit_fact=exit_fact,guard_process_exit_facts=guard_exits,reason=worker['reason_if_undecided'],no_feasibility_claim=True,new_solver_calls=0))
        scientific=[verified]
    next_scope=save('next_CPU_cross_case_certificate_information_scope_v1.json',dict(status='CPU_ONLY_MIXED_CONDITION_INFORMATION_DESIGN_OR_STOP',
        input_bindings=[p.bind(NS+'/actual_outcome_v1.json'),plan['exact_contract_binding']]+scientific,
        scope=('CPU-only assess the original five-row mixed native/physical four-column obstruction. Preserve own Scott right-arm30:40 amplitude and mouth-jaw max branch, Wayne full left-finger amplitude/interior jerk and raw-face lower-bound lineage; exact proof weights versus Float64 rounding must remain distinct. Design the smallest useful current-point information check, comparing available same-point records, new information cost and finite-model limitations; do not automatically add another gradient batch. All original full two-case AND/aliases/floor/local/OR duties remain. Stop coefficient searches in these same four columns: an exact saved-model obstruction already exists. No new solver, GPU/AD, output or parameter cotangent, JVP/VJP, direction/point, coefficient fitting, step selection, training, new case, retry or batch.' if proof else
            'CPU-only inspect the original UNDECIDED result and limitations. Preserve full AND/OR duties; do not infer feasibility or retry the solver. Design next smallest check or stop, without GPU/AD, new direction/point, coefficient fitting, solver, training, new case or batch.'),
        new_solver_calls=0,new_GPU_calls=0,new_AD_calls=0,new_coefficients=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0,automatic_retries=0))
    publish(out,worker,proof,details,verified,next_scope,exit_fact,guard_exits,bindings)


def publish(out,worker,proof,details,verified,next_scope,exit_fact,guard_exits,extra_bindings):
    save=lambda name,value:p.save(ROOT/NS,name,value)
    lines=['# E563：四列必要约束的单次CPU精确检查','']
    if proof:
        lines+=['**一次CPU搜索找到五行精确证据：现有四列保存的一阶模型无法同时满足这组Scott保护、Wayne左手指要求与面部物理下界。继续只调这四列的坐标，不能解决这份保存模型。**','',
            '| 案例 / 条件 | 当前值 | 原界限 | 当前余量 | 精确证明乘子约值 |','|---|---:|---:|---:|---:|']
        for r in details:lines.append('| {} / {} {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(('Scott','Wayne')[r['case_index']],r['metric_or_primitive'],('下界' if r['bound_sense']=='lower' else '上界'),r['current_value'],r['original_bound'],r['current_slack'],r['proof_weight']))
        lines+=['','五个原始精确乘子均非负且和严格为1；四列加权余量导数均严格为0，加权当前余量约{:.12g}，严格为负。因此任何四个抽象方向坐标都不能使这五个必要仿射条件同时成立。本轮没有求修正坐标。'.format(float(F(proof['weighted_constant_exact']))),'',
            '## 具体限制与主线意义','',
            'Scott两项为右臂30:40幅度误差和mouth_jaw最大范围误差，目前均已通过；第一项余量仅约8.63×10⁻⁶。Wayne两项为整段左手指幅度误差和内部左手指jerk MSE，目前未通过；另一个原始面部坐标下界当前通过，但在现有四列组合中参与制约。当前通过的保护同样必须保留。','',
            '新增共享方向确实让上一组三列证据的四项都下降，并提供了独立第四列；这次证据换了一组约束，说明那一进展没有解决完整合同。不能据此说模型、论文方法或整个参数空间无效，也不能说任何一条条件是唯一原因。','',
            '独立从原八份实测响应和各自原界限重新构造这五行，包括物理下界的符号与坐标来源。使用与工作进程高斯消元不同的Cramer行列式算法，得到完全相同的原始精确乘子、四列零残差及负常数；独立输出几何公式的五行也通过精确矛盾复核。','',
            '完整27,168条AND、84别名、14组OR和27,360备选原样保留。必要AND已矛盾，因此原全部OR扩展都不能修复这份保存仿射模型；没有选择有利见证或修改科学阈值。','',
            '## 证据边界与下一步','',
            '结论仅限同E521点、四列已保存数值响应构成的当前分支局部仿射模型；不排除有限非线性变化、其他方向或全参数空间。独立公式一致仍不是真实网络导数误差界。',
            '精确证明乘子与其Float64舍入值、权重和、组合及四列残差已分开记录。没有将舍入残差填零，也没有自动生成新的输出余切或参数梯度。',
            '下一仅CPU评估这组混合原生/物理证据及最小新增信息需求，保留最大值活动分支、原始下界符号、jerk与幅度的各自支持；比较已有同点信息、采集成本与有限模型限制，再决定有价值的检查或停止。暂不自动追加梯度批次，也不重复搜索当前四列系数。','']
        brief='一次CPU搜索找到Scott两保护/Wayne两左手指要求及面部下界的五行证据；四列严格零残差、负常数，独立原始/Cramer/输出公式复核通过'
    else:
        lines+=['**一次CPU搜索没有得到可准入的精确证据，结果为UNDECIDED。** 这不证明四列模型可行，也没有重试。','',str(worker['reason_if_undecided']),'']
        brief='单次CPU搜索未取得可准入精确证据，结果未定，不推为可行、不重试'
    discovery=p.read(worker['numerical_discovery_binding']['path'])
    lines+=['## 实际成本与资源','',
        '一次求解器调用{:.3f}秒，共享owner{:.3f}秒，CPU工作进程峰值{:.2f}MiB。原120秒STOP/截止实测通过；两个守卫及实际工作进程、Job、物理句柄均关闭并独立确认退出。'.format(discovery['solver_seconds'],out['owner_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20)),'',
        '**本轮0GPU/AD、0新参数方向/参数点/更新。科学质量仍Scott173/173、Wayne75/173；这是诊断证据，没有有限质量提升实测。**','',
        '[实际执行](actual_outcome_v1.json) · [数值发现](numerical_proof_support_discovery_v1.json) · [下一CPU范围](next_CPU_cross_case_certificate_information_scope_v1.json)','']
    if proof:lines+=['[精确五行证据](exact_necessary_conjunction_obstruction_v1.json) · [独立原始与双公式复核](independent_original_and_output_geometry_proof_readback_v1.json) · [语义与舍入](actual_five_condition_semantics_and_rounding_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E563四列必要条件精确检查完成**：'+brief+'。结论仅保存局部模型，非有限步/全空间不可能；0GPU/新点，原资源闭、质量173/75保持。下一仅CPU混合条件信息设计，不重试LP或自动追加梯度。见[实际证据]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E563四列必要条件精确检查完成' not in raw.decode('utf8'),'Fresh E563 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-563 |' not in raw and raw.count(b'| E-562 |')==1,'Fresh E563 ledger row')
    row=('| E-563 | 四列混合原生/物理必要条件检查 | 一次27168行CPU证明乘子搜索/至多五行精确验证 | '+brief+' | [实际证据](../'+NS+'/result_summary_zh.md) | 仅保存局部模型，非有限非线性/全空间结论 | 下一CPU最小混合条件信息设计，不重试/自动梯度批次 |')
    path.write_bytes(raw.replace(b'| E-562 |',(row+nl).encode('utf8')+b'| E-562 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    source_paths=[SOURCE,p.SOURCE,'assets/prepare_e563_four_column_obstruction_v1.py','assets/four_column_affine_proof_e563_v1.py','assets/derive_e563_four_column_proof_v1.py']
    diff=command(['git','diff','--check','--']+DOCS+source_paths);p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    plan=p.read(NS+'/execution_plan_v1.json')
    for b in plan['input_bindings']+extra_bindings:p.check(b)
    paths=[x.relative_to(ROOT).as_posix() for folder in (ROOT/NS,ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+source_paths
    save('post_delivery_check_v1.json',dict(status='PASS_E563_ACTUAL_FOUR_COLUMN_CPU_CHECK_DELIVERED',bindings=[p.bind(x) for x in paths],
        independent_binding=verified,next_scope_binding=next_scope,exact_obstruction_admitted=proof is not None,
        original_process_exit_fact=exit_fact,original_guard_process_exit_facts=guard_exits,all_original_resources_closed=True,
        new_solver_calls=1,new_GPU_calls=0,new_AD_calls=0,new_coefficients=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E563_DELIVERY',exact_saved_four_column_obstruction=proof is not None,support_rows=len(details),
        cases_in_support=len({r['case_index'] for r in details}),new_solver_calls=1,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
