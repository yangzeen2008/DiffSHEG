"""Build all original first-order rows and a one-call proof-discovery design."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from collections import Counter
import importlib.metadata,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e540_two_column_first_order_contract_20261020'
PREV='logs/e539_two_current_direction_information_20261020'
SOURCE='assets/prepare_e540_two_column_proof_contract_v1.py'
VERIFIER='assets/two_column_affine_proof_e540_v1.py'


def save(name,value):
    e.budget();raw=(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf8')
    e.require(len(raw)<24<<20,'Bounded exact row artifact')
    with (ROOT/NS/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    scope_path=PREV+'/next_CPU_two_column_first_order_design_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE),e.binding(VERIFIER)]+scope['input_bindings']
    for b in inputs:e.check(b)
    review=e.read(scope['input_bindings'][0]['path']);case_data=[e.read(b['path']) for b in scope['input_bindings'][1:3]]
    contract=e.read(scope['input_bindings'][3]['path']);rules=e.read(scope['input_bindings'][4]['path'])
    e.require(len(case_data)==2 and len(contract['cases'])==2 and review['response_columns_not_merely_duplicate_in_saved_data'],'Two original cases and two existing columns')
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No solver child or network in CPU design')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.tar','.pt','.pth'),'Saved JSON only')
    sys.addaudithook(audit)
    (ROOT/NS).mkdir(exist_ok=False)
    rows=[];groups=[];canonical=[];counts=[]
    def append(case_index,kind,index,constant,g,**metadata):
        e.require(len(g)==2,'Exactly the two measured response coordinates')
        row=dict(row_id='case{}/{}/{:05d}'.format(case_index,kind,index),case_index=case_index,kind=kind,
            constant_exact=str(constant),slack_derivatives_exact=list(map(str,g)),**metadata)
        rows.append(row);return row['row_id']
    for case_index,(case,data) in enumerate(zip(contract['cases'],case_data)):
        e.require(case['case_id']==data['case_id'] and case['scientific_tolerance']==0,'Original case-specific zero tolerance')
        native={r['metric']:r for r in data['native_rows']};primitives=data['primitive_rows'];native_ids={}
        before=len(rows)
        for index,guard in enumerate(case['native173']):
            r=native[guard['metric']];branch=r['current_branch']
            e.require(r['cap']==guard['cap'] and not branch.get('at_abs_kink',False) and branch.get('unique_active',True),'Current observed native branch remains locally smooth')
            native_ids[r['metric']]=append(case_index,'native',index,F(r['cap'])-F(r['value']),
                [-F(r['plus_direction00']),-F(r['plus_direction01'])],metric=r['metric'],current_branch=branch)
        for region in case['canonical42']:
            canonical.append(dict(case_index=case_index,region=region['region'],metric=region['metric'],alias_of_row_id=native_ids[region['metric']]))
        for i,(p,physical) in enumerate(zip(primitives,case['physical_primitives'])):
            if i%128==0:e.budget()
            e.require(p['index']==physical['index']==i and p['key']==physical['key'],'All original primitive order')
            value=F(p['value']);g=[F(p['plus_direction00']),F(p['plus_direction01'])]
            for offset,sign,bound in ((0,-1,F(Decimal(physical['upper_exact']))-value),(1,1,value-F(Decimal(physical['lower_exact'])))):
                e.require(bound==F(p['exact_upper_slack' if offset==0 else 'exact_lower_slack']),'Exact original physical slack')
                append(case_index,'physical',2*i+offset,bound,[sign*x for x in g],primitive_index=i,primitive_key=p['key'],original_side_index=2*i+offset)
        for index,link in enumerate(case['floor1440']):
            p=primitives[link['primitive_index']]
            append(case_index,'floor',index,F(p['value'])-F(link['original_floor']['required_raw_floor']),
                [F(p['plus_direction00']),F(p['plus_direction01'])],primitive_index=link['primitive_index'],original_floor=link['original_floor'])
        for index,local in enumerate(case['local_caps']):
            r=native[local['metric']]
            append(case_index,'stricter_local',index,F(local['local_prediction_upper'])-F(r['value']),
                [-F(r['plus_direction00']),-F(r['plus_direction01'])],metric=r['metric'],original_local_cap=local['local_prediction_upper'])
        for group in case['OR7']:
            alternatives=[];le=group['operator']=='some_cell_le';bound=F(Decimal(group['bound_exact']))
            for i in group['candidate_primitive_indices']:
                p=primitives[i];s=bound-F(p['value']) if le else F(p['value'])-bound;sign=-1 if le else 1
                alternatives.append(dict(primitive_index=i,constant_exact=str(s),slack_derivatives_exact=[str(sign*F(p[k])) for k in ('plus_direction00','plus_direction01')]))
            groups.append(dict(group_id='case{}/OR/{}'.format(case_index,len(groups)%7),case_index=case_index,metric=group['metric'],
                original_operator=group['operator'],alternatives=alternatives,witness_selected=False))
        current_rows=rows[before:];failed=Counter(r['kind'] for r in current_rows if F(r['constant_exact'])<0)
        counts.append(dict(case_id=case['case_id'],case_index=case_index,conjunction_rows=len(current_rows),
            per_kind=dict(Counter(r['kind'] for r in current_rows)),negative_constants_by_kind=dict(failed),
            OR_groups=7,OR_alternatives=sum(len(g['alternatives']) for g in groups if g['case_index']==case_index)))
    e.require(len(rows)==27168 and len(canonical)==84 and len(groups)==14 and sum(len(g['alternatives']) for g in groups)==27360,'All original conditions and OR supports')
    e.require(len({r['row_id'] for r in rows})==len(rows) and [r['negative_constants_by_kind'] for r in counts]==[{},dict(native=98,physical=100,floor=1)],'Unique rows and original baseline failures')
    bank=save('exact_two_column_full_first_order_contract_v1.json',dict(schema='E540_TWO_CASE_TWO_COLUMN_CURRENT_LOCAL_MODEL_V1',
        fixed_point_state_hash=contract['fixed_diagnostic_point_state_hash'],direction_indices=[0,1],coordinate_meaning='Abstract local coordinates only; no values selected or parameter points generated.',
        row_convention='constant + g0*c0 + g1*c1 >= 0',conjunction_rows=rows,canonical_aliases=canonical,OR_groups=groups,
        full_formula='AND(all conjunction rows) AND AND_over_groups(OR(all original alternatives))',
        case_counts=counts,scientific_tolerance=0,current_native_branches_only=True,finite_step_branch_stability_unknown=True,
        no_scientific_row_or_OR_alternative_dropped=True,no_OR_witness_selected=True,
        duplicate_logical_obligations_preserved_not_independent_samples=True,network_derivative_error_not_certified=True))
    scipy_version=importlib.metadata.version('scipy')
    e.require(scipy_version=='1.13.1','Installed known CPU discovery implementation')
    protocol=dict(stage='NECESSARY_CONJUNCTION_OBSTRUCTION_ONLY',maximum_solver_calls=1,method='highs-ds',scipy_version=scipy_version,
        options=dict(time_limit=20.0,maxiter=10000,presolve=True,dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9),
        rows='All27168 original conjunctive conditions, not only199 currently failing rows.',
        row_scaling='max(1,abs(constant),abs(g0),abs(g1)); positive numerical discovery scaling only.',
        column_scaling='max(1e-12, max absolute row-scaled column); positive numerical discovery scaling only.',
        variables='Nonnegative proof multipliers, not the two local parameter coordinates.',
        equalities='sum_i lambda_i*(g_ij/row_scale_i/column_scale_j)=0 for j=0,1; sum_i lambda_i=1',
        objective='min sum_i lambda_i*constant_i/row_scale_i',candidate_support='Every strictly positive solver multiplier, no threshold; maximum3 rows or remain UNDECIDED.',
        exact_admission='Refine original unscaled Fraction rows with sum weights=1, nonnegative weights, both derivative residuals exactly zero and strictly negative weighted constant.',
        OR_handling='OR groups and all27360 alternatives remain in the full contract. A necessary-conjunction contradiction excludes every OR extension. Absence of this certificate is UNDECIDED, never feasibility.',
        numerical_tolerances_do_not_relax_scientific_rows=True,exact_proof_concerns_saved_binary_local_model_only=True,
        no_claim_about_true_derivative_error_finite_steps_or_full_parameter_space=True,no_parameter_coefficient_solution=True,
        automatic_retries=0,automatic_fallback_solver=False)
    proof_plan=save('one_CPU_two_column_obstruction_protocol_v1.json',dict(status='DESIGNED_NOT_EXECUTED_ONE_CPU_PROOF_DISCOVERY',
        exact_contract_binding=bank,verifier_binding=e.binding(VERIFIER),input_bindings=inputs,protocol=protocol,
        owner_seconds=120,worker_seconds=90,host_RSS_bytes=2<<30,solver_seconds=20,required_original_process_job_and_handle_cleanup=True,
        required_execution_preparation='Before executing this design, bind an isolated owned CPU worker, strict no-model/no-GPU/file-boundary and STOP/timeout lifecycle; verify the actual installed version. No solver ran during E540.',
        new_solver_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,new_GPU_calls=0))
    save('next_CPU_obstruction_executor_preparation_scope_v1.json',dict(status='CPU_ONLY_ONE_PROOF_EXECUTOR_PREPARATION',
        input_bindings=[proof_plan,bank,e.binding(VERIFIER)]+inputs,
        scope='Implement and preflight one isolated owned CPU proof-multiplier discovery using this frozen full27168-row conjunction and exact support validator. Keep all ORs in the full contract and return only exact saved-model obstruction or UNDECIDED, never a feasible parameter solution. Prepare actual STOP/deadline/cleanup and version checks before any LP execution. This preparation does not call a solver, fit coefficients, generate parameters/directions, run GPU/AD, expand cases or train.',
        new_solver_calls=0,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    lines=['# E540：双方向局部一阶合同与必要条件证明设计', '',
        '**完整条件已落成精确行合同；下一步准备一次CPU必要条件矛盾检查，不求修正系数。** 本轮没有调用求解器。', '',
        '局部模型明确为：全部AND行同时成立，且每组OR至少一个原备选成立。每行保存`精确当前余量 + 两列余量导数·抽象坐标 ≥ 0`；抽象坐标未取值，没有创建参数点。', '',
        '| 义务 | 两案例数量 |', '|---|---:|','| 原生指标 | 346 |','| 物理上下侧 | 23940 |','| 原始通道下限 | 2880 |','| Scott更严格局部上界 | 2 |','| AND合计 | 27168 |','| 原42区域别名 | 84 |','| OR组 / 全部备选 | 14 / 27360 |', '',
        '在零坐标处复核原状态：Scott全部行通过，Wayne有98原生、100物理侧、1下限负余量。它们有逻辑重叠，199不是独立失败样本。原目标、精确上下界和科学容差0保持。', '',
        '## 准备的证明路线', '',
        '只在全部27168条必要AND行上做一次至多20秒的数值证明支持发现，变量是非负证明乘子，不是模型修正系数。正行列缩放只帮助数值发现，不改原始条件。候选支持至多3行，之后回到原始未缩放有理数：乘子非负且和为1、两列加权导数严格为0、加权当前余量严格为负，才接受保存局部模型的矛盾。', '',
        '若严格复核失败、支持过大、预算截止或没有负证据，结果统一为未定，不自动换求解器或重试。不能把“没找到矛盾”写成可行。', '',
        '14组OR及全部27360备选保留在完整合同中。本阶段不挑OR见证：必要AND已矛盾时，任何OR扩展都无法挽救；否则仍未定。这个逻辑无需穷举或删减OR。', '',
        '即使将来获得精确矛盾，也只排除这两个既有方向的已保存当前一阶模型。已有数值一致性尺度并非真实网络导数误差界，结论不扩展到有限步、整个参数空间或方法有效性。没有新GPU、梯度、参数方向、参数点或训练。', '',
        '[精确完整合同](exact_two_column_full_first_order_contract_v1.json) · [单次CPU证明协议](one_CPU_two_column_obstruction_protocol_v1.json) · [下一执行器准备范围](next_CPU_obstruction_executor_preparation_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E540_TWO_COLUMN_PROOF_CONTRACT_DESIGN',input_bindings=inputs,
        contract_binding=bank,protocol_binding=proof_plan,case_counts=counts,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        new_solver_calls=0,framework_imported=False,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E540_CPU_DESIGN',AND_rows=len(rows),OR_alternatives=27360,new_solver_calls=0,CPU_seconds=time.monotonic()-e.BEGAN)))


if __name__=='__main__':main()
