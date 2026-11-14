"""Independent full fifth-column readback and bounded next-check design delivery."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from collections import Counter
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e570_five_column_joint_information_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e570_five_column_joint_information_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def determinant(matrix):
    """Independent rational triangular elimination; no fitted direction coordinates."""
    x=[row[:] for row in matrix];result=F(1)
    for j in range(len(x)):
        pivot=next((i for i in range(j,len(x)) if x[i][j]),None)
        if pivot is None:return F(0)
        if pivot!=j:x[pivot],x[j]=x[j],x[pivot];result=-result
        d=x[j][j];result*=d
        for i in range(j+1,len(x)):
            factor=x[i][j]/d
            for k in range(j+1,len(x)):x[i][k]-=factor*x[j][k]
            x[i][j]=F(0)
    return result


def main():
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done[k] for k in ('contract_binding','review_binding','protocol_binding','next_scope_binding')]:e.check(b)
    e.require(done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30 and not done['framework_imported'] and not done['parameter_material_read']
        and all(done[k]==0 for k in a.ZERO),'Actual JSON-only zero-execution information analysis')
    bank=e.read(done['contract_binding']['path']);review=e.read(done['review_binding']['path']);proof=e.read(a.PROOF);old=e.read(proof['contract_binding']['path'])
    plan=e.read(a.PREV+'/execution_plan_v1.json');joint=e.read(plan['joint_contract_binding']['path']);registry=e.read(a.PREV+'/saved_five_column_two_case_response_registry_v1.json')
    e.require(bank['fixed_point_state_hash']==old['fixed_point_state_hash']==registry['fixed_point_state_hash'] and bank['columns'][:4]==old['columns'] and len(bank['columns'])==5,'Same exact E521 and coordinate identities')
    e.require(len(bank['conjunction_rows'])==len(old['conjunction_rows'])==27168 and bank['canonical_aliases']==old['canonical_aliases'] and len(bank['canonical_aliases'])==84,'All original rows and aliases')
    for new,previous in zip(bank['conjunction_rows'],old['conjunction_rows']):
        restored=dict(new,slack_derivatives_exact=new['slack_derivatives_exact'][:4])
        e.require(len(new['slack_derivatives_exact'])==5 and restored==previous,'Every old row, source metadata, constant and all four old columns byte-value preserved')
    rows={r['row_id']:r for r in bank['conjunction_rows']};independent_support=[[F(0)]*5 for _ in range(5)];case_counts=[]
    for ci,(case,entry,recorded) in enumerate(zip(joint['cases'],registry['cases'],review['case_summaries'])):
        e.require(recorded['case_id']==entry['case_id']==case['case_id'],'Original own case')
        binding=entry['columns'][4]['response_binding'];e.check(binding);response=e.read(binding['path']);native={r['metric']:r for r in response['native_rows']}
        guards={r['metric']:r for r in case['native173']};own=[r for r in bank['conjunction_rows'] if r['case_index']==ci]
        for row in own:
            kind=row['kind']
            if kind in ('native','stricter_local'):
                source=native[row['metric']];slope=-F(source['plus_derivative']);cap=guards[row['metric']]['cap'] if kind=='native' else row['original_local_cap'];constant=F(cap)-F(source['value'])
            else:
                i=row['primitive_index'];source=response['primitive_rows'][i];value=F(source['value']);slope=F(source['plus_derivative'])
                if kind=='floor':constant=value-F(row['original_floor']['required_raw_floor'])
                else:
                    physical=case['physical_primitives'][i];upper=row['original_side_index']%2==0
                    constant=F(Decimal(physical['upper_exact']))-value if upper else value-F(Decimal(physical['lower_exact']))
                    if upper:slope=-slope
            e.require(F(row['constant_exact'])==constant and F(row['slack_derivatives_exact'][4])==slope,'Independent every fifth AND derivative and original constant')
        groups=[g for g in bank['OR_groups'] if g['case_index']==ci];prior_groups=[g for g in old['OR_groups'] if g['case_index']==ci]
        for g,prior,original in zip(groups,prior_groups,case['OR7']):
            e.require({k:v for k,v in g.items() if k!='alternatives'}=={k:v for k,v in prior.items() if k!='alternatives'} and not g['witness_selected'],'Original OR group metadata')
            e.require([x['primitive_index'] for x in g['alternatives']]==original['candidate_primitive_indices'],'All original OR indices')
            sign=-1 if original['operator']=='some_cell_le' else 1;bound=F(Decimal(original['bound_exact']))
            for row,previous in zip(g['alternatives'],prior['alternatives']):
                primitive=response['primitive_rows'][row['primitive_index']];constant=bound-F(primitive['value']) if sign<0 else F(primitive['value'])-bound
                restored=dict(row,slack_derivatives_exact=row['slack_derivatives_exact'][:4])
                e.require(restored==previous and len(row['slack_derivatives_exact'])==5 and F(row['constant_exact'])==constant
                    and F(row['slack_derivatives_exact'][4])==sign*F(primitive['plus_derivative']),'Every old OR entry and exact fifth derivative independently read back')
        for kind in ('native','physical','floor','stricter_local'):
            selected=[r for r in own if r['kind']==kind]
            for sign,key in ((1,'formal_positive_orientation_counts'),(-1,'formal_negative_orientation_counts')):
                counts=Counter()
                for row in selected:
                    constant=F(row['constant_exact']);slope=sign*F(row['slack_derivatives_exact'][4]);state='failed' if constant<0 else 'boundary' if constant==0 else 'positive_slack'
                    counts[state+('/improves' if slope>0 else '/erodes' if slope<0 else '/unchanged')]+=1
                e.require(dict(counts)==recorded[key][kind],'Independent sign/positive margin/failed inventory')
        failed=dict(Counter(r['kind'] for r in own if F(r['constant_exact'])<0));e.require(failed==recorded['negative_constants_by_kind']==({'native':98,'physical':100,'floor':1} if ci else {}),'Original failures unchanged')
        e.require(recorded['positive_ray_unrepairable_failed_rows']==[r['row_id'] for r in own if F(r['constant_exact'])<0 and F(r['slack_derivatives_exact'][4])<=0]
            and recorded['negative_ray_unrepairable_failed_rows']==[r['row_id'] for r in own if F(r['constant_exact'])<0 and F(r['slack_derivatives_exact'][4])>=0],'Both formal rays retain actual unrepairable failures')
        case_counts.append(dict(case_id=case['case_id'],rows=len(own),all_OR_alternatives=sum(len(g['alternatives']) for g in groups),exact_failure_counts=failed))
        # Independent output-geometry slopes on the five support rows only.
        for j,column in enumerate(entry['columns']):
            e.check(column['response_binding']);actual=e.read(column['response_binding']['path']);nm={r['metric']:r for r in actual['native_rows']}
            for k,p in enumerate(proof['support_rows']):
                if p['case_index']!=ci:continue
                independent_support[k][j]=-F(nm[p['metric']]['independent_plus']) if p['kind']=='native' else F(actual['primitive_rows'][p['primitive_index']]['independent_plus'])
    projection=review['old_exact_proof_projection'];support=[rows[k] for k in proof['row_ids']];matrix=[list(map(F,r['slack_derivatives_exact'])) for r in support]
    exact_det=determinant(matrix);independent_det=determinant(independent_support)
    e.require(exact_det==F(projection['saved_five_row_determinant_exact'])!=0 and independent_det!=0,'Independent elimination verifies saved rank5 and independent analytic response rank5')
    weights=list(map(F,proof['proof_weights_exact']));residuals=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,support)),F(0)) for j in range(5)]
    constant=sum((w*F(r['constant_exact']) for w,r in zip(weights,support)),F(0))
    e.require(projection['support_rows']==support and projection['exact_residuals']==list(map(str,residuals)) and residuals[:4]==[F(0)]*4
        and residuals[4]!=0 and str(constant)==proof['weighted_constant_exact'],'Exact proof projection, old certificate and constants preserved')
    e.require(len(bank['OR_groups'])==14 and sum(len(g['alternatives']) for g in bank['OR_groups'])==27360 and bank['scientific_tolerance']==0 and bank['no_OR_witness_selected'],'Full disjunctive obligations retained')
    measured=e.read(a.PREV+'/actual_retained_Scott_response_information_v1.json')
    e.require(F(measured['mixed5_combined']['exact_proof_projection'])==residuals[4] and measured['mixed5_combined']['output_response_exceeds_original_agreement_scale']
        and review['original_old_native4_case_and_joint_adjoints']==measured['old_native4_case_adjoints']+[measured['old_native4_combined_adjoint']]
        and review['original_mixed5_cases_and_joint']==measured['mixed5_cases']+[measured['mixed5_combined']],'Separate actual old and new case/joint pairing records')
    protocol=e.read(done['protocol_binding']['path']);next_scope=e.read(done['next_scope_binding']['path'])
    e.require(protocol['maximum_solver_calls']==1 and protocol['solver_seconds']==20 and protocol['owner_seconds']==120 and protocol['new_solver_calls']==0
        and protocol['automatic_retries']==0 and protocol['worker_RSS_bytes']==2<<30 and next_scope['maximum_solver_calls']==1,'One later bounded CPU proof-multiplier search only, not run here')
    independent=a.save('independent_full_fifth_column_readback_v1.json',dict(status='PASS_E570_ALL_ORIGINAL_ROWS_AND_NEW_FIFTH_COLUMN',case_counts=case_counts,
        exact_saved_support_determinant=str(exact_det),independent_analytic_support_determinant=str(independent_det),exact_saved_response_rank=5,independent_analytic_response_rank=5,
        old_four_columns_and_every_original_constant_preserved=True,all_AND_rows=27168,canonical_aliases=84,OR_groups=14,OR_alternatives=27360,
        exact_old_proof_residuals=list(map(str,residuals)),finite_feasibility_or_quality_not_claimed=True,**a.ZERO))
    publish(done,review,protocol,independent,exact_det,independent_det)


def publish(done,review,protocol,independent,exact_det,analytic_det):
    projection=review['old_exact_proof_projection'];mixed=review['original_mixed5_cases_and_joint'][-1]
    lines=['# E570：五列实测信息已完整合并，下一先检查CPU必要条件','',
        '**五列保存响应确实具有五个独立列，但单独沿新增方向的正反两种形式方向都不能修复全部失败条件。当前最有价值的下一步是一次CPU必要条件检查，无需新增GPU测量。**','',
        '## 本轮回答了什么','',
        '原四列精确矛盾的五个支持行，在第五列上的精确投影约{:.12g}，明确非零。旧四列证明保留有效，但这组旧乘子不能直接排除五列联合模型。保存五行×五列行列式精确非零，独立有理数消元和独立解析响应也给出秩5。这是保存局部响应信息，不是全参数空间秩、导数误差保证或可行性结论。'.format(projection['new_column_projection_float']),
        '新方向联合mixed5违约目标导数约+{:.12g}，正向趋差；反向使该组合下降，但不能据此忽略单项失败和Scott保护条件。本轮没有选择方向符号、拟合系数或生成参数点。'.format(float(F(mixed['actual_joint_q_dot_JVP_exact']))),'',
        '| 案例与形式方向 | 失败原生改善/趋差/不变 | 已通过原生余量被侵蚀 |','|---|---:|---:|']
    for case in review['case_summaries']:
        for label,key in (('正向','formal_positive_orientation_counts'),('反向','formal_negative_orientation_counts')):
            c=case[key]['native'];lines.append('| {} {} | {}/{}/{} | {} |'.format(case['case_id'],label,c.get('failed/improves',0),c.get('failed/erodes',0),c.get('failed/unchanged',0),c.get('positive_slack/erodes',0)+c.get('boundary/erodes',0)))
    lines+=['','这里的“余量侵蚀”是导数趋势，不等于当前已经失守；失败项在某条射线上无法修复，指对应保存一阶不等式的负常数且导数不利。指标重叠，不是独立样本。原指标与原门槛均未更改。','',
        '## 原完整合同保持','',
        '27168条AND、84个区域别名、14个OR组全部27360备选均保留；逐条常数和旧四列完全相同，只增加已准入第五列。Scott两条严格局部保护、物理5985量/11970侧界及每例1440下限均包含。独立读回逐条核对新列与实际响应及两种符号，没有筛选OR见证。',
        '旧native4自身/联合参数伴随与新mixed5自身/联合输出配对分别保留。五项精确原证明投影和Float64权重投影分离；小舍入残差不用于制造新信息。','',
        '## 下一步为何先用CPU','',
        '设计一次必要AND矛盾检查：最多一次20秒CPU搜索、120秒共享owner、2GiB worker。搜索变量仅为非负证明乘子，不是修正方向系数；候选最多6个支持行，须独立精确核验五列残差严格为0、乘子非负且和为1、原常数加权严格为负。',
        '若通过，只能排除这五列的冻结局部模型，并由必要AND矛盾排除所有OR扩展；不能外推真实非线性或完整参数空间。若没有精确证据、超时或数值错误，结果为UNDECIDED，不能声称可行，不自动重试或追加GPU。',
        '**本轮0GPU/AD/求解器/参数点/更新；原质量仍Scott173/173、Wayne75/173。下一仅CPU执行器预检，通过后最多一次证明检查。**','',
        '[五列完整合同](exact_five_column_full_first_order_contract_v1.json) · [联合分析](five_column_joint_information_review_v1.json) · [独立逐条读回](independent_full_fifth_column_readback_v1.json) · [下一CPU检查设计](next_one_CPU_five_column_obstruction_design_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E570五列完整联合分析完成**：五支持行保存/独立解析响应秩5，旧四列证明不再消去新增列；但正反单列均不能修复全部Wayne失败项。27168AND/84别名/14OR及27360备选逐条保持，0GPU/AD/求解/新点，质量173/75不变；下一仅一次有界CPU五列必要条件证明检查。见[联合记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E570五列完整联合分析完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require(b'| E-570 |' not in raw and raw.count(b'| E-569 |')==1,'Fresh stage ledger row')
    row=('| E-570 | 五列同点响应完整联合信息 | 原四列/常数不变、第五列全AND/OR与秩5独立复核 | 正反单列均有失败项不可修复，五列联合可行性未求解；0GPU/求解 | [联合记录](../'+NS+'/result_summary_zh.md) | 仅保存局部信息，非有限质量/全空间结论 | 下一一次CPU五列证明乘子检查，无新梯度批次 |')
    path.write_bytes(raw.replace(b'| E-569 |',(row+nl).encode('utf8')+b'| E-569 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE]);e.require('broken links     : 0' in update['stdout'],'Workbench zero broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E570_FIVE_COLUMN_FULL_INFORMATION_DELIVERED',bindings=[e.binding(p) for p in files],independent_binding=independent,next_scope_binding=done['next_scope_binding'],
        exact_saved_response_rank=5,independent_analytic_response_rank=5,five_column_joint_feasibility='NOT_SOLVED',training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff,**a.ZERO))
    print(json.dumps(dict(status='PASS_E570_DELIVERY',saved_response_rank=5,new_GPU_calls=0,new_solver_calls=0,broken_links=0)))


if __name__=='__main__':main()
