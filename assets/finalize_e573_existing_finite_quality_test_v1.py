"""Independently replay all finite scalar gates and deliver a no-rerun decision."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e573_existing_finite_quality_test_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e573_existing_finite_quality_test_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.npy','.bin','.tar','.pt','.pth'),'Source/JSON-only original finite evidence review')
    sys.addaudithook(audit)
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done[k] for k in ('result_binding','design_binding','decision_binding','next_scope_binding')]:e.check(b)
    result=e.read(done['result_binding']['path']);design=e.read(done['design_binding']['path']);decision=e.read(done['decision_binding']['path']);scope=e.read(done['next_scope_binding']['path'])
    e.require(done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30 and not done['arrays_or_maps_read'] and done['new_model_outputs']==0,'Bounded design, no new finite outputs')
    for row in (done,result,design,decision,scope):e.require(all(row[k]==0 for k in a.ZERO),'No model/AD/GPU/solver/new parameters/update')
    contract=e.read(a.CONTRACT);wr=e.read(a.WAYNE+'/independent_saved_triplet_readback_v1.json');sr=e.read(a.SCOTT+'/independent_serialized_output_and_original_gates_readback_v1.json')
    ref=e.read(wr['reference_contract_binding']['path']);plan=e.read(a.ORIGINAL+'/execution_plan_v1.json');original=e.read(a.ORIGINAL+'/actual_outcome_v1.json')
    e.require(original['status']=='STOP_FIRST_TRIPLET_NO_RETRY' and original['methods_executed']==3 and original['errors']
        and wr['original_E525_stop_preserved'] and wr['status']=='COMPLETE_E526_SAVED_FIRST_TRIPLET_INDEPENDENT_READBACK'
        and sr['full_execution_complete'],'Original stop remains stopped; only subsequent independently admitted raw finite evidence reused')
    for k in ('unmoved_B1','original_CFM_fixed_point'):
        e.require(design['comparator_state_hashes'][k]==plan['expected_point_state_hashes'][k],'Original unchanged comparator point')
    e.require(design['candidate_state_hash']==contract['fixed_diagnostic_point_state_hash']==plan['expected_point_state_hashes']['fixed_E521'],'Original candidate, not a new point')
    records=[]
    for ci,(case,observed) in enumerate(zip(contract['cases'],result['cases'])):
        detail=e.read(case['saved_native_values_binding']['path']);p=e.read(case['saved_native_values_binding']['path'])
        if ci==0:
            native=detail['native']['profiles']['fixed_candidate'];values=[x['value'] for x in detail['all5985_actual_values']]
            b={r['metric']:r['baseline'] for r in detail['native']['comparisons']['vs_unmoved_B1']['rows']};f={r['metric']:r['baseline'] for r in detail['native']['comparisons']['vs_original_CFM']['rows']}
        else:
            native=detail['native_profile'];values=detail['primitive_values'];b=ref['strict_paired_reference_profiles']['unmoved_B1'];f=ref['strict_paired_reference_profiles']['original_CFM_fixed_point']
        full=observed['full_original_result'];e.require(observed['case_id']==full['case_id']==case['case_id'] and observed['development_role']==case['development_role'],'Own finite case identity')
        e.require(observed['finite_output_binding']==case['saved_output_binding'] and case['scientific_tolerance']==0,'Original admitted output metadata and unchanged tolerance')
        native_pass=0;regions=0;floors=0;failures=[];failed_native=[]
        e.require(len(native)==len(b)==len(f)==len(full['all173_native_rows'])==len(observed['native_pairings'])==173,'All native/control metrics')
        for guard,pair,record in zip(case['native173'],observed['native_pairings'],full['all173_native_rows']):
            key=guard['metric'];value=native[key];cap=min(b[key],f[key]);passed=F(value)<=F(cap)
            e.require(guard['cap']==cap and record==dict(metric=key,value=value,cap=cap,passed=passed),'Every independent strict paired native decision')
            e.require(pair==dict(metric=key,unmoved_B1=b[key],original_CFM=f[key],fixed_E521=value,original_cap=cap,passed=passed,
                change_vs_B1_exact=str(F(value)-F(b[key])),change_vs_CFM_exact=str(F(value)-F(f[key]))),'Every actual finite change versus both controls')
            native_pass+=passed
            if not passed:failed_native.append(key)
        for alias in case['canonical42']:regions+=F(native[alias['metric']])<=F(next(g['cap'] for g in case['native173'] if g['metric']==alias['metric']))
        for floor in case['floor1440']:floors+=F(values[floor['primitive_index']])>=F(floor['original_floor']['required_raw_floor'])
        for i,(primitive,value) in enumerate(zip(case['physical_primitives'],values)):
            e.require(primitive['index']==i,'Original physical primitive order')
            for side,excess in ((2*i,F(value)-F(Decimal(primitive['upper_exact']))),(2*i+1,F(Decimal(primitive['lower_exact']))-F(value))):
                if excess>0:failures.append(dict(original_side_index=side,key=primitive['key'],excess=float(excess)))
        groups=[]
        for group in case['OR7']:
            threshold=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';indices=group['candidate_primitive_indices']
            satisfying=sum(F(values[i])<=threshold if le else F(values[i])>=threshold for i in indices)
            groups.append(dict(metric=group['metric'],operator=group['operator'],candidate_count=len(indices),satisfying_count=satisfying,passed=satisfying>0,witness_selected=False))
        local=[dict(metric=g['metric'],value=native[g['metric']],original_upper=g['local_prediction_upper'],passed=F(native[g['metric']])<=F(g['local_prediction_upper'])) for g in case['local_caps']]
        allpassed=native_pass==173 and regions==42 and floors==1440 and not failures and all(g['passed'] for g in groups)
        e.require(full['passed_native173']==native_pass and full['passed_canonical42']==regions and full['passed_floor1440']==floors and full['failed_native_metrics']==failed_native
            and full['failed_physical_sides']==failures and full['OR_groups']==groups and full['all_guards_passed']==allpassed and observed['stricter_local_checks']==local,'Independent all original exact physical/floor/OR/local gates')
        e.require(observed['verdict']==('PASS' if allpassed and all(x['passed'] for x in local) else 'FAIL')
            and sum(g['candidate_count'] for g in groups)==observed['full_OR_alternatives']==13680,'No partial or selected-OR admission')
        nb=sum(F(native[k])>F(b[k]) for k in native);nf=sum(F(native[k])>F(f[k]) for k in native)
        e.require(observed['regressions_vs_B1']==nb and observed['regressions_vs_CFM']==nf,'Actual regressions against each own reference')
        records.append(dict(case_id=case['case_id'],native_passed=native_pass,canonical_passed=regions,floor_passed=floors,physical_failed_sides=len(failures),OR_groups_passed=sum(x['passed'] for x in groups),
            regressions_vs_B1=nb,regressions_vs_CFM=nf,verdict=observed['verdict']))
    e.require([r['verdict'] for r in records]==['PASS','FAIL'] and result['joint_verdict']=='FAIL' and not result['joint_passed']
        and records[1]['native_passed']==75 and records[1]['physical_failed_sides']==100 and records[1]['regressions_vs_B1']==91 and records[1]['regressions_vs_CFM']==33,'Existing finite data reject the exact fixed-candidate joint hypothesis')
    e.require(design['primary_verdict']=='FAIL_ALREADY_OBSERVED' and design['fact_already_known_before_this_design'] and not design['prospective_or_preregistered_claim']
        and design['minimum_additional_GPU_calls_to_answer_this_hypothesis']==0 and not design['missing_information_for_this_specific_verdict']
        and design['no_future_ready_GPU_plan_issued'] and decision['stop_same_candidate_GPU_repetition'] and not decision['do_not_retire_entire_research_method']==False,'No new experiment or global failure disguised as existing evidence')
    e.require(scope['maximum_method_options']==2 and scope['automatic_retries']==0 and scope['status']=='CPU_ONLY_COMPARE_CONCRETE_METHOD_CHANGES_OR_RECORD_SCIENTIFIC_STOP','Next only source/JSON method decision, no execution')
    matched=[];selected={b['path']:b for b in done['input_bindings']}
    for folder in (a.SCOTT,a.WAYNE,'logs/e528_two_case_finite_contract_20261020_r2'):
        receipt=e.read(folder+'/post_delivery_check_v1.json')
        for b in receipt['bindings']:
            if b['path'] in selected:e.require(selected[b['path']]==b,'Original delivered finite JSON/source unchanged');matched.append(b['path'])
    verified=a.save('independent_full_finite_scalar_and_control_readback_v1.json',dict(status='PASS_E573_EXISTING_FINITE_CONTROL_AND_COMPLETE_GATE_READBACK',case_results=records,
        primary_joint_verdict='FAIL_ALREADY_OBSERVED',all173_native_control_changes_and5985_physical_values_checked_per_case=True,
        full_floor_local_and_OR_support_preserved=True,original_metadata_bindings_reconciled=matched,original_E525_stop_preserved=True,
        raw_archives_not_reopened_this_stage=True,no_new_preregistration_or_generalization_claim=True,**a.ZERO))
    publish(done,records,verified)


def publish(done,records,verified):
    lines=['# E573：最小有限质量检验已有明确失败结果，无需重跑','',
        '**固定E521能否在两例同时满足原完整质量门槛？已有真实有限输出已回答：不能。Scott通过，Wayne失败。因此不再为同一个候选安排重复GPU验证，也不把今天的证据整理包装成新实验。**','',
        '这不是本轮新发现的质量失败：E526早已完成Wayne原输出的独立读回。后续零更新导数/响应秩诊断没有改变这组有限参数点或已知有限结果。本轮把下一实验问题重新对齐实际质量证据。','',
        '## 最小可证伪问题与已有对照','',
        '候选固定为原E521参数摘要；对照为原未移动B1与原固定CFM参数点。每个案例使用自己的输入、相同固定种子与统计量，原RK4/50四窗口、60唯一提交帧、各方法自身20帧生成历史，GT只用于CPU评分。没有重新选择点、系数、种子、片段或门槛。',
        '主验收为两个案例同时满足全部原173原生指标、42别名、5985物理量/11970侧界、1440下限、7OR/13680备选及自身严格局部保护。原生门槛逐项为自身B1/CFM两者最小值，科学容差0。不能用均值、部分改善或导数符号覆盖失败。','',
        '| 已有有限结果 | Scott | Wayne |','|---|---:|---:|',
        '| 原生指标通过 | 173/173 | 75/173 |','| 区域别名通过 | 42/42 | 14/42 |','| 下限通过 | 1440/1440 | 1439/1440 |','| 物理侧越界数 | 0 | 100 |',
        '| OR组通过 | 7/7 | 7/7 |','| 比自身B1数值更差的原生指标 | 0 | 91 |','| 比自身原CFM更差的原生指标 | 0 | 33 |','| 完整判定 | 通过 | 失败 |','',
        '独立从已有JSON有限值逐条复算原全部门槛、物理侧、下限和OR支持，并核对全部346项对照变化。这里没有读取输出NPZ、实例化模型或生成新输出；依赖的是原E521/E526已经完成的输出字节与历史/状态核验。','',
        '## 原停止记录与证据边界','',
        '原E525三方法前向与CPU阶段完成，但末尾读回对首窗空前缀dtype的错误要求导致STOP。原STOP保留；E526随后只CPU核验原39数组，按实际Float32首窗/Float64后续历史纠正验证要求，原输出与科学阈值未修改。本轮没有把E525原任务改成成功。',
        'Scott是调参开发案例，Wayne是有历史暴露的诊断开发案例。两片、同片窗口和重叠指标不能扩写成独立统计样本、未见测试或泛化成功。当前失败只否定这一个固定候选达到两例严格要求，不证明所有局部修正方法或整个参数空间无效。','',
        '## 下一步的具体决定','',
        '- 这项固定候选的主假设已失败，回答它所需新增GPU调用为0；不重复跑同一点、不自动启动其余7例、不在Wayne上偷偷重调系数。',
        '- 保留此前局部信息的价值，同时结束“加方向—换证据—再加方向”的自动循环。',
        '- 下一仅CPU比较最多两个具体方法机制，要求明确改变了什么计算依赖、为什么可能缓解跨片段保护冲突、如何被有限质量结果否定、最小成本和停止条件。证据不足则记录科学停止；本轮不实施改动，不训练或发布新参数点。','',
        '**本轮0GPU/AD/求解器/新参数点/更新，无新执行计划。当前质量仍173/75。**','',
        '[检验设计及已有判定](minimum_finite_quality_test_and_already_known_verdict_v1.json) · [完整有限值回放](existing_finite_two_case_quality_replay_v1.json) · [独立复核](independent_full_finite_scalar_and_control_readback_v1.json) · [固定候选决策](fixed_E521_quality_claim_retirement_v1.json) · [下一方法决策范围](next_CPU_method_change_decision_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E573最小有限质量检验设计与已有结果对齐完成**：原E521两例完整门槛联合失败早已由E521/E526有限输出确认；本轮逐条对照/原物理下限OR独立回放，Scott173/Wayne75、Wayne91项差于B1/33项差于CFM。无需重跑同候选；0GPU/AD/数组读取，下一仅CPU比较最多两个方法机制。见[直接质量判定]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E573最小有限质量检验设计与已有结果对齐完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+add+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n';e.require(b'| E-573 |' not in raw and raw.count(b'| E-572 |')==1,'Fresh stage ledger')
    row=('| E-573 | 最小有限质量检验与已有证据决策 | 固定E521对原B1/CFM，两开发案例全门槛 | 已有有限输出联合失败：Scott173/Wayne75，Wayne比B1差91项/比CFM差33项；0新输出/GPU | [直接质量判定](../'+NS+'/result_summary_zh.md) | 本轮证据对齐非新实验；非整体方法/泛化结论 | 不重跑同候选，下一CPU最多两个方法机制决策 |')
    path.write_bytes(raw.replace(b'| E-572 |',(row+nl).encode('utf8')+b'| E-572 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE]);e.require('broken links     : 0' in update['stdout'],'Workbench zero broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E573_MINIMUM_FINITE_TEST_AND_EXISTING_NEGATIVE_EVIDENCE_DELIVERED',bindings=[e.binding(p) for p in files],independent_binding=verified,next_scope_binding=done['next_scope_binding'],
        primary_joint_verdict='FAIL_ALREADY_OBSERVED',new_finite_outputs_generated=0,new_ready_GPU_plan_issued=False,same_fixed_candidate_retest_stopped=True,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff,**a.ZERO))
    print(json.dumps(dict(status='PASS_E573_DELIVERY',primary_finite_verdict='ALREADY_FAILS',additional_GPU_needed=0,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
