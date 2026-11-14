"""Deliver a CPU source/API finding; never claim real-model JVP coverage."""
from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e379_directional_response_feasibility_v2 as p
SOURCE='assets/finalize_e379_directional_response_feasibility_v1.py'


def closed(outcome):
    clean=outcome['owned_cleanup']
    return (clean['job_empty'] and clean['job_close']['closed']
        and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'])


def main():
    p.c.framework_free()
    plan=p.load('CPU_audit_plan_v1.json');review=p.load('CPU_audit_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    p.c.require(review['status']=='PASS_E379_CPU_SOURCE_API_FEASIBILITY_AUDIT_ONLY'
        and outcome['status']=='PASS_E379_CPU_AUDIT_AND_ORIGINAL_RESOURCES_CLOSED' and not outcome['errors']
        and review['CPU_seconds']<60 and outcome['parent_seconds']<80 and review['CPU_peak_RSS_bytes']<2<<30
        and closed(outcome),'Bounded actual CPU source/API audit and original resource closure')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for b in review['report_bindings']:p.c.require(p.c.snapshot(b['path'])['binding']==b,'Saved audit and adjoint specification unchanged')
    report=p.load('source_API_and_unexecuted_adapter_review_v1.json')
    spec=p.load('archived_normals_and_adjoint_expectations_v1.json')
    p.c.require(report['checkpoint_path_direct_reuse_blocked']
        and report['checkpoint_free_forward_AD_adapter_implemented_but_not_executed']
        and report['measured_model_JVP_seconds'] is None and report['measured_model_JVP_peak_memory'] is None
        and not spec['real_JVP_compatibility_proven'] and spec['actual_JVP_numerical_tolerance_not_selected'],
        'Distinguish installed API blocker, unexecuted adapter and unknown real operator coverage')
    p.c.require(review['all_archived_normal_rows_rehashed']==20 and review['already_computed_expected_entries']==560
        and len(spec['permutation_archive_rows_to_current20'])==20
        and len(set(spec['permutation_archive_rows_to_current20']))==20
        and len(spec['expected_native_adjoint_response'])==28
        and all(len(row)==20 for row in spec['expected_native_adjoint_response']),
        'Original complete20 normals and all28-by20 expected adjoints, no actual JVP observations')
    old=p.read(plan['inputs']['prior_CPU_technical_stop']['binding']['path'])
    p.c.require(old['status']=='E379_CPU_AUDIT_STOP_NO_RETRY' and closed(old),'Earlier misspelled-field CPU stop retained, all original resources closed')
    next_binding=p.save('next_one_direction_executor_preparation_requirements_v1.json',dict(
        status='CPU_ONLY_FINISH_ONE_REAL_DIRECTION_OWNED_EXECUTOR_BEFORE_EXECUTION',
        scope='Complete one actual original E346 complete-reference output-JVP smoke runner, without invoking it: immutable original model/config/B1/features loader; original first current20 basis direction only; full-SHA streaming and fixed named-coordinate normalization; actual owned process/clock/STOP/RSS/CUDA/capture caps; checkpoint-free adapter; save raw outputs/tangents before expensive postchecks; exact all13 saved primal parity and three live prefix checks; all28 archived-normal adjoint checks with declared numerical tolerances before execution; independent CPU review and restoration/physical cleanup. No full20 collection, coefficient selection, solve or new candidate.',
        original_first_basis_metric=spec['current20_basis_order'][0],
        fixed_reference_hash=spec['anchor_hash'],adapter_binding=report['adapter_binding'],
        adjoint_spec_binding=report['adjoint_spec_binding'],
        required_before_real_execution=['concrete owned runner and startup preflight',
            'fixed one-case total cap including setup/input hashing/actual800 fields/export/postreview/cleanup',
            'explicit actual-case human authorization, separately from CPU preparation'],
        runtime_and_peak_memory_unknown=True,no_inferred_JVP_cost_from_VJP=True,
        all173_42_1440_existing_upper_gates_retained=True,unknown_responses_not_zero_filled=True,
        no_GPU_model_AD_or_solve_execution_authorized=True,no_automatic20_direction_batch=True,
        training_authorized=False,sealed_holdout_authorized=False))
    summary=dict(status='PASS_E379_CPU_SOURCE_API_AUDIT_AND_UNEXECUTED_ADAPTER_DELIVERED',
        audit_bindings=review['report_bindings'],adapter_binding=report['adapter_binding'],
        CPU_review_binding=p.c.snapshot(p.NS+'/CPU_audit_review_v1.json')['binding'],
        CPU_outcome_binding=p.c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        prior_CPU_stop_binding=plan['inputs']['prior_CPU_technical_stop']['binding'],
        CPU_seconds=review['CPU_seconds'],CPU_parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        torch_version=report['torch_version'],checkpoint_input_saver_has_setup_context_but_no_JVP=True,
        normal_no_grad_does_not_disable_forward_AD=True,checkpoint_free_adapter_not_executed=True,
        real_complete_model_JVP_compatibility_proven=False,real_model_JVP_cost_measured=False,
        all20_archived_output_normal_row_hashes_verified=True,all560_existing_expected_adjoint_entries_reviewed=True,
        observed_real_JVP_entries=0,original_CPU_resources_closed=True,old_CPU_technical_stop_preserved=True,
        original20_input_bytes=24966755840,original20_output_response_matrix_bytes=1843200,
        no_new_direction_coefficients_margins_or_quality_tolerances=True,
        no_complete20_route_or_runtime_selected=True,original_reference_quality_passed=147,original_reference_quality_total=173,
        rejected_candidate_quality_passed=146,rejected_candidate_quality_total=173,quality='LOCAL_REGRESSION_STOP',
        next_CPU_requirements_binding=next_binding,new_GPU_calls=0,new_model_calls=0,new_JVPs=0,new_VJPs=0,
        new_solves=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 E379真实方向响应CPU兼容性审计完成**：本机Torch2.1.0非重入checkpoint的输入保存算子有setup_context但未实现JVP，已有双数状态/前缀不能直接复用此路径；no_grad本身不关闭前向自动微分。已准备不执行checkpoint的真实四窗适配器源码，保留原float32首窗空前缀/两次原噪声、Double计算、内部历史方向响应与先取导数后detach；未调用模型，不能称真实算子兼容通过。'
        f'原20输出导数逐行SHA及28×20既有预期伴随值复核通过；强度能量到原生误差的链因子、归档顺序、8支持恢复保留。CPU{review["CPU_seconds"]:.3f}秒，峰值{review["CPU_peak_RSS_bytes"]}字节，原Job/句柄关闭；首次配置键拼写错误的CPU停止记录保留。'
        '实际JVP耗时/显存、全20方向路线和有限步质量仍未知；原参照147/173、被拒候选146/173不变。下一仅CPU补齐单方向真实执行器的流式输入、原输出一致性/28伴随数值准则与同一总预算停止/落盘/复核，真实单例须另行授权；不自动采20方向、求解、训练或写论文。'
        f'见[源码/API审计与未执行适配器]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.c.require('E379真实方向响应CPU兼容性审计完成' not in text,'Unique CPU audit delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E379真实完整模型方向响应的CPU源码/API审计、checkpoint阻碍定位、未执行适配器及20归档导数/560预期伴随项复核；无真实网络或自动微分调用。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.c.require('| E-379 |' not in text,'Unique source/API audit row')
    pos=text.index('| E-378 |')
    row=(f'| E-379 | 真实完整方向响应CPU源码/API审计 | 本机Torch/四窗历史/原噪声/临时状态/归档20导数 | checkpoint输入算子缺JVP；无checkpoint适配器未执行；560既有预期伴随项复核 | [审计与源码](../{target}) | 真实算子覆盖/耗时/显存仍未知；下一仅CPU单方向执行器准备 | CPU{review["CPU_seconds"]:.3f}秒；无GPU/模型/AD/求解/新点/训练/论文修改 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
        p.c.require(result.returncode==0,'Workbench update/check completed')
    p.c.require('27 open / 366 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One CPU audit task delivered, no broken links')
    p.c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only pre-existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E379_CPU_SOURCE_API_AUDIT_DELIVERED_NO_REAL_JVP',
        summary_binding=binding,finalizer_binding=p.c.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        all_frozen_inputs_sources_and_protected_files_unchanged=True,original_CPU_resources_closed=True,
        real_model_JVP_unexecuted=True,new_GPU_model_AD_or_solve_calls=0,training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
