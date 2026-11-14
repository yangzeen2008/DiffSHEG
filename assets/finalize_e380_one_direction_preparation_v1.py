"""Deliver a concrete unexecuted one-direction case and CPU evidence."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e380_one_direction_v2 as p
SOURCE='assets/finalize_e380_one_direction_preparation_v1.py'


def closed(result):
    clean=result['owned_cleanup']
    return (clean['job_empty'] and clean['job_close']['closed']
        and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'])


def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    prepared=p.load('prepared_review_v1.json');preflight=p.load('real_input_CPU_preflight_v1.json')
    native=p.load('native_smoke_result_v1.json');ready=p.load('startup_acceptance_v1.json')
    p.require(prepared['status']=='PASS_E380_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED'
        and preflight['status']=='PASS_E380_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY'
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP'
        and ready['status']=='PASS_E380_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED'
        and not prepared['errors'] and not native['errors'] and closed(prepared) and closed(native),
        'Real CPU input review, raw-clock nested Job hard-stop, physical handle closure and startup acceptance passed')
    p.require(preflight['CPU_seconds']<60 and prepared['CPU_parent_seconds']<80
        and preflight['CPU_peak_RSS_bytes']<2<<30 and preflight['full_original_material_SHAs_verified']
        and preflight['original552_named_coordinates_verified'] and preflight['expected_entries_independently_reviewed']==560
        and preflight['actual_JVP_observations']==0,'Bounded real-input CPU checks, no actual JVP observations')
    materials={r['role']:r for r in protocol['materials']}
    for row in protocol['materials']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original full-CPU-SHA-verified input identities unchanged')
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
    old=p.read(materials['prior_CPU_technical_stop']['binding']['path'])
    p.require(old['status']=='E380_CPU_PREFLIGHT_STOP_NO_RETRY' and old['GPU_started'] is False and closed(old),
        'Original first combined process/RSS guard stop retained and original resources closed')
    p.require(not any((p.OUT/name).exists() for name in ('user_authorization_v1.json','pipeline_deadline_v1.json',
        'run_consumed_v1.json','direction_primal_and_tangent_v1.npz','worker_result_v1.json','author_review_v1.json')),
        'Actual case unexecuted, no GPU authorization issued, no fabricated observed review')
    proposal=p.save('prospective_single_actual_case_v1.json',dict(
        status='READY_FOR_SEPARATE_HUMAN_ACCEPTANCE_NOT_AUTHORIZED_NOT_EXECUTED',
        scope=p.SCOPE,protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],
        CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],orchestrator_binding=p.snapshot(p.COORD)['binding'],
        proposed_total_seconds=600,worker_phase_stop_at_owner_second=480,independent_GPU_stop_at_owner_second=500,
        CPU_phase_maximum_seconds=80,all_CPU_work_stops_by_owner_second=580,cleanup_inside_original600=True,
        actual_device_name=p.GPU_NAME,actual_device_UUID=p.UUID,local_device_only_no_remote_server=True,
        direction_index=0,direction_metric=protocol['direction_metric'],direction_raw_norm=protocol['direction_raw_norm'],
        actual_model=protocol['reference_sources']['complete_condition'],anchor_hash=protocol['temporary_anchor_hash'],
        parameter_directions=1,complete_windows=4,RK4_steps_per_window=50,network_field_calls=800,
        zero_reverse_backward=True,zero_optimizer_updates=True,no_finite_difference=True,no_new_candidate_or_solve=True,
        host_RSS_cap_bytes=8<<30,CUDA_allocator_allocated_cap_bytes=10<<30,CPU_RSS_cap_bytes=2<<30,output_bytes_cap=32<<20,
        actual_GPU_host_disk_inventory_required_before_model_start=True,
        output_capture='22 original primal/tangent arrays durably saved UNADMITTED before post-run full hashes; partial/failed capture never admitted.',
        exact_saved_primal_arrays_required=13,generated_history_tangent_boundaries_required=3,
        existing_native_adjoint_checks_required=28,numerical_adjoint_tolerance=protocol['adjoint_tolerance_rule'],
        independent_CPU_Decimal60_dots_required=True,source_state_B1_RNG_options_objects_versions_and_resources_required_restored=True,
        original_scientific_caps_unchanged=True,all173_42_1440_upper_gates_preserved=True,
        known_open_limitations=['Actual complete-model forward-AD operator coverage and runtime/peak memory remain unmeasured.',
            'First CPU process-count/RSS guard stopped without disaggregated observations; no cause established. Same2GiB v2 preflight passed; future CPU violations now record actual members and RSS. This does not establish an environmental root-cause fix.',
            'Numerical agreement for one direction does not validate all20 directions, restricted-span feasibility, finite correction safety or quality.'],
        failure_policy='Stop on unsupported operator, missing/nonfinite derivative, primal mismatch, any failed adjoint, clock/RSS/CUDA/output/STOP violation. No retry, reverse-mode fallback, second direction or automatic20 batch.',
        hard_stop_is_not_runtime_prediction=True,training_authorized=False,sealed_holdout_authorized=False))
    summary=dict(status='PASS_E380_ONE_DIRECTION_EXECUTOR_CPU_PREPARATION_DELIVERED_GPU_NOT_STARTED',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],
        real_CPU_preflight_binding=p.snapshot(p.NS+'/real_input_CPU_preflight_v1.json')['binding'],
        CPU_cleanup_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],native_stop_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],
        prospective_actual_case_binding=proposal,original_first_CPU_stop_binding=materials['prior_CPU_technical_stop']['binding'],
        first_CPU_combined_guard_stop_root_cause_established=False,CPU_bound_not_relaxed=True,
        CPU_seconds=preflight['CPU_seconds'],CPU_parent_seconds=prepared['CPU_parent_seconds'],CPU_peak_RSS_bytes=preflight['CPU_peak_RSS_bytes'],
        full_original_material_SHA_checks_completed=True,full_direction_bytes=1248337792,full_anchor_delta_bytes=1248337792,
        original552_names_and_coordinates_verified=True,archived_output_normal_row_hashes_verified=20,
        existing_expected_adjoint_entries_independently_checked=560,actual_observed_JVP_entries=0,
        real_complete_model_JVP_compatibility_proven=False,actual_JVP_cost_or_peak_memory_measured=False,
        native_nested_process_hard_stop_and_original_CPU_resources_closed=True,
        future_single_case_total_seconds=600,future_parameter_directions=1,future_field_calls_per_network=800,
        future_exact_primal_arrays=13,future_internal_prefix_tangents=3,future_native_adjoint_checks=28,
        prospective_scope_requires_separate_actual_human_acceptance=True,no_actual_case_authorization_issued=True,
        no_auto20_direction_batch_or_new_solve=True,original_reference_quality_passed=147,original_reference_quality_total=173,
        rejected_candidate_quality_passed=146,rejected_candidate_quality_total=173,quality='LOCAL_REGRESSION_STOP',
        new_GPU_calls=0,new_model_calls=0,new_JVPs=0,new_parameter_VJPs=0,new_parameter_points=0,new_solves=0,new_updates=0,
        training_authorized=False,paper_files_edited=False)
    b=p.save('execution_summary_20261018_v1.json',summary);target=b['path']
    notice=(f'> **2026-10-18 E380单方向真实JVP执行器CPU准备完成，GPU未启动**：固定原E346/完整真实参考模型与第1现有方向（右指0:10强度能量单位梯度），CPU完整校验1.248GB方向及1.248GB起点位移的SHA、552命名参数/156042224坐标和范数，20归档输出导数逐行SHA及560预期伴随值Decimal60复核通过。'
        '无checkpoint适配器保留原浮点/噪声/生成历史，要求8个原随机抽样无方向导数，先保存22原值/导数数组再做昂贵完整哈希和恢复；真实CPU复核要求13原值逐字节一致、3内部前缀与28原生伴随值全部通过，数值容差预先固定，原173/42/1440/上界科学门限不变。'
        f'CPU{preflight["CPU_seconds"]:.3f}秒，峰值{preflight["CPU_peak_RSS_bytes"]}字节；真实嵌套Job/原QPC硬停与原句柄关闭通过。首轮CPU进程数/RSS合并守卫停止保留，缺细分读数、根因未证；v2相同2GiB限制通过并增强失败观测，不写成根因修复。'
        '具体未来单例最多600秒（GPU480/独立500、CPU80且截至580、清理含在600），一次800场、8GiB主存/10GiB CUDA分配/32MiB输出；预算不是耗时预测，未证真实算子覆盖或显存可用。只绑定本机原4070 SUPER，不需远端GPU；启动前需实时资源预检和单例新授权。'
        '本轮无真实模型/JVP/GPU/求解/新点/训练/论文修改；不自动20方向，不换路线或重试，参照147/173、被拒候选146/173及训练阻断不变。'
        f'见[准备证据和具体单例方案]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require('E380单方向真实JVP执行器CPU准备完成' not in text,'Unique E380 preparation delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        add='\n'+local+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E380单方向真实JVP执行器、完整实输入SHA/命名范数、预先固定13原值/28伴随复核及原QPC嵌套硬停CPU准备；实际GPU未授权/启动。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-380 |' not in text,'Unique one-direction preparation row');pos=text.index('| E-379 |')
    row=(f'| E-380 | 单方向真实JVP执行器CPU准备 | 原第1单位方向/完整E346，13原值+9导数/28伴随 | 真实大输入SHA/552命名范数及560预期Decimal60通过；CPU硬停/关闭通过，未运行模型 | [准备与具体单例](../{target}) | 待单独接受最多600秒/800场；实际算子/显存/耗时未证，首次CPU合并守卫停止根因未知 | CPU{preflight["CPU_seconds"]:.3f}秒，无GPU/AD/新点/求解/训练/论文修改 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.require(result.returncode==0,'Workbench update/check completed')
    p.require('27 open / 367 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One preparation task delivered, no broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E380_CPU_PREPARATION_DELIVERED_NO_ACTUAL_MODEL_OR_JVP',
        summary_binding=b,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        frozen_sources_protected_files_and_original_input_identities_unchanged=True,original_CPU_resources_closed=True,
        actual_GPU_authorization_not_issued=True,actual_GPU_model_AD_or_solve_calls=0,paper_files_edited=False,training_authorized=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=preflight['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
