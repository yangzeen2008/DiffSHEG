"""Publish CPU-only first-five preparation; never issue execution authority."""
from pathlib import Path
import json, os, subprocess, sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e384_remaining_directions_v1 as b
p=b.p
SOURCE='assets/finalize_e384_remaining_direction_preparation_v1.py'


def main():
    p.common.framework_free();b.no_actual_case()
    protocol=p.load('batch_protocol_v1.json');plan=p.load('CPU_preflight_plan_v1.json')
    review=p.load('CPU_preflight_review_v1.json');outcome=p.load('CPU_preflight_outcome_v1.json')
    native=p.load('native_smoke_result_v1.json');startup=p.load('startup_acceptance_v1.json')
    p.require(outcome['status']=='PASS_E384_CPU_CONTRACT_AND_ORIGINAL_RESOURCES_CLOSED'
        and review['status']=='PASS_E384_FIRST5_REAL_INPUT_CONTRACT_CPU_ONLY'
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP'
        and startup['status']=='PASS_E384_FIRST5_BATCH_CPU_STARTUP_GPU_NOT_STARTED','Completed CPU input and actual native lifecycle checks')
    for row in (outcome,native):
        c=row['owned_cleanup'];p.require(not row['errors'] and c['job_empty'] and c['job_close']['closed']
            and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'Original CPU Jobs and handles closed')
    p.require(review['CPU_seconds']<120 and outcome['parent_seconds']<150 and review['CPU_peak_RSS_bytes']<2<<30
        and review['future_indexed_output_columns_observed']==0 and review['generalized_reader_reproduces_actual_index0_only']
        and review['all_original560_expectations_reviewed'] and review['all_selected_input_SHAs_names_norms_verified'],
        'CPU budgets and expected-versus-observed boundary')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in plan['inputs']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Inputs unchanged since bounded full SHA review')
    p.require(protocol['direction_indices']==[1,2,3,4,5] and protocol['batch_owner_seconds']==900
        and protocol['column_total_cap_seconds']==240 and protocol['latest_new_column_start_owner_second']==640
        and protocol['minimum_free_GPU_MiB']==10240 and protocol['automatic_retries']==0
        and not protocol['automatic_following_batches'],'Fixed first-five order, original free-memory guard and strict outer caps')
    p.require([r['index'] for r in review['selected_input_reviews']]==protocol['direction_indices'],'Five real inputs reviewed in original order')
    old=p.read('logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json')
    immutable=('temporary_anchor_hash','derived_encoder_hash','expected_raw_arrays','parameter_directions',
        'field_cap','owner_seconds','worker_seconds','watchdog_seconds','CPU_seconds','parameter_VJPs',
        'new_parameter_points','optimizer_updates','reference_sources')
    views=[]
    cases=p.load('case_binding_index_v1.json')['cases']
    p.require(startup['case_index_binding']==p.snapshot(p.BATCH_NS+'/case_binding_index_v1.json')['binding']
        and startup['batch_protocol_binding']==p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'], 'Frozen root startup bindings')
    for entry in cases:
        i=entry['index'];cp=p.read(entry['protocol_binding']['path'])
        p.require(entry['protocol_binding']==p.snapshot(b.case_path(i,'protocol_v1.json'))['binding']
            and entry['CPU_plan_binding']==p.snapshot(b.case_path(i,'CPU_review_plan_v1.json'))['binding']
            and all(cp[k]==old[k] for k in immutable),'Original source/anchor and per-column scientific parameters retained')
        p.require(cp['direction_index']==i and cp['direction_raw_norm']==protocol['selected_directions'][i-1]['raw_norm']
            and cp['outer_column_total_cap_seconds']==240 and cp['outer_batch_total_cap_seconds']==900,'Every indexed direction belongs to the accepted preparation')
        result=subprocess.run([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/p.START),'--ready'],cwd=ROOT,
            env=dict(os.environ,E384_DIRECTION_INDEX=str(i),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=15)
        p.require(result.returncode==0,'Real indexed CPU startup view: '+result.stderr)
        views.append(dict(index=i,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    proposal=p.save('prospective_first5_actual_batch_v1.json',dict(
        status='CONCRETE_FIRST5_GPU_BATCH_PROPOSAL_NOT_AUTHORIZATION',scope=b.SCOPE,
        batch_protocol_binding=p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'],
        startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],
        batch_source_binding=p.snapshot(b.SOURCE)['binding'],direction_indices=[1,2,3,4,5],
        total_seconds_authorized_if_separately_accepted=900,whole_column_cap_seconds=240,
        final_cleanup_reserve_seconds=20,latest_new_column_start_owner_second=640,
        minimum_free_GPU_MiB=10240,minimum_free_host_bytes=16<<30,minimum_free_disk_bytes=2<<30,
        order='Original manifest order only; fresh complete model process per direction, no parallel GPU workers.',
        per_direction_requirements=dict(exact_original_primal_arrays=13,live_prefix_boundaries=3,
            indexed_native_adjoint_checks=28,native_directional_metrics=173,canonical_regions=42,
            smooth_transition_energies=2773,raw_face_coordinates=3060,raw_face_bounds=6120,
            original_floor_rows=1440,existential_obligations=7),
        stop_rule='Stop whole batch at any failed technical check, resource guard, original deadline or STOP file. Close original owned resources; retain completed-prefix evidence but require independent postrun exit/resource review before admission. No retries, later batches or unknown-column zero filling.',
        total_new_fields_per_network_at_most=4000,
        timing_observation=protocol['observed_single_case'],observation_not_completion_guarantee=True,
        independent_outer240_and900_override_subordinate600=True,
        current_projected_direction_coverage='1/20',coverage_only_if_all5_later_pass='6/20',
        no_sign_coefficients_weights_margins_radius_points_solves_updates_or_training=True,
        next_actual_batch_needs_separate_human_acceptance=True,GPU_started=False))
    summary=dict(status='PASS_E384_REMAINING19_PLAN_FIRST5_CPU_STARTUP_COMPLETE_GPU_NOT_STARTED',
        prospective_batch_binding=proposal,CPU_preflight_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_review_v1.json')['binding'],
        CPU_outcome_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_outcome_v1.json')['binding'],
        native_lifecycle_binding=p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],
        startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],
        CPU_seconds=review['CPU_seconds'],CPU_parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        indexed_CPU_startup_views=views,remaining19_schedule=protocol['schedule'],
        prepared_first_batch_indices=[1,2,3,4,5],later14_registered_only=True,
        current_projected_columns=1,total_fixed_directions=20,remaining_unknown_columns=19,
        full_parameter_covector_count=28,reference_quality_passed=147,quality_total=173,
        first5_input_full_SHA_bytes=protocol['minimum_selected_direction_SHA_input_bytes'],
        first5_input_names_and_norms_checked=True,expected560_entries_not_new_observations=True,
        nested_CPU_job_levels=3,original_CPU_jobs_and_handles_closed=True,
        new_GPU_calls=0,new_model_calls=0,new_network_JVPs=0,new_parameter_VJPs=0,new_parameter_points=0,new_solves=0,new_updates=0,
        no_numerical_or_scientific_threshold_changed=True,no_auto_later_batch_or_retry=True,
        training_authorized=False,sealed_holdout_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 E384剩余19方向分批方案及首批5方向CPU启动检查完成**：保持原清单次序，分5/5/5/4；仅首批原索引1至5已准备，其余14仅登记。首批6.242GB真实方向输入完整SHA、552命名张量/范数及原560预期伴随值复核通过；广义读取器仅用已验收索引0真实输出核对，不冒称新5列。CPU{review["CPU_seconds"]:.3f}秒、峰值{review["CPU_peak_RSS_bytes"]}字节；三层真实CPU Job同源QPC硬停止与原Job/句柄关闭通过，5个实际索引CPU启动视图通过。'
        '未来首批总上限900秒、每完整列240秒，含加载/哈希/采集/落盘/恢复/CPU/清理，末20秒清理，owner640秒后不启新列；保留10GiB空闲显存原门及原数值/科学门限，每列要求13原值精确、3历史前缀、28伴随及完整173/42/2773过渡能量/3060面部6120界/1440下限/7存在谓词复核，失败即停整批。原600秒子案仅为从属上限，独立240/900秒守卫优先。136.41秒首例仅为观测，不保证批量完成。'
        '本轮无GPU/网络/新导数/新点/求解/更新/训练/holdout或论文修改；实际投影覆盖仍1/20、19列未知，完整参数梯度仍28项，质量147/173不变。下一须单独接受这一次最多15分钟首批5方向真实采集及CPU复核；不自动后续批次或重试。'
        f'见[首批方案与CPU证据]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require('E384剩余19方向分批方案' not in text,'Unique E384 operational delivery')
        pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E384剩余19方向5/5/5/4固定分批及首批5方向CPU输入/索引启动/三层资源停止检查；真实GPU批次另行接受，未采新列。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-384 |' not in text,'Unique E384 experiment row');pos=text.index('| E-383 |')
    row=(f'| E-384 | 剩余19方向分批与首批5方向CPU准备 | 原序5/5/5/4，仅首5就绪；900秒整批/240秒整列硬停 | 首5完整SHA/552命名范数、560预期、5索引启动及3层原生停止通过 | [首批具体方案](../{target}) | 实际仍1/20，19未知；首例136.41秒不保证批量完成 | CPU{review["CPU_seconds"]:.3f}秒；GPU未启，无新列/求解/训练/论文修改，质量147/173 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check completed')
    p.require('27 open / 371 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Single CPU preparation task delivered, zero broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    b.no_actual_case()
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E384_CPU_FIRST5_PREPARATION_DELIVERED_NO_GPU_AUTHORITY',
        summary_binding=binding,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        frozen_sources_and_protected_manuscripts_unchanged=True,no_GPU_authorization_or_actual_case_created=True,
        current_coverage='1/20',training_authorized=False,paper_files_edited=False))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
