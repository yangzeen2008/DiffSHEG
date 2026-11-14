"""Deliver a concrete final-four CPU preparation, without execution authority."""
from pathlib import Path
import ast,json,os,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import batch_e392_final_directions_v1 as b
p=b.p
SOURCE='assets/finalize_e392_final_direction_preparation_v1.py'
PRIOR_NS='logs/e389_third_direction_batch_20261018_v2'


def main():
    p.common.framework_free();b.no_actual_case()
    protocol=p.load('batch_protocol_v1.json');plan=p.load('CPU_preflight_plan_v1.json')
    review=p.load('CPU_preflight_review_v1.json');outcome=p.load('CPU_preflight_outcome_v1.json')
    native=p.load('native_smoke_result_v1.json');startup=p.load('startup_acceptance_v1.json')
    p.require(review['status']=='PASS_E392_FINAL4_REAL_INPUT_CONTRACT_CPU_ONLY'
        and outcome['status']=='PASS_E392_CPU_CONTRACT_AND_ORIGINAL_RESOURCES_CLOSED'
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP'
        and startup['status']=='PASS_E392_FINAL4_BATCH_CPU_STARTUP_GPU_NOT_STARTED','CPU preflight and native lifecycle completed')
    for r in (outcome,native):
        c=r['owned_cleanup'];p.require(not r['errors'] and c['job_empty'] and c['job_close']['closed']
            and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'Original CPU resources closed')
    p.require(review['CPU_seconds']<120 and outcome['parent_seconds']<150 and review['CPU_peak_RSS_bytes']<2<<30
        and review['future_indexed_output_columns_observed']==0 and review['all_original560_expectations_reviewed']
        and review['all_selected_input_SHAs_names_norms_verified'] and review['generalized_reader_reproduces_actual_index0']
        and [r['index'] for r in review['selected_input_reviews']]==[16,17,18,19]
        and [r['index'] for r in review['accepted_previous_batch_indexed_reader_checks']]==[11,12,13,14,15]
        and [r['index'] for r in review['accepted_prior16_report_checks']]==list(range(16)), 'Four real inputs, sixteen prior reports and five actual captures correctly indexed')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in plan['inputs']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Reviewed immutable inputs unchanged')
    prior=p.read(protocol['prior_batch_binding']['path']);old=p.read(PRIOR_NS+'/batch_protocol_v1.json')
    p.require(prior['status']=='PASS_E391_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'
        and prior['current_projected_direction_coverage']=='16/20' and prior['remaining_unknown_columns']==4
        and p.snapshot(protocol['prior_batch_binding']['path'])['binding']==protocol['prior_batch_binding']
        and p.snapshot(prior['native_projected_matrix_binding']['path'])['binding']==prior['native_projected_matrix_binding'], 'Accepted sixteen-column evidence retained')
    for row in old['sources']+old['protected']:p.verify(row)
    for key in ('batch_owner_seconds','column_total_cap_seconds','cleanup_and_receipt_reserve_seconds','latest_new_column_start_owner_second',
        'maximum_parallel_GPU_workers','maximum_owned_processes','host_RSS_bytes','CUDA_allocated_bytes','CPU_RSS_bytes',
        'subcase_output_bytes','batch_output_bytes','minimum_free_GPU_MiB','minimum_free_host_bytes','minimum_free_disk_bytes',
        'automatic_retries','automatic_following_batches'):
        p.require(protocol[key]==old[key],'Original deadline/resource/stop cap unchanged: '+key)
    p.require(protocol['direction_indices']==[16,17,18,19] and protocol['accepted_previous_direction_indices']==list(range(16))
        and protocol['total_complete_model_trajectories']==4 and protocol['maximum_total_fields_per_network']==3200
        and protocol['independent_adjoint_checks']==112 and protocol['exact_primal_array_checks']==52
        and protocol['live_internal_history_checks']==12 and protocol['native_directional_rows']==692
        and protocol['minimum_selected_direction_SHA_input_bytes']==4*1248337792,'Only four final original-order directions, all per-column checks retained')
    pairs=[('assets/probe_e392_direction_v1.py','assets/probe_e389_direction_v2.py'),
        ('assets/audit_e392_direction_v1.py','assets/audit_e389_direction_v2.py'),
        ('assets/start_e392_direction_v1.py','assets/start_e389_direction_v2.py'),
        ('logs/run_e392_direction_pipeline_20261018_v1.py','logs/run_e389_direction_pipeline_20261018_v2.py'),
        ('assets/column_protection_e392_v1.py','assets/column_protection_e389_v2.py'),
        ('assets/batch_e392_final_directions_v1.py','assets/batch_e389_third_directions_v2.py')]
    def canonical(text):
        for new,old_path in pairs:text=text.replace(new,old_path).replace(Path(new).stem,Path(old_path).stem)
        return text.replace('E392','E389').replace('final-four','third-five').replace('logs/e392_final_direction_batch_20261018',PRIOR_NS)
    def function(text,name):return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    for new,old_path in pairs[1:5]:p.require(canonical((ROOT/new).read_text('utf8'))==(ROOT/old_path).read_text('utf8'),'Actual independent review, protection and lifecycle unchanged except routing')
    new_text=canonical((ROOT/p.SOURCE).read_text('utf8'));old_text=(ROOT/pairs[0][1]).read_text('utf8')
    for name in ('worker','run','resource_preflight'):
        p.require(ast.dump(function(new_text,name))==ast.dump(function(old_text,name)),'Model math, real platform cache, RNG, restoration and single-worker guard unchanged: '+name)
    new_batch=canonical((ROOT/b.SOURCE).read_text('utf8'));old_batch=(ROOT/pairs[-1][1]).read_text('utf8')
    normalized=new_batch.replace('len(completed)==4','len(completed)==5').replace('FOUR_REAL_DIRECTIONS','FIVE_REAL_DIRECTIONS').replace('maximum_total_network_fields=3200','maximum_total_network_fields=4000').replace('Actual four-column batch','Actual five-column batch')
    for name in ('run_batch','launch','make_clock','native_node','native_smoke'):
        p.require(ast.dump(function(normalized,name))==ast.dump(function(old_batch,name)),'Independent stop implementation unchanged after final-four completion-count adjustment: '+name)
    cases=p.load('case_binding_index_v1.json')['cases'];views=[]
    p.require([r['index'] for r in cases]==[16,17,18,19]
        and startup['case_index_binding']==p.snapshot(p.BATCH_NS+'/case_binding_index_v1.json')['binding']
        and startup['batch_protocol_binding']==p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'],'Frozen final-four startup bindings')
    original=p.read('logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json')
    immutable=('temporary_anchor_hash','derived_encoder_hash','reference_sources','expected_raw_arrays','field_cap','parameter_directions',
        'owner_seconds','worker_seconds','watchdog_seconds','CPU_seconds','parameter_VJPs','new_parameter_points','optimizer_updates','adjoint_abs_tolerance','adjoint_rel_tolerance')
    for row in cases:
        i=row['index'];cp=p.read(row['protocol_binding']['path'])
        p.require(row['protocol_binding']==p.snapshot(b.case_path(i,'protocol_v1.json'))['binding']
            and row['CPU_plan_binding']==p.snapshot(b.case_path(i,'CPU_review_plan_v1.json'))['binding']
            and all(cp[k]==original[k] for k in immutable) and cp['direction_index']==i
            and cp['direction_raw_norm']==protocol['selected_directions'][i-16]['raw_norm'],'Original anchor, normalized direction and tolerances')
        r=subprocess.run([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/p.START),'--ready'],cwd=ROOT,
            env=dict(os.environ,E392_DIRECTION_INDEX=str(i),CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=15)
        p.require(r.returncode==0,'Actual indexed CPU startup view: '+r.stderr);views.append(dict(index=i,returncode=r.returncode,stdout=r.stdout))
    proposal=p.read(PRIOR_NS+'/prospective_third5_actual_batch_v1.json')
    proposal.update(status='CONCRETE_FINAL4_GPU_BATCH_PROPOSAL_NOT_AUTHORIZATION',scope=b.SCOPE,
        batch_protocol_binding=p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'],
        startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],batch_source_binding=p.snapshot(b.SOURCE)['binding'],
        direction_indices=[16,17,18,19],current_projected_direction_coverage='16/20',prior_batch_binding=protocol['prior_batch_binding'],
        coverage_only_if_all4_later_pass='20/20',total_new_fields_per_network_at_most=3200,
        observed_previous_batch_seconds=prior['batch_total_seconds'],observed_previous_column_seconds=[r['whole_column_seconds'] for r in prior['accepted_columns']],
        no_automatic_solve_or_training_after_full_coverage=True,new_full_coverage_not_quality_or_finite_step_safety=True,
        GPU_started=False,next_actual_batch_needs_separate_human_acceptance=True)
    proposal.pop('coverage_only_if_all5_later_pass',None)
    proposed=p.save('prospective_final4_actual_batch_v1.json',proposal)
    summary=dict(status='PASS_E392_FINAL4_CPU_PREPARATION_AND_STARTUP_COMPLETE_GPU_NOT_STARTED',prospective_batch_binding=proposed,
        CPU_preflight_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_review_v1.json')['binding'],CPU_outcome_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_outcome_v1.json')['binding'],
        native_smoke_binding=p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],startup_binding=p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding'],
        prior_batch_binding=protocol['prior_batch_binding'],indexed_CPU_startup_views=views,selected_directions=protocol['selected_directions'],
        CPU_seconds=review['CPU_seconds'],CPU_parent_seconds=outcome['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],
        selected_input_full_SHA_bytes=protocol['minimum_selected_direction_SHA_input_bytes'],prior16_protection_reports_rehashed=True,
        prior_batch5_captures_replayed=True,expected560_not_new_observations=True,collector_math_protection_cache_and_stops_unchanged=True,
        current_projected_direction_coverage='16/20',remaining_unknown_columns=4,full_parameter_covectors=28,
        reference_native_quality_passed=147,native_quality_total=173,new_GPU_calls=0,new_model_calls=0,new_network_JVPs=0,
        new_parameter_VJPs=0,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,automatic_later_batches=False,
        no_automatic_solve_or_training_after_full_coverage=True,training_authorized=False,sealed_holdout_authorized=False,paper_files_edited=False)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];title='E392最后4方向CPU准备与启动检查完成'
    notice=(f'> **2026-10-18 {title}**：固定原索引16至19（左指加速度内部、右指速度接缝/内部、全身jerk内部），4图4.993GB完整SHA/552命名范数、原560预期伴随值、已有16份173保护报告摘要/顺序及上一批5份真实捕获的65原值/15前缀/140伴随索引重放通过。'
        f'CPU{review["CPU_seconds"]:.3f}秒，峰值{review["CPU_peak_RSS_bytes"]}字节；三层真实CPU Job共享QPC硬停/原Job句柄关闭及4索引启动视图通过。实测第三批的采集数学、真实平台缓存、随机流、恢复、独立保护/复核及时间资源守卫保持，仅改原序路由和最终4列完成计数；最大3200场/网络。'
        '未来单批仍最多900秒、每整列240秒，含加载/哈希/采集/恢复/CPU/清理，owner640秒后不启新列、末20秒清理；原10GiB空闲/1worker/8GiB RSS及数值科学门限保持。每列13原值/3前缀/28伴随及完整173/42/2773过渡能量/3060面部6120界/1440下限/7存在谓词通过后才进下一列。前批708.17秒仅作观测，不保证新批完成。'
        '本轮无GPU/网络/新列/新点/求解/更新/训练/holdout/论文修改，实际仍16/20、4未知，质量147/173、完整参数梯度28项不变。下一可单独接受最多15分钟最后4方向真实采集及CPU复核，全过才20/20；全部方向齐备也不自动求解、训练或宣称有限步安全/质量改善。'
        f'见[最后4方向方案与CPU证据]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E392 notice');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        add='\n'+(notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice)+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E392最后4方向16至19的CPU输入/已有16报告/上一批真实捕获重放/三层停止及4启动检查；实际仍16/20，GPU未启。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-392 |' not in text,'Unique E392 row');pos=text.index('| E-391 |')
    row=(f'| E-392 | 最后4方向CPU准备 | 原16至19；900秒整批/240秒整列 | 4图SHA/552命名范数/560预期、16报告及上一批5捕获重放、三层停止/4启动通过 | [最终4列具体方案](../{target}) | 实际仍16/20、4未知；全过才20/20，非质量/安全或训练准入 | CPU{review["CPU_seconds"]:.3f}秒，无GPU/新列/新点/求解/训练，质量147/173 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update/check completed')
    p.require('27 open / 379 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Final-four CPU task delivered, zero broken links')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only existing workbench warnings')
    b.no_actual_case()
    for row in protocol['sources']+protocol['protected']+old['sources']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E392_FINAL4_CPU_PREPARATION_DELIVERED_NO_GPU_AUTHORITY',
        summary_binding=binding,finalizer_binding=p.snapshot(SOURCE)['binding'],workbench_commands=commands,
        operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],
        original_and_new_frozen_sources_and_protected_manuscripts_unchanged=True,no_GPU_authorization_or_actual_case_created=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'])),flush=True)


if __name__=='__main__':main()
