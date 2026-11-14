"""Deliver the original stop honestly and the separately preflighted CPU-only repair."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e565_two_case_mixed5_cotangent_v1 as p
from assets import execute_e565_two_case_mixed5_cotangent_r2_v1 as revision
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/finalize_e565_stopped_mixed5_and_repair_v1.py';NS=p.NS
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/CPU_plan_v1.json');token=p.read(NS+'/run_consumed_v1.json')
    p.check(token['plan_binding'])
    for b in plan['input_bindings']:p.check(b)
    stderr=(p.OUT/'AD_stderr.txt').read_text('utf8');consumed=p.read(NS+'/output_AD_call_consumed_v1.json')
    p.c.require(out['status']=='STOP_CPU_MIXED5_NO_RETRY' and out['resources_closed'] and out['CPU_output_AD_calls']==1
        and consumed['actual_call_index']==consumed['maximum_calls']==1 and consumed['owner_nonce']==token['nonce']
        and "KeyError: 'expected_combined_JVP_products_exact'" in stderr,'Original one-call AD stop caused by observed late metadata field')
    p.c.require(not (p.OUT/'two_case_mixed5_output_cotangent_arrays_v1.npz').exists()
        and not (p.OUT/'admitted_two_case_mixed5_output_seeds_v1.json').exists(),'No new saved scientific seed or completed admission from stopped original')
    repair=p.read(NS+'/CPU_only_postcheck_schema_repair_v1.json')
    for b in repair['corrected_source_bindings']:p.check(b)
    ready_binding=p.bind(revision.PREP+'/ready_one_CPU_mixed5_execution_scope_v1.json');ready=p.read(ready_binding['path'])
    revision.check(ready['plan_binding']);revision.check(ready['independent_binding']);revised_plan=p.read(ready['plan_binding']['path'])
    for b in revised_plan['input_bindings']:p.check(b)
    numerical=p.read(revision.PREP+'/numerical_preflight_result_v1.json');policy=p.read(revision.PREP+'/archive_boundary_preflight_result_v1.json')
    p.c.require(numerical['CPU_output_AD_calls']==0 and numerical['individual_pair_count']==20 and numerical['case_term_counts']==[2,3]
        and len(policy['denied_operations'])==6 and policy['policy']['input_count']==13 and not revision.OUT.exists(), 'Revision real numerical/boundary preflight passed; revision actual task not consumed')
    exit_facts=[]
    for folder,phases in ((p.PREP,('STOP','DEADLINE','ARCHIVE','NUMERIC')),(NS,('AD',)),(revision.PREP,('STOP','DEADLINE','ARCHIVE','NUMERIC'))):
        for phase in phases:
            owned=p.read(folder+'/'+phase+'_owned_outcome_v1.json')
            p.c.require(owned['resources_closed'] and p.closed(owned['owned_cleanup']),'All attempted original native resources closed')
            p.c.require(not owned['errors'] or folder==NS and phase=='AD','Only the preserved original AD worker error')
            proc=owned['owned_cleanup']['popen_close']['original_process']
            exit_facts.append(dict(folder=folder,phase=phase,**not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))))
    for folder in (p.PREP,revision.PREP):
        for mode,condition in (('STOP','CPU_PROOF_STOP'),('DEADLINE','CPU_PROOF_OWNER_DEADLINE')):
            test=p.read(folder+'/'+mode+'_guard_result_v1.json');descriptor=p.read(folder+'/'+mode+'_guard_token_v1.json')
            p.c.require(test['condition']==condition and descriptor['owner_deadline_ns']-descriptor['owner_start_ns']==180*10**9,'Both original/revision production180s guard acceptance')
    save=lambda name,value:p.save(p.OUT,name,value)
    independent=save('independent_original_stop_and_revision_preflight_review_v1.json',dict(status='ORIGINAL_STOP_PRESERVED_R2_CPU_PREFLIGHT_PASSED_NO_NEW_AD',
        original_actual_outcome_binding=p.bind(NS+'/actual_outcome_v1.json'),original_stderr_binding=p.bind(NS+'/AD_stderr.txt'),
        original_output_AD_calls=1,original_seed_admitted=False,original_new_gradient_array_archive_saved=False,
        root_cause='Late combined product lookup uses expected_combined_JVP_products_exact; frozen mixed5 design uses expected_combined_four_JVP_products_exact.',
        numerical_or_geometry_failure_not_observed=True,revision_ready_scope_binding=ready_binding,revision_new_output_AD_calls=0,
        revision_actual_runtime_exercised=False,revision_source_bindings=repair['corrected_source_bindings'],
        revision_all_design_fields_checked_before_AD=True,revision_immediate_unadmitted_capture_before_late_checks=True,
        revision_REAL_no_AD_numeric_binding=p.bind(revision.PREP+'/numerical_preflight_result_v1.json'),
        original_process_exit_facts=exit_facts,all_original_resources_closed=True,new_GPU_calls=0,new_parameter_VJPs=0,optimizer_updates=0))
    next_scope=save('next_one_named_R2_CPU_output_AD_scope_v1.json',dict(status='READY_NEW_NAMED_R2_CPU_OUTPUT_ATTEMPT_ON_LATER_CONTINUATION',
        original_stop_binding=p.bind(NS+'/actual_outcome_v1.json'),repair_preflight_binding=independent,ready_scope_binding=ready_binding,
        input_bindings=[independent,ready_binding]+ready['input_bindings'],
        scope='On a later continuation execute only the separate named R2 CPU output-only attempt from its actually preflighted ready plan, at most one new two-leaf output AD, immediate unadmitted archive, full mixed5/four-column checks and fresh no-Torch independent readback. Preserve original E565 stopped/consumed records; do not rerun original. No current-turn AD retry, GPU/model/parameter AD, new parameter direction/point, coefficient fit, solver, training, extra case or automatic later gradient batch. After genuine output admission only CPU benefit/cost assessment, never automatic parameter VJPs.',
        maximum_new_CPU_output_AD_calls=1,owner_seconds=180,source_namespace=revision.NS,automatic_retries=0,
        new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_directions=0,new_coefficients=0,optimizer_updates=0))
    lines=['# E565：原始CPU输出任务停止与修复版预检','',
        '**本次原始任务未完成输出种子准入。一次CPU输出求导已执行，归档前因末尾字段名不一致停止；没有已准入的新种子或可复用的新余切归档。原记录与资源清理完整保留。**','',
        '## 根因与已完成修复','',
        '原工作进程读取 `expected_combined_JVP_products_exact`，而冻结mixed5设计的字段为 `expected_combined_four_JVP_products_exact`。这是适配旧检查器时遗漏字段名，不是本次记录中的数值/几何不一致。错误发生在末尾联合产品检查，旧保存顺序尚未写出新余切归档，因此不能把本次求导当作已交付结果。','',
        '修复在独立r2源码中完成，原源码、执行计划、停止和已消费调用记录未覆盖。修复版先检查全部设计字段、四个联合期待值与各案例2/3项结构；求导返回后立即独占写出“未准入”完整数组，再做晚期元数据/数值检查。只有全部复核、独立无Torch读回和资源关闭后才能准入。几何公式与原预算保持。','',
        '修复版已完成真实零求导CPU预检：5个自身标量、20个单项配对、原13输入归档/6项禁读写、180秒共享STOP/截止及4个原进程/Job/句柄清理均通过。实际自身face_std[43]={:.12g}，解析候选嘴角坐标约{:.12g}，旧Scott保存余切面部块为零。这是解析预检记录，尚不能宣称实际新AD余切或参数信息已准入。'.format(numerical['support_witness']['own_face_std'],numerical['support_witness']['expected_Float64_coordinate']),'',
        '## 实际执行边界','',
        '原180秒owner在{:.3f}秒停止；原始求导调用计数1，修复版求导调用计数0，未启动修复版实际任务。原4个预检进程、原实际AD进程及修复版4个预检进程共9组原生资源均已关闭，进程退出逐一核验。没有GPU、参数回传、参数点或更新。'.format(out['owner_seconds']),'',
        '下一次继续时可执行独立命名的唯一r2 CPU输出任务；不重复原已停止任务，不自动追加梯度批次。成功后仍仅CPU评估采集参数信息的价值/成本。当前科学质量保持Scott173/173、Wayne75/173。','',
        '[原始停止](actual_outcome_v1.json) · [原始错误](AD_stderr.txt) · [修复字段检查](CPU_only_postcheck_schema_repair_v1.json) · [独立停止/预检复核](independent_original_stop_and_revision_preflight_review_v1.json) · [后续唯一修复版范围](next_one_named_R2_CPU_output_AD_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E565原CPU输出任务停止、修复版预检通过**：原一次AD已执行但末尾字段名错导致归档/准入未完成，原记录保留；r2改为求导前完整字段检查、求导后立即保存未准入输出。'
        'r2真实五值/20配对/13归档与180秒停止清理零AD预检通过；本轮未重跑AD，9组原资源闭、0GPU/更新。下一仅独立命名r2 CPU输出验证。见[原始与修复记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E565原CPU输出任务停止、修复版预检通过' not in raw.decode('utf8'),'Fresh E565 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-565 |' not in raw and raw.count(b'| E-564 |')==1,'Fresh E565 ledger row')
    row=('| E-565 | mixed5 CPU输出原尝试与r2修复预检 | 原AD1次/晚期元数据KeyError；修复字段/即时未准入捕获 | 原新种子未准入；r2真实五值/20配对/归档/180秒生命周期预检通过、r2 AD0 | '
        '[停止与修复](../'+NS+'/result_summary_zh.md) | 不将停止求导当成已交付结果；质量173/75不变 | 后续唯一r2 CPU输出任务，不重跑原任务/自动参数批次 |')
    path.write_bytes(raw.replace(b'| E-564 |',(row+nl).encode('utf8')+b'| E-564 |',1))
    def command(args):
        result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(result.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    sources=[SOURCE,'assets/derive_e565_mixed5_output_v1.py','assets/repair_e565_mixed5_postcheck_r2_v1.py',p.SOURCE,
        'assets/prepare_e565_two_case_mixed5_cotangent_v1.py','assets/mixed_output_worker_e565_v1.py','assets/mixed_output_geometry_e565_v1.py']+[b['path'] for b in repair['corrected_source_bindings']]
    diff=command(['git','diff','--check','--']+DOCS+sources);p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    files=[x.relative_to(ROOT).as_posix() for folder in (p.OUT,ROOT/p.PREP,ROOT/revision.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+sources
    save('post_delivery_check_v1.json',dict(status='PASS_E565_ORIGINAL_STOP_AND_R2_CPU_PREPARATION_DELIVERED',bindings=[p.bind(x) for x in files],
        original_actual_execution_complete=False,original_seed_admitted=False,original_output_AD_calls=1,revision_output_AD_calls=0,
        revision_real_CPU_preflight_passed=True,revision_actual_execution_started=False,independent_binding=independent,next_scope_binding=next_scope,
        original_process_exit_facts=exit_facts,all_original_resources_closed=True,new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_points=0,optimizer_updates=0,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='DELIVERED_ORIGINAL_STOP_AND_R2_CPU_PREFLIGHT',original_seed_admitted=False,original_AD_calls=1,revision_AD_calls=0,all_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
