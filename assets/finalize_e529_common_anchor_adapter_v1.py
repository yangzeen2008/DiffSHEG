# -*- coding: utf-8 -*-
"""Publish closed CPU data/adapter preparation; no GPU entry is admitted."""
from pathlib import Path
import ast, json, subprocess, sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e529_common_anchor_adapter_v1 as e
from assets.finalize_e400_composite_output_v1 import arrays
from assets.audit_e273_single_real_field_precision_v1 import not_live
p=e.p
SOURCE='assets/finalize_e529_common_anchor_adapter_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(e.NS+'/CPU_plan_v1.json');outcome=p.read(e.NS+'/CPU_owned_outcome_v1.json')
    token=p.read(e.NS+'/CPU_consumed_v1.json');p.binding_check(token['plan_binding'])
    for b in plan['bindings']:p.binding_check(b)
    p.c.require(not outcome['errors'] and outcome['resources_closed'] and p.closed(outcome['owned_cleanup']), 'Original CPU Job and physical process handle closed')
    original=outcome['owned_cleanup']['popen_close']['original_process']
    exited=not_live(dict(pid=original['pid'],native_birth_100ns=original['native_create_time_100ns']))
    worker=p.read(e.NS+'/CPU_worker_review_v1.json');source=p.read(e.NS+'/source_adapter_review_v1.json')
    for b in worker['case_context_bindings']+[worker['Scott_generation_binding'],worker['Scott_scoring_binding'],source['design_binding'],source['adapter_binding']]:
        p.binding_check(b)
    p.c.require(worker['feature_routes_exact']==2 and worker['native_metrics_exact']==346
        and worker['actual_E521_primal_arrays_read']==26 and worker['historical_JVP_rejected_for_both_E521_cases']
        and worker['no_autograd_calls'] and worker['no_model_imported'] and worker['no_CUDA_initialized'], 'Actual CPU scope and saved-data evidence')
    design=p.read(source['design_binding']['path']);joint=p.read(plan['joint_contract_binding']['path'])
    contexts=[p.read(b['path']) for b in worker['case_context_bindings']];face_target_checks=[]
    for spec,case,context in zip(design['case_specs'],joint['cases'],contexts):
        p.c.require(spec['case_id']==case['case_id']==context['case_id'] and context['actual_point']=='fixed_E521', 'Same ordered case identity')
        expected=p.read(case['saved_native_values_binding']['path'])
        native=expected['native']['profiles']['fixed_candidate'] if 'native' in expected else expected['native_profile']
        caps={r['metric']:r['cap'] for r in case['native173']};rows=context['native_guard_rows']
        p.c.require(len(rows)==173 and {r['metric'] for r in rows}==set(caps), 'All case-specific expression identities')
        score=arrays(spec['scoring_only_inputs_binding']['path']);gt=score['gt_normalized'][1]
        mean=score['face_mean'][1];std=score['face_std'][1]
        for row in rows:
            key=row['metric'];p.c.require(row['original_native_cap']==caps[key] and row['current_value']==native[key]
                and row['currently_passed']==(native[key]<=caps[key]) and row['scientific_tolerance']==0
                and not row['current_parameter_derivative_available'] and 'E346_value' not in row, 'No old point value/cap/derivative imported')
            if row['kind']=='native_absolute_amplitude_error':
                v,t=row['current_amplitude'],row['target_amplitude']
                p.c.require(abs(v-t)==native[key] and row['current_abs_sign']==(1 if v>t else -1 if v<t else 0), 'Each actual absolute amplitude branch')
            if row['kind']=='native_absolute_face_extreme_error':
                raw=[gt[t*192+141+j]*std[j]+mean[j] for t in range(60) for j in row['group_indices']]
                target=min(raw) if row['extreme']=='min' else max(raw)
                p.c.require(target==row['target_extreme'], 'Independent raw GT face extreme per case')
                face_target_checks.append(dict(case_id=case['case_id'],metric=key,target=target))
    p.c.require(len(face_target_checks)==12,'Every paired raw-face extreme checked')
    budget=design['execution_budget'];watch_total=2*budget['GPU_watchdog_seconds_each']+2*budget['CPU_watchdog_seconds_each']+budget['cleanup_and_independent_reserve_seconds']
    p.c.require(watch_total==2070 and watch_total<budget['proposed_total_owner_seconds']==2100
        and budget['minimum_free_VRAM_MiB']==10240 and budget['minimum_available_host_bytes']==16<<30
        and not design['actual_execution_entry_ready'] and not design['actual_E521_JVP_runtime_or_operator_coverage'], 'Conservative proposed budget without claiming executable readiness')
    adapter_tree=ast.parse((ROOT/e.ADAPTER).read_bytes())
    p.c.require(not any(isinstance(x,ast.If) and '__name__' in ast.unparse(x.test) for x in adapter_tree.body), 'Adapter cannot launch a GPU CLI')
    independent=e.save('independent_CPU_case_context_and_adapter_review_v1.json',dict(
        status='PASS_E529_INPUT_CONTEXT_AND_UNEXECUTED_ADAPTER_INDEPENDENT_READBACK',
        source_review_binding=e.bind(e.NS+'/source_adapter_review_v1.json'),worker_review_binding=e.bind(e.NS+'/CPU_worker_review_v1.json'),
        original_process_exit_fact=exited,case_native_context_rows=346,face_GT_extreme_checks=face_target_checks,
        original_caps_and_current_abs_branches_preserved=True,no_E346_value_or_response_transferred=True,
        CPU_original_resources_closed=True,proposed_watchdog_plus_cleanup_total_seconds=watch_total,
        GPU_entry_ready=False,actual_operator_coverage=False,new_GPU_calls=0,new_parameter_AD_calls=0,
        new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    report=e.OUT/'result_summary_zh.md';text=report.read_text('utf8')
    text=text.replace('各自26份参考数组','各自13份、合计26份参考数组')
    with report.open('w',encoding='utf8',newline='\n') as f:
        f.write(text+'\n独立标准库读回逐项核对346条当前值/cap/幅度分支，并直接从各案例评分GT反归一化核对12个面部极值目标；CPU原进程退出、Job和句柄关闭通过。[独立复核](independent_CPU_case_context_and_adapter_review_v1.json)。\n')
    notice=('> **2026-10-20 E529共同E521方向0适配器CPU准备完成**：两案例原case_features路由与346项原生重算精确一致；Scott七真实生成字段/GT分离，Wayne八字段沿用，各自目标/分支上下文固定。'
        '旧E346捕获被两E521参考拒绝，原完整历史AD/噪声/时间AST保留；CPU资源闭。拟共享2100秒、原资源门槛保持，但GPU总执行器和逐例响应复核尚待接线。'
        '下一仅CPU接两GPU/两CPU流程与停止验收，无GPU/新系数/训练。见[适配器与输入证据]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E529共同E521方向0适配器CPU准备完成' not in raw.decode('utf8'),'Fresh E529 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+e.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();p.c.require(b'| E-529 |' not in raw and raw.count(b'| E-528 |')==1,'One E529 experiment row')
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-529 | 两案例同E521方向0适配器CPU准备 | 原AD/完整历史AST保持，各例生成/GT分离和目标上下文重建 | '
        '2路由/346指标精确；旧JVP拒绝两E521参考；独立12面部GT极值/346分支复核；0GPU | '
        '[CPU输入与适配器](../'+e.NS+'/result_summary_zh.md) | 无真实E521 JVP兼容/响应证据，GPU总入口未就绪 | '
        'CPU原资源闭，下一CPU接四阶段执行器与逐例响应/停止，不求解/训练 |')
    path.write_bytes(raw.replace(b'| E-528 |',(row+nl).encode('utf8')+b'| E-528 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in plan['bindings']:p.binding_check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted(e.OUT.rglob('*')) if x.is_file()]+[e.SOURCE,e.ADAPTER,SOURCE]+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in paths),'Fresh E529 delivery')
    e.save('post_delivery_check_v1.json',dict(status='PASS_E529_CPU_COMMON_ANCHOR_ADAPTER_DELIVERED',
        bindings=[e.bind(x) for x in paths],independent_binding=independent,original_process_exit_fact=exited,
        CPU_resources_closed=True,new_GPU_calls=0,new_VJP_calls=0,new_JVP_calls=0,new_parameter_points=0,
        new_coefficients=0,optimizer_updates=0,actual_GPU_entry_ready=False,remaining_cases_started=False,
        training_admitted=False,manuscript_or_default_changed=False,original_inputs_and_outputs_preserved=True,
        next_work='CPU wire owned four-phase pipeline and case-specific response review',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E529_DELIVERY',CPU_resources_closed=True,native_context_rows=346,
        independent_GT_face_extreme_checks=12,GPU_entry_ready=False,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
