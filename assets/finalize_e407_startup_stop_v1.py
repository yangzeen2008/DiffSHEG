# -*- coding: utf-8 -*-
"""Deliver an honest stopped-run record and checked correction, not admission."""
from pathlib import Path
import ast,json,subprocess,sys

ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
OLD='logs/e407_stable_native_reference_20261018'
NEW=OLD+'_r2'
SOURCE='assets/finalize_e407_startup_stop_v1.py'

def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    path=ROOT/OLD/name
    with path.open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return c.snapshot(str(path.relative_to(ROOT)).replace('\\','/'))['binding']

def main():
    c.framework_free()
    original=read(OLD+'/CPU_plan_v1.json');outcome=read(OLD+'/CPU_outcome_v1.json')
    plan=read(NEW+'/CPU_plan_v1.json');preflight=read(NEW+'/CPU_preflight_v1.json')
    for row in original['sources']+original['protected']+list(original['inputs'].values())+plan['sources']+list(plan['inputs'].values()):c.verify(row)
    error=(ROOT/OLD/'CPU_stderr.txt').read_text('utf8')
    c.require("NameError: name 'pack' is not defined" in error and outcome['status']=='STOP_E407_CPU_REFERENCE_NO_RETRY','Actual dependency failure preserved')
    clean=outcome['owned_cleanup'];handle=clean['popen_close'];process=handle['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original stopped process/Job/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    for name in ('CPU_review_v1.json','uniform_stable_native28_reference_v2.json'):c.require(not (ROOT/OLD/name).exists(),'No completed result in failed run')
    c.require(not (ROOT/NEW/'CPU_consumed_v1.json').exists() and not (ROOT/NEW/'CPU_review_v1.json').exists(),'Corrected full execution not started')
    c.require(preflight['status']=='PASS_REAL21_MAP_CHUNK_DEPENDENCIES_AND_EXACT_PRODUCTS' and preflight['all5120_exact'] and preflight['sample_count']==5120 and preflight['validate_on_off_identical'] and preflight['bytes_read']==44040192 and preflight['all_handles_closed'] and not preflight['unresolved_global_dependencies'],'Actual isolated21-file chunk regression checks')
    # Independently compare ASTs. Preserve the old frozen sources and arithmetic.
    old_tree=ast.parse((ROOT/'assets/prepare_e407_stable_native_reference_v1.py').read_bytes())
    new_tree=ast.parse((ROOT/'assets/prepare_e407_stable_native_reference_r2_v1.py').read_bytes())
    fn=lambda tree,name:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    class ArithmeticOnly(ast.NodeTransformer):
        def visit_ImportFrom(self,node):
            if node.module=='assets.stable_parameter_dot_e406_r2_v1':node.module='assets.stable_parameter_dot_e406_v1'
            return node
        def visit_Assign(self,node):
            if any(isinstance(x,ast.Name) and x.id=='sample_binding' for x in node.targets):return None
            return self.generic_visit(node)
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id=='dict':node.keywords=[k for k in node.keywords if k.arg not in ('sample_validation_binding','fully_verified_parameter_map_bindings')]
            return node
    for name in ('worker','run'):
        old_ast=ArithmeticOnly().visit(fn(old_tree,name));new_ast=ArithmeticOnly().visit(fn(new_tree,name))
        c.require(ast.dump(old_ast,include_attributes=False)==ast.dump(new_ast,include_attributes=False),'Full worker arithmetic and parent resource policy unchanged: '+name)
    old_kernel=ast.parse((ROOT/'assets/stable_parameter_dot_e406_v1.py').read_bytes());new_kernel=ast.parse((ROOT/'assets/stable_parameter_dot_e406_r2_v1.py').read_bytes())
    c.require(ast.dump(fn(old_kernel,'create_expanded_dot'),include_attributes=False)==ast.dump(fn(new_kernel,'create_expanded_dot'),include_attributes=False),'No kernel arithmetic change')
    historical=ast.parse((ROOT/'assets/audit_e406_two_jerk_precision_v1.py').read_bytes())
    c.require(ast.dump(fn(historical,'pack'),include_attributes=False)==ast.dump(fn(new_kernel,'pack'),include_attributes=False),'Missing helper copied exactly from executed original')
    old_case=read('logs/e404_certificate_direction_preparation_20261018/stopped_execution_summary_20261018_v1.json')
    c.require(old_case['status']=='STOP_E405_ACTUAL_JVP_SAVED_NATIVE28_NOT_ADMITTED' and old_case['existing_native_response_matrix_shape']==[173,20] and not old_case['new_column_admitted'],'Scientific result unchanged')
    independent=save('repair_independent_review_v1.json',dict(status='PASS_E407_DEPENDENCY_REPAIR_PREFLIGHT_ONLY_FULL_RUN_NOT_STARTED',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit=exited,numerical_worker_AST_identical_except_kernel_import_and_evidence=True,original_kernel_factory_AST_identical=True,pack_helper_AST_matches_E406=True,isolated_actual_input_preflight_binding=c.snapshot(NEW+'/CPU_preflight_v1.json')['binding'],original_failed_run_preserved=True,no_full_run_retry=True,new_reference_generated=False,new_column_admitted=False))
    text='''# E407 启动错误与修复结果

本次完整CPU任务启动后0.485秒停止。原因是提取E406内核时遗漏了其原有 `pack` 辅助函数，真实校验分支第一次调用它就触发 NameError。此前函数主体AST一致的检查没有覆盖全局依赖，也没有实际调用提取后的校验分支，这是执行器准备缺陷。

该失败不推翻E406对旧参考精度问题的诊断。E407未生成稳定28项参考，也未完成JVP离线复核。原CPU进程、Job和物理句柄均关闭，原STOP和全部冻结输入保留；按无自动重试约束，未重启完整任务。

修正版复制了E406实际使用的原始pack函数，所有数值内核主体保持一致。新增全局依赖检查，并在与正式worker相同的 `-I -S` 隔离Python环境执行真实文件首块：21个参数文件共44,040,192字节，20条原始回传图全部覆盖，5120个真实坐标的乘积展开与精确有理数相等，校验开启/关闭数值结果一致，耗时1.594秒。此首块检查没有完成全文件SHA，也不能代表全部28项伴随通过。

已准备新的修正版完整执行计划，worker最多1200秒、父进程1220秒、2GiB内存、约26.2GB原参数数据；保持原1e-10绝对/1e-7相对门限。仍须先生成并固定全部参数侧参考，再比较已有JVP。该完整任务尚未启动，不自动重试或进入后续批次。

当前仍为173×20响应矩阵，质量147/173；完整173指标/原子保护和证书新列复核未完成。没有调用GPU、网络、AD、求解、生成新参数点、训练或修改论文正文。目前不需要GPU服务器。
'''
    with (ROOT/OLD/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    summary=save('execution_summary_20261018_v1.json',dict(status='STOP_E407_FULL_REFERENCE_UNFINISHED_DEPENDENCY_REPAIRED_PREFLIGHT_ONLY',CPU_outcome_binding=c.snapshot(OLD+'/CPU_outcome_v1.json')['binding'],failure_trace_binding=c.snapshot(OLD+'/CPU_stderr.txt')['binding'],independent_review_binding=independent,readable_result_binding=c.snapshot(OLD+'/result_summary_zh.md')['binding'],prepared_next_CPU_plan_binding=c.snapshot(NEW+'/CPU_plan_v1.json')['binding'],original_parent_seconds=outcome['parent_seconds'],corrected_preflight_seconds=preflight['CPU_seconds'],new_full_reference_generated=False,corrected_full_run_started=False,automatic_retries=0,scientific_result_unchanged=True,native_response_matrix_shape=[173,20],original_quality='147/173',new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,next_action='Run the corrected prepared CPU-only uniform28 reference task upon the next continuation; max1200sec worker, no automatic retry or follow-on173 review.'))
    title='E407启动依赖缺失已修复，真实块预检通过但完整复核未完成'
    notice=f'> **2026-10-18 {title}**：完整任务0.485秒因提取内核漏带pack函数停止，资源关闭、无自动重试；旧失败保留。修正版全局依赖/同隔离环境21真实参数首块44MB通过，5120真实坐标精确乘积、校验开关一致，CPU{preflight["CPU_seconds"]:.3f}秒。数值内核/门限未变；完整28参考与JVP复核尚未完成，矩阵173×20、质量147/173，无GPU/新列/点/求解/训练/论文正文修改。下一修正版CPU完整任务最多1200秒，已准备未启动。见[启动错误与修复结果]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique startup failure delivery')
        position=0 if name=='PROGRESS.md' else body.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        path.write_text(body[:position]+'\n'+local+'\n\n'+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-407 |' not in body,'Unique E407 record')
    index=body.index('| E-406 |');row=f'| E-407 | 统一参考任务启动错误及依赖修复 | 提取漏带pack；真实21文件首块回归 | 原任务0.485秒STOP、资源闭；修正版5120精确坐标通过，完整任务未重启 | [停止与修复预检](../{summary["path"]}) | 未生成全部28参考、未完成JVP或新列验收 | 修正版纯CPU最多1200秒待执行；矩阵173×20、质量147/173，无GPU/训练 |\n'
    path.write_text(body[:index]+row+body[index:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(result.returncode==0,'Operational workbench refresh/check')
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in original['sources']+original['protected']+list(original['inputs'].values())+plan['sources']+list(plan['inputs'].values()):c.verify(row)
    c.require(not (ROOT/NEW/'CPU_consumed_v1.json').exists(),'No corrected full execution')
    binding=save('post_delivery_checks_v1.json',dict(status='PASS_STOP_RECORDED_DEPENDENCY_FIXED_PREFLIGHT_ONLY',summary_binding=summary,original_sources_and_protected_files_unchanged=True,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],corrected_full_run_unconsumed=True))
    print(json.dumps(dict(status='STOP_FULL_TASK_UNFINISHED_CORRECTED_EXECUTABLE_READY',receipt=binding,preflight_seconds=preflight['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
