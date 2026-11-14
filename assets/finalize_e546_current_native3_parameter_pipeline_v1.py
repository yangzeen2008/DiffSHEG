"""Independent CPU delivery: actual deny-set cardinality, no repeated work/AD."""
from pathlib import Path
import ast,importlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets import current_native3_owned_runtime_e546_r4_v1 as runtime
from assets.prepare_e546_current_native3_parameter_pipeline_r4_v1 import build_support
from assets.build_e546_current_native3_parameter_pipeline_r4_v1 import build,RUNTIME,TARGET
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS=runtime.PREP;OUT=ROOT/NS
SOURCE='assets/finalize_e546_current_native3_parameter_pipeline_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
read=lambda p:json.loads((ROOT/p).read_bytes())
bind=lambda p:c.snapshot(p)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def main():
    c.framework_free();c.require(not runtime.OUT.exists(),'Real GPU pullback remains unconsumed')
    plan_path=NS+'/prepared_one_current_parameter_VJP_plan_v1.json';plan=read(plan_path)
    cpu=read(NS+'/CPU_actual_preflight_v1.json');paths=read(NS+'/CPU_actual_GPU_startup_and_postcheck_paths_v1.json')
    declared=sorted(plan['GPU_forbidden_scoring_and_old_outputs']);seen=sorted(r['path'] for r in paths['denied_opens'])
    c.require(seen==declared and len(seen)==9 and all(r['error']=='STRICT_GPU_DENIED_INPUT_OPEN' for r in paths['denied_opens'])
        and paths['all_actual_small_GPU_read_paths_passed'],'Exact all nine actual denied inputs, no dropped protection')
    c.require(cpu['all_six_forbidden_operations_rejected'] and cpu['current_saved_q_and_two_JVP_references_exact']
        and cpu['stable_prefix']['coordinates']==262144 and cpu['stable_prefix']['original_handles_closed']
        and not cpu['stable_prefix']['full_SHAs_verified'] and len(cpu['stable_prefix']['exact_coordinate_checks'])==768,'Actual prefix only; never claim a full current map read')
    save('CPU_preparation_driver_report_count_stop_v1.json',dict(status='STOP_REPORT_CARDINALITY_EXPECTED8_ACTUAL9',
        source_binding=bind('assets/prepare_e546_current_native3_parameter_pipeline_r4_v1.py'),actual_denied_input_count=len(seen),
        actual_boundary_and_numeric_workers_passed=True,actual_STOP_and_deadline_workers_passed=True,
        no_scientific_rule_or_file_changed=True,new_GPU_calls=0,new_AD_calls=0,
        correction='This independent finalizer checks the full exact declared path set; no data worker or guard rerun. Original preparation source and all evidence remain unchanged.'))
    exits=[];outcomes=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        path=NS+'/'+phase+'_owned_outcome_v1.json';out=read(path)
        c.require(not out['errors'] and out['resources_closed'] and runtime.closed(out['owned_cleanup']),'Every original final preparation process/Job/handle closed')
        proc=out['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])));outcomes.append(bind(path))
    for mode,expected in (('STOP','FIRST_TRIPLET_SHARED_STOP'),('DEADLINE','FIRST_TRIPLET_SHARED_OWNER_DEADLINE')):
        guard=read(NS+'/'+mode+'_guard_result_v1.json');c.require(guard['condition']==expected and guard['owner_descriptor_unchanged'],'Actual shared production stop/deadline')
    # Read unchanged actual input bindings after all tests. Large maps were only
    # sampled in this CPU stage, and retain their full recorded path identities.
    for b in plan['parent_integrity_bindings']:c.require(bind(b['path'])==b,'All CPU/GPU protected small input bytes preserved')
    catalog=read(plan['direction_catalog_binding']['path'])
    for row in [catalog['common_materials']['anchor_delta']]+[d['raw_gradient'] for d in catalog['directions']]:
        c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original large parameter map identity preserved')
    for path,text in zip((RUNTIME,TARGET),build()):c.require((ROOT/path).read_text('utf8')==text,'Reproducible prepared runtime and actual model setup')
    c.require((ROOT/'assets/current_native3_CPU_support_e546_r4_v1.py').read_text('utf8')==build_support(),'Reproducible ownership tests')
    # Import only the entry module, not its GPU/CPU functions: catch global name
    # binding errors without model imports or callback substitutes.
    modules=[importlib.import_module(p) for p in ('assets.current_native3_parameter_vjp_e546_v1','assets.current_native3_parameter_review_e546_v1',
        'assets.current_native3_CPU_support_e546_r4_v1','assets.execute_e547_current_native3_parameter_vjp_r4_v1')]
    import builtins,symtable
    checks=[]
    for module in modules+[runtime]:
        path=Path(module.__file__);table=symtable.symtable(path.read_text('utf8'),str(path),'exec');missing=[]
        def visit(t):
            for s in t.get_symbols():
                if s.is_referenced() and s.is_global() and s.get_name() not in module.__dict__ and not hasattr(builtins,s.get_name()):missing.append(s.get_name())
            for child in t.get_children():visit(child)
        visit(table);c.require(not missing,'All future entry and stable stream global names resolved: '+str(missing));checks.append(path.relative_to(ROOT).as_posix())
    c.framework_free();c.require(plan['maximum_parameter_VJPs']==1 and plan['maximum_parameter_JVPs']==0 and plan['owner_seconds']==2100
        and sum(runtime.WATCH.values())+150<=2100 and not runtime.OUT.exists(),'Only one later current VJP; whole budgets fit')
    ready=save('independent_preflight_v1.json',dict(status='PASS_E546_CURRENT_NATIVE3_PARAMETER_VJP_CPU_PREPARATION',ready_for_one_current_parameter_VJP=True,
        prepared_plan_binding=bind(plan_path),actual_CPU_preflight_binding=bind(NS+'/CPU_actual_preflight_v1.json'),
        full_production_GPU_path_replay_binding=bind(NS+'/CPU_actual_GPU_startup_and_postcheck_paths_v1.json'),
        report_count_stop_binding=bind(NS+'/CPU_preparation_driver_report_count_stop_v1.json'),
        global_dependency_checked_sources=checks,owned_outcome_bindings=outcomes,original_process_exit_facts=exits,
        actual_denied_GPU_input_count=len(seen),actual_GPU_model_or_parameter_AD_calls=0,new_output_AD_calls=0,
        full_current_VJP_or_three_map_runtime_exercised=False,original_resources_closed=True,finalizer_binding=bind(SOURCE)))
    scope=save('next_one_current_parameter_VJP_scope_v1.json',dict(status='READY_ONE_CURRENT_E521_WAYNE_NATIVE3_PARAMETER_VJP',
        prepared_plan_binding=bind(plan_path),preflight_binding=ready,input_bindings=[bind(plan_path),ready,bind(SOURCE)]+plan['worker_bindings'],
        scope='A later continuation may execute only one owned current E521 Wayne checkpoint parameter VJP from the admitted detached native3 q. Preserve exact13 current primal arrays and full generated20-frame histories; at most one complete552-tensor/156042224-coordinate gradient map. Stream all three maps for full SHA/named/normalization digests, stable norm and current direction0/1 adjoints versus the exact serialized q dot current JVP references. Require full original restoration and cleanup. No ordinary primal rerun, output AD, new direction or finite point, solve, training, other case or automatic retry.',
        owner_seconds=2100,maximum_parameter_VJPs=1,maximum_parameter_JVPs=0,maximum_new_parameter_points=0,maximum_new_parameter_directions=0,
        optimizer_updates=0,automatic_retries=0,minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30,
        resource_preflight_does_not_consume_case=True))
    report='''# E546：一次当前参数回传的 CPU 准备完成

**已接好唯一一次 Wayne / 当前 E521 / native3 固定余切的完整参数 VJP 执行器，最终 CPU 启动检查通过。本轮没有运行 GPU、模型、参数 AD、输出 AD、求解或训练。**

这一步要回答的是：已有两个方向无法同时改善的三个原生条件，在完整网络参数空间中是否仍有可用的梯度信息。完整参数梯度尚未采集，当前不能宣称找到了新方向或改善了质量。Scott 仍为 173/173，Wayne 为 75/173。

后续执行固定原 E521 参数构造、B1、四个窗口、60 个提交帧及完整20帧生成历史。只做一次检查点前向和一次回传，逐字节检查已有13个参考数组；省去普通前向。1600次/网络由源码路径推导，真实计数和成本仍待实测，不匹配即停止。

GPU 目标是保存的 detached q 与 Y 的线性内积，当前为 -0.09542191673225371；不是原生组合违规值 0.049700612481627514。只有临时552张参数成为梯度叶；原模型、B1、参数/缓冲版本、RNG、选项、对象身份和空 .grad 均须恢复。

未来最多导出一张 1248337792 字节、156042224坐标的完整梯度图，不生成方向或参数点。CPU 逐块读取新图及两个原有原图共3745013376字节，检查完整SHA、带名称/形状摘要、原舍入归一化摘要、稳定范数及两个伴随内积。参考取当前序列化余切×当前JVP的精确二进制和，不填理想零值，不搬旧参数点响应；数值一致性不是整个网络真实导数的严格误差界。

## 实际 CPU 验收

- 11520坐标的两份 q·JVP 精确参考重新一致；原始 q 起点字节一致。
- 用实际已有参数图读取262144坐标前缀、6291456字节；768个高低乘积样本与精确二进制乘积核对，句柄关闭。这不是完整新图验收。
- 真实唯一新NPZ独占创建、哈希、读回通过；两类输入写、重复创建、覆盖、评分GT及检查点读取共六种操作均在字节读取/写入前被拒绝。
- 用生产规则复放 GPU 全部启动/末尾小文件读取清单，9个CPU专用路径全部读前拒绝，包含两份当前JVP捕获；科学文件及原保护未删减。
- 原2100秒共享时钟、真实跨进程STOP及截止通过；最终四个CPU进程、Job及原始物理句柄关闭，进程退出独立确认。入口及辅助函数的全局依赖检查通过。

CPU准备中的字段缺失、重复open通知、报告函数漏导入和报告禁读数量误写均有原始停止记录。前两版未准入；第三版局部检查通过后补充了完整GPU读取清单。最终驱动只在报告阶段把实际9项误写为8项而停止，本独立收尾按完整路径集合核验已有成功证据，无计算重跑；原源码、停止和原始资源记录全部保留。

## 下一步

下次继续时，可先检查本机资源；达标即直接执行唯一 E547：共享35分钟，GPU工作最多20分钟，CPU工作最多7分钟，预留清理。门槛保持空闲显存10240MiB、可用主存16GiB、磁盘16GiB。资源不足不消费任务，不额外请求时间授权；不自动重试，不启动其他案例、有限参数点、训练或论文写作。

[独立启动检查](independent_preflight_v1.json) · [全部GPU读取路径](CPU_actual_GPU_startup_and_postcheck_paths_v1.json) · [唯一后续范围](next_one_current_parameter_VJP_scope_v1.json)
'''
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E546当前参数VJP执行器CPU准备完成**：固定E521/完整历史checkpoint/唯一552张参数图/两当前伴随复核已接线；'
        '真实输出参考、参数图前缀、全部GPU小文件读取及9禁读、STOP/截止/四CPU原资源闭通过。报告数量误写按原证据独立收尾，停止保持。'
        '本轮0模型/0AD/0GPU，完整参数梯度仍未知；下一资源达标直接唯一E547，不新方向/点/训练。见[执行准备]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E546当前参数VJP执行器CPU准备完成' not in raw.decode('utf8'),'Fresh E546 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    c.require(b'| E-546 |' not in raw and raw.count(b'| E-545 |')==1,'Fresh E546 experiment row')
    row=('| E-546 | 当前native3单次参数VJP执行器CPU准备 | 固定E521全历史/552参数/两当前伴随、生产9路径隔离/真实停止 | '
        '四CPU原资源闭；0GPU/0AD；真实梯度尚未知 | [执行准备](../'+NS+'/result_summary_zh.md) | '
        '仅参数图前缀验算，完整当前VJP及三图时耗未测 | 下一资源达标唯一E547/35分钟，不新方向/点/训练 |')
    path.write_bytes(raw.replace(b'| E-545 |',(row+nl).encode('utf8')+b'| E-545 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    paths=[x.relative_to(ROOT).as_posix() for x in sorted(OUT.rglob('*')) if x.is_file()]+[SOURCE]+DOCS
    save('post_delivery_check_v1.json',dict(status='PASS_E546_CURRENT_PARAMETER_VJP_CPU_PREPARATION_DELIVERED',
        bindings=[bind(p) for p in paths],prepared_plan_binding=bind(plan_path),independent_preflight_binding=ready,next_scope_binding=scope,
        actual_GPU_calls=0,new_parameter_VJPs=0,new_output_AD_calls=0,new_parameter_points=0,new_parameter_directions=0,
        original_process_exit_facts=exits,original_stops_preserved=True,full_current_parameter_gradient_unknown=True,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E546_DELIVERY',ready_for_one_later_current_VJP=True,new_GPU_calls=0,new_AD_calls=0,denied_GPU_inputs=9,broken_links=0)))


if __name__=='__main__':main()
