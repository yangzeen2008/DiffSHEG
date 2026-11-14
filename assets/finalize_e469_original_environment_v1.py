"""Deliver genuine CPU environment/phase-custody checks without GPU replay."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e469_original_environment_v2 as p
from assets.finalize_e431_screen23_v1 import closed
c=p.c;SOURCE='assets/finalize_e469_original_environment_v1.py'


def main():
    c.framework_free()
    summary=p.read(p.NS+'/preparation_summary_v1.json')
    review=p.read(summary['CPU_review_binding']['path'])
    scope=p.read(summary['next_scope_binding']['path'])
    plan=p.read(scope['prepared_execution_plan_binding']['path'])
    contract=p.read(scope['worker_environment_contract_binding']['path'])
    old_stop=p.read('logs/e469_original_environment_20261020/coordinator_stop_readback_v1.json')
    old_probe=p.read(old_stop['GPU_environment_CPU_probe_binding']['path'])
    c.require(closed(old_probe['owned_cleanup']) and not old_stop['CPU_phase_stdout_exists'],
              'Original first CPU probe closed and second phase not launched; original delivery failure retained')
    c.require(review['status']=='PASS_BOTH_ACTUAL_ISOLATED_CPU_ENVIRONMENT_PROBES_AND_NATIVE_CLEANUP'
              and review['distinct_single_use_factories_verified_in_same_parent']
              and len(review['probes'])==2,'Both actual original single-use factory stages tested in one parent')
    results=[]
    for row in review['probes']:
        binding=row['outcome_binding'];c.require(c.snapshot(binding['path'])['binding']==binding,'Actual phase outcome SHA')
        outcome=p.read(binding['path']);c.require(not outcome['errors'] and outcome['resources_closed']
            and closed(outcome['owned_cleanup']) and outcome['peak_RSS_bytes']<1<<30 and outcome['parent_seconds']<60,
            'Every original CPU probe native Job/process/physical handle closed within original limits')
        for key in ('stdout_binding','stderr_binding'):
            b=outcome[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual probe trace binding')
        actual=json.loads((ROOT/outcome['stdout_binding']['path']).read_bytes())
        expected=contract['expected_'+row['phase']]
        c.require(actual==row['observed'] and actual['environment_before_Torch']['environment']==expected
            and actual['environment_after_CPU_imports']==expected and actual['source_binding']==scope['executor_binding']
            and not actual['CUDA_initialized'] and actual['new_parameter_points']==actual['model_calls']==0
            and not actual['original_material_contents_opened'],'Genuine environment values before Torch and after real CPU imports; no model/CUDA/data replay')
        results.append(dict(phase=row['phase'],environment=expected,CPU_seconds=actual['seconds'],
            parent_seconds=outcome['parent_seconds'],peak_RSS_bytes=outcome['peak_RSS_bytes'],resources_closed=True))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    catalog=p.read(plan['direction_catalog_binding']['path'])
    material_rows=list(catalog['common_materials'].values())+[v['raw_gradient'] for v in catalog['directions']]
    for row in material_rows:
        c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],
                  'Original checkpoint/maps/anchor metadata identities unchanged; no full content reread')
    c.require(not (ROOT/'logs/e470_real_fixed_point_20261020').exists()
              and not (ROOT/'logs/e470_real_fixed_point_20261020_v2').exists(),'Neither prepared executor was run')
    independent=p.save('independent_environment_and_native_cleanup_readback_v1.json',dict(
        status='PASS_E469_REAL_ENVIRONMENT_AND_TWO_DISTINCT_PHASE_CPU_PROBES_READBACK',
        original_failure_binding=c.snapshot('logs/e468_real_fixed_point_20261019/actual_outcome_v1.json')['binding'],
        original_E469_coordinator_stop_binding=c.snapshot('logs/e469_original_environment_20261020/coordinator_stop_readback_v1.json')['binding'],
        CPU_review_binding=summary['CPU_review_binding'],executor_binding=scope['executor_binding'],results=results,
        original_job_factory_not_modified_or_global_flag_reset=True,original_deterministic_scientific_setup_unchanged=True,
        full_GPU_runtime_exercised=False,new_parameter_points=0,automatic_actual_retries=0))
    text='\n'.join(['# E469 原执行环境与阶段资源所有权修复完成','',
        '**仅CPU核验完成；原环境缺项已恢复，阶段Job工厂的复用问题已修复。没有重新运行真实GPU点，完整GPU流程和质量仍待验证。**','',
        '- 逐项对照原E376父进程环境表达式，恢复原四个缺项：CUBLAS_WORKSPACE_CONFIG=:4096:8、CUDA_DEVICE_ORDER=PCI_BUS_ID、MPLBACKEND=Agg、WANDB_MODE=offline。GPU可见设备改回原UUID精确绑定（此前0是单卡别名，不能据此声称旧运行选错卡）；CPU子进程从启动起CUDA_VISIBLE_DEVICES为空。全部配置在Popen创建进程前生效。',
        '- 实际新worker在任何Torch导入前核对并记录这五项值。原线程数、deterministic algorithms、cuDNN deterministic/benchmark、TF32及全部随机种子设置块与原参考AST完全一致；参数组合、同一23系数/地图、采样、原173/42/1440/11970/7OR质量守卫和原预算未改变。',
        '- 首个E469 v1的“GPU环境CPU子进程”通过并关闭资源。随后协调器第二阶段未启动；最终打包时读取不存在的CPU stdout，掩盖了内部异常，原始内部异常没有持久记录，不能伪装成直接观测。源码核对确认：原Job工厂每个加载实例只允许构造一次，同一模块不能直接承担先后两个阶段。v1源码、准备的未执行executor、stdout/资源记录和停止说明全部保留。',
        '- v2为GPU阶段和CPU阶段各持有一个独立的原始冻结Job工厂实例；原工厂源码及一次性标志不修改、不重置，也不允许重复进入同一阶段。资源、时钟、清理及不重试逻辑保留；错误报告容忍尚未生成stdout/stderr，避免缺文件再次覆盖主要错误。',
        f'- 使用同一基础Python的-I -S -B -X utf8环境，在同一个父进程中真实完成两种环境的CPU子进程检查。配置在导入Torch前正确，导入真实NumPy/Torch/SciPy/psutil与评估模块后仍正确；worker耗时分别{results[0]["CPU_seconds"]:.3f}/{results[1]["CPU_seconds"]:.3f}秒，峰值RSS分别{results[0]["peak_RSS_bytes"]}/{results[1]["peak_RSS_bytes"]}字节。两个不同工厂实际各用一次，原进程、Job和物理句柄全部关闭。',
        '- 这些是真实启动配置和原生资源所有权检查，不是模型/评估回调的模拟替代。两个探测子进程均未打开原checkpoint/参数图/数据内容，父进程仅沿用小文件绑定校验及大材料元数据核对。没有初始化CUDA、调用模型、生成参数/输出点或训练；CPU环境通过仍不能证明CuBLAS实际运算、完整前向或科学质量通过。',
        '- 已准备独立E470 v2单点执行器与固定协议：原2100秒owner、1800秒GPUworker、1860秒watchdog、120秒CPU复核、800场调用及原资源门槛保持；原13数组先保存、再做后验状态复核、关闭GPU进程后完成全部原CPU指标。E469只准备，不自动启动E470或重跑E468；后续直接执行指令不需要再次询问分钟。',
        '- 科学状态不变：物理输出代理173/173通过；真实网络仍原147/173未重测。E468已构造临时参数但无完整输出，不能将CPU修复计为质量改善。原失败/模型/论文正文/默认推理/系数与方向图保持。','',
        '检查记录：[CPU环境与原生阶段验收](CPU_environment_review_v1.json)。',
        '后续范围：[E470 v2单点协议，尚未运行](next_one_GPU_fixed_parameter_forward_scope_v1.json)。',''])
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write(text)
    execution=p.save('execution_summary_20261020_v1.json',dict(
        status='E469_ORIGINAL_ENVIRONMENT_AND_PER_PHASE_NATIVE_FACTORY_FIX_CPU_VERIFIED',
        independent_readback_binding=independent,CPU_review_binding=summary['CPU_review_binding'],
        next_scope_binding=summary['next_scope_binding'],executor_binding=scope['executor_binding'],
        readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        original_E468_and_E469_v1_stops_preserved=True,new_GPU_calls=0,new_parameter_points=0,
        quality='147/173_NOT_REEVALUATED',full_GPU_runtime_exercised=False,training_authorized=False))
    notice='> **2026-10-20 E469原执行环境及阶段Job工厂修复通过CPU实测**：原四项环境缺失已恢复，Torch导入前核对；原确定性/TF32/种子设置不变。v1第一CPU检查通过、第二未启动及报告错误保留；v2每阶段独立原一次性工厂，两个真实隔离CPU子进程同父进程通过并资源闭，未重置保护。E470 v2执行器已固定，完整GPU尚未重跑；代理173/173保持，真实147/173未重测。见[环境与阶段资源修复](logs/e469_original_environment_20261020_v2/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        f=ROOT/name;body=f.read_text('utf8');c.require('E469原执行环境及阶段Job工厂修复' not in body,'Unique delivery')
        pos=0 if name=='PROGRESS.md' else body.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        f.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    f=ROOT/'paper-workbench/experiments.md';body=f.read_text('utf8');c.require('| E-469 |' not in body,'Unique experiment')
    pos=body.index('| E-468 |')
    row='| E-469 | 原始完整启动环境与阶段Job工厂核对修复 | 五项显式环境值、确定性/TF32/种子AST、两个独立原一次性工厂 | v1协调器停止保留；v2同父两个真实隔离CPU子进程通过、资源闭 | [环境/阶段资源证据](../logs/e469_original_environment_20261020_v2/result_summary_zh.md) | 无GPU/模型调用/新参数点；真实147/173未重测 | E470 v2单点执行器准备完成，禁止自动重试 |\n'
    f.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        c.require(result.returncode==0,'Workbench '+action)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
    c.require(diff.returncode==0,'Scoped operational whitespace check')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    for row in review['probes']:c.require(closed(p.read(row['outcome_binding']['path'])['owned_cleanup']),'Each original probe remains exited')
    for name in [SOURCE,p.SOURCE,p.NEW]:compile((ROOT/name).read_bytes(),name,'exec')
    c.require(not (ROOT/'logs/e470_real_fixed_point_20261020_v2').exists(),'No GPU replay during delivery')
    receipt=p.save('post_delivery_checks_v1.json',dict(
        status='PASS_E469_CPU_ENVIRONMENT_AND_TWO_PHASE_FACTORY_READBACK_E470_UNEXECUTED',
        execution_summary_binding=execution,finalizer_binding=c.snapshot(SOURCE)['binding'],
        workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),
        operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],
        original_failures_scientific_sources_maps_coefficients_protected_models_manuscripts_unchanged=True,
        no_actual_GPU_attempt_or_parameter_point_or_automatic_retry=True))
    c.framework_free();print(json.dumps(dict(status='E469_CPU_REPAIR_DELIVERED',receipt=receipt)),flush=True)


if __name__=='__main__':main()
