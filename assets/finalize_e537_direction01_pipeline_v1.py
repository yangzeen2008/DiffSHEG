"""Publish the actual direction1 CPU preparation and preserve the first stop."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e537_direction01_pipeline_v1 as p
from assets import strict_common_anchor_runtime_e537_v1 as runtime
c=p.c;NS=p.NS;OUT=p.OUT
SOURCE='assets/finalize_e537_direction01_pipeline_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    c.framework_free();complete=p.read(NS+'/CPU_preparation_completion_v1.json')
    for b in complete['input_bindings']+[complete['prepared_plan_binding'],complete['independent_binding'],complete['next_scope_binding']]:runtime.binding_check(b)
    plan=p.read(complete['prepared_plan_binding']['path']);ready=p.read(complete['independent_binding']['path'])
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    for b in plan['worker_bindings']+plan['parent_integrity_bindings']:runtime.binding_check(b)
    replay=p.read(ready['actual_historical_replay_binding']['path']);reject=p.read(ready['negative_current_reference_binding']['path'])
    boundary=p.read(ready['production_read_boundary_binding']['path'])
    c.require(replay['native_signed_responses']==346 and replay['physical_primitive_responses']==5985
        and replay['maximum_native_response_error']<=1e-8 and replay['maximum_primitive_response_error']==0
        and replay['new_GPU_calls']==replay['new_network_AD_calls']==0,'Actual historical numeric replay, no network AD')
    c.require(len(reject['cases'])==2 and all(r['rejected'] for r in reject['cases'])
        and len(boundary['actual_denied_file_opens'])==6,'Both current references reject historical capture, six inputs denied')
    for b in ready['owned_outcome_bindings']:
        runtime.binding_check(b);row=p.read(b['path']);c.require(not row['errors'] and row['resources_closed'] and runtime.closed(row['owned_cleanup']),'All original native CPU resources closed')
    c.require(ready['ready_for_named_two_case_JVP'] and ready['existing_direction_index']==1 and not runtime.OUT.exists(),'Prepared but actual direction1 run unconsumed')
    prior=p.read(NS+'/CPU_preparation_attempt1_stop_v1.json')
    c.require(prior['status']=='CPU_GENERATOR_STOP_BEFORE_WORKER' and not prior['model_or_GPU_started'],'First CPU generation stop retained')
    report=['# E537：方向1双案例执行器与CPU预检', '',
        '**既有方向1的双案例同E521执行器已完成，真实CPU预检通过；本轮没有启动GPU。** 下一次继续可直接按资源门槛运行唯一命名E538任务，无需重新询问时间授权。', '',
        '方向1沿用原始文件、原正向符号、归一化配方和已保存字节摘要，不生成新梯度或参数点。E534实际执行的完整RK4/50、四窗生成历史传播、13原始数组/9切向数组、状态和资源恢复逻辑保持。', '',
        '## 实际CPU证据', '',
        '- 使用真实历史方向1捕获，复核全部173值、346正反响应及5985物理响应；原生响应最大误差{:.12g}、物理响应最大误差0，符合原有数值限。'.format(replay['maximum_native_response_error']),
        '- 同一历史捕获对Scott和Wayne当前E521参考均被拒绝，未把旧点响应当成当前响应。',
        '- 生产GPU读取隔离实际哈希全部允许清单，6个评分GT/旧输出文件均在读取字节前被拒绝。',
        '- 新版共享2100秒时钟的真实跨进程停止、截止检查通过；4个CPU原进程、Job及物理句柄均关闭。', '',
        '父进程独立读回新增显式检查Scott两项更严格局部上界；原346指标、84区域、2880下限、23940物理侧和14组OR/27360备选保留，科学容差0。独立输出几何一致性仍不等于独立网络参数VJP或有限步误差证明。', '',
        '初次CPU脚本生成因标签替换过宽（direction01被误改为direction11）触发断言，停止于任何子进程和模型启动之前。原停止记录保留，仅修复标签生成，随后完成上述实际CPU验收；没有GPU重试。', '',
        '## 后续唯一执行范围', '',
        'E538仅固定E521点与同一既有方向1：Scott GPU→Scott CPU→Wayne GPU→Wayne CPU→独立读回。共享预算2100秒，空闲显存至少10240MiB、可用主存至少16GiB；门槛未达标不消耗执行次数。已通过方向0不重跑，不求解、改系数或参数点、不训练、不自动后续批次；实际停止后不自动重试。', '',
        '当前Scott173/173、Wayne75/173的质量结果保持。第二列是否带来独立且有用的信息，必须等真实响应采集后再分析，不能由历史指标标签推出。', '',
        '[独立CPU预检](independent_pipeline_preflight_v1.json) · [实际历史响应复核](CPU_actual_historical_direction01_replay_v1.json) · [旧点拒绝检查](CPU_historical_direction01_current_reference_rejections_v1.json) · [唯一后续执行范围](next_two_case_direction01_GPU_scope_v1.json)', '']
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E537方向1执行器CPU预检通过**：真实历史346/5985响应复核、两当前参考拒绝旧捕获、生产6文件读前隔离、STOP/截止及4CPU原资源闭。'
        '初次CPU生成标签断言停止已保留并修复；本轮0GPU。下一继续可按原资源门槛运行唯一E538双例方向1，不重跑方向0、不求解/新点/训练。见[执行准备](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E537方向1执行器CPU预检通过' not in raw.decode('utf8'),'Fresh E537 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    c.require(b'| E-537 |' not in raw and raw.count(b'| E-536 |')==1,'Fresh E537 row')
    row=('| E-537 | 同E521方向1执行器与CPU预检 | E534全历史流程派生，真实旧方向1复核/当前点拒绝/生产隔离/停止 | '
        '346/5985响应通过，6文件读前拒绝、4CPU资源闭，0GPU | [执行准备](../'+NS+'/result_summary_zh.md) | '
        'CPU生成标签停止保留；新JVP及新增信息待实测 | 下一继续可按10240MiB/16GiB门槛执行E538唯一双例，无求解/重跑方向0 |')
    path.write_bytes(raw.replace(b'| E-536 |',(row+nl).encode('utf8')+b'| E-536 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);c.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in plan['worker_bindings']+plan['parent_integrity_bindings']:runtime.binding_check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted(OUT.rglob('*')) if x.is_file()]+complete['sources']+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E537_DIRECTION01_PIPELINE_PREPARATION_DELIVERED',bindings=[p.bind(x) for x in paths],
        independent_binding=complete['independent_binding'],next_scope_binding=complete['next_scope_binding'],
        original_process_exit_facts=complete['original_process_exit_facts'],initial_CPU_generator_stop_preserved=True,
        new_GPU_calls=0,new_network_AD_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0,
        original_results_unchanged=True,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff,next_work='Later continuation may execute named E538 direction1 pair after resource gate'))
    print(json.dumps(dict(status='PASS_E537_DELIVERY',new_GPU_calls=0,ready_for_later_named_run=True,broken_links=0)))


if __name__=='__main__':main()
