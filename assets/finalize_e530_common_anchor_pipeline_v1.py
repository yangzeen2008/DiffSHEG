# -*- coding: utf-8 -*-
"""Independent readiness of one named two-case common-anchor JVP diagnostic."""
from pathlib import Path
import ast,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e530_common_anchor_pipeline_v1 as e
from assets.audit_e273_single_real_field_precision_v1 import not_live
p=e.p;c=e.c;runtime=e.runtime
SOURCE='assets/finalize_e530_common_anchor_pipeline_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    c.framework_free();pre=e.read(e.NS+'/CPU_pipeline_preflight_v1.json');e.verify(pre['prepared_plan_binding'])
    plan=e.read(pre['prepared_plan_binding']['path']);cpuplan=e.read(e.NS+'/CPU_plan_v1.json')
    for b in cpuplan['bindings']+plan['worker_bindings']:e.verify(b)
    for row in plan['sources']+plan['protected']+plan['small_inputs']:c.verify(row)
    expected=e.build();c.require((ROOT/e.RUNTIME).read_text('utf8')==expected[0] and (ROOT/e.TARGET).read_text('utf8')==expected[1],'Exact deterministic generated runtime and worker sources')
    outcomes=[];exits=[]
    for name in ('CPU_owned_outcome_v1.json','STOP_owned_outcome_v1.json','DEADLINE_owned_outcome_v1.json'):
        out=e.read(e.NS+'/'+name);c.require(not out['errors'] and out['resources_closed'] and e.closed(out['owned_cleanup']),'Actual CPU original resources closed: '+name)
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])));outcomes.append(e.bind(e.NS+'/'+name))
    replay=e.read(e.NS+'/CPU_actual_historical_direction00_replay_v1.json');rules=e.read(plan['response_numeric_binding']['path'])
    c.require(replay['native_values']==173 and replay['native_signed_responses']==346 and replay['physical_primitive_responses']==5985
        and replay['physical_sides']==11970 and replay['OR_alternatives']==13680
        and replay['historical_anchor_not_relabelled_as_E521'] and replay['new_network_AD_calls']==0,'Complete actual historical CPU replay, no new parameter response')
    for mode,want in (('STOP','FIRST_TRIPLET_SHARED_STOP'),('DEADLINE','FIRST_TRIPLET_SHARED_OWNER_DEADLINE')):
        token=e.read(e.NS+'/'+mode+'_guard_token_v1.json');ready=e.read(e.NS+'/'+mode+'_guard_ready_v1.json');result=e.read(e.NS+'/'+mode+'_guard_result_v1.json')
        c.require(token['descriptor']['owner_deadline_ns']-token['descriptor']['owner_start_ns']==2100*10**9
            and ready['original_descriptor']==token['descriptor'] and result['condition']==want
            and result['owner_descriptor_unchanged'] and result['new_GPU_calls']==0,'Exact production2100 descriptor and real cross-process guard')
    joint=e.read(plan['joint_contract_binding']['path']);c.require(len(joint['cases'])==len(plan['case_specs'])==2,'Exactly the two fixed cases')
    required_forbidden=set()
    for i,(case,spec) in enumerate(zip(joint['cases'],plan['case_specs'])):
        c.require(case['case_id']==spec['case_id']==spec['condition_case']['case_id'] and spec['condition_case']['source_index']==0
            and spec['condition_case']['window_indices']==[0,1,2,3] and spec['seed']==144123,'Exact original source routing and seed')
        c.require(spec['fixed_primal_reference_binding']==case['saved_output_binding'] and len(spec['generation_field_keys'])==(7 if i==0 else 8)
            and not any('gt' in k or 'target' in k for k in spec['generation_field_keys']),'Each exact E521 reference and real generation fields')
        required_forbidden.add(spec['scoring_only_inputs_binding']['path'])
        c.require(spec['generation_inputs_binding']['path'] not in plan['GPU_forbidden_scoring_and_old_outputs']
            and spec['fixed_primal_reference_binding']['path'] not in plan['GPU_forbidden_scoring_and_old_outputs'],'Intended generation and exact primal-reference files remain readable')
    c.require(required_forbidden<=set(plan['GPU_forbidden_scoring_and_old_outputs']),'Both scoring GT paths forbidden to GPU')
    oldtree=ast.parse((ROOT/'assets/triplet_runtime_e524_v1.py').read_bytes());newtree=ast.parse((ROOT/e.RUNTIME).read_bytes())
    get=lambda tree,name:next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    for name in ('deadline_check','owned_phase','resource_inventory'):
        c.require(ast.dump(get(oldtree,name))==ast.dump(get(newtree,name)),'Previously exercised original deadline/resource ownership retained: '+name)
    worker=ast.parse((ROOT/e.TARGET).read_bytes())
    functions={x.name:x for x in worker.body if isinstance(x,ast.FunctionDef)}
    gpucalls=[x for x in ast.walk(functions['gpu_worker']) if isinstance(x,ast.Call)]
    c.require(sum(isinstance(x.func,ast.Name) and x.func.id=='run_same_point_direction' for x in gpucalls)==1
        and not any(isinstance(x.func,ast.Name) and x.func.id=='run_stage0_rollout' for x in gpucalls),'One real adapter call, no extra primal rollout')
    c.require(runtime.ORDER==['Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU'] and sum(runtime.WATCH.values())+150==2070
        and sum(runtime.WORK.values())+150==1950 and plan['owner_seconds']==2100,'Work/watchdog/cleanup budgets fit original35 minutes')
    c.require(not runtime.OUT.exists(),'Actual GPU diagnostic not yet consumed')
    independent=e.save('independent_pipeline_preflight_v1.json',dict(status='PASS_E530_INDEPENDENT_TWO_CASE_COMMON_E521_READINESS',
        prepared_plan_binding=pre['prepared_plan_binding'],ready_for_named_two_case_JVP=True,
        actual_historical_replay_binding=pre['actual_historical_replay_binding'],original_process_exit_facts=exits,
        owned_CPU_and_guard_outcomes=outcomes,phase_order=runtime.ORDER,owner_seconds=2100,
        two_case_routing_and_separated_GT_verified=True,original_source_custody_and_no_additional_rollout=True,
        native_signed_responses_replayed=346,primitive_responses_replayed=5985,original_numeric_rules_binding=plan['response_numeric_binding'],
        same_E521_JVP_primal_parity_and_operator_coverage_not_yet_measured=True,
        expected_JVPs=2,expected_fields_per_network_each_case=800,expected_fields_per_network_total=1600,
        new_GPU_calls=0,new_JVP_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    scope=e.save('next_two_case_direction00_GPU_scope_v1.json',dict(status='READY_ONE_BOUNDED_TWO_CASE_EXISTING_DIRECTION00_MEASUREMENT',
        prepared_plan_binding=pre['prepared_plan_binding'],independent_preflight_binding=independent,
        input_bindings=[pre['prepared_plan_binding'],independent]+plan['worker_bindings'],
        scope='At the same frozen E521 point, measure existing normalized positive direction0 once per fixed Scott/Wayne case. Sequential Scott GPU/CPU then Wayne GPU/CPU under2100s, full original primal parity, all173/5985/sides/OR response review and original cleanup. Only this named diagnostic; no other direction/case, finite point, coefficient solve, training, promotion or automatic retry.',
        owner_seconds=2100,maximum_real_JVPs=2,new_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        automatic_retries=0,resource_preflight_does_not_consume_case=True,
        minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,
        future_execution_may_proceed_when_resources_ready_under_existing_user_continuation=True))
    report=['# E530：双案例共同E521方向0执行流程CPU验收', '',
        '**两GPU/两CPU的完整执行入口已通过CPU准备与独立启动验收；本轮未运行GPU，真实E521 JVP兼容性及响应仍待测。**', '',
        '顺序固定为Scott GPU→Scott CPU→Wayne GPU→Wayne CPU；每例仅一个已有方向0的完整历史JVP，精确复用各自E521原始输出作为13数组参考。没有重新计算B1/CFM，没有新参数点或系数。', '',
        '逐案例CPU复核重算原173指标，使用各自GT/目标/绝对值分支，独立比较Torch输出几何双数与解析SO(3)的正负向响应；覆盖5985物理量、11970侧及7组13680个OR备选。保留不可微极值的活跃集合和两个方向，不把旧E346导数当新期望值。输出几何独立性不是独立网络参数VJP证明。', '',
        '真实历史方向0 CPU回放：173个值、346个正负响应及5985个物理响应均在原数值规则内复现；原生响应最大误差{:.12g}，物理响应最大误差{:.12g}。此次只用历史点自身数据校验复核代码，没有把旧切向量挂到E521。'.format(replay['maximum_native_response_error'],replay['maximum_primitive_response_error']), '',
        '共享2100秒执行时钟、单进程Job、原句柄清理和资源检查沿用已实测实现。新增真实跨进程STOP/截止测试均完成，三个CPU原进程均退出且原Job和句柄关闭。GPU每例780秒工作/810秒watchdog，CPU每例120/150秒，末尾150秒清理及独立读回；总watchdog及清理2070秒。', '',
        '启动前仍检查同一4070 SUPER、至少10240MiB空闲显存、16GiB可用主存、2GiB磁盘；未达标不消费本次测量。满足资源时可按已有持续推进授权直接进行这一次诊断，无需再次确认分钟数。停止后不自动重试，不扩展23方向、其余7例或训练。', '',
        '科学结果保持Scott173/173、Wayne75/173，不能用CPU准备声称质量改善，也不能凭一列响应声称联合可行/不可行。完成后只CPU分析两例在同一方向上的保护/改善冲突。', '',
        '[固定执行计划](prepared_two_case_JVP_execution_plan_v1.json) · [真实历史回放](CPU_actual_historical_direction00_replay_v1.json) · [独立启动验收](independent_pipeline_preflight_v1.json) · [唯一有界执行范围](next_two_case_direction00_GPU_scope_v1.json)', '']
    with (e.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E530双案例方向0完整流程CPU验收完成**：Scott GPU/CPU→Wayne GPU/CPU已接线，逐例173/5985/全部侧与OR、精确E521原始数组及原状态恢复保持。'
        '真实历史346正负响应/5985物理响应复现，真实跨进程2100秒STOP/截止与三CPU资源关闭通过。0GPU、质量仍173/75；下一按原显存/主存门槛进行唯一一次双案例JVP，无求解/训练/自动其他方向或重试。见[完整流程验收]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E530双案例方向0完整流程CPU验收完成' not in raw.decode('utf8'),'Fresh E530 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+e.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();c.require(b'| E-530 |' not in raw and raw.count(b'| E-529 |')==1,'One E530 row');nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-530 | 两例同E521方向0四阶段流程CPU验收 | 真实历史全响应回放、逐例目标/正负分支、共享2100秒停止与原资源 | 346原生正负/5985物理响应原限复现，两个跨进程守卫通过，0GPU | '
        '[完整启动证据](../'+e.NS+'/result_summary_zh.md) | E521真实算子/原始值一致性待测，质量保持173/75 | 唯一双例方向0资源达标可执行；无求解/训练/其他批次 |')
    path.write_bytes(raw.replace(b'| E-529 |',(row+nl).encode('utf8')+b'| E-529 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    c.require('broken links     : 0' in update['stdout'],'No broken links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted(e.OUT.rglob('*')) if x.is_file()]+[SOURCE,e.SOURCE,e.RUNTIME,e.TARGET,'assets/case_response_e530_v1.py','assets/build_e530_common_anchor_pipeline_v1.py']+DOCS
    c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh E530 delivery receipt')
    e.save('post_delivery_check_v1.json',dict(status='PASS_E530_COMPLETE_CPU_PIPELINE_READY',bindings=[e.bind(x) for x in files],independent_binding=independent,next_execution_scope_binding=scope,
        original_process_exit_facts=exits,new_GPU_calls=0,new_parameter_JVPs=0,new_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        original_outputs_and_model_preserved=True,training_admitted=False,default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E530_DELIVERY',ready_for_named_two_case_JVP=True,new_GPU_calls=0,broken_links=0,original_process_exit_facts=exits)))


if __name__=='__main__':main()
