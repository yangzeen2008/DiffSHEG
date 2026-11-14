# -*- coding: utf-8 -*-
"""Independently deliver CPU-only executor preparation, never launch CUDA."""
from pathlib import Path
import ast,hashlib,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e401_composite_vjp_v1 as p
from assets import build_e401_composite_vjp_preparation_v1 as b
SOURCE='assets/finalize_e401_composite_vjp_preparation_v1.py'

def main():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');prepared=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');ready=p.load('startup_acceptance_v1.json');cost=p.load('measured_history_and_fixed_budget_v1.json')
    p.require(prepared['status']=='PASS_E401_CPU_SEED_SOURCE_AND_COST_PREPARATION' and ready['status']=='PASS_ONE_COMPOSITE_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED','Prepared CPU executor and startup check passed')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identity only, no new full SHA claim')
    p.require(plan['protocol_binding']==prepared['protocol_binding']==ready['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Same concrete protocol in every receipt')
    p.require(prepared['CPU_plan_binding']==ready['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],'Same frozen CPU reviewer plan')
    p.require(ready['native_smoke_binding']==p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'] and ready['prepared_review_binding']==p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],'Same actual native/seed evidence')
    clean=native['owned_cleanup'];handle=clean['popen_close'];o=handle['original_process']
    p.require(not native['errors'] and clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Real nested Job stop and physical handle closure')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    from assets.finalize_e400_composite_output_v1 import arrays
    seed=arrays(protocol['seed_binding']['path']);q=seed['cotangent'][1];aq=seed['independent_cotangent'][1];anchor=seed['original_anchor_committed'][1]
    p.require(len(q)==11520 and seed['cotangent'][0]==(1,60,192) and seed['cotangent'][2]=='<f8' and all(math.isfinite(x) for x in q) and any(q),'Actual admitted full CPU output seed')
    p.require(hashlib.sha256(q.tobytes()).hexdigest()==protocol['metric_specs'][0]['normal_sha256'] and hashlib.sha256(anchor.tobytes()).hexdigest()==protocol['fixed_output_sha256'],'Exact seed and E346 output bytes')
    p.require(all(abs(x-y)<=1e-10+1e-8*abs(y) for x,y in zip(q,aq)),'Every seed coordinate at inherited original limits')
    spec=protocol['metric_specs'][0]
    p.require(spec['scalar_value']==math.fsum(x*y for x,y in zip(q,anchor)) and protocol['expected_nonlinear_composite_value_is_not_linear_seed_value'],'Fixed-seed linear functional explicitly separated from nonlinear composite')
    info=p.read(plan['current20_manifest_binding']['path']);prior=p.read(prepared['accepted_scope_binding']['path']);norm_checks=[];pairings=[]
    for j,(row,m,cap,target) in enumerate(zip(plan['existing20_files'],info['current20_maps'],prior['original20_capture_bindings'],protocol['actual_output_seed_adjoint_targets'])):
        p.require(row['binding']==m['binding'] and row['named_digest']==m['named_digest'] and p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original map order, named digest and current identity')
        old_protocol_path=(Path(cap['path']).parent/'protocol_v1.json').as_posix();old=p.read(old_protocol_path);direction=next(x for x in old['materials'] if x['role']=='direction')
        p.require(direction['binding']==row['binding'] and direction['identity']==row['identity'] and old['direction_index']==j,'Original actual JVP direction provenance')
        norm=math.sqrt(info['current20_Gram'][j][j]);p.require(norm==old['direction_raw_norm'],'Bit-identical original unit-direction normalizer, not refitted')
        norm_checks.append(dict(direction_index=j,raw_norm=norm,original_protocol_binding=p.snapshot(old_protocol_path)['binding']))
        p.require(p.snapshot(cap['path'])['binding']==cap,'Actual saved JVP SHA')
        v=arrays(cap['path'])['tangent_committed'][1];dot=math.fsum(x*y for x,y in zip(q,v))
        p.require(dot==target['actual_admitted_q_dot_saved_JVP'] and target['direction_index']==j,'All20 primary adjoint targets from real q dot JVP, not zeros')
        pairings.append(dict(direction_index=j,actual_primary_target=dot))
    oldtext=(ROOT/'assets/probe_e370_all_jerk_v1.py').read_text('utf8');text=(ROOT/p.SOURCE).read_text('utf8')
    for first,last in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:
        p.require(text[text.index(first):text.index(last,text.index(first))]==oldtext[oldtext.index(first):oldtext.index(last,oldtext.index(first))],'Byte-identical actual named export and source/RNG/object restoration')
    p.require(text.count('pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)')==1 and 'q_direct' not in text and 'physical_scalar(' not in text and 'q_analytic' in text,'Single unchanged reverse primitive with fixed detached CPU seed')
    for path in (p.SOURCE,b.REVIEW,b.COORD,b.START):
        tree=ast.parse((ROOT/path).read_bytes())
        forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func).split('.')[-1] in ('Adam','SGD','step','backward')]
        p.require(not forbidden,'No optimizer or implicit backward execution in new executor sources')
    p.require(plan['expected_full_files']==21 and plan['expected_full_stream_bytes']==21*1248337792 and plan['expected_parameter_coordinates']==156042224,'One map plus original20, all156M coordinates')
    p.require(protocol['field_cap']==2400 and protocol['parameter_VJPs']==1 and protocol['worker_seconds']==660 and protocol['watchdog_seconds']==680 and plan['CPU_seconds']==180 and protocol['cleanup_reserve_seconds']==40 and protocol['owner_seconds']==900,'Single shared900sec envelope including CPU/cleanup')
    p.require(protocol['adjoint_abs_tolerance']==plan['adjoint_abs_tolerance']==1e-10 and protocol['adjoint_rel_tolerance']==plan['adjoint_rel_tolerance']==1e-7 and protocol['scientific_tolerance']==0,'Original adjoint limits and zero scientific slack fixed before run')
    p.require(not any((p.OUT/x).exists() for x in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json')) and not list(p.OUT.glob('*_gradients.bin')),'No GPU authorization/attempt/new map or network execution this CPU stage')
    # Read-only inventory: does not instantiate a model/CUDA context or spend the
    # proposed case budget. Runtime must repeat it under its original clock.
    inventory={}
    try:inventory=dict(status='CURRENT_RESOURCES_MEET_FIXED_PREFLIGHT',**p.resource_preflight())
    except BaseException as exc:inventory=dict(status='CURRENT_RESOURCE_PREFLIGHT_NOT_PASSED',type=type(exc).__name__,message=str(exc))
    independent=p.save('independent_preparation_review_v1.json',dict(status='PASS_E401_INDEPENDENT_FIXED_SEED_EXECUTOR_AND_BUDGET_REVIEW',finalizer_binding=p.snapshot(SOURCE)['binding'],all20_direction_normalizers_exact=norm_checks,all20_actual_primary_adjoint_targets=pairings,all11520_seed_coordinates_checked=True,original_native_parent_exit=exited,
        full_export_and_restoration_blocks_byte_identical=True,original_parameter_VJP_primitive_unchanged=True,no_new_output_autograd=True,all20_large_parameter_maps_identity_only_not_new_full_SHA=True,
        current_read_only_resource_inventory=inventory,GPU_computation_started=False,new_network_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,verification_seconds=time.monotonic()-began))
    title='E401单组合完整网络回传执行器CPU准备完成'
    lines=['# E401 完整网络组合回传准备','',
        '已准备可独立启动的真实完整网络组合回传执行器、CPU复核器、共享截止协调器和启动器。输入固定为E400已通过独立复核的实际输出梯度q；未来计算J_theta(Y_E346)^T q，不重新选择21项权重，也不分别生成21张参数图。q固定后的q·Y是线性回传目标，不等于离开起点后的原非线性组合目标。','',
        '继续使用历史E370实际执行过的完整条件/生成历史参考图、普通与检查点双前向、原参数VJP原语。完整导出和参数/缓冲区/RNG/模式/对象恢复代码块逐字相同；GPU运行时仍须核对全部13个普通输出数组和13个检查点输出数组，以及三个内部生成前缀的活梯度。CPU准备没有用模拟网络替代实际模块，也没有证明新组合的GPU回传已经可用。','',
        '后续导出一张552个张量、156,042,224坐标的Float64参数图，净载荷1,248,337,792字节。CPU完整读取新图与原20张图，共26,215,093,632字节，核对所有SHA/命名摘要/数值及20个实际伴随关系。原20单位方向的归一化常数与当时真实JVP执行所用常数逐位一致。主目标使用实际q·JVP微小残差，原精确证书与机器系数期望另行记录；不把它们置零。','',
        '拟定一次总上限900秒：GPU监督阶段660秒，独立GPU硬停680秒；CPU最多180秒且不得超过总起点860秒，最后40秒留作清理。场调用最多2,400次，参数VJP最多1次。CUDA分配上限6 GiB、进程树RSS上限8 GiB、CPU复核RSS上限2 GiB。启动门槛为空闲显存10 GiB、内存16 GiB和磁盘16 GiB。STOP文件、共享单调时钟、嵌套kill-on-close Job、完整资源关闭和不接纳不完整输出均保留；不自动重试。','',
        f'历史E370 GPU阶段为{cost["historical_GPU_parent_seconds"]:.3f}秒，旧68文件CPU复核为{cost["historical_CPU_seconds"]:.3f}秒。新组合的GPU时间、显存和完成概率尚未测量；900秒是硬上限，不是完成保证。减少CPU输入文件是此次实现的读取范围变化，不据此宣称GPU加速或新方法收益。','',
        '本次CPU源准备耗时约%.3f秒，额外完成约2秒的真实嵌套进程停止测试，Job为空、句柄关闭、原进程退出复核通过。已独立检查输出种子全部坐标和20个真实配对。'%prepared['CPU_preparation_seconds'],'',
        '只读资源查询：'+json.dumps(inventory,ensure_ascii=False)+'。资源会变化，实际启动须在原900秒时钟内重新查询。','',
        '本轮没有启动GPU计算、模型构造或网络VJP，没有新参数方向、参数点、求解、更新、训练、holdout读取或论文正文修改。质量仍147/173。q在输出空间非零不能证明完整参数梯度非零；未来CPU复核只报告实际范数及相对20方向的Gram信息，不自动构造修正方向。','',
        '下一步须单独接受“一次最多15分钟的完整网络组合VJP及同预算CPU复核”，然后在本机RTX 4070 SUPER执行；本轮没有生成该授权文件。无需开启远端GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E401_CPU_EXECUTOR_PREPARATION_INDEPENDENTLY_DELIVERED_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],startup_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],independent_review_binding=independent,native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],readable_result_binding=p.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        proposed_GPU_case_total_seconds=900,maximum_parameter_VJPs=1,field_calls_cap=2400,CPU_full_files=21,CPU_full_input_bytes=26215093632,CPU_preparation_seconds=prepared['CPU_preparation_seconds'],current_read_only_resource_inventory=inventory,actual_composite_GPU_runtime_and_memory_unknown=True,
        new_GPU_computation_calls=0,new_model_calls=0,new_network_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,actual_LP_calls=0,original_quality='147/173',training_authorized=False,paper_files_edited=False,original_native_resources_closed=True,full_parameter_aggregate_still_unknown=True,
        next_step='Separately accept one at-most900sec real full-network fixed-q composite VJP plus full21-file CPU adjoint/information review and cleanup on the bound local GPU. No solve, direction, point, update, training, holdout, retry or later batch. Fresh resource preflight remains mandatory.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：固定E400实际q，完整参考/普通与检查点双前向/原VJP原语保持；完整图导出及状态恢复块逐字相同，20方向归一化与真实JVP记录逐位一致。准备一次完整参数VJP及21文件/26.215GB CPU伴随复核，原数值门限不变、实际残差不填零。总预算拟900秒，GPU660/独立680硬停、CPU180且总860前结束、清理40；新组合GPU成本仍未测量。真实CPU嵌套Job停止与句柄关闭通过，启动检查通过。未生成GPU授权或启动模型/网络VJP/GPU/新方向/真实点/求解/更新/训练/holdout/正文修改，质量147/173。下一需单独接受该15分钟真实组合回传；使用本机4070 SUPER，无需远端GPU服务器。见[执行器与预算]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E401 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E401真实单组合网络VJP执行器、21完整文件CPU复核器及900秒资源/停止/启动协议；仅CPU准备与真实进程关闭测试，未启动GPU。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-401 |' not in text,'Unique E401 experiment ledger');pos=text.index('| E-400 |')
    row=f'| E-401 | 单组合完整网络回传CPU准备 | 固定q、原完整参考与VJP、21文件CPU复核 | 执行器/预算/启动检查及真实CPU嵌套Job关闭通过；GPU未启动 | [准备与独立复核](../{target}) | 尚无新参数梯度或质量证据，GPU成本未知 | 拟单次900秒需另行接受；无训练/方向/参数点，质量147/173 |\n'
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));p.require(r.returncode==0,'Workbench update and check passed')
    p.require('30 open / 389 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One delivered mainline task, all links intact')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only pre-existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E401_MAINLINE_CPU_PREPARATION_DELIVERED',summary_binding=binding,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_sources_and_manuscripts_unchanged=True,no_GPU_authorization_or_attempt_created=True))
    p.common.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,resource_status=inventory['status'],verification_seconds=time.monotonic()-began)),flush=True)
if __name__=='__main__':main()
