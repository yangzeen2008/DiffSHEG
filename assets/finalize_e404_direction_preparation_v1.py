# -*- coding: utf-8 -*-
"""Deliver a reviewable one-JVP executor without starting the case."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
SOURCE='assets/finalize_e404_direction_preparation_v1.py'

def check_closed(clean):
    p.require(clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual CPU Job empty and original physical handle closed')
    h=clean['popen_close'];p.require(h['primary_failure'] is None and not h['secondary_failures'],'No unresolved handle cleanup errors')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    o=h['original_process'];return not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))

def main():
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');prepared=p.load('prepared_review_v1.json');CPU=p.load('real_input_CPU_preflight_v1.json');native=p.load('native_smoke_result_v1.json');ready=p.load('startup_acceptance_v1.json');builder=p.load('CPU_builder_review_v1.json')
    p.require(prepared['status']=='PASS_E404_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED' and not prepared['errors'] and CPU['status']=='PASS_E404_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY' and ready['status']=='PASS_E404_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED','Real saved-input CPU preflight and startup readiness passed')
    p.require(ready['protocol_binding']==builder['protocol_binding']==plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and ready['CPU_plan_binding']==prepared['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],'Same concrete protocol/reviewer in original receipts')
    p.require(ready['native_smoke_binding']==p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'] and ready['prepared_review_binding']==p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],'Original actual CPU/native startup receipts')
    exits=[check_closed(prepared['owned_cleanup']),check_closed(native['owned_cleanup'])];p.require(not native['errors'],'Real CPU native lifecycle succeeded')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identity only; full read deferred to actual case')
    materials={r['role']:r for r in protocol['materials']};get=lambda key:p.read(materials[key]['binding']['path'])
    prediction=get('signed_prediction');design=get('acquisition_design');admission=get('signed_source_admission');spec=get('normal_spec');manifest=get('manifest')
    norm=math.sqrt(admission['descriptive_parameter_information']['squared_norm'])
    p.require(protocol['direction_sign']==-1 and protocol['direction_index']==20 and protocol['direction_raw_norm']==norm==prediction['parameter_norm'] and protocol['direction_named_digest']==admission['gradient_map']['named_digest'] and protocol['signed_gradient_binding']==admission['gradient_map']['binding']==materials['direction']['binding'],'Exactly admitted full g, measured positive norm and frozen negative sign')
    for i,row in enumerate(prediction['native28_predictions']):
        raw=[-F(math.sqrt(manifest['current20_Gram'][j][j]))*F(r['observed_parameter_adjoint'])/F(norm) for j,r in enumerate(admission['adjoint_checks'])]
        exact=F(spec['native_chain_factors'][i])*sum((F(a)*v for a,v in zip(spec['recovery28_from_current20'][i],raw)),F(0))
        saved=row['exact_expression_from_archived_rounded_observations']
        p.require(exact==F(int(saved['numerator']),int(saved['denominator'])) and spec['expected_native_adjoint_response'][i][20]==row['expected_native_adjoint']!=0,'All28 exact predictions retained without filling small values with zero')
    adapter=(ROOT/p.ADAPTER).read_text('utf8');original_adapter=(ROOT/'assets/directional_response_forward_ad_e380_v1.py').read_text('utf8')
    p.require(adapter.replace('ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD','ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE')==original_adapter,'Actual forward AD algorithm unchanged, only authority scope adapted')
    original=(ROOT/'assets/probe_e392_direction_v1.py').read_text('utf8');worker=(ROOT/p.SOURCE).read_text('utf8')
    for begin,end in [('    def source_probe():','    before_probe=source_probe();'),('    def on_capture(captured):','    torch.cuda.synchronize();start=clock.sample()')]:
        p.require(worker[worker.index(begin):worker.index(end,worker.index(begin))]==original[original.index(begin):original.index(end,original.index(begin))],'Original source/RNG/version probe and durable capture code unchanged')
    helper=(ROOT/'assets/signed_direction_e404_v1.py').read_text('utf8');tree=ast.parse(helper)
    materializer=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Materializer');consume=next(n for n in materializer.body if isinstance(n,ast.FunctionDef) and n.name=='consume')
    actual=next(n.value for n in consume.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='actual' for t in n.targets))
    p.require(ast.unparse(actual)=="-value / self.protocol['direction_raw_norm']",'Materializer has explicit negative signed division by frozen positive norm')
    p.require("want=construction['actual_g_dot_constructed_d']" in helper and "actual_g_dot_constructed_d=dot" in helper and 'Decimal.from_float' in helper,'Actual constructed tangent pairing is measured separately from theoretical -norm')
    reviewer=(ROOT/p.REVIEW).read_text('utf8');coordinator=(ROOT/p.COORD).read_text('utf8')
    p.require('certificate_review=evaluate(' in reviewer and "get('certificate_packet')" in reviewer and "certificate_review['negative_at_inherited_numeric_agreement_limits']" in reviewer and "review['extra_composite_adjoint_checked']" in coordinator and "review['certificate_new_column_checked']" in coordinator,'Actual physical report and exact/machine certificate checks required before coordinator success')
    for path in (p.SOURCE,p.REVIEW,p.START,p.COORD,p.ADAPTER,'assets/signed_direction_e404_v1.py'):
        t=ast.parse((ROOT/path).read_bytes())
        p.require(not any(isinstance(n,ast.Call) and ast.unparse(n.func).split('.')[-1] in ('grad','backward','step','Adam','SGD','AdamW') for n in ast.walk(t)),'No reverse parameter gradient, optimizer or hidden update in new paths')
    p.require(protocol['owner_seconds']==600 and protocol['worker_seconds']==480 and protocol['watchdog_seconds']==500 and protocol['CPU_seconds']==80 and protocol['cleanup_reserve_seconds']==20 and protocol['field_cap']==800 and protocol['parameter_VJPs']==0 and protocol['cuda_allocated_bytes']==6<<30 and protocol['scientific_tolerance']==0,'Unchanged designed inclusive budget/caps')
    p.require(protocol['adjoint_abs_tolerance']==1e-10 and protocol['adjoint_rel_tolerance']==1e-7 and protocol['dot_abs_tolerance']==1e-12 and protocol['dot_rel_tolerance']==1e-10,'Original numerical limits frozen before new real JVP')
    p.require(CPU['full_parameter_map_reads']==CPU['new_GPU_calls']==CPU['new_parameter_directions']==CPU['new_AD_operations']==CPU['new_model_calls']==0 and CPU['actual_direction_materializer_not_invoked'] and CPU['no_fake_model_or_tangent_inputs'],'CPU preflight used real saved inputs, no synthetic model/tangent test or direction materialization')
    forbidden=('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json','signed_direction_materialization_v1.json','direction_primal_and_tangent_v1.npz')
    p.require(not any((p.OUT/name).exists() for name in forbidden) and not list(p.OUT.glob('*.bin')),'No actual case authorization/attempt/direction/capture created')
    # Separate read-only inventory, leaving the future worker's required
    # resource_inventory_before_worker path available for its original clock.
    from assets import probe_e401_composite_vjp_v1 as inventory_source
    try:inventory=dict(status='CURRENT_RESOURCES_MEET_FIXED_PREFLIGHT',**inventory_source.resource_preflight())
    except BaseException as exc:inventory=dict(status='CURRENT_RESOURCE_PREFLIGHT_NOT_PASSED',type=type(exc).__name__,message=str(exc))
    independent=p.save('independent_executor_preparation_review_v1.json',dict(status='PASS_E404_INDEPENDENT_SIGNED_JVP_EXECUTOR_STARTUP_REVIEW',finalizer_binding=p.snapshot(SOURCE)['binding'],actual_CPU_process_exit_observations=exits,
        original_full_forward_AD_algorithm_unchanged=True,original_state_probe_and_capture_blocks_unchanged=True,explicit_negative_tensor_formula_AST_checked=True,actual_g_dot_constructed_d_not_theoretical_target=True,native28_expectations_independently_reconstructed=True,
        new_direction_GPU_operator_compatibility_not_tested=True,large_parameter_input_identities_only_not_new_full_SHA=True,no_mock_model_or_new_tangent_fixture_used=True,current_read_only_resource_inventory=inventory,verification_seconds=time.monotonic()-began))
    authorization_scope=p.save('prospective_single_real_JVP_authorization_scope_v1.json',dict(status='READY_FOR_SEPARATE_HUMAN_ACCEPTANCE_NO_GPU_AUTHORIZATION_ISSUED',scope=p.SCOPE,protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],orchestrator_binding=p.snapshot(p.COORD)['binding'],independent_executor_review_binding=independent,
        proposed_total_seconds=600,actual_new_direction_JVPs=1,maximum_field_calls_per_network=800,CPU_review_and_resource_cleanup_inside_same_budget=True,new_parameter_directions_materialized_in_future_worker=1,new_parameter_points=0,new_parameter_VJPs=0,new_correction_solves=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False,automatic_retries=0,automatic_later_batches=False,
        requested_human_scope='One at-most10min actual negative composite-gradient direction JVP, complete native28 plus composite adjoints, full173/atomic response review, exact/machine certificate new-column review and original cleanup. No parameter point, correction solve, update, training or automatic retry.',
        runtime_must_repeat_fresh_resource_preflight_under_original_clock=True))
    title='E404真实单方向JVP执行器CPU预检完成'
    lines=['# E404 单方向真实JVP执行器准备','',
        '已将固定负方向方案接入真实JVP执行器：参数输入是E402完整组合梯度g，未来实际切向张量逐坐标按−g/正范数构造。正范数固定为%.15g；不额外导出方向文件。原正向AD算法逐字保持，只改授权范围字符串；完整参考模型、原Float32噪声工厂、Double参数切向与内部生成历史路径保持。'%norm,'',
        '新增实际构造回执：未来完整读取并校验原图SHA及命名摘要时，同时记录实际d范数、g·d及独立求和，理论−‖g‖只作单独对照。CPU再以真实q·JVP与真实g·d做配对，并以Decimal70独立核算；没有用理论预测替代实测。','',
        '原28指标的伴随预期已作为新第21列接入，原20列保留，所有微小非零预期保留。真实CPU预检重新核对20个原输出法向哈希、13份原输出、组合q及28个精确预期表达式；未读取1.248GB参数图，也未调用方向构造器、网络或AD。没有模拟模型或假新方向响应代替真实模块。','',
        '未来真实一次轨迹将保存全部13份原始数组与9份浮点切向，再复核3个内部生成历史、28伴随及新增组合伴随，恢复完整173指标及42区域、2773转移、3060表情坐标、1440幅度保护和7组OR响应。仅在实际响应报告上检查原精确证书新列投影、机器系数投影及舍入差异。即使旧乘子不再成立，也不宣称扩展问题可行或有限质量改善。','',
        '具体单例总预算固定为600秒：GPU监督480秒、独立硬停500秒，CPU80秒且总580秒前结束、清理20秒；每个网络800场，零参数VJP。CUDA分配上限6 GiB，进程树RSS8 GiB、CPU2 GiB；启动需空闲显存10 GiB、内存16 GiB、磁盘16 GiB。原数值及科学门限不变，不自动重试或启动后续批次。','',
        'CPU预检耗时%.3f秒、峰值RSS %d字节。真实嵌套CPU进程停止、Job为空、句柄关闭和原进程退出复核均通过，启动检查通过。'%(CPU['CPU_seconds'],CPU['CPU_peak_RSS_bytes']),'',
        '当前只读资源查询：'+json.dumps(inventory,ensure_ascii=False)+'。实际启动仍须在原时钟内重新查询。','',
        '本轮未构造参数方向或参数点、未启动GPU/网络/AD、未求解、未更新或训练，质量仍147/173。新增方向在GPU上的兼容性和近零28伴随数值稳定性尚未测量；未放宽门限。','',
        '下一步可单独接受一次最多10分钟的真实新方向JVP及同预算CPU复核与清理。此准备没有生成实际授权文件，无需开启远端GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E404_SIGNED_DIRECTION_REAL_JVP_EXECUTOR_CPU_PREPARED_INDEPENDENTLY_DELIVERED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],startup_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],independent_review_binding=independent,prospective_authorization_scope_binding=authorization_scope,readable_result_binding=p.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_preflight_seconds=CPU['CPU_seconds'],CPU_preflight_peak_RSS_bytes=CPU['CPU_peak_RSS_bytes'],current_read_only_resource_inventory=inventory,
        proposed_total_case_seconds=600,proposed_real_direction_JVPs=1,field_calls_per_network_cap=800,parameter_VJPs=0,original_native28_plus_extra_composite_adjoint_required=True,all173_atomic_and_exact_certificate_review_required=True,
        new_GPU_calls=0,new_network_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,full_parameter_map_reads=0,original_resources_closed=True,new_direction_GPU_compatibility_unknown=True,original_quality='147/173',training_authorized=False,paper_files_edited=False,
        next_step='After separate acceptance, one600sec real JVP along temporary -g/norm, complete original28 and extra composite adjoints, full173/atomic responses and exact/machine certificate review plus cleanup. No point, correction solve, parameter VJP, update, training, retry or later batch.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：真实正向AD算法/完整参考/原噪声/3活历史保持；新切向固定−g/正范数，实际g·d与理论−范数分别记录，新增q·真实JVP配对，原28预期作为第21列且微小残差不填零。未来单800场轨迹、完整173原子保护及精确/机器证书新列复核均接入。CPU预检{CPU["CPU_seconds"]:.3f}秒、20法向SHA/13输出/q/28精确预期通过，未全读参数图或构造方向；真实CPU嵌套Job硬停/关闭与启动检查通过。具体600秒总预算：GPU480/硬停500、CPU80至总580、清理20；原门限保持，新方向GPU兼容性仍未知。无GPU授权/调用/方向/参数点/求解/训练/正文修改，质量147/173。下一须单独接受该10分钟真实JVP，无自动后续批次。见[执行器与CPU预检]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');p.require(title not in text,'Unique E404 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E404真实负方向单JVP执行器、28+组合伴随/完整173保护/证书列复核与600秒生命周期，CPU及启动预检通过；未构造方向或启动GPU。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');p.require('| E-404 |' not in text,'Unique E404 ledger');pos=text.index('| E-403 |')
    row=f'| E-404 | 新负方向真实JVP执行器CPU准备 | 原算法、28+组合伴随、完整173/证书列 | CPU{CPU["CPU_seconds"]:.3f}秒及真实Job/关闭/启动检查通过；未构造方向或运行GPU | [执行器与启动证据](../{target}) | 新方向GPU与近零伴随稳定性未知，无质量收益主张 | 拟单例600秒需另行接受；无参数点/训练，质量147/173 |\n'
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));p.require(result.returncode==0,'Workbench update/check')
    p.require('30 open / 392 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'One executor-preparation task delivered and links intact')
    p.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E404_CPU_JVP_EXECUTOR_PREPARATION_DELIVERED',summary_binding=binding,workbench_commands=commands,operational_bindings=[p.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_manuscripts_unchanged=True,no_GPU_authorization_or_direction_created=True))
    p.common.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,resource_status=inventory['status'])),flush=True)
if __name__=='__main__':main()
