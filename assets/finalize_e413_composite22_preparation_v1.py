"""Independent saved-input and source review; deliver CPU preparation only."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import build_e413_composite22_vjp_preparation_v1 as b
from assets.finalize_e400_composite_output_v1 import arrays
c=b.c;SOURCE='assets/finalize_e413_composite22_preparation_v1.py'

def main():
    c.framework_free();began=time.monotonic();protocol=b.load('protocol_v1.json');plan=b.load('CPU_review_plan_v1.json');pre=b.load('CPU_preflight_v1.json');out=b.load('CPU_preflight_outcome_v1.json');ready=b.load('startup_acceptance_v1.json');native=b.load('native_smoke_result_v1.json');prepared=b.load('prepared_review_v1.json');cost=b.load('measured_history_and_fixed_budget_v1.json')
    c.require(out['status']=='PASS_E413_REAL_PREFIX_PREFLIGHT_RESOURCES_CLOSED' and not out['errors'] and ready['status']=='PASS_ONE_COMPOSITE22_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED','Actual prefix preflight and source startup complete')
    c.require(pre['exact_real_sample_count']==5632 and pre['all_exact_samples'] and pre['full_parameter_map_reads']==0 and pre['unique_old_parameter_files_read']==21 and pre['actual_stream_bytes']==46137344,'Real prefix-only full dependency path, not a new parameter map')
    unpack=lambda r:F(int(r['numerator']),int(r['denominator']))
    c.require(all(unpack(r['exact_product'])==unpack(r['expanded_product']) and unpack(r['difference'])==0 for r in pre['exact_sample_checks']),'Saved exact product sample checks independently replay')
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    c.require(plan['protocol_binding']==c.snapshot(b.NS+'/protocol_v1.json')['binding'] and plan['source_binding']==c.snapshot(b.REVIEW)['binding'],'Future CPU reviewer and protocol frozen')
    accepted=b.load('accepted_scope_v1.json');scope=accepted['scope'];c.require(c.snapshot(accepted['binding']['path'])['binding']==accepted['binding'],'Accepted CPU scope exact')
    q=arrays(scope['output_cotangent_binding']['path'])['cotangent'][1];pairs=[]
    for j,(rule,row,target,cap) in enumerate(zip(plan['direction_rules'],plan['existing21_files'],protocol['actual_output_seed_adjoint_targets'],scope['all21_capture_bindings'])):
        c.require(rule['direction_index']==j and rule['raw_map_binding']==row['binding'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All original map order and identities')
        dp=b.read(rule['original_protocol_binding']['path']);c.require(c.snapshot(rule['original_protocol_binding']['path'])['binding']==rule['original_protocol_binding'],'Actual direction protocol SHA')
        c.require(dp['direction_index']==j and dp['direction_raw_norm']==rule['positive_raw_normalizer'] and rule['direction_sign']==(1 if j<20 else -1),'All actual normalization constants unchanged')
        c.require(c.snapshot(cap['path'])['binding']==cap,'Actual historical JVP capture SHA')
        v=arrays(cap['path'])['tangent_committed'][1];dot=math.fsum(x*y for x,y in zip(q,v))
        c.require(dot==target['actual_admitted_q_dot_saved_JVP']==pre['actual21_primary_targets'][j]['value'] and target['direction_index']==j,'All21 actual output pairings independently replayed')
        pairs.append(dict(direction_index=j,actual_primary_target=dot,normalizer=rule['positive_raw_normalizer'],sign=rule['direction_sign']))
    old=(ROOT/'assets/probe_e401_composite_vjp_v1.py').read_text('utf8');new=(ROOT/b.PROBE).read_text('utf8')
    fn=lambda t,name:next(n for n in ast.walk(ast.parse(t)) if isinstance(n,ast.FunctionDef) and n.name==name)
    for name in ('run_phase','export_gradient'):
        c.require(ast.dump(ast.parse(b.rename(ast.unparse(fn(old,name)))),include_attributes=False)==ast.dump(ast.parse(ast.unparse(fn(new,name))),include_attributes=False),'Original actual network/export/restoration AST preserved')
    reviewer=(ROOT/b.REVIEW).read_text('utf8');stream=(ROOT/b.STREAM).read_text('utf8');coord=(ROOT/b.COORD).read_text('utf8');start=(ROOT/b.START).read_text('utf8')
    c.require('stream22(np,[new]+plan[\'existing21_files\']' in reviewer and 'create_expanded_dot' in stream and "v=g if j==21 else materialize(np,values[j+1],rules[j])" in stream,'Future runtime uses stable products on actual rounded directions, not post-dot normalization')
    c.require('np.linalg' not in reviewer and 'np.linalg' not in stream and 'np.dot' not in stream and 'einsum' not in stream,'No unstable raw BLAS or Gram solve path in new full reviewer')
    c.require('abs(got-want)<=tol' in reviewer and "tol=plan['adjoint_abs_tolerance']+plan['adjoint_rel_tolerance']*abs(want)" in reviewer,'Arithmetic allowances do not enlarge original adjoint gate')
    for path in (b.PROBE,b.REVIEW,b.COORD,b.START,b.STREAM):
        tree=ast.parse((ROOT/path).read_bytes());c.require(not [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func).split('.')[-1] in ('Adam','SGD','step','backward','solve','lstsq')],'No update/training/solve in new runtime')
    c.require(new.count('pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)')==1 and "P=(committed*q_bank).sum()" in new and 'torch.autograd.grad' not in new,'One unchanged parameter pullback of detached frozen seed')
    c.require(protocol['owner_seconds']==protocol['whole_case_seconds']==2100 and protocol['worker_seconds']==720 and protocol['watchdog_seconds']==740 and plan['CPU_seconds']==protocol['CPU_seconds']==1300 and plan['CPU_latest_owner_second']==2040 and protocol['cleanup_reserve_seconds']==60,'Fixed total35min all-phase budget')
    c.require('make_clock(2100)' in coord and 'budget(740)' in coord and 'cpu_begin+1300,2040' in coord and 'elapsed()>=2100' in coord and 'timeout=2110' in start,'Executable shared clock, GPU/CPU hard limits and closure boundary')
    c.require(protocol['field_cap']==2400 and protocol['parameter_VJPs']==1 and plan['expected_full_files']==22 and plan['expected_full_stream_bytes']==27463431424 and plan['expected_parameter_coordinates']==156042224,'One full parameter map and exact complete22-file CPU review')
    c.require(protocol['adjoint_abs_tolerance']==plan['adjoint_abs_tolerance']==1e-10 and protocol['adjoint_rel_tolerance']==plan['adjoint_rel_tolerance']==1e-7 and protocol['scientific_tolerance']==0 and protocol['required_free_GPU_MiB']==10240 and protocol['host_rss_bytes']==8<<30 and plan['CPU_RSS_bytes']==2<<30,'Original numerical/scientific/resource thresholds')
    exits=[]
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    for result in (out,native):
        clean=result['owned_cleanup'];h=clean['popen_close'];proc=h['original_process']
        c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Actual original Jobs and handles physically closed')
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    c.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'],'Actual shared-clock nested containment test')
    c.require(not any((b.OUT/name).exists() for name in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json')) and not list(b.OUT.glob('*_gradients.bin')),'No authorization, model/GPU attempt or new parameter export')
    independent=b.save('independent_preparation_review_v1.json',dict(status='PASS_E413_FIXED22_SEED_STABLE21_DIRECTION_EXECUTOR_INDEPENDENT_REVIEW',all21_actual_primary_pairings=pairs,all5632_exact_samples_replayed=True,original_graph_and_export_restoration_AST_preserved=True,all21_parameter_identities_only_no_full_SHA_claim=True,actual_native_process_exits=exits,shared35min_includes_GPU_stable_CPU_and_closure=True,original_numeric_thresholds_preserved=True,no_new_GPU_or_model=True,parameter_gradient_and_novelty_unknown=True,verification_seconds=time.monotonic()-began))
    title='E413新22项完整网络回传执行器与稳定21方向CPU预检完成'
    lines=['# E413 完整网络组合回传准备','',
        '已准备新22项固定输出种子的真实完整网络回传执行器、稳定CPU复核器、共享截止协调器和启动器。原网络双前向、全部13原始数组与检查点数组、3个生成历史前缀、一次参数回传、552命名张量完整导出及状态/RNG/选项/对象恢复路径保持。CPU源码检查不代表新回传已实际成功。','',
        '21个方向分别绑定原始真实执行协议、参数文件身份和逐坐标归一化规则：前20为value/norm，第21为(-value)/norm，均用原始正归一化常数。以21张旧图的真实首段作为算术探针，复用旧g并明确标记为前缀验证；共读取46,137,344字节，不是新梯度，不做全图SHA声明。稳定乘积核与完整流读依赖路径检查通过，5632个真实坐标乘积以精确有理数独立复算一致；全部21个真实q·JVP主目标重放通过，微小值未置零。','',
        f'CPU输入预检{pre["CPU_seconds"]:.3f}秒，父监督{out["parent_seconds"]:.3f}秒，峰值RSS{pre["CPU_peak_RSS_bytes"]}字节；另完成真实嵌套Job共享时钟硬停止测试，原进程退出、Job与物理句柄关闭通过。','',
        f'后续单次建议总上限35分钟（2100秒）：GPU监督720秒、独立GPU硬停740秒；CPU最多1300秒且不得超过总起点2040秒，最后60秒清理。参数VJP最多1次，场/网络最多2400次，导出一张1,248,337,792字节参数图，CPU完整流读新图及21张旧图共27,463,431,424字节。历史GPU阶段{cost["historical_GPU_parent_seconds"]:.3f}秒，稳定20乘积CPU复核{cost["historical_stable20_product_CPU_seconds"]:.3f}秒，仅作预算依据，不保证新任务完成。','',
        '启动仍须空闲显存10GiB、内存16GiB、磁盘16GiB，CUDA分配最多6GiB，GPU进程树RSS最多8GiB，CPU单进程RSS最多2GiB。STOP、独立QPC时钟、嵌套kill-on-close Job、完整SHA/命名摘要/每坐标覆盖及物理句柄关闭均固定；超限或原伴随门失败即停，不自动重试、不接纳未完成输出。根监督额外10秒只用于兜底收尾，不延长2100秒任务边界。','',
        '参数侧主验收将用真实舍入方向上的稳定内积，与已保存的21个q·JVP比较；原1e-10+1e-7|目标|数值门不变，算术误差余量单列，不扩大门限。次级原机器系数有理数期望另行保留。报告实际新图范数与21方向配对，不求解Gram系统、不构造方向或参数点；是否产生参数新信息仍未知。','',
        '本轮无模型构造、网络/参数回传、GPU计算、参数点、求解、更新或训练，原质量仍147/173。论文正文和既有科学门限未改。','',
        '下一步需要单独授权这一次最多35分钟的真实完整网络组合回传及同预算CPU复核/清理。目标为本机已绑定RTX 4070 SUPER；暂不用开启远端GPU服务器。本轮未写入GPU授权文件，当前资源是否满足启动门须执行前重新查询。','']
    with (b.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=b.save('execution_summary_20261018_v1.json',dict(status='PASS_E413_FULL_NETWORK22_EXECUTOR_AND_STABLE21_DIRECTION_CPU_PREPARATION_NO_GPU',protocol_binding=c.snapshot(b.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=c.snapshot(b.NS+'/CPU_review_plan_v1.json')['binding'],startup_binding=c.snapshot(b.NS+'/startup_acceptance_v1.json')['binding'],independent_review_binding=independent,preflight_binding=c.snapshot(b.NS+'/CPU_preflight_v1.json')['binding'],preflight_outcome_binding=c.snapshot(b.NS+'/CPU_preflight_outcome_v1.json')['binding'],native_stop_binding=c.snapshot(b.NS+'/native_smoke_result_v1.json')['binding'],readable_result_binding=c.snapshot(b.NS+'/result_summary_zh.md')['binding'],proposed_total_seconds=2100,maximum_parameter_VJPs=1,CPU_full_files=22,CPU_full_bytes=27463431424,CPU_preflight_seconds=pre['CPU_seconds'],new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,actual_LP_calls=0,original_quality='147/173',original_resources_closed=True,training_authorized=False,paper_files_edited=False,next_step='Separate authorization for one2100sec real fixed-seed network VJP with stable21 adjoints and cleanup on bound local GPU; no solve,direction,point,training,retry or follow-on.'))
    notice=f'> **2026-10-18 {title}**：真实完整参考图/双前向/回传及恢复AST保持，21原方向协议/符号/逐坐标归一化绑定；旧图真实前缀46.14MB与稳定22乘积依赖路径通过，5632精确乘积/21真实q·JVP重放通过。CPU{pre["CPU_seconds"]:.3f}秒、原Job/句柄与真实嵌套停止关闭通过。未来总35分钟含GPU720/硬停740、CPU1300且截止2040、清理60秒；一图1.248GB、22文件27.46GB完整SHA/命名/稳定21伴随复核，原数值及资源门不变，不求解/取方向或点。本轮无模型/GPU/回传/更新/训练/正文修改，质量147/173，参数新信息未知；下一须单独授权本机单次35分钟，不自动启动。见[执行器与独立预检](logs/e413_composite22_vjp_preparation_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E413 delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E413新22项完整网络组合VJP执行器、稳定21原方向复核器与真实前缀/5632精确乘积/21配对/原生停止预检；拟定35分钟含CPU及清理，未启动GPU。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-413 |' not in body,'Unique E413 ledger');position=body.index('| E-412 |');row=f'| E-413 | 新22项网络VJP与稳定21伴随执行准备 | 真参考图AST/21规则/真实前缀/5632精确乘积/原生停止 | CPU{pre["CPU_seconds"]:.3f}秒、资源闭；无GPU/新回传 | [执行器与独立预检](../{summary["path"]}) | 参数新信息未知；质量147/173 | 待单独授权单次35分钟含GPU/27.46GB稳定CPU/清理；无点或训练 |\n';path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    receipt=b.save('post_delivery_checks_v1.json',dict(status='PASS_E413_CPU_PREPARATION_DELIVERED_NO_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,no_GPU_authorization_or_execution=True,verification_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E413_CPU_PREPARATION_DELIVERED_NO_GPU',receipt=receipt,CPU_preflight_seconds=pre['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
