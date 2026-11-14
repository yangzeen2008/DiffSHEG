"""Independent saved-input/source review and operational delivery; no GPU/model."""
from pathlib import Path
from fractions import Fraction as F
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import build_e425_composite23_vjp_preparation_v1 as b
from assets.finalize_e400_composite_output_v1 import arrays
c=b.c;SOURCE='assets/finalize_e425_composite23_preparation_v1.py'

def main():
    c.framework_free();began=time.monotonic();p=b.load('protocol_v1.json');plan=b.load('CPU_review_plan_v1.json');pre=b.load('CPU_preflight_v1.json');out=b.load('CPU_preflight_outcome_v1.json');ready=b.load('startup_acceptance_v1.json');native=b.load('native_smoke_result_v1.json');prepared=b.load('prepared_review_v1.json')
    c.require(out['status']=='PASS_E425_REAL_PREFIX_PREFLIGHT_RESOURCES_CLOSED' and not out['errors'] and ready['status']=='PASS_ONE_COMPOSITE23_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED','Real prefix preflight/startup completed')
    c.require(pre['exact_real_sample_count']==5888 and pre['all_exact_samples'] and pre['full_parameter_map_reads']==0 and pre['unique_old_parameter_files_read']==22 and pre['actual_stream_bytes']==48234496,'Only genuine historical prefixes; not new/full maps')
    unpack=lambda r:F(int(r['numerator']),int(r['denominator']))
    c.require(all(unpack(r['exact_product'])==unpack(r['expanded_product']) and unpack(r['difference'])==0 for r in pre['exact_sample_checks']),'All5888 exact coordinate products independently replay')
    for row in p['sources']+p['protected']:c.verify(row)
    c.require(plan['protocol_binding']==c.snapshot(b.NS+'/protocol_v1.json')['binding'] and plan['source_binding']==c.snapshot(b.REVIEW)['binding'],'Future reviewer/protocol binding')
    accepted=b.load('accepted_scope_v1.json');scope=accepted['scope'];c.require(c.snapshot(accepted['binding']['path'])['binding']==accepted['binding'],'Accepted CPU scope exact')
    sr=b.read(scope['independent_output_review_binding']['path']);q=arrays(scope['output_cotangent_binding']['path'])['cotangent'][1];pairs=[]
    c.require(len(sr['all506_primitive_pairs'])==506 and len(sr['all23_values'])==23 and prepared['actual_primitive_pair_count']==506,'Actual complete506 records used, not old462 summary')
    c.require(len(plan['direction_rules'])==len(plan['existing22_files'])==len(p['actual_output_seed_adjoint_targets'])==len(scope['all22_capture_bindings'])==22,'All22 exact dimensions')
    for j,(rule,row,target,cap) in enumerate(zip(plan['direction_rules'],plan['existing22_files'],p['actual_output_seed_adjoint_targets'],scope['all22_capture_bindings'])):
        c.require(rule['direction_index']==j and rule['raw_map_binding']==row['binding'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original map order and identity')
        dp=b.read(rule['original_protocol_binding']['path']);c.require(c.snapshot(rule['original_protocol_binding']['path'])['binding']==rule['original_protocol_binding'],'Actual direction protocol SHA')
        c.require(dp['direction_index']==j and dp['direction_raw_norm']==rule['positive_raw_normalizer'] and rule['direction_sign']==(1 if j<20 else -1),'Original signs/normalizers unchanged')
        c.require(c.snapshot(cap['path'])['binding']==cap,'Historical actual JVP SHA')
        v=arrays(cap['path'])['tangent_committed'][1];dot=math.fsum(x*y for x,y in zip(q,v))
        c.require(dot==target['actual_admitted_q_dot_saved_JVP']==pre['actual22_primary_targets'][j]['value'] and target['direction_index']==j,'All22 saved true output pairings independently replayed')
        pairs.append(dict(direction_index=j,actual_primary_target=dot,normalizer=rule['positive_raw_normalizer'],sign=rule['direction_sign']))
    old=(ROOT/'assets/probe_e414_composite22_vjp_v1.py').read_text('utf8');new=(ROOT/b.PROBE).read_text('utf8')
    for name in ('run_phase','export_gradient'):
        c.require(ast.dump(ast.parse(b.rename(ast.unparse(b.function(old,name)))),include_attributes=False)==ast.dump(ast.parse(ast.unparse(b.function(new,name))),include_attributes=False),'Original real network/export/restoration AST preserved')
    oldp=b.read(b.OLD+'protocol_v1.json')
    for key in ('case','reference_sources','temporary_anchor_hash','B1_hash','derived_encoder_hash','fixed_output_sha256','expected_actual_field_calls','expected_internal_prefix_grad_flags','expected_raw_arrays','clock_source_binding','clock_contract_binding','clock_schema'):
        c.require(p[key]==oldp[key],'Original graph, inputs and validated clock contract: '+key)
    reviewer=(ROOT/b.REVIEW).read_text('utf8');stream=(ROOT/b.STREAM).read_text('utf8');coord=(ROOT/b.COORD).read_text('utf8');start=(ROOT/b.START).read_text('utf8')
    c.require("stream23(np,[new]+plan['existing22_files']" in reviewer and 'create_expanded_dot' in stream and 'v = g if j == 22 else materialize(np, values[j + 1], rules[j])' in stream,'True23 stable products on actual rounded directions')
    tree=ast.parse(stream);mat=b.function(stream,'materialize');expr=next(n for n in ast.walk(mat) if isinstance(n,ast.IfExp))
    c.require(ast.unparse(expr.test)=="rule['direction_index'] < 20" and ast.unparse(expr.body)=="value / rule['positive_raw_normalizer']" and ast.unparse(expr.orelse)=="-value / rule['positive_raw_normalizer']",'Both20/21 negative divisions, original0..19 positive')
    c.require('np.linalg' not in reviewer+stream and 'np.dot' not in stream and 'einsum' not in stream,'No Gram solve/raw BLAS substitution')
    c.require('abs(got-want)<=tol' in reviewer and "tol=plan['adjoint_abs_tolerance']+plan['adjoint_rel_tolerance']*abs(want)" in reviewer,'Arithmetic allowances never enlarge original gate')
    rt=ast.parse(reviewer);keywords={n.arg for n in ast.walk(rt) if isinstance(n,ast.keyword)}
    c.require({'all23_full_input_SHAs_verified','actual22_unit_direction_pairings','outside_existing22_norm_not_computed'}<=keywords,'Actual runtime keyword dimensions updated')
    for path in (b.PROBE,b.REVIEW,b.COORD,b.START,b.STREAM):
        tree=ast.parse((ROOT/path).read_bytes());c.require(not [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func).split('.')[-1] in ('Adam','SGD','step','backward','solve','lstsq')],'No training/update/solve in new runtime')
    c.require(new.count('pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)')==1 and 'P=(committed*q_bank).sum()' in new and 'torch.autograd.grad' not in new,'One unchanged full parameter pullback')
    c.require(p['owner_seconds']==p['whole_case_seconds']==2100 and p['worker_seconds']==720 and p['watchdog_seconds']==740 and plan['CPU_seconds']==p['CPU_seconds']==1300 and plan['CPU_latest_owner_second']==2040 and p['cleanup_reserve_seconds']==60,'Inclusive35min fixed by operator')
    c.require('make_clock(2100)' in coord and 'budget(740)' in coord and 'cpu_begin+1300,2040' in coord and 'elapsed()>=2100' in coord and 'timeout=2110' in start,'Executable shared clock and GPU/CPU/cleanup limits')
    c.require(p['field_cap']==2400 and p['parameter_VJPs']==1 and plan['expected_full_files']==23 and plan['expected_full_stream_bytes']==28711769216 and plan['expected_parameter_coordinates']==156042224,'One new full map and23-file review')
    c.require(p['adjoint_abs_tolerance']==plan['adjoint_abs_tolerance']==1e-10 and p['adjoint_rel_tolerance']==plan['adjoint_rel_tolerance']==1e-7 and p['scientific_tolerance']==0 and p['required_free_GPU_MiB']==10240 and p['host_rss_bytes']==8<<30 and plan['CPU_RSS_bytes']==2<<30,'Original scientific/numerical/resource thresholds')
    exits=[]
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    for result in (out,native):
        clean=result['owned_cleanup'];h=clean['popen_close'];proc=h['original_process']
        c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Native Jobs/original handles physically closed')
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    c.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and native['descriptor']['wall_seconds']==2100,'Real2100 constructor and nested stop completed')
    c.require(not any((b.OUT/name).exists() for name in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json')) and not list(b.OUT.glob('*_gradients.bin')),'No GPU/model/parameter attempt in CPU preparation')
    ib=b.save('independent_preparation_review_v1.json',dict(status='PASS_E425_FIXED23_SEED_STABLE22_DIRECTION_EXECUTOR_INDEPENDENT_REVIEW',all22_actual_primary_pairings=pairs,all5888_exact_samples_replayed=True,actual_original_primitive_pairs=506,original_graph_and_export_restoration_AST_preserved=True,all22_parameter_identities_only_no_full_SHA_claim=True,actual_native_process_exits=exits,shared2100_includes_GPU_stable_CPU_and_cleanup=True,original_numeric_thresholds_preserved=True,no_new_GPU_or_model=True,parameter_gradient_and_novelty_unknown=True,verification_seconds=time.monotonic()-began))
    lines=['# E425 真实23项组合参数回传准备完成','',
        '已接入E424含原眼部下限的23项输出组合，准备一次完整网络参数VJP、22方向稳定伴随复核、23文件全量核验及资源清理。原始网络双前向、完整条件/生成历史、552张量导出和状态/RNG/对象恢复函数AST保持。这里只完成CPU准备，尚未得到新的参数梯度。','',
        f'使用22张历史真实参数图的首段验证23条稳定乘积路径，读取48,234,496字节，5888个坐标乘积精确有理复算通过；22份真实q·JVP独立重放通过，未将微小值置零。前20方向为raw/norm，后两方向为(-raw)/norm。实际506项原子配对记录与计数补充绑定，未沿用旧462摘要。CPU预检{pre["CPU_seconds"]:.3f}秒，峰值RSS{pre["CPU_peak_RSS_bytes"]}字节；原生嵌套Job硬停止、进程退出和物理句柄关闭通过。前缀检查不是完整图SHA核验，也不是模拟新梯度。','',
        '后续执行预算由操作方固定为2100秒（35分钟），不再询问分钟数：GPU监督720秒、独立硬停740秒；稳定CPU复核最多1300秒且不晚于总起点2040秒；清理60秒。历史GPU677.406秒、22文件稳定CPU973.594秒仅为估算依据，不保证本次耗时。未来最多一次VJP、2400次场求值/网络，一张1,248,337,792字节新图，CPU完整读取23图28,711,769,216字节。','',
        '原10GiB空闲显存/16GiB空闲主存/16GiB磁盘门不变，GPU树RSS8GiB/CPU单进程2GiB。22个真实参数配对使用原1e-10+1e-7|目标|门，稳定算术余量单列，不放宽门限。STOP/QPC截止/嵌套kill-on-close Job/全SHA与命名坐标核验保留，不自动重试或追加批次。','',
        '与主线的关系：新眼部原下限信息已进入输出组合，下一次真实回传检查其是否保留为非零参数梯度。输出空间新增信息不自动等于参数独立、可行修正或质量改善。当前仍22参数图/22响应方向，质量147/173未重测；无新参数点、求解、更新或训练。论文正文未改。','',
        '下一步在资源达标后执行这一个已固定的真实组合VJP及同预算CPU复核/清理，沿用用户不再按分钟重复确认的授权；本轮未启动GPU，也未开启远端服务器。','']
    with (b.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=b.save('execution_summary_20261018_v1.json',dict(status='PASS_E425_FULL_NETWORK23_EXECUTOR_AND_STABLE22_DIRECTION_CPU_PREPARATION_NO_GPU',protocol_binding=c.snapshot(b.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=c.snapshot(b.NS+'/CPU_review_plan_v1.json')['binding'],startup_binding=c.snapshot(b.NS+'/startup_acceptance_v1.json')['binding'],independent_review_binding=ib,preflight_binding=c.snapshot(b.NS+'/CPU_preflight_v1.json')['binding'],preflight_outcome_binding=c.snapshot(b.NS+'/CPU_preflight_outcome_v1.json')['binding'],native_stop_binding=c.snapshot(b.NS+'/native_smoke_result_v1.json')['binding'],readable_result_binding=c.snapshot(b.NS+'/result_summary_zh.md')['binding'],proposed_total_seconds=2100,repeated_duration_confirmation_required=False,maximum_parameter_VJPs=1,CPU_full_files=23,CPU_full_bytes=28711769216,CPU_preflight_seconds=pre['CPU_seconds'],new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,actual_LP_calls=0,current_direct_parameter_maps=22,current_native_response_columns=22,original_quality='147/173',original_resources_closed=True,training_authorized=False,paper_files_edited=False,next_step='On resource readiness run the single frozen2100sec fixed23-seed network VJP with22 stable actual adjoints and cleanup; use standing duration acceptance,no repeated minute confirmation,no solve/direction/point/training/retry/follow-on.'))
    title='E425新23项完整网络回传执行器与22稳定方向CPU预检完成'
    notice=f'> **2026-10-18 {title}**：原真参考图/双前向/参数回传及导出恢复AST保持，22实际方向符号/逐坐标归一化绑定；历史真实首段48.23MB、23稳定乘积/5888精确样本/22真实q·JVP独立重放通过，原506记录及计数补充绑定。CPU{pre["CPU_seconds"]:.3f}秒、原生2100秒构造/嵌套停止/资源关闭通过。未来单次35分钟含GPU720/硬停740、CPU1300截止2040与清理60；23文件28.71GB全量SHA/命名/22伴随，原门不变。本轮无GPU/新参数VJP/点/求解/训练/正文修改，质量147/173；下一资源达标后执行固定单例，不再重复询问分钟数。见[执行器与独立预检]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E425 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E425真实23项组合VJP执行器、22稳定方向复核器、真实前缀/5888精确样本/22配对与原生停止预检；CPU准备完成，尚未GPU。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-425 |' not in body,'Unique E425 ledger');pos=body.index('| E-424 |')
    row=f'| E-425 | 新23项网络VJP与22稳定方向准备 | 原网络/导出恢复AST、22实际规则/5888精确样本/真实前缀/原生停止 | CPU{pre["CPU_seconds"]:.3f}秒，48.23MB/22真配对通过、资源闭；无GPU | [执行器与独立预检](../{summary["path"]}) | 参数新信息未测；质量147/173 | 资源达标后单固定35分钟，含23图28.71GB稳定CPU及清理，不再问分钟数 |\n'
    path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in p['sources']+p['protected']:c.verify(row)
    receipt=b.save('post_delivery_checks_v1.json',dict(status='PASS_E425_CPU_PREPARATION_DELIVERED_NO_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,no_GPU_authorization_or_execution=True,verification_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E425_CPU_PREPARATION_DELIVERED_NO_GPU',receipt=receipt,CPU_preflight_seconds=pre['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
