"""Independent real-input and source admission; CPU preparation only."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e428_reference_first_sources_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e428_reference_first_preparation_v1.py'

def main():
    c.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');ref=p.load('CPU_reference_plan_v1.json');plan=p.load('CPU_review_plan_v1.json');pre=p.load('CPU_preflight_v1.json');out=p.load('CPU_preflight_outcome_v1.json');native=p.load('native_smoke_result_v1.json');ready=p.load('startup_acceptance_v1.json');prep=p.load('CPU_preparation_plan_v1.json')
    c.require(pre['status']=='PASS_E428_REAL_HISTORICAL_PREFIX_AND_REFERENCE_REVIEW_PATHS' and out['status']=='PASS_E428_CPU_PREFLIGHT_RESOURCES_CLOSED' and not out['errors'] and ready['status']=='PASS_E428_REFERENCE_FIRST_STARTUP_GPU_NOT_STARTED','Actual historical preflight/native startup complete')
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    frac=lambda r:F(int(r['numerator']),int(r['denominator']))
    c.require(len(pre['exact_product_samples'])==6144 and all(frac(r['exact_product'])==frac(r['expanded_product']) and frac(r['difference'])==0 for r in pre['exact_product_samples']),'All6144 real product samples independently replay')
    c.require(pre['new_candidate_coordinates_materialized']==pre['full_parameter_map_reads']==pre['new_GPU_calls']==pre['new_model_calls']==pre['new_JVPs']==pre['new_VJPs']==0 and pre['prefix_stream_bytes']==48234496 and pre['old_parameter_files_partially_read']==22 and not pre['prohibited_new_candidate_opens'] and not prep['prohibited_build_parameter_opens'],'Only48.23MB historical prefixes; new g23 protected against opens')
    history=pre['historical_actual28_capture_replay'];c.require(history['primal_arrays_exact']==13 and history['internal_history_tangents_checked']==3 and history['adjoints_passed']==28 and len(history['rows'])==28 and len(pre['historical_actual3_composite_replay'])==3,'All31 genuine historical adjoints and original arrays exercised')
    for key in ('old_capture_binding','old_reference_binding','old_physical_report_binding','old_new23_pair_review_binding'):
        b=prep[key];c.require(c.snapshot(b['path'])['binding']==b,'Historical capture/evidence SHA')
    material={row['role']:row for row in protocol['materials']};capture=arrays(prep['old_capture_binding']['path']);v=capture['tangent_committed'][1];anchor=arrays(material['anchor_raw']['binding']['path'])
    for name,value in anchor.items():
        if name.startswith('fixed_candidate_'):
            got=capture[name.replace('fixed_candidate_','primal_',1)];c.require(got[0]==value[0] and got[2]==value[2] and got[1].tobytes()==value[1].tobytes(),'Independent all13 raw primal shapes/types/bytes')
    normals=arrays(material['normals']['binding']['path'])['normals'];spec=p.read(material['normal_spec']['binding']['path']);c.require(normals[0]==(20,1,60,192),'Actual full20 output normal shape')
    with localcontext() as ctx:
        ctx.prec=100;dots=[]
        for i in spec['permutation_archive_rows_to_current20']:
            dots.append(sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(normals[1][i*11520:(i+1)*11520],v)),Decimal(0)))
        for j,row in enumerate(history['rows']):
            value=Decimal.from_float(float(spec['native_chain_factors'][j]))*sum((Decimal.from_float(float(a))*b for a,b in zip(spec['recovery28_from_current20'][j],dots)),Decimal(0))
            want=row['expected_existing_VJP_adjoint'];tol=1e-10+1e-7*abs(want)
            c.require(float(value)==row['observed_JVP_adjoint'] and row['numerical_tolerance']==tol and row['passed'] and abs(float(value)-want)<=tol,'All28 historical native pairings independently Decimal100 replay')
    extra=[];oldref=p.read(prep['old_reference_binding']['path']);oldseedreview=p.read(prep['old_new23_pair_review_binding']['path'])
    expected=[oldref['old_composite_adjoint'],oldref['new_composite_adjoint'],oldseedreview['all22_real_JVP_pairs'][21]['actual_admitted_q_dot_saved_JVP']]
    for j,(role,row,want) in enumerate(zip(('old_output_seed','middle_output_seed','new_output_seed'),pre['historical_actual3_composite_replay'],expected)):
        source=material[role];c.require(c.snapshot(source['binding']['path'])['binding']==source['binding'],'Original composite seed SHA')
        seed=arrays(source['binding']['path']);q=seed['cotangent'][1];c.require(seed['original_anchor_committed'][1].tobytes()==capture['primal_committed'][1].tobytes(),'Original same-anchor seed')
        got=math.fsum(a*b for a,b in zip(q,v))
        with localcontext() as ctx:
            ctx.prec=100;dec=sum((Decimal.from_float(a)*Decimal.from_float(b) for a,b in zip(q,v)),Decimal(0))
        tol=1e-10+1e-7*abs(want);c.require(got==row['observed'] and str(dec)==row['Decimal100_observed'] and row['expected']==want and row['numeric_limit']==tol and row['passed'] and max(abs(got-want),abs(float(dec)-want))<=tol,'All3 real composite pairings independently replay')
        extra.append(dict(seed=role,observed=got,expected=want,Decimal100=str(dec)))
    histcert=pre['historical23_certificate_and_raw_eye_review'];c.require(len(histcert['terms'])==23 and frac(histcert['exact_certificate_new_entry'])==0 and histcert['terms'][-1]['key']=='raw_face/5/9' and histcert['terms'][-1]['side_sign']==-1,'Actual23-term/raw-eye helper exercised on historical report')
    c.require(pre['actual2100_constructor_checked'] and pre['actual2100_descriptor']['wall_seconds']==native['descriptor']['wall_seconds']==2100 and native['descriptor']['schema']==protocol['clock_schema']=='development_sampling_owned_qpc_clock_e414_2100_v1','Real2100 clock constructor and shared native process domain')
    worker=(ROOT/p.PROBE).read_text('utf8');coord=(ROOT/p.COORD).read_text('utf8');reference=(ROOT/p.REFERENCE).read_text('utf8');stream=(ROOT/p.STREAM).read_text('utf8');review=(ROOT/p.REVIEW).read_text('utf8');starter=(ROOT/p.START).read_text('utf8')
    c.require(coord.index("phase('reference_CPU'")<coord.index("phase('GPU'")<coord.index("phase('response_CPU'"),'Actual reference before JVP before physical review')
    c.require('np.load' not in reference and "raw_JVP_not_observed=True" in reference and "not (p.OUT/'direction_capture_v1.json').exists()" in reference,'No new output observation in reference stage')
    c.require("signed_receipt['rounded_direction_named_digest']==reference['rounded_direction_named_digest']" in worker and "gpu_deadline=phase['supervisor_deadline_tick']" in worker,'Same actual rounded named direction and exact phase clock')
    oldworker=(ROOT/'assets/probe_e417_direction_v1.py').read_text('utf8')
    for first,last in [('    def source_probe():','    torch.cuda.synchronize();start=clock.sample()'),('    torch.cuda.synchronize();start=clock.sample()',"    receipt=dict(status=")]:
        c.require(p.rename(oldworker[oldworker.index(first):oldworker.index(last,oldworker.index(first))])==worker[worker.index(first):worker.index(last,worker.index(first))],'Actual forward/capture/restoration blocks unchanged')
    c.require((ROOT/p.ADAPTER).read_bytes()==(ROOT/'assets/directional_response_forward_ad_e417_v1.py').read_bytes(),'Actual full forward AD adapter byte-identical')
    oldstream=(ROOT/'assets/reference_first_direction_e417_v1.py').read_text('utf8')
    for name in ('rounded_direction','Materializer','native_reference'):c.require(ast.dump(p.fn(oldstream,name),include_attributes=False)==ast.dump(p.fn(stream,name),include_attributes=False),'Original real rounded materialization/native recovery AST')
    c.require('right = values[j + 1] if j < 22 else values[0] if j == 22 else d' in stream and 'range(24)' in stream and 'len(rows) == 23' in stream,'All24 stable products/23 streams including2 old composites and newself/norm')
    rt=ast.parse(reference);keywords={n.arg for n in ast.walk(rt) if isinstance(n,ast.keyword)};c.require({'old_composite_adjoint','middle_composite_adjoint','new_composite_adjoint','full23_file_bindings','all23_full_SHA_and_named_verified'}<=keywords,'Reference keyword dimensions correctly adapted')
    c.require("middle_composite_adjoint=result['products'][21]" in reference and "new_composite_adjoint=result['products'][22]" in reference and "direction_squared_norm=result['products'][23]" in reference,'Correct full reference product indices')
    c.require("('middle_output_seed','middle_composite_adjoint')" in review and 'composite3_rows=extras' in review and 'all31_adjoint_checks_passed=True' in review and 'certificate_column23_e427_v1' in review and 'original_eye_lower_response_v1.json' in review,'All31 adjoints plus exact23 certificate and explicit eye lower response')
    c.require(starter.index('inventory=prelaunch_resources()')<starter.index("p.save('root_attempt_v1.json'") and 'WAIT_RESOURCES_ATTEMPT_UNCONSUMED' in starter,'Resource check before consuming launch or full reference')
    c.require("now['tick']+500*d['frequency_hz']" in coord and "now['tick']+480*d['frequency_hz']" in coord and "clock.sample()['tick']+240*d['frequency_hz']" in coord and 'timeout=2110' in starter,'Exact GPU/CPU hard ticks and root closure fallback')
    for path in (p.PROBE,p.ADAPTER,p.REFERENCE,p.REVIEW,p.STREAM,p.COORD,p.START):
        tree=ast.parse((ROOT/path).read_bytes());c.require(not [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func).split('.')[-1] in ('Adam','SGD','step','backward','solve','lstsq','svd','eigh')],'No reverse/update/Gram/correction solve in new runtime')
    c.require(protocol['direction_index']==22 and protocol['expected_adjoint_count']==31 and protocol['direction_sign']==-1 and protocol['expected_raw_arrays']==22 and protocol['expected_primal_arrays']==13 and protocol['expected_tangent_arrays']==9 and protocol['field_cap']==800,'One direction22, exact original13+9 arrays/800 calls')
    c.require(protocol['owner_seconds']==2100 and protocol['reference_CPU_seconds']==1300 and protocol['worker_seconds']==480 and protocol['watchdog_seconds']==500 and protocol['CPU_seconds']==240 and protocol['cleanup_reserve_seconds']==60 and 1300+500+240+60==2100,'Inclusive all-phase2100 design')
    c.require(protocol['adjoint_abs_tolerance']==1e-10 and protocol['adjoint_rel_tolerance']==1e-7 and protocol['scientific_tolerance']==0 and protocol['cuda_allocated_bytes']==6<<30 and protocol['host_rss_bytes']==8<<30 and ref['CPU_RSS_bytes']==plan['CPU_RSS_bytes']==2<<30,'Original numerical/scientific/resource limits')
    c.require(ref['full_bytes']==28711769216 and len(ref['parameter_maps'])==23 and ref['stable_products']==24 and plan['expected_adjoints']==31,'Exact complete reference/review plan dimensions')
    for row in ref['parameter_maps']:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'All23 map identities unchanged, no full read')
    exits=[]
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    for o in (out,native):
        clean=o['owned_cleanup'];h=clean['popen_close'];proc=h['original_process'];c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'] and not o['errors'],'Native CPU Jobs/handles physically closed');exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    c.require(not any((p.OUT/name).exists() for name in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','stable_parameter_reference_v1.json','request_v1.json','worker_result_v1.json','signed_direction_materialization_v1.json')) and not list(p.OUT.glob('*.bin')),'No full reference/candidate/GPU attempt produced by preparation')
    independent=p.save('independent_reference_first_preparation_review_v1.json',dict(status='PASS_E428_REFERENCE_FIRST_DIRECTION23_EXECUTOR_CPU_ADMITTED',all6144_exact_samples_replayed=True,all31_historical_adjoints_independently_replayed=True,three_composite_replays=extra,historical23_certificate_and_eye_path=True,actual2100_clock_and_native_cleanup=True,original_CPU_process_exits=exits,actual_adapter_and_restore_blocks_unchanged=True,no_new_candidate_coordinate_or_full_read=True,reference_before_new_output_enforced=True,original_numeric_and_scientific_limits=True,future31_reference_and_JVP_unknown=True,verification_seconds=time.monotonic()-began))
    title='E428第23方向参考先行JVP执行器与31项真实旧数据预检完成'
    lines=['# E428 第23方向JVP执行准备完成','', '三阶段执行器已实现：先CPU完整读取23张参数图，固定新方向的稳定参数参考，再运行一次完整生成历史网络JVP，最后独立复核31项伴随、173指标与全部原子保护、新23项证书及原眼部下限响应。本轮只完成CPU准备，没有运行这些新采集阶段。','', '参考阶段使用实际逐坐标舍入d=(-g23)/固定正范数，共24稳定乘积：20个原始图、两个旧组合、新组合自配对和方向范数；23文件28,711,769,216字节、552张量和156,042,224坐标全部SHA/命名摘要完成后才冻结参考。CPU和GPU按同一方向名称、形状、字节形成摘要，不导出额外方向文件。禁止缩放旧归一化配对来伪造新的raw20/native28参考。','',f'真实旧数据预检：以旧g22首段为明确算术探针，读取22张历史图48,234,496字节；6144个坐标乘积有理数独立复核通过。原生28项和3个真实组合输出配对分别Decimal100独立重放通过；13原值数组及3内部生成历史保持，23项证书与原眼部坐标路径也用旧真实报告检查。新g23在源码构建和预检阶段均受文件访问限制，未打开或构造它的方向坐标。CPU预检{pre["CPU_seconds"]:.3f}秒，父监督{out["parent_seconds"]:.3f}秒，峰值RSS{pre["CPU_peak_RSS_bytes"]}字节。','', '真实2100秒计时构造、跨进程同域、嵌套Job硬停止和物理句柄清理均通过。正式启动前先查询10GiB空闲显存/16GiB主存与磁盘，不足时不消耗启动机会；GPU运行前还会再次检查。CPU2GiB、GPU树8GiB/CUDA6GiB与原数值/科学门限保持。','', '未来单次2100秒含CPU参考最多1300秒、GPU监督480秒/独立500秒且共享截止1800秒、响应CPU240秒且截止2040秒、最后60秒清理。沿用用户不再询问分钟数的授权。仅一次JVP/每网络800场；无参数VJP、新参数点、求解、更新、训练、自动重试或后续批次。','', '实际新参考与第23列响应仍未知。下一步资源达标后执行这一例，检查它是否打破当前23项固定冲突证书并保留完整保护响应；旧证书失效仍不等于可行或质量改善。当前响应173×22、参数图23张，质量147/173未重测，论文正文未改。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E428_REFERENCE_FIRST_DIRECTION23_EXECUTOR_CPU_ADMITTED_NO_GPU',protocol_binding=c.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=c.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],reference_plan_binding=c.snapshot(p.NS+'/CPU_reference_plan_v1.json')['binding'],startup_binding=c.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],independent_review_binding=independent,preflight_binding=c.snapshot(p.NS+'/CPU_preflight_v1.json')['binding'],preflight_outcome_binding=c.snapshot(p.NS+'/CPU_preflight_outcome_v1.json')['binding'],native_stop_binding=c.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_preflight_seconds=pre['CPU_seconds'],actual6144_product_checks=True,actual_historical31_adjoint_replay=True,actual2100_clock_checked=True,proposed_total_seconds=2100,repeated_duration_confirmation_required=False,maximum_new_JVPs=1,maximum_new_parameter_VJPs=0,future_full_reference_bytes=28711769216,future_stable_products=24,future_adjoints=31,actual_future_reference_and_JVP_unknown=True,full_parameter_map_reads=0,new_candidate_coordinates_materialized=0,new_GPU_calls=0,new_model_calls=0,new_JVPs=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_resources_closed=True,original_quality='147/173',current_response_matrix_shape=[173,22],training_authorized=False,paper_files_edited=False,next_step='On resource readiness use standing human duration acceptance to execute one fixed2100sec reference-first actual JVP31/full protection/exact23 certificate review and cleanup. No point,solve,VJP,update,training,retry or follow-on.'))
    notice=f'> **2026-10-18 {title}**：三阶段CPU参考→单真实JVP→响应CPU已固定，23图28.71GB/24稳定乘积先于输出，CPU/GPU同舍入方向摘要；原生28+3组合共31伴随、完整保护及23项证书/原眼下限复核。历史48.23MB首段/6144精确乘积、31真旧配对独立重放、原13数组/3历史/2100时钟与原生停止资源关闭通过，CPU{pre["CPU_seconds"]:.3f}秒；新g23禁止打开、未构造新方向。本轮无完整图读取/AD/GPU/点/求解/训练/正文修改，质量147/173，矩阵173×22。下一资源达标后固定单次35分钟含全部参考/采集/复核/清理，不再问分钟数，启动先查资源不消耗机会。见[执行器与独立预检]({summary["path"]})。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E428 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E428第23方向参考先行执行器、历史6144精确乘积/31配对/原眼证书路径、2100时钟和停止清理预检；新g23禁止打开，未GPU。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-428 |' not in body,'Unique E428 ledger');pos=body.index('| E-427 |');row=f'| E-428 | 第23方向参考先行JVP执行器准备 | 23图/24稳定参考、31伴随、6144真样本、原眼证书/停止 | CPU{pre["CPU_seconds"]:.3f}秒、资源闭；未打开新g23或GPU | [执行器与独立预检](../{summary["path"]}) | 新参考/第23列未知；质量147/173 | 资源达标后单35分钟含全量参考/JVP/复核/清理，不再问分钟数 |\n';path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        res=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(res.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E428_REFERENCE_FIRST_PREPARATION_DELIVERED_NO_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_manuscripts_unchanged=True,no_new_candidate_or_GPU_attempt=True,verification_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E428_CPU_PREPARATION_DELIVERED',receipt=receipt,CPU_seconds=pre['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
