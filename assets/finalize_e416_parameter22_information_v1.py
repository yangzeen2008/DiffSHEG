"""Independent exact arithmetic and information-design admission; no large reads."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal,localcontext
import ast,json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e416_parameter22_information_v1 as p
c=p.c;SOURCE='assets/finalize_e416_parameter22_information_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E416_PARAMETER22_INFORMATION_AND_ACTUAL21_CERTIFICATE_REPLAY' and out['status']=='PASS_E416_CPU_INFORMATION_AND_RESOURCES_CLOSED' and not out['errors'],'Completed bounded CPU audit and physical cleanup')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    get=lambda k:p.read(plan['inputs'][k]['binding']['path']);scope=get('scope');actual=get('review');packet=get('packet');certificate=get('certificate');model=get('model')
    for key in ('actual_information_binding','certificate_replay_binding','candidate_math_binding','acquisition_design_binding'):b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual CPU artifact SHA')
    info=p.read(review['actual_information_binding']['path']);replay=p.read(review['certificate_replay_binding']['path']);candidate=p.read(review['candidate_math_binding']['path']);design=p.read(review['acquisition_design_binding']['path'])
    n=math.sqrt(actual['descriptive_parameter_information']['squared_norm']);c.require(n==info['positive_raw_normalizer']==candidate['positive_raw_normalizer']==design['positive_raw_normalizer'] and n>0 and candidate['ideal_self_adjoint_prediction']==-n,'Same actual nonzero gradient norm, mathematical negative sign only')
    with localcontext() as ctx:
        ctx.prec=100;dn=Decimal.from_float(info['parameter_squared_norm']).sqrt()
        for j,(row,pair) in enumerate(zip(info['pairings'],actual['adjoint_checks'])):
            ratio=pair['observed_stable_parameter_adjoint']/n
            c.require(row['direction_index']==j and row['actual_stable_pairing']==pair['observed_stable_parameter_adjoint'] and row['normalized_direction_scale']==ratio and Decimal(row['Decimal100_normalized_pairing'])==Decimal.from_float(pair['observed_stable_parameter_adjoint'])/dn,'Independent all21 normalized correlations')
    c.require(info['outside_existing21_squared_norm'] is None and info['parameter_basis_rank_not_computed'] and review['parameter_outside_existing21_norm_unknown'],'Do not promote tiny pairings into solved span/rank claims')
    weighted_rhs=F(0)
    for side,y in zip(certificate['original_side_indices'],certificate['multipliers']):weighted_rhs+=p.unpack(y)*F(model['conjunctive_rhs_exact'][side])
    c.require(weighted_rhs==p.unpack(certificate['weighted_original_RHS_exact'])<0,'Original exact weighted negative RHS independently reassembled')
    total_pairs=0
    for j,column in enumerate(replay['all21_reports']):
        total=F(0);machine=F(0)
        c.require(column['direction_index']==j and len(column['terms'])==22,'Complete original21-by22 dimensions')
        for row,term,y in zip(column['terms'],packet['primitive_terms'],certificate['multipliers']):
            side=term['original_side_index'];sign=1 if side%2==0 else -1;slope=F(term['original21_primitive_response'][j])
            c.require(row['actual_primitive_slope']==float(slope) and row['original_side_index']==side and row['side_sign']==sign==term['sign'],'Actual stored physical slope/sign matches independent packet')
            total+=sign*p.unpack(y)*slope;machine+=F(term['actual_signed_Float64_scalar_coefficient'])*slope;total_pairs+=1
        c.require(total==0 and p.unpack(column['exact_certificate_new_entry'])==0 and p.unpack(column['actual_machine_coefficient_new_entry'])==machine==p.unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),'All21 exact certificate cancellations and machine-weight residuals independently recomputed')
    c.require(total_pairs==462 and replay['certificate_still_valid_on_existing21_affine_screen'] and replay['new_direction_certificate_entry'] is None,'Current21-column conflict retained, new column remains unknown')
    c.require(design['proposed_direction_index']==21 and design['proposed_direction_sign']==-1 and design['new_network_JVPs_if_later_separately_authorized']==1 and design['new_parameter_VJPs_if_later_separately_authorized']==0 and not design['GPU_authorized'],'Only mathematical one-JVP plan; no GPU budget issued')
    c.require(design['must_not_reuse_E415_normalized_pairings_as_raw_expectations'] and design['new_native28_parameter_expectations_currently_unknown'] and design['old_composite_parameter_expectation_currently_unknown'] and design['new_self_actual_parameter_expectation_currently_unknown'],'No fabricated near-zero reference or post-dot normalization')
    c.require(design['future_full_parameter_files']==22 and design['future_full_input_bytes']==27463431424 and design['proposed_reference_CPU_seconds']==1300 and design['proposed_independent_GPU_latest_owner_second']==1800 and design['proposed_response_CPU_seconds']==240 and design['proposed_cleanup_seconds']==60 and 1300+500+240+60==design['proposed_total_seconds']==2100,'Inclusive CPU-reference/GPU/physical-review/cleanup design')
    c.require(design['numerical_limits']['adjoint_abs']==1e-10 and design['numerical_limits']['adjoint_rel']==1e-7 and design['numerical_limits']['scientific_tolerance']==0,'Original numerical/scientific limits retained')
    c.require(review['prohibited_open_attempts']==[] and all(review[key]==0 for key in ('full_parameter_map_reads','new_GPU_calls','new_network_calls','new_AD_calls','new_parameter_directions','new_parameter_points','new_solves','new_updates')),'No new parameter acquisition, full reads, solver or vector construction')
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());c.require(not [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func).split('.')[-1] in ('solve','lstsq','eig','eigh','svd','autograd','backward','step')],'No hidden linear/eigen/gradient solve path')
    c.require(c.identity(c.plain(ROOT/scope['admitted_parameter_map_binding']['path']))==scope['admitted_parameter_map_identity'] and not list(p.OUT.glob('*.bin')),'Original map identity; no exported parameter vector')
    clean=out['owned_cleanup'];h=clean['popen_close'];proc=h['original_process'];c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job and physical process handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    independent=p.save('independent_information_and_exact21_replay_v1.json',dict(status='PASS_E416_INDEPENDENT_PARAMETER22_INFORMATION_462_CERTIFICATE_PAIRS_AND_SCOPE',original_CPU_process_exit=exited,all21_normalized_correlations_recomputed=True,all462_real_slope_sign_and_exact_weight_checks=True,original_negative_rhs=p.pack(weighted_rhs),new_gradient_norm=n,maximum_abs_normalized_direction_scale=info['max_abs_normalized_direction_scale'],original21_conflict_retained=True,new_parameter_span_component_and_new_JVP_unknown=True,no_expectation_vector_created=True,no_parameter_file_open_no_Gram_solve=True,verification_seconds=time.monotonic()-began))
    future=p.save('next_CPU_one_direction_executor_scope_v1.json',dict(status='PREPARED_CPU_ONLY_NEW_GRADIENT_ONE_JVP_EXECUTOR_ADAPTATION',acquisition_design_binding=review['acquisition_design_binding'],candidate_math_binding=review['candidate_math_binding'],independent_review_binding=independent,certificate_helper_binding=c.snapshot(p.HELPER)['binding'],gradient_binding=scope['admitted_parameter_map_binding'],gradient_identity=scope['admitted_parameter_map_identity'],original21_map_rows=scope['original21_map_rows'],
        scope='CPU-only implement/preflight the fixed mathematical negative-new-gradient one-JVP executor and its stable parameter-reference-before-output stage. No full map reads or parameter direction materialization during preparation; no model/GPU/JVP/VJP,Gram/correction solve,point,update,training or holdout. Preserve original E346/full-reference/seed,all173/42/1440/upper/OR protections and numerical gates. Test real helper dependencies on bounded original input coordinates and the actual2100sec clock path; do not replace real modules with callbacks.',
        required_changes=['Reference-first: compute frozen full stable raw20/old-composite/new-self parameter adjoints before new capture; no scaling archived normalized products into native28 targets.','Bind a shared full named digest of actual rounded (-newg)/positive_norm in CPU reference and future GPU materialization. No independent direction file required.','Use one actual800-field complete-reference forward AD; preserve all13 primal/9 tangent arrays and3 live generated histories,full state/RNG/options/object restoration and durable capture before late probes.','Review30 adjoints(native28 plus old/new composites),full173/atomic reports,and new exact22-weight certificate projection and actual-machine/rounding difference. A broken old certificate is not feasibility.','Freeze35min all-phase budget and actual2100 clock domain across reference/CPU/GPU/cleanup; preserve no-retry and native resource closure.'],
        maximum_CPU_preparation_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,maximum_full_parameter_map_reads=0,new_parameter_directions=0,new_parameter_points=0,new_network_calls=0,new_GPU_calls=0,new_AD_calls=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,GPU_budget_authorized=False))
    title='E416真实新梯度信息审查与22项证书21列重放完成'
    lines=['# E416 新参数梯度的信息审查','',
        f'新组合梯度实际范数为{n:.15g}，与原21个已采集方向的最大归一化内积标度仅{info["max_abs_normalized_direction_scale"]:.12g}（最大实际内积{info["max_abs_pairing"]:.12g}）。全部实际微小残差均保留，Decimal100独立复算通过。它支持继续检查一个新响应方向，但未计算原21方向之外的分量范数或参数基秩；没有把机器舍入方向当作精确单位向量，也没有把接近零当作严格正交。','',
        f'重放原21份完整物理响应报告及462个原子斜率：22项精确非负乘子对全部21旧列仍严格抵消，加权原右端仍为{float(weighted_rhs):.15g}。机器权重的微小非零残差和精确乘子结果分别保存。原21列仿射筛选仍有这份冲突证书；新参数图本身不会修改旧矩阵，也没有证明全非线性问题不可行。','',
        f'下一候选仅在数学上固定为d=-g_new/‖g_new‖，索引21，理想同种子自伴随值为{-n:.15g}。本轮没有构造任何参数方向张量、文件或点。真实舍入后的g·d、新列证书投影及完整保护响应都仍未知，必须实际采集。','',
        '后续最小新增网络数据为一次完整参考JVP（每网络800场），无需再采22张参数梯度。关键调整是先在CPU稳定读取新图和21旧图，固定实际舍入方向上的20个原始参数内积、旧组合内积、新组合自内积，以及方向命名摘要，再运行JVP。原生28项按原恢复/链式规则计算，连同两个组合共核对30项伴随。不能把本轮21个近零内积简单缩放为新的原生28项预期；那会忽略逐坐标归一化舍入，重现此前参考精度问题。','',
        '完整173指标、42区域、2773过渡能量、3060表情坐标及6120界、1440下限、全部7组OR，以及新22项精确/机器证书投影均需保留。即使新列使旧证书失效，也不等于可行或有限步安全，更不等于动作质量改善。','',
        '未来方案总上限拟为35分钟：先CPU参数参考最多1300秒；GPU监督最多480秒、共享起点1800秒独立硬停；新响应CPU复核最多240秒且截止2040秒；清理60秒。当前仅为设计，执行器和启动预检尚待下一步CPU完成，未授权GPU。历史稳定CPU973.594秒及旧真实JVP243.079秒只用于预算判断，不保证新任务完成。','',
        f'本次CPU{review["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，原Job/句柄和进程退出通过。审计钩子禁止参数、数组与模型文件打开，未触发禁止访问；只读取JSON及源码证据，未读完整参数图、求解Gram/修正问题、构造方向/点、求导、启动GPU、更新或训练。质量仍147/173，响应矩阵仍173×21，论文正文未改。','',
        '下一步只在CPU实现并预检这一单方向JVP执行器与参考先行阶段，目前无需开启GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E416_ACTUAL_PARAMETER22_INFORMATION_AND_CERTIFICATE21_REPLAY_ADMITTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent,actual_information_binding=review['actual_information_binding'],certificate_replay_binding=review['certificate_replay_binding'],candidate_math_binding=review['candidate_math_binding'],acquisition_design_binding=review['acquisition_design_binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],next_CPU_scope_binding=future,CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],actual_new_gradient_norm=n,maximum_abs_normalized_direction_scale=info['max_abs_normalized_direction_scale'],actual_certificate_primitive_pairs=462,exact_old_columns_cancelled=21,weighted_original_RHS=float(weighted_rhs),outside_existing21_norm_unknown=True,new_response_column_unknown=True,current_response_registry_shape=[173,21],full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_quality='147/173',original_resources_closed=True,training_authorized=False,paper_files_edited=False))
    notice=f'> **2026-10-18 {title}**：实际新梯度范数{n:.10g}，21归一化内积标度最大{info["max_abs_normalized_direction_scale"]:.3g}；非严格正交/基秩或空间外范数证明。21真实报告/462斜率与22精确乘子重放通过，原负RHS{float(weighted_rhs):.8g}、21列冲突保持，机器残差保留。已固定数学负梯度候选及最小一次JVP设计，实际新列未知；后续须先稳定计算raw20/旧组合/新自伴随参考与方向摘要，再观测JVP，禁止缩放旧近零内积冒充新28项参考。未来拟35分钟含1300秒CPU参考/500秒GPU隔离/240秒响应CPU/60秒清理，未授权GPU。本次CPU{review["CPU_seconds"]:.3f}秒、资源闭、禁止参数文件打开；无完整图读取/求解/方向/点/求导/更新/训练/正文修改，质量147/173、矩阵173×21。下一只CPU准备执行器。见[新梯度信息与最小验证方案](logs/e416_parameter22_information_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E416 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E416真实新梯度21方向信息审查、22项证书21列/462斜率重放与参考先行单JVP方案；无参数文件打开/Gram求解/方向构造/GPU。\n\n'
        path.write_text(body[:pos]+addition+body[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-416 |' not in body,'Unique E416 ledger');pos=body.index('| E-415 |');row=f'| E-416 | 新参数图信息与22项证书重放 | 范数/21近零内积/462实际斜率/稳定参考先行设计 | CPU{review["CPU_seconds"]:.3f}秒、原资源闭，21列证书仍成立 | [信息审查与最小JVP设计](../{summary["path"]}) | 空间外分量与新列未知；质量147/173 | 下一只CPU实现参考先行单JVP；无完整图读取/方向/求解/GPU |\n';path.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(r.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E416_CPU_INFORMATION_DESIGN_DELIVERED_NO_EXECUTOR_OR_GPU_RUN',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_manuscripts_unchanged=True,no_new_GPU_direction_point_or_full_map_read=True,verification_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E416_CPU_INFORMATION_MAINLINE_DELIVERED',receipt=receipt,norm=n,maximum_normalized_pairing=info['max_abs_normalized_direction_scale'],CPU_seconds=review['CPU_seconds'])),flush=True)

if __name__=='__main__':main()
