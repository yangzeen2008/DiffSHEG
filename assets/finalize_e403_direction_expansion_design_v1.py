# -*- coding: utf-8 -*-
"""Independent small-receipt/math verification and CPU-design delivery."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e403_direction_expansion_design_v1 as p
c=p.c;SOURCE='assets/finalize_e403_direction_expansion_design_v1.py'

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E403_CPU_SIGN_NATIVE28_AND_EXACT_CERTIFICATE_COLUMN_DESIGN' and outcome['status']=='PASS_E403_CPU_DESIGN_AND_RESOURCES_CLOSED' and not outcome['errors'],'Actual bounded CPU design passed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('prediction_binding','certificate_replay_binding','acquisition_design_binding'):
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual CPU mathematical artifact SHA')
    clean=outcome['owned_cleanup'];h=clean['popen_close'];o=h['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and h['physical_handle_closed'] and not clean['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job/process handle physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    get=lambda k:p.read(plan['inputs'][k]['binding']['path'])
    scope=get('scope');actual=get('review');info=get('manifest');spec=get('normal_spec');model=get('model');certificate=get('certificate');packet=get('packet')
    pred=p.read(review['prediction_binding']['path']);replay=p.read(review['certificate_replay_binding']['path']);design=p.read(review['acquisition_design_binding']['path']);norm=math.sqrt(actual['descriptive_parameter_information']['squared_norm'])
    c.require(pred['parameter_norm']==norm and norm>0 and pred['prospective_direction_sign']==-1 and pred['theoretical_fixed_seed_directional_derivative']==-norm,'Sign and normalizer use actual full parameter gradient')
    raw=[-F(math.sqrt(info['current20_Gram'][j][j]))*F(row['observed_parameter_adjoint'])/F(norm) for j,row in enumerate(actual['adjoint_checks'])]
    for i,row in enumerate(pred['native28_predictions']):
        expression=F(spec['native_chain_factors'][i])*sum((F(a)*v for a,v in zip(spec['recovery28_from_current20'][i],raw)),F(0))
        c.require(row['metric']==spec['metric_order'][i] and p.unpack(row['exact_expression_from_archived_rounded_observations'])==expression and expression!=0 and row['expected_native_adjoint']!=0 and not row['zero_filled'],'Every28 exact rounded-observation prediction independently reassembled, no near-zero fill')
    weighted_rhs=sum((p.unpack(y)*F(model['conjunctive_rhs_exact'][side]) for side,y in zip(certificate['original_side_indices'],certificate['multipliers'])),F(0))
    c.require(weighted_rhs==p.unpack(certificate['weighted_original_RHS_exact'])<0,'Original exact signed-bound RHS remains strictly negative')
    for j,column in enumerate(replay['reports']):
        total=F(0);machine=F(0)
        for row,term,y in zip(column['terms'],packet['primitive_terms'],certificate['multipliers']):
            side=row['original_side_index'];sign=1 if side%2==0 else -1;s=F(term['original20_primitive_response'][j])
            c.require(row['actual_primitive_slope']==float(s) and row['side_sign']==sign==term['sign'] and side==term['original_side_index'],'Every original420 raw scalar slope and side sign')
            total+=sign*p.unpack(y)*s;machine+=F(term['actual_signed_Float64_scalar_coefficient'])*s
        c.require(total==0 and p.unpack(column['exact_certificate_new_entry'])==0 and p.unpack(column['actual_machine_coefficient_new_entry'])==machine==p.unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j]),'Independent original20 exact cancellation and non-zero-filled machine residuals')
    c.require(design['proposed_direction_index']==20 and design['proposed_direction_sign']==-1 and design['raw_gradient_normalizer']==norm and design['proposed_caps']['field_calls_per_network']==800 and design['proposed_caps']['new_network_JVPs']==1 and design['proposed_caps']['parameter_VJPs']==0,'One prospective new response column, no second reverse acquisition')
    c.require(design['proposed_shared_seconds']==600 and design['independent_GPU_hard_stop_seconds']+design['CPU_seconds']+design['cleanup_reserve_seconds']==600 and design['CPU_latest_owner_second']==580,'Ten-minute proposed inclusive envelope, not an issued execution budget')
    c.require(design['numerical_limits']['native28_abs']==1e-10 and design['numerical_limits']['native28_rel']==1e-7 and design['numerical_limits']['scientific_tolerance']==0,'Original near-zero adjoint and scientific limits unchanged')
    c.require(c.identity(c.plain(ROOT/scope['admitted_parameter_map_binding']['path']))==scope['admitted_parameter_map_identity'] and not list(p.OUT.glob('*.bin')) and review['full_parameter_map_reads']==0 and review['new_parameter_directions']==0,'Full map identity only, no full reread or direction export')
    independent=p.save('independent_sign_predictions_and_certificate_review_v1.json',dict(status='PASS_E403_INDEPENDENT_NATIVE28_EXACT20_CERTIFICATE_REPLAY_AND_SCOPE',finalizer_binding=c.snapshot(SOURCE)['binding'],original_CPU_process_exit=exited,native28_exact_expressions_reassembled=True,old20_by21_actual_slope_and_side_checks=420,original_negative_rhs=p.pack(weighted_rhs),actual_machine_residuals_preserved=True,
        parameter_norm=norm,predicted_fixed_seed_slope=-norm,maximum_abs_native28_prediction=max(abs(r['expected_native_adjoint']) for r in pred['native28_predictions']),new_direction_certificate_entry_still_unknown=True,no_full_map_read_or_parameter_direction_constructed=True,verification_seconds=time.monotonic()-began))
    future=p.save('next_CPU_one_direction_executor_preparation_scope_v1.json',dict(status='PREPARED_CPU_EXECUTOR_ADAPTATION_ONLY_NOT_RUN',acquisition_design_binding=review['acquisition_design_binding'],prediction_binding=review['prediction_binding'],independent_design_review_binding=independent,certificate_helper_binding=c.snapshot(p.HELPER)['binding'],
        gradient_binding=scope['admitted_parameter_map_binding'],gradient_identity=scope['admitted_parameter_map_identity'],
        scope='CPU-only implement and preflight one new-direction real JVP executor, using the existing admitted gradient map as input with explicit negative sign and fixed positive normalizer. Bind real complete reference/source/B1/E346, new native28 expectations and extra fixed-q adjoint. Preserve original output physical protection and exact certificate new-column review. No parameter direction vector/file materialization or full map reread during CPU preparation. No network/GPU/JVP/VJP/point/solve/update/training/holdout.',
        reusable_actual_forward_AD_adapter='assets/directional_response_forward_ad_e380_v1.py',reusable_actual_worker='assets/probe_e392_direction_v1.py',reusable_complete_CPU_protection='assets/saved_direction_protection_e383_v2.py',
        required_changes=['Direction source is the admitted composite g, tangent=-g/positive_norm; never silently use positive old-basis direction or choose a new sign/normalizer from output results.','Replace the old twenty-column normal spec with one new-column native28 predictions, preserving actual small residuals and original limits.','Compute actual streamed g dot constructed_d and q dot real JVP separately, plus theoretical -norm; no substitution of missing observations.','Save all actual22 primal/tangent arrays before expensive final state/hash probes; preserve original source/RNG/options/objects and all3 live histories.','Compute full173 and atomic protection responses; run the exact/machine certificate helper only on actual report data.','Concrete one600sec coordinator/stop/resource/CPU review startup must pass before requesting a new actual GPU case.'],
        CPU_worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,new_parameter_directions=0,full_parameter_map_reads=0,new_network_calls=0,new_GPU_calls=0,new_parameter_points=0,new_solves=0,new_updates=0,training_authorized=False,automatic_retries=0))
    title='E403单方向符号与完整响应采集CPU方案完成'
    lines=['# E403 单方向扩展方案','',
        f'候选方向的数学符号已核对为 d = −g/‖g‖，其中g是E402实际完整参数组合梯度，‖g‖={norm:.15g}。同一输出种子与参考下，理想恒等式预测组合导数为−{norm:.15g}。本轮没有实际构造或导出该方向；未来须用实际读取的g与实际构造的d计算g·d，再与真实q·JVP配对，不能把该预测当成实测。','',
        '已固定28个原有指标在候选方向上的预期伴随值，来自E402完整文件复核得到的参数内积及原恢复/链式规则。28项都保留实际微小残差，未填零；独立精确有理数及Decimal70计算通过。这些近零预期不是新JVP观测，大尺度指标的数值核对可能困难，仍须遵守原1e−10绝对/1e−7相对门限。','',
        '原21项冲突证书的正负号直接按每个原上界/下界重建。复放20个已有真实响应列、420项原子导数，精确乘子仍对原20列严格抵消，原加权右端仍为%.15g。实际机器权重对应的微小非零残差也逐项重算并保留。'%float(weighted_rhs),'',
        '非零参数组合梯度不能自动宣告原精确证书解除。已实现未来实际响应列复核函数：分别求精确乘子新列投影、机器系数新列投影及舍入差异。新列投影非零只使这组旧乘子不再是扩展后的序列化仿射矩阵证书；不排除其他冲突证书，也不证明可行性、有限步安全或质量改善。数值误差包络仅继承原一致性检验，不能冒充真实导数的严格区间证明。','',
        '未来执行器可直接完整读取现有1.248GB梯度图，在临时张量中构造负号与归一化，不必额外保存一份方向文件。计划只做一次完整参考的正向AD轨迹，800场调用/网络；采集13个原始数组、9个浮点切向数组、3个内部生成历史传递。CPU核对原28伴随与新增组合伴随，再恢复全部173指标、42区域、2773转移、3060表情原始坐标、1440幅度保护和7组OR响应。','',
        '拟定单例10分钟总预算：GPU监督480秒、独立硬停500秒，CPU最多80秒且须在总580秒前结束，清理20秒。该预算只是后续执行器准备要求，尚未授权GPU；原同参考JVP历史单例约141秒，新方向的速度和数值兼容性仍待实测。所有原质量门、真实幅度下界和OR保护保留，不选择修正步长、权重、系数或见证。','',
        f'本次CPU工作进程{review["CPU_seconds"]:.3f}秒、峰值RSS {review["CPU_peak_RSS_bytes"]}字节，原Job与进程句柄关闭。只核对原梯度文件身份，没有重读1.248GB图；未构造方向、未启动网络/GPU、未求解、未生成参数点、未更新或训练，质量仍147/173。','',
        '下一步将该方案接入真实单方向JVP执行器并做CPU启动前检查。通过后才能申请那一次真实响应采集；本轮没有生成GPU授权或启动后续任务。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E403_SIGN_NATIVE28_CERTIFICATE_COLUMN_DESIGN_INDEPENDENTLY_DELIVERED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_review_binding=independent,prediction_binding=review['prediction_binding'],certificate_replay_binding=review['certificate_replay_binding'],acquisition_design_binding=review['acquisition_design_binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],parameter_norm=norm,theoretical_composite_slope=-norm,native28_predictions_preserved=True,actual_old20_primitive_pairs_replayed=420,new_direction_entry_of_exact_certificate_unknown=True,no_expanded_feasibility_or_finite_quality_claim=True,
        full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solves=0,new_updates=0,original_resources_closed=True,original_quality='147/173',training_authorized=False,paper_files_edited=False,next_CPU_scope_binding=future)
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：候选数学方向为−g/‖g‖，真实参数范数{norm:.10g}，组合理论导数−{norm:.10g}；未构造方向。原28伴随预期保留全部微小残差，精确/Decimal独立复核；原21证书侧符号/420真实斜率复放，原20精确抵消与机器舍入差异保持。新增真实列的证书投影仍未知，不能从g非零直接宣告证书解除或可行。准备单JVP800场/完整173及原子保护、拟600秒总预算；执行器/启动预检未完成、GPU未授权。CPU{review["CPU_seconds"]:.3f}秒、资源闭，原梯度仅身份核对无全读，无GPU/网络/方向/参数点/求解/训练/正文修改，质量147/173。下一只CPU接入真实执行器并预检。见[符号与响应采集方案]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E403 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E403负方向符号、28伴随预期和原21项证书/20真实列复放，固定单JVP完整响应方案；不构造方向或启动GPU。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-403 |' not in text,'Unique E403 ledger');pos=text.index('| E-402 |')
    row=f'| E-403 | 单方向扩展CPU设计 | −g/‖g‖、28预期、21证书/20真实列 | CPU{review["CPU_seconds"]:.3f}秒，420原斜率及证书符号复放，固定800场/完整保护方案 | [符号与采集协议](../{target}) | 新列精确证书投影未知，未证明扩展可行或质量收益 | 无方向/GPU/求解/训练；质量147/173，下一CPU真实执行器准备 |\n'
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update and check')
    c.require('30 open / 391 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Mainline CPU design task delivered with intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E403_MAINLINE_CPU_DIRECTION_DESIGN_DELIVERED',summary_binding=binding,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_sources_and_manuscripts_unchanged=True,no_direction_or_GPU_started=True))
    c.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,CPU_seconds=review['CPU_seconds'],parameter_norm=norm,theoretical_slope=-norm)),flush=True)
if __name__=='__main__':main()
