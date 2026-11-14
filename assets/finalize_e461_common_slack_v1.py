# coding: utf-8
"""Read back one actual solve, its exact original certificate, and owned cleanup."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import json,math,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e461_common_slack_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.finalize_e400_composite_output_v1 import arrays
from assets.certified_problem_e461_v1 import review_values,fraction_record
c=p.c;SOURCE='assets/finalize_e461_common_slack_v1.py'
def unpack(v):return F(int(v['numerator']),int(v['denominator']))

def main():
    c.framework_free();plan=p.load('CPU_plan_v1.json');out=p.load('CPU_outcome_v1.json');r=p.load('CPU_review_v1.json');scope=p.read(p.SCOPE)
    c.require(not out['errors'] and out['status']=='PASS_E461_CPU_AND_RESOURCES_CLOSED' and closed(out['owned_cleanup']),'Actual common-slack worker and all native resources closed')
    c.require(r['CPU_seconds']<1200 and out['parent_seconds']<1260 and r['CPU_peak_RSS_bytes']<2<<30,'Original CPU budgets')
    c.require(r['solver_calls']==r['selected_coefficient_vectors']==1 and r['parameter_map_open_attempts']==[],'One actual solver and selected coefficient vector')
    for key in ['new_proxy_points','new_parameter_points','new_Gram_constructions','new_GPU_calls','new_AD_calls','new_updates']:c.require(r[key]==0,'No physical/network/training stage')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    for key in ['preflight_binding','solver_outcome_binding','selected_coefficients_binding','selected_exact_review_binding','strict_certificate_binding']:
        b=r[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual worker artifact SHA binding')
    solve=p.read(r['solver_outcome_binding']['path']);candidate=p.read(r['selected_coefficients_binding']['path']);exact=p.read(r['selected_exact_review_binding']['path']);cert=p.read(r['strict_certificate_binding']['path']);model=p.read(scope['original_full_model_binding']['path'])
    c.require(candidate['coefficients']==solve['selected_coefficients']==exact['coefficients'] and len(solve['selected_u24'])==24,'Selected24 record retains precisely23 coefficient coordinates')
    c.require([v*.015625 for v in solve['selected_u24'][:23]]==candidate['coefficients'] and solve['selected_u24'][23]==candidate['auxiliary_t'],'Power-of-two coefficient units, t stays auxiliary')
    trace=[json.loads(line) for line in (p.OUT/'solver_trace_v1.jsonl').read_bytes().splitlines()];selected=next(v for v in trace if v['sequence']==solve['selection_trace_sequence'])
    c.require([v['sequence'] for v in trace]==list(range(1,len(trace)+1)) and all(len(v['z'])==len(v['objective_gradient'])==24 for v in trace),'Full finite dimension24 ordered journal')
    c.require(selected['z']==solve['selected_u24'] and selected['kind']==solve['selection_kind'],'Actual selected trace record')
    checkpoint=p.load('accepted_checkpoint_v1.json');raw=(p.OUT/'solver_trace_v1.jsonl').read_bytes()[:checkpoint['trace_end']]
    c.require(raw.endswith(b'\n') and json.loads(raw.splitlines()[-1])==checkpoint['record'] and checkpoint['record']['sequence']==solve['last_accepted_checkpoint_sequence'],'Durable accepted checkpoint exact prefix')
    c.require(solve['termination'] in ['NORMAL_NUMERICAL_RETURN','SOFT_DEADLINE'] and (selected['kind']=='normal_return' if solve['termination']=='NORMAL_NUMERICAL_RETURN' else selected==checkpoint['record']),'Normal-return or last-accepted selection only')
    for kind,count in solve['actual_callback_counts'].items():c.require(sum(v['kind']==kind for v in trace)<=count,'Only actual trace callbacks; interrupted call may lack completion record')
    if solve['termination']=='NORMAL_NUMERICAL_RETURN':
        for kind,count in solve['actual_callback_counts'].items():c.require(sum(v['kind']==kind for v in trace)==count,'Every actual completed callback recorded')
        c.require(solve['normal_result']['nfev']==solve['actual_callback_counts']['objective'] and solve['normal_result']['njev']==solve['actual_callback_counts']['objective_jacobian'],'Library actual objective call counts')
    rows=cert['all11977_slacks'];c.require(len(rows)==11977 and [v['original_constraint_index'] for v in rows]==list(range(11977)),'All original11977 certified positions')
    slacks=[unpack(v['exact_scaled_slack']) for v in rows];t=unpack(cert['auxiliary_t']);c.require(t==F(candidate['auxiliary_t']),'Exact auxiliary t readback')
    for row,value in zip(rows,slacks):
        v=row['conservative_float_slack'];c.require(F(v)<=value<F(math.nextafter(v,math.inf)) and (v<0)==(value<0),'All11977 independent directed conversion certificates')
    scale_archive=arrays(scope['original_scale_arrays_binding']['path']);scales=scale_archive['primitive_binary_scales'][1];ORscales=scale_archive['OR_binary_scales'][1];values=[]
    for i,row in enumerate(model['primitive_rows']):
        upper=F(D(row['upper_exact']));lower=F(D(row['lower_exact']));s=F(float(scales[i]));value=upper-slacks[2*i]/s
        c.require(value==lower+slacks[2*i+1]/s,'All5985 opposite-side exact identities independently checked');values.append(value)
    for k,g in enumerate(model['existential_obligations']):
        ge=g['operator']=='some_cell_ge';extreme=(max if ge else min)(values[i] for i in g['candidate_primitive_indices']);b=F(D(g['bound_exact']))
        c.require(slacks[11970+k]==(extreme-b if ge else b-extreme)*F(float(ORscales[k])),'All7 OR extrema over all13680 original alternatives')
    # Readback derives exact energies from both original sides; independent energy
    # recomputation is explicitly reserved for the next separately named stage.
    repeated=review_values(model,values,candidate['coefficients'],lambda:None);c.require(repeated==exact,'Native173/canonical42/floor1440/exact11970 decisions from serialized certificate reproduce worker review')
    failures=[i for i,s in enumerate(slacks) if s<t];minimum=min(slacks);strict=t>0 and not failures and exact['exact_mixed_surrogate_passed']
    c.require(minimum==unpack(cert['minimum_original_exact_slack']) and failures==cert['failed_epigraph_rows']==r['failed_epigraph_rows'] and strict==cert['strict_local_interior']==r['strict_local_interior'],'Strict-interior protocol uses exact unrounded constraints and all original native gates')
    readback=p.save('independent_certificate_and_trace_readback_v1.json',dict(status='PASS_E461_ORIGINAL_SLACK_NATIVE_AND_JOURNAL_READBACK',all11977_directed_conversions=True,all5985_pair_identities=True,all7_OR_alternatives=True,full_native_review_reproduced=True,independent_energy_recomputation=False,selected_trace_kind=selected['kind'],trace_records=len(trace),strict_local_interior=strict,original_exact_passed=exact['exact_mixed_surrogate_passed'],minimum_original_exact_slack=fraction_record(minimum),auxiliary_t=fraction_record(t),failed_epigraph_rows=failures,original_zero_tolerance_preserved=True))
    future=p.save('next_CPU_independent_selected_energy_and_physical_screen_preparation_scope_v1.json',dict(status='PREPARED_NEXT_READ_ONLY_SELECTED_ENERGY_REVIEW_AND_PHYSICAL_SCREEN_PREPARATION_NOT_LAUNCHED',CPU_plan_binding=c.snapshot(p.NS+'/CPU_plan_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],selected_coefficient_binding=r['selected_coefficients_binding'],selected_exact_review_binding=r['selected_exact_review_binding'],slack_certificate_binding=r['strict_certificate_binding'],readback_binding=readback,original_scope_binding=c.snapshot(p.SCOPE)['binding'],worker_seconds=180,parent_seconds=210,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_new_solver_calls=0,new_proxy_points=0,new_parameter_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,automatic_retries=0,scope='Read the one selected E46123-vector, independently recompute all5985 exact values using original83 residual factors including centered44 coefficient differences, then all11970 original sides,173 native,42 canonical,1440 floors and7 OR alternatives. Reproduce all11977 exact slacks, t comparison and strict certificate with original bounds/units/zero tolerance. No optimizer, scan, repair or new coefficient vector. If original local full review passes, prepare (do not launch in this stage) one separately named CPU saved-output physical/native screen using this identical selected vector, the original anchor and23 saved real outputJVPs and all original173/42/1440/OR guards. If local review fails, diagnose the fixed selected point without retry/repair. No physical output construction, network/parameters/GPU/AD/update/training/holdout in this read-only stage. Positive numerical t or original local pass is not physical or real-network admission. Current E461 must not auto-launch this next stage.'))
    passed=exact['exact_mixed_surrogate_passed'];title='原局部模型全部通过' if passed else '原局部模型仍有失败'
    normal=solve['normal_result'];status=str(normal) if normal else solve['termination']
    lines=['# E461 一次CPU共同余量求解与精确原界验收','',f'**{title}；严格共同余量证书'+('成立。**' if strict else '未成立。**'),'',
        f'- 实际一次SLSQP，终止：{status}；求解{solve["solver_seconds"]:.3f}秒，完整worker{r["CPU_seconds"]:.3f}秒、父监督{out["parent_seconds"]:.3f}秒，峰值RSS{r["CPU_peak_RSS_bytes"]}字节，资源全部关闭。',
        f'- 原界精确结果：{r["passed_native173"]}/173指标、{r["passed_canonical42"]}/42区域、{r["passed_floor1440"]}/1440原下限、{r["OR_groups_passed"]}/7 OR；原11970侧失败{r["exact_failed_sides"]}。科学容差仍为0。',
        f'- 原缩放单位下：求解辅助量t={float(t):.17g}，最小精确原余量={float(minimum):.17g}；精确s_i>=t失败{len(failures)}条。没有修改返回t或系数，数值成功/正t均不替代原界或严格共同余量证书。',
        f'- 完成{r["completed_exact_energy_passes"]}次真实精确能量遍历、{r["coefficient_cache_hits"]}次缓存命中。缓存键为23系数的binary64字节，t独立变化复用能量；回调直接down(s_exact-F(t))，OR由全部精确候选重新求极值/并列导数。',
        '- 启动前逐项复现E460全部11977精确原余量、四条原失败与169/173、39/42结果；实际解析Jacobian为11977×24。初始t取最小保守原余量，不改原系数。日志保留真实24维记录及最后接受检查点，无备用求解器、重试、扫描或点后修补。',
        '- 交付读回独立检查全部11977向下取整证书、5985对界和恒等式、7OR/13680候选及原生/区域/下限结果；这里从已保存精确余量恢复能量，尚不冒充独立重算所有残差能量。',
        '- 本轮没有构建物理输出代理。既有E454/E455物理代理仍172/173、41/42，本轮新系数尚未做物理验收；真实网络147/173未重测。无新参数点、GPU、AD、训练或holdout；论文正文未修改。','',
        '下一阶段：独立重算这一存档候选全部精确能量；原局部验收通过才准备同一系数的一次CPU原始物理输出检查，失败则只分析该存档点。不重新求解或挑点。']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    summary=p.save('execution_summary_20261019_v1.json',dict(status='E461_ONE_COMMON_SLACK_SOLVE_AND_EXACT_REVIEW_DELIVERED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],certificate_readback_binding=readback,next_CPU_scope_binding=future,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],local_original_exact_passed=passed,strict_local_interior=strict,passed_native173=r['passed_native173'],passed_canonical42=r['passed_canonical42'],minimum_original_exact_slack=float(minimum),auxiliary_t=float(t),failed_epigraph_rows=failures,new_proxy_points=0,new_GPU_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED',paper_files_edited=False))
    notice=f'> **2026-10-19 E461一次CPU共同余量求解及精确验收完成**：原局部{r["passed_native173"]}/173、{r["passed_canonical42"]}/42、{r["passed_floor1440"]}/1440、{r["OR_groups_passed"]}/7 OR，原界失败{r["exact_failed_sides"]}侧；t={float(t):.8g}，最小精确原余量{float(minimum):.8g}，严格s>=t证书'+('成立' if strict else f'未成立（{len(failures)}条未达t）')+'。原界/容差0不变，一次求解及24维日志完整，资源闭，无自动重试。下一独立重算候选能量，通过才准备CPU物理验收；未生成物理输出/GPU/训练，真实147/173未重测。见[一次求解与完整原界结果](logs/e461_certified_common_slack_20261019/result_summary_zh.md)。'
    changed=[]
    for name in ['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md']:
        file=ROOT/name;body=file.read_text('utf8');c.require('E461一次CPU共同余量求解及精确验收完成' not in body,'Unique E461 delivery');pos=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice
        file.write_text(body[:pos]+'\n'+local+'\n\n'+body[pos:],'utf8');changed.append(name)
    file=ROOT/'paper-workbench/experiments.md';body=file.read_text('utf8');c.require('| E-461 |' not in body,'Unique experiment');pos=body.index('| E-460 |')
    row=f'| E-461 | 一次CPU保守回调下的共同余量求解 | 原23系数+辅助t；全11977精确slack与24维解析Jacobian | 原局部{r["passed_native173"]}/173、{r["passed_canonical42"]}/42，{r["exact_failed_sides"]}侧失败；严格共同余量证书'+('成立' if strict else '未成立')+' | [精确结果与证书](../logs/e461_certified_common_slack_20261019/result_summary_zh.md) | 物理未验；真实147/173未重测，无GPU/训练 | 独立重算已选候选能量及准备CPU物理检查 |\n'
    file.write_text(body[:pos]+row+body[pos:],'utf8');changed.append('paper-workbench/experiments.md');commands=[]
    for action in ['update','check']:
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench update/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken links')
    diff=subprocess.run(['git','diff','--check','--']+changed+['paper-workbench/DASHBOARD.md'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(diff.returncode==0,'Scoped whitespace check')
    for source in [p.SOURCE,p.HELPER,SOURCE]:compile((ROOT/source).read_bytes(),source,'exec')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E461_ONE_SOLVE_EXACT_CERTIFICATE_AND_NEXT_READ_ONLY_SCOPE_RECORDED',summary_binding=summary,finalizer_binding=c.snapshot(SOURCE)['binding'],workbench_commands=commands,scoped_git_diff_check=dict(returncode=diff.returncode,stdout=diff.stdout,stderr=diff.stderr),operational_bindings=[c.snapshot(n)['binding'] for n in changed+['paper-workbench/DASHBOARD.md']],original_bounds_factors_outputs_coefficients_sources_STOP_records_and_manuscripts_unchanged=True,no_optimizer_retry_or_new_physical_point=True))
    c.framework_free();print(json.dumps(dict(status='E461_DELIVERED',original_local_exact_passed=passed,strict_common_slack=strict,receipt=receipt)),flush=True)

if __name__=='__main__':main()
