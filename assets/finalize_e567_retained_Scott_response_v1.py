"""Independent metadata/mathematical design review, with no vector payload reads."""
from pathlib import Path
from fractions import Fraction as F
import json, math, os, struct, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e567_retained_Scott_response_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e567_retained_Scott_response_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.npy','.tar','.pt','.pth'),'Independent design delivery reads no vectors/arrays/model')
    sys.addaudithook(audit)
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done[k] for k in ('formula_binding','reference_binding','design_binding','next_scope_binding')]:e.check(b)
    e.require(done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30 and not done['binary_open_attempts'],'CPU90s/2GiB metadata-only design completion')
    formula=e.read(done['formula_binding']['path']);ref=e.read(done['reference_binding']['path']);design=e.read(done['design_binding']['path']);scope=e.read(done['next_scope_binding']['path'])
    for row in (done,formula,ref,design,scope):e.require(all(row[k]==0 for k in a.ZERO),'No scientific call/direction/point/solve/update/retry in this stage')
    plan=e.read(a.RUN+'/execution_plan_v1.json');summary=e.read(a.OLD+'/shared_current_parameter_information_summary_v1.json')
    maps=[x['map_row'] for x in summary['case_maps']];oldseed=e.read(plan['native4_seed_binding']['path']);oldterms=e.read(oldseed['design_binding']['path'])
    seed=e.read(a.MIXED+'/admitted_two_case_mixed5_output_seeds_v1.json');mix=e.read(seed['design_binding']['path']);joint=e.read(plan['joint_contract_binding']['path'])
    proof=e.read(design['original_exact_four_column_proof_binding']['path']);registry=e.read(design['original_four_column_registry_binding']['path'])
    e.require(formula['source_map_row']==scope['source_map_row']==maps[0] and formula['reference_only_Wayne_map_row']==scope['reference_only_Wayne_map_row']==maps[1]
        and ref['ordered_reference_map_rows']==maps and ref['direction_uses_source_index_only']==0,'Single retained Scott candidate, Wayne reference only')
    for row in maps:e.require(a.c.identity(a.c.plain(ROOT/row['binding']['path']))==row['identity'],'Source file original stat only')
    e.require(formula['fixed_point_state_hash']==design['fixed_point_state_hash']==summary['fixed_point_state_hash']==seed['fixed_point_state_hash']==oldseed['fixed_point_state_hash']
        ==joint['fixed_diagnostic_point_state_hash']==registry['fixed_point_state_hash'],'All original E521 reference identities')
    n=formula['positive_frozen_Float64_normalizer'];norm=F(summary['products']['Scott_norm2'])
    low=(F(math.nextafter(n,-math.inf))+F(n))/2;high=(F(n)+F(math.nextafter(n,math.inf)))/2
    e.require(0<low**2<norm<high**2 and struct.pack('<d',n).hex()==formula['normalizer_binary64_le_hex'],'Independent exact nearest-square-root midpoint proof')
    e.require(formula['squared_norm_of_saved_source']==summary['products']['Scott_norm2'] and formula['source_norm_arithmetic_allowance']==summary['arithmetic_allowances']['Scott_norm2']
        and F(formula['ideal_Scott_pairing_exact'])==-norm/F(n) and F(formula['ideal_Wayne_pairing_exact'])==-F(summary['products']['cross'])/F(n)
        and formula['ideal_values_are_not_actual_rounded_direction_references'],'Own old covector normalizer, ideal pairings not measured references')
    layout=formula['named_layout'];offset=0
    for row in layout:e.require(row['offset']==offset and math.prod(row['shape'])==row['count'],'Same complete canonical layout');offset+=row['count']
    e.require(layout==plan['named_layout'] and len(layout)==552 and offset==156042224 and ref['expected_read_bytes']==2496675584
        and not ref['current_full_reference_executed'] and formula['no_full_direction_file_export'],'Full reference designed, not executed')
    support=[];required_denied={maps[1]['binding']['path'],oldseed['array_binding']['path'],seed['array_binding']['path']}
    for i,(inv,check,case,spec,oc,ot,mc,mt,reg) in enumerate(zip(design['case_inventories'],design['case_checks'],joint['cases'],plan['case_specs'],oldseed['cases'],oldterms['cases'],seed['cases'],mix['cases'],registry['cases'])):
        e.require(inv['case_id']==check['case_id']==case['case_id']==spec['case_id']==oc['case_id']==ot['case_id']==mc['case_id']==mt['case_id']==reg['case_id'],'Original own case throughout')
        e.require(inv['original_case_spec']==spec and inv['all_previous_columns']==reg['columns'] and inv['local_caps']==case['local_caps'],'Inputs/protections and all four columns preserved')
        e.require((inv['native_count'],inv['canonical_aliases'],inv['physical_primitives'],inv['physical_sides'],inv['floors'],inv['OR_groups'],inv['OR_alternatives'])==(173,42,5985,11970,1440,7,13680)
            and sum(len(g['candidate_primitive_indices']) for g in case['OR7'])==13680,'Full own native/physical/OR contract')
        e.require(check['old_native4_terms']==ot['primitive_terms'] and check['new_mixed5_terms']==mt['primitive_terms'] and check['old_parameter_map_row']==maps[i]
            and check['old_scalar']==oc['native_violation_scalar'] and check['old_linear_q_dot_Y']==oc['linear_seed_dot_current_output']
            and check['mixed_scalar']==mc['mixed_violation_scalar'] and check['mixed_linear_q_dot_Y']==mc['linear_seed_dot_current_output'],'Separate old and new functionals/scalars/q dot Y')
        e.require(check['old_seed_array_binding']==oldseed['array_binding'] and check['mixed_seed_array_binding']==seed['array_binding']
            and check['old_seed_metadata_binding']==plan['native4_seed_binding'],'Actual admitted old and mixed output seed inventory')
        required_denied|={spec['scoring_only_inputs_binding']['path'],spec['native_expression_context_binding']['path']}
        meta=e.read(a.RUN+'/'+('Scott_GPU','Wayne_GPU')[i]+'/GPU_worker_result_v1.json');required_denied.add(meta['raw_binding']['path'])
        native={r['metric']:r for r in case['native173']}
        for t in mt['primitive_terms']:
            k=t['support_index'];p=proof['support_rows'][k];weight=F(proof['proof_weights_exact'][k]);signed=F(t['coefficient_binary_exact'])
            e.require(p['case_index']==i and p.get('metric',p.get('primitive_key'))==t['key'] and signed==t['scalar_orientation']*F(float(weight)),'Own exact proof and signed rounded coefficient')
            if t['kind']=='native':e.require(t['reference_cap']==native[t['key']]['cap'],'Actual native original cap')
            else:
                primitive=case['physical_primitives'][p['primitive_index']]
                e.require(primitive['key']==t['key'] and F(primitive['lower_exact'])==F(t['reference_cap']) and t['scalar_orientation']==-1
                    and signed<0 and F(t['reference_cap'])!=F(t['template_bound_not_the_current_case_bound']),'Actual own physical lower bound and negative sign')
            support.append(k)
    e.require(support==list(range(5)) and [len(x['old_native4_terms']) for x in design['case_checks']]==[2,2]
        and [len(x['new_mixed5_terms']) for x in design['case_checks']]==[2,3],'All9 old/mixed individual expressions and five proof supports')
    expected_support=[]
    for i,mt in enumerate(mix['cases']):
        for t in mt['primitive_terms']:
            k=t['support_index'];expected_support.append(dict(case_index=i,support_index=k,row_id=proof['support_rows'][k]['row_id'],kind=t['kind'],key=t['key'],
                exact_positive_proof_weight=str(F(proof['proof_weights_exact'][k])),signed_Float64_coefficient_exact=str(F(t['coefficient_binary_exact'])),scalar_orientation=t['scalar_orientation'],original_cap=t['reference_cap']))
    e.require(design['five_mixed_supports']==expected_support and design['all_AND_rows']==27168 and design['canonical_aliases']==84 and design['OR_groups']==14
        and design['OR_alternatives']==27360 and proof['column_residuals_exact']==['0']*4,'Original exact obstruction and every full obligation preserved')
    numerical=design['numerical_contract'];rules=e.read(plan['response_numeric_binding']['path'])
    e.require(numerical['original_slope_abs']==rules['slope_abs'] and numerical['original_slope_rel']==rules['slope_rel']
        and numerical['mixed_output_numeric_rules']==e.read(a.MIXED+'/CPU_plan_v1.json')['numeric_rules']
        and numerical['no_true_network_derivative_error_bound'] and numerical['no_postcapture_tolerance_fitting'],'Inherited agreement scales, no true error certificate')
    policy=design['GPU_input_policy'];denied=set(policy['CPU_only_or_GPU_denied_paths'])
    e.require(required_denied<=denied and maps[0]['binding']['path'] not in denied and policy['paired_Wayne_map_CPU_reference_only']
        and all(s['fixed_primal_reference_binding']['path'] not in denied for s in plan['case_specs']),'Old/new seeds and GT/archives/Wayne map CPU only; own primal verify only')
    measurement=design['minimum_measurement'];pipeline=design['prospective_pipeline']
    e.require(measurement['future_network_JVPs']==2 and measurement['future_parameter_VJPs']==measurement['future_output_AD_calls']==0
        and not measurement['old_four_columns_rerun'] and measurement['one_named_reuse_candidate'],'Minimum one candidate and two cases')
    e.require(pipeline['order'][0]=='REFERENCE_CPU' and pipeline['owner_seconds']==scope['future_owner_seconds']==3600
        and sum(pipeline['watchdog_seconds'].values())+pipeline['independent_readback_reserve_seconds']+pipeline['cleanup_reserve_seconds']<3600
        and pipeline['minimum_free_GPU_MiB']==10240 and pipeline['minimum_available_host_bytes']==16<<30
        and pipeline['minimum_free_disk_bytes']==16<<30 and not design['execution_entry_ready'] and not design['GPU_execution_started'],'Reference-first owner/reserves/resource gates and execution not started')
    for phase,seconds in pipeline['worker_seconds'].items():e.require(seconds<pipeline['watchdog_seconds'][phase],'Each worker fits watchdog')
    reviewed=[];selected={b['path']:b for b in done['input_bindings']}
    for prefix in (a.PREV,a.OLD,a.RUN,a.MIXED):
        prior=e.read(prefix+'/post_delivery_check_v1.json')
        for b in prior['bindings']:
            if b['path'] in selected:e.require(selected[b['path']]==b,'Original delivered metadata/source binding');reviewed.append(b)
    verified=a.save('independent_design_readback_v1.json',dict(status='PASS_E567_ORIGINAL_SOURCE_CASE_SEED_AND_REFERENCE_DESIGN',
        input_completion_binding=e.binding(NS+'/CPU_completion_v1.json'),reconciled_prior_binding_count=len(reviewed),normalizer_midpoint_square_proof=True,
        old_native_terms=4,mixed_native_physical_terms=5,future_network_JVPs=2,future_new_parameter_VJPs=0,
        original_actual_physical_lower_verified=True,arrays_or_maps_read=False,new_target_response_still_UNKNOWN=True,finite_quality_improvement_still_UNKNOWN=True,**a.ZERO))
    text=['# E567：单张保留Scott梯度的最小双案例响应设计','',
        '**设计和独立读回已完成。下一测量候选固定为原E557单独保存的Scott native4梯度的负归一化方向，两个原案例各一次JVP；无需新参数VJP或输出AD。本轮只读JSON/源码，未读取图或数组、未启动GPU。**','',
        'E566证明的是保存参数向量具有四方向空间外分量；尚不说明新mixed5目标会响应。本设计直接测这件事，同时保留原质量保护条件。','',
        '## 固定来源和实际舍入参考','',
        '唯一数学配方是 `d_i = Float64(-gScott_i / n)`，n固定为 **{:.17g}**，由原Scott完整稳定平方范数的平方根得到，独立精确中点平方证明已通过。原图已含旧native4权重，不再次乘系数、不与Wayne求和、不扣投影、不选步长。没有生成这个完整方向。'.format(n),
        '未来先CPU完整读取两张原图（合计2,496,675,584字节），核验原SHA/命名形状顺序/EOF/原句柄身份，并流式计算真实舍入方向digest、范数及两例各自`g_case·d`。Scott图决定方向，Wayne图只用于CPU伴随参考，不作为GPU方向输入。不拿理论负平方根替代真实舍入参考；参考未完成不启动GPU。','',
        '## 分开验收旧目标与新目标','',
        '| 层次 | 要验证的内容 |','|---|---|',
        '| 旧native4 | 两例各自旧输出种子与JVP配对，和完整原图的真实舍入参数内积比较；4项原生表达式另行复核 |',
        '| 新mixed5 | 两例各自2/3项、共5项原生/物理表达式；冻结新输出种子和独立解析余切、各例/联合配对 |',
        '| 原证据投影 | 原精确正权重乘slack导数，与Float64权重投影分开；新余切配对对应后者的负号，保留所有舍入残差 |',
        '| 全部保护 | 每例173指标、42别名、5985物理量/11970侧界、1440下限、原局部条件、7OR及13680备选 |','',
        'Wayne raw_face/14/30采用本例真实下界−0.03145475285950283，保留负标量系数，不用旧模板下界。两例各自GT/统计量只在CPU评分和输出几何中使用。保留原13量/9切向、生成20帧历史、RK4/50/四窗口/原噪声和固定E521。','',
        '旧native4回传一致性通过，只能说明对应旧目标的导数检查一致；它不能替代新mixed5响应检查。原一致性尺度保持，微小非零精确残差不足以判定目标信息有效，更不是真实网络导数误差保证。','',
        '## 执行边界与下一步','',
        '后续拟议顺序为完整CPU参考→Scott JVP及CPU复核→Wayne JVP及CPU复核→独立读回和清理。共享3600秒资源时钟、每阶段上限及清理预留；该上限是资源控制，无需再向用户询问时长。启动门槛维持空闲显存10240MiB、可用主存16GiB、磁盘16GiB；需要实际执行器预检和实时资源准入。',
        '下一步仅CPU实现和预检：允许有限原坐标前缀与已有真实响应回放，不跑完整参考、模型、GPU或新求导，不生成完整方向或参数点。优先复用已有执行主体，只补单源参考和旧/新目标分离核验。',
        '若未来这个唯一候选没有可分辨的新目标响应，停止该复用分支并重新评估成本，不自动遍历其他图、追加参数回传、拟合旧四列或训练。','',
        '**质量仍Scott173/173、Wayne75/173；新目标响应和有限质量改善尚未知。**','',
        '[数学配方](prospective_negative_retained_Scott_math_only_v1.json) · [参考要求](required_full_reference_before_GPU_v1.json) · [完整设计](minimum_retained_Scott_two_case_response_design_v1.json) · [独立读回](independent_design_readback_v1.json) · [下一CPU准备范围](next_CPU_retained_Scott_pipeline_preparation_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(text))
    notice=('> **2026-10-20 E567单图双案例响应设计完成**：固定旧Scott图负归一化、完整双图参考先于GPU；旧native4伴随与新mixed5五项/精确证据投影分离，全部原保护保持。独立读回/平方根与实际物理下界核验通过；本轮0图数组读取/AD/GPU，质量173/75保持。拟议2JVP/0新VJP，下一仅CPU执行器实现预检。见[最小响应设计]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E567单图双案例响应设计完成' not in raw.decode('utf8'),'Fresh stage notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';add=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=add+raw
        else:
            index=raw.index(b'\n')+1;raw=raw[:index]+nl.encode()+add+raw[index:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-567 |' not in raw and raw.count(b'| E-566 |')==1,'Fresh ledger row')
    row=('| E-567 | 保留Scott单图最小双案例响应设计 | 单源负归一化/双旧图完整参考、旧4原生与新5混合表达式分离 | 原来源/平方根/本例物理下界/全保护独立复核；0图数组读取/AD/GPU | [响应设计](../'+NS+'/result_summary_zh.md) | 新mixed5响应/有限质量未知，质量173/75保持 | 下一仅CPU实现预检，拟议2JVP/0新VJP |')
    path.write_bytes(raw.replace(b'| E-566 |',(row+nl).encode('utf8')+b'| E-566 |',1))
    def command(args):
        result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(result.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);sources=[SOURCE,a.SOURCE]
    diff=command(['git','diff','--check','--']+DOCS+sources);e.require('broken links     : 0' in update['stdout'],'Workbench zero broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+sources
    a.save('post_delivery_check_v1.json',dict(status='PASS_E567_RETAINED_SCOTT_RESPONSE_DESIGN_DELIVERED',bindings=[e.binding(p) for p in files],
        independent_binding=verified,next_scope_binding=done['next_scope_binding'],workbench_update=update,workbench_check=check,diff_check=diff,
        arrays_or_maps_read=False,execution_entry_ready=False,training_admitted=False,manuscript_or_default_changed=False,**a.ZERO))
    print(json.dumps(dict(status='PASS_E567_DELIVERY',future_network_JVPs=2,future_parameter_VJPs=0,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
