"""Independently check the frozen common-gradient response recipe and publish it."""
from pathlib import Path
from fractions import Fraction as F
import json, math, struct, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e559_shared_gradient_response_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e559_shared_gradient_response_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done['design_binding'],done['formula_binding'],done['reference_binding'],done['next_scope_binding']]:e.check(b)
    e.require(not done['binary_open_attempts'] and done['CPU_seconds']<90 and done['CPU_peak_RSS_bytes']<2<<30,'Actual metadata-only mathematical design')
    design=e.read(done['design_binding']['path']);formula=e.read(done['formula_binding']['path']);reference=e.read(done['reference_binding']['path'])
    base=e.read(a.RUN+'/execution_plan_v1.json');summary=e.read(a.RUN+'/shared_current_parameter_information_summary_v1.json')
    seed=e.read(base['native4_seed_binding']['path']);seed_design=e.read(seed['design_binding']['path']);contract=e.read(base['joint_contract_binding']['path'])
    proof=e.read(design['original_four_row_obstruction_binding']['path']);registry=e.read(design['prior_three_column_registry_binding']['path'])
    original_paths={b['path'] for b in done['input_bindings']}|{done['design_binding']['path']}
    checked=[]
    for ns in ('logs/e558_shared_parameter_three_direction_span_20261020',a.RUN,'logs/e555_two_case_native4_output_cotangent_20261020'):
        receipt=e.read(ns+'/post_delivery_check_v1.json')
        for b in receipt['bindings']:
            if b['path'] in original_paths and Path(b['path']).suffix=='.json':e.check(b);checked.append(b)
    e.require(formula['ordered_source_rows']==[r['map_row'] for r in summary['case_maps']] and len(formula['ordered_source_rows'])==2,'Original two weighted case maps and fixed addition order')
    for row in formula['ordered_source_rows']:
        e.require(a.c.identity(a.c.plain(ROOT/row['binding']['path']))==row['identity'],'Source map identities preserved, no content reopen')
    n=formula['positive_frozen_Float64_normalizer'];norm=F(formula['squared_norm_of_actual_rounded_shared_covector'])
    lower=(F(math.nextafter(n,-math.inf))+F(n))/2;upper=(F(n)+F(math.nextafter(n,math.inf)))/2
    e.require(0<lower*lower<norm<upper*upper and struct.pack('<d',n).hex()==formula['normalizer_binary64_le_hex'], 'Exact rational midpoint-squared proof of the frozen nearest binary64 square root')
    expected_ideal=-(F(summary['products']['rounded_sum_norm2'])+F(summary['products']['rounded_sum_low']))/F(n)
    e.require(str(expected_ideal)==formula['ideal_unrounded_division_joint_pairing_exact'] and formula['ideal_pairing_is_not_measurement_or_admission'], 'Sum-rounding term preserved in ideal pairing, no replacement for actual reference')
    e.require(design['minimum_measurement']['future_network_JVPs']==2 and design['minimum_measurement']['future_parameter_VJPs']==0
        and design['minimum_measurement']['future_seed_output_AD_calls']==0 and design['minimum_measurement']['new_mathematical_orientation']==1,'Minimum measured column is exactly two same-direction case JVPs')
    e.require(design['original_AND_rows']==27168 and design['canonical_aliases']==84 and design['OR_groups']==14 and design['OR_alternatives']==27360,'Full original conjunctive and disjunctive obligations')
    support=[]
    for i,(inventory,checks,case,spec,case_seed,case_design,reg) in enumerate(zip(design['case_inventories'],design['case_checks'],contract['cases'],base['case_specs'],seed['cases'],seed_design['cases'],registry['cases'])):
        e.require(inventory['case_id']==checks['case_id']==case['case_id']==spec['case_id']==case_seed['case_id']==case_design['case_id']==reg['case_id'],'Case-local inputs/caps/seeds/reference identity')
        e.require(checks['native_terms']==case_design['primitive_terms'] and checks['prior_parameter_map_row']==summary['case_maps'][i]['map_row'], 'Own two native terms and actual parameter covector')
        e.require(inventory['own_generation_binding']==spec['generation_inputs_binding'] and inventory['own_scoring_only_binding']==spec['scoring_only_inputs_binding']
            and inventory['own_reference_binding']==spec['fixed_primal_reference_binding'] and inventory['all_previous_columns']==reg['columns'],'Own generation/GT/reference and all old3 columns retained')
        e.require(inventory['OR_alternatives']==sum(len(g['candidate_primitive_indices']) for g in case['OR7'])==13680
            and inventory['local_caps']==case['local_caps'] and len(checks['native_terms'])==2,'Complete OR/local protections and own two terms')
        for term in checks['native_terms']:
            support.append(term['support_index']);row=proof['support_rows'][term['support_index']]
            e.require(row['case_index']==i and row['metric']==term['key']
                and term['actual_signed_Float64_scalar_coefficient']==float(F(proof['proof_weights_exact'][term['support_index']])),'Original native4 coefficients unchanged and not applied twice')
        e.require(checks['native_violation_scalar']==case_seed['native_violation_scalar']
            and checks['linear_seed_dot_output']==case_seed['linear_seed_dot_current_output']
            and checks['native_violation_scalar']!=checks['linear_seed_dot_output'],'Keep each true native scalar distinct from linear q dot Y')
    e.require(sorted(support)==list(range(4)) and [c['current_quality_passed_native'] for c in design['case_inventories']]==[173,75], 'Every original support term and unchanged baseline')
    denied=set(design['GPU_input_policy']['CPU_only_or_GPU_denied_paths'])
    e.require(seed['array_binding']['path'] in denied and all(s['scoring_only_inputs_binding']['path'] in denied for s in base['case_specs'])
        and not denied&{s['fixed_primal_reference_binding']['path'] for s in base['case_specs']},'Seeds/GT CPU-only, own references verification allowed')
    for c in design['case_inventories']:
        e.require(c['own_context_binding']['path'] in denied,'Case scoring geometry context kept CPU-only')
    pipe=design['prospective_pipeline'];reserve=pipe['independent_readback_reserve_seconds']+pipe['cleanup_reserve_seconds']
    worker_total=sum(pipe['worker_seconds'].values());watch_total=sum(pipe['watchdog_seconds'].values())
    e.require(worker_total==2220 and watch_total+reserve==2670<pipe['owner_seconds']==3600 and reserve==300,'Reference-first work, all watchdogs and both final reserves fit one owner')
    e.require(reference['expected_full_read_bytes']==2496675584 and not reference['current_full_reference_executed']
        and not design['execution_entry_ready'] and not design['GPU_execution_started'],'Reference and GPU task not yet executed or ready')
    independent=a.save('independent_minimum_response_design_review_v1.json',dict(status='PASS_E559_MINIMUM_TWO_CASE_SHARED_GRADIENT_RESPONSE_DESIGN',
        design_binding=done['design_binding'],formula_binding=done['formula_binding'],reference_binding=done['reference_binding'],
        original_delivered_JSON_bindings_checked=checked,normalizer_verified_by_exact_rational_midpoint_squares=True,
        two_weighted_source_maps_and_no_second_weighting=True,future_required_reference_reads=2496675584,
        four_individual_terms_and_two_case_composites_retained=True,all_original_AND_rows=27168,OR_groups=14,OR_alternatives=27360,
        actual_future_rounded_direction_hash_and_pairings_still_unknown=True,total_watchdog_plus_reserve_seconds=2670,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    lines=['# E559：共享梯度信息的最小双案例响应设计', '',
        '**下一次最少只需两次真实JVP：Scott与Wayne各一次、同一固定E521点和同一拟议共享方向。无需重跑三旧列或追加参数回传。** 本轮只固定数学配方、参考与保护协议；方向尚未生成，GPU尚未启动。', '',
        '## 冻结数学配方', '',
        '两张已准入参数图分别来自Scott两项保护、Wayne两项误差的已加权输出余切，权重已经包含在图中，不能再次乘证明权重。保持552名称/形状和156042224坐标，先逐坐标Float64相加 `h = gScott + gWayne`，再按Float64执行 `d = (-h) / n`。源顺序固定Scott在前、Wayne在后。', '',
        '冻结正归一化常数 **{:.17g}**，由已保存合成平方范数的平方根得到，binary64字节固定；独立用精确有理数中点平方确认该平方根舍入。没有减去旧方向投影、重拟合权重或选择学习率/步长。'.format(n), '',
        '## GPU之前必须先取得真实参考', '',
        'CPU完整读取两张原图共2496675584字节，复核原始/命名哈希、共同布局、原路径/句柄身份和EOF。流式计算实际舍入的h与d，不导出完整合成图或方向文件；固定实际方向命名摘要。GPU临时方向必须复现同一摘要。', '',
        '分别稳定计算gScott·d、gWayne·d、h·d、相加舍入余项low·d、d·d和h·h，并确认 `gScott·d+gWayne·d = h·d+low·d` 的算术一致性。只有实际组合参考在声明算术界下明确为负，才启动GPU。', '',
        '不能直接把−sqrt(norm_h_squared)当成组合伴随参考：原生组合实际由两份参数协向量相加定义，h先有相加舍入，d又有除法舍入。当前理论负值只作数学检查，不能替代完整实测参考。每例的参考符号单独保留，不用总量覆盖。', '',
        '## 两案例必须分别核对什么', '',
        '- 两项自身原生条件分别导数配对，共四项；Scott仍为左手指10:20幅度、右臂接缝姿态，Wayne为other_face全段加速度、mouth_jaw内部速度。',
        '- 每例自身的固定q、独立解析q与两项加权原生响应；再核对两例联合组合伴随。沿用原数值预算，精确证明乘子、Float64权重残差、参数/输出乘积误差分别记录。',
        '- 每例13个原始数组逐字节/类型一致，9个切向数组及掩码、拼接、完整20帧生成历史保持；RK4/50/四窗口及原Float32噪声/时间特征路径保持。',
        '- 原173指标、42区域别名、5985原子物理量/11970侧、1440下限、Scott两项严格局部上界、每例7组OR/13680备选全部保持；共27168条AND、84别名、14组OR/27360备选。不选OR见证、不加科学容差。', '',
        '负组合导数不保证四个单项都下降，也不保证Scott其他保护通过。测量完成后才描述四单项、两个案例组合、联合组合及原精确证据新增列的投影；不能把解除了一个旧矛盾写作全合同可行或有限质量提升。', '',
        '## 固定执行设计与下一步', '',
        '| 顺序 | 工作上限 |', '|---|---:|', '| CPU完整双图参考 | 420秒 |', '| Scott GPU JVP / CPU复核 | 780 / 120秒 |',
        '| Wayne GPU JVP / CPU复核 | 780 / 120秒 |', '| 独立读回 / 清理保留 | 150 / 150秒 |', '| 共享owner | 3600秒 |', '',
        '全部阶段watchdog加保留时间合计2670秒，放入统一3600秒owner；CPU准备必须绑定并实际验收该参考先行方案的共享时钟/STOP/截止和原进程、Job、句柄清理。每例每网络800次原场调用，合计两次网络JVP、零次参数VJP。历史成本只作参考，不保证本次实际耗时。', '',
        '资源门槛保持：空闲显存10240MiB、可用主存16GiB、磁盘16GiB。未达标不消耗实际任务；失败停止并清理，不自动重试或追加批次。GPU只读取各自GT-free生成特征、用于比对的自身原参考及数学共享方向的两张源图；输出余切、GT、原生评分上下文、新旧JVP归档保留CPU专用，父CPU维持其完整性。GPU隔离必须在首次科学哈希前安装，并预检实际启动/末尾清单与完整拒绝集合，不写死拒绝数量。', '',
        '下一只在CPU实现并预检双源相加/归一化、完整参考先行及双例新列复核执行器。可用有限真实坐标和历史响应验算；本轮不打开参数图、输出数组或模型，不生成完整方向、参数点、系数或训练。质量仍Scott173/173、Wayne75/173。', '',
        '[完整测量设计](minimal_two_case_shared_gradient_response_design_v1.json) · [数学配方](prospective_negative_shared_gradient_math_only_v1.json) · [GPU前参考要求](required_reference_before_any_GPU_v1.json) · [独立设计复核](independent_minimum_response_design_review_v1.json) · [下一CPU执行器准备范围](next_CPU_shared_gradient_JVP_pipeline_preparation_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E559共享梯度最小双案例响应设计完成**：两源先Float64相加再负归一化，双图完整稳定参考先行；'
        '各自q/四原生/两个案例与联合伴随及全部原保护保持。拟议2JVP/0VJP、3600秒共享计划，未生成方向/未启动GPU。'
        '本轮0数组/图读取/0AD/0求解，质量173/75保持；下一仅CPU执行器实现与预检。见[响应设计]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E559共享梯度最小双案例响应设计完成' not in raw.decode('utf8'),'Fresh E559 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-559 |' not in raw and raw.count(b'| E-558 |')==1,'Fresh E559 experiment')
    row=('| E-559 | 共享梯度最小双例响应设计 | 两源舍入/归一化配方、完整参考先行、四项/双例/联合伴随 | '
        '精确平方根及原合同复核；拟议2JVP/0VJP，0图数组读取/0AD/GPU | [响应设计](../'+NS+'/result_summary_zh.md) | '
        '组合下降非四单项/全合同/有限改善，参考与方向未生成 | 下一CPU双源JVP执行器预检，不生成点/系数/训练 |')
    path.write_bytes(raw.replace(b'| E-558 |',(row+nl).encode('utf8')+b'| E-558 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE]);e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E559_SHARED_GRADIENT_MINIMUM_RESPONSE_DESIGN_DELIVERED',bindings=[e.binding(p) for p in files],
        independent_binding=independent,next_scope_binding=done['next_scope_binding'],new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,
        new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,training_admitted=False,
        manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E559_DELIVERY',future_network_JVPs=2,future_parameter_VJPs=0,new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
