"""JSON-only next-measurement design. Never materialize a parameter vector."""
from pathlib import Path
from decimal import Decimal,localcontext
from fractions import Fraction as F
import json,math,os,struct,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e549_current_gradient_response_design_20261020';OUT=ROOT/NS
PREV='logs/e548_current_parameter_span_information_20261020';RUN='logs/e547_current_native3_parameter_vjp_20261020'
SOURCE='assets/design_e549_current_gradient_response_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
read=lambda p:json.loads((ROOT/p).read_bytes())
bind=lambda p:c.snapshot(p)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh JSON-only measurement design');began=time.monotonic();binary_attempts=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).suffix.lower() in ('.bin','.npz','.npy','.tar','.pt','.pth'):
            binary_attempts.append(str(args[0]));raise RuntimeError('E549_NO_PARAMETER_MODEL_OR_ARRAY_CONTENT_OPEN')
    sys.addaudithook(audit)
    scope=read(PREV+'/next_CPU_information_to_single_response_design_scope_v1.json')
    for b in scope['input_bindings']:c.require(bind(b['path'])==b,'Bound CPU information input '+b['path'])
    info=read(scope['input_bindings'][0]['path']);base=read(RUN+'/execution_plan_v1.json');gpu=read(RUN+'/Wayne_GPU/GPU_worker_result_v1.json')
    current=read(RUN+'/current_parameter_information_summary_v1.json');seed=read(base['native3_seed_binding']['path'])
    packet=read(seed['scalar_packet_binding']['path']);joint=read(base['joint_contract_binding']['path'])
    for binding in (base['native3_seed_binding'],seed['scalar_packet_binding'],base['joint_contract_binding'],base['response_numeric_binding']):
        c.require(bind(binding['path'])==binding,'Original small scientific design binding '+binding['path'])
    c.require(current['gradient_nonzero'] and F(info['saved_outside_span_squared_norm_lower_exact'])>0
        and current['fixed_point_state_hash']==seed['fixed_point_state_hash']==joint['fixed_diagnostic_point_state_hash']==base['expected_point_state_hashes']['fixed_E521'], 'Admitted current same-point information only')
    c.require(gpu['map_row']['binding']==current['full_gradient_map_binding'] and c.identity(c.plain(ROOT/gpu['map_row']['binding']['path']))==gpu['map_row']['identity'], 'Original admitted gradient identity; no content read')
    cases=joint['cases'];specs=base['case_specs'];c.require(len(cases)==len(specs)==2 and [x['case_id'] for x in cases]==[x['case_id'] for x in specs],'Both exact development cases')
    c.require(cases[1]['case_id']==seed['case_id']==packet['case_id'] and len(cases[0]['local_caps'])==2 and not cases[1]['local_caps'],'Wayne composite only; original stricter Scott caps retained')
    inventories=[]
    for case,spec in zip(cases,specs):
        condition=spec['condition_case']
        c.require(case['scientific_tolerance']==0 and case['GT_used_only_for_offline_scoring']
            and condition['initial_history']=='empty_mask' and condition['mode']=='cold_start'
            and condition.get('GT_prefixes_authorized',False)==False
            and set(spec['generation_field_keys'])<=set(('audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std')),
            'Original empty cold prefix, actual generation-field contract and zero scientific tolerance')
        c.require((len(case['native173']),len(case['canonical42']),len(case['physical_primitives']),len(case['floor1440']),len(case['OR7']))==(173,42,5985,1440,7),'Every original native/physical/floor/OR obligation')
        alternatives=sum(len(group['candidate_primitive_indices']) for group in case['OR7']);c.require(alternatives==13680,'All original OR alternatives, no chosen witness')
        saved=read(case['saved_native_values_binding']['path'])
        c.require(bind(case['saved_native_values_binding']['path'])==case['saved_native_values_binding'],'Original own saved native values')
        native=saved['native']['profiles']['fixed_candidate'] if 'native' in saved else saved['native_profile']
        passed=sum(native[r['metric']]<=r['cap'] for r in case['native173'])
        inventories.append(dict(case_id=case['case_id'],native_count=173,canonical_alias_count=42,physical_primitives=5985,physical_sides=11970,
            floor_count=1440,local_caps=case['local_caps'],OR_groups=7,OR_alternatives=alternatives,
            own_generation_binding=spec['generation_inputs_binding'],own_scoring_only_binding=spec['scoring_only_inputs_binding'],
            own_fixed_E521_reference_binding=spec['fixed_primal_reference_binding'],own_native_context_binding=spec['native_expression_context_binding'],
            current_quality_passed_native=passed,derivative_sign_alone_not_finite_acceptance=True))
    c.require([x['current_quality_passed_native'] for x in inventories]==[173,75],'Original saved case decisions unchanged')
    necessary=346+23940+2880+2;c.require(necessary==27168,'All necessary AND obligations, aliases not double-counted')
    guards={r['metric']:r for r in cases[1]['native173']};terms=packet['primitive_terms'];c.require(len(terms)==3,'Only original three native scalar terms')
    for term in terms:c.require(term['key'] in guards and term['native_cap']==guards[term['key']]['cap'],'Each native term uses own Wayne cap')
    norm2=current['stable_squared_norm']
    with localcontext() as context:
        context.prec=100;norm_decimal=Decimal.from_float(norm2).sqrt();normalizer=float(norm_decimal)
    c.require(math.isfinite(normalizer) and normalizer>0 and normalizer==math.sqrt(norm2),'Independent Decimal100 and binary64 sqrt agree')
    formula=dict(status='MATH_ONLY_NO_DIRECTION_TENSOR_OR_FILE',source_current_gradient_row=gpu['map_row'],
        fixed_point_state_hash=current['fixed_point_state_hash'],source_case_id=seed['case_id'],raw_map_tensors=552,raw_map_coordinates=156042224,
        raw_gradient_squared_norm=norm2,positive_frozen_binary64_normalizer=normalizer,normalizer_binary64_le_hex=struct.pack('<d',normalizer).hex(),
        Decimal100_sqrt_of_saved_binary64_norm2=str(norm_decimal),prospective_sign=-1,
        actual_future_coordinate_recipe='IEEE754 binary64 divide(unary_minus(raw_gradient_coordinate), frozen_positive_normalizer), in original552-name/shape/offset order',
        no_projection_subtraction=True,no_old_direction_refit=True,no_parameter_step_or_learning_rate=True,
        theoretical_self_pairing=-norm2/normalizer,theoretical_self_pairing_is_not_measurement=True,
        future_required_reference='Stream original full g; compute stable g dot actual rounded (-g)/normalizer and actual rounded named digest before any GPU launch. Never admit from -sqrt(norm2) alone.',
        old_direction_correlations_not_replacement_for_native_or_Scott_responses=True,new_parameter_directions_created_this_stage=0)
    rules=read(base['response_numeric_binding']['path'])
    numerical=dict(original_rules_binding=base['response_numeric_binding'],self_adjoint_abs=rules['slope_abs'],self_adjoint_rel=rules['slope_rel'],
        self_adjoint_limit_formula='Original slope_abs + slope_rel*abs(full stable actual g dot rounded d reference) + stable CPU product arithmetic allowance + explicitly recorded output-product summation allowance.',
        native_response_limit_formula='Original slope_abs+slope_rel*abs(independent current native response), separately for all original plus/minus expressions.',
        native3_composite_limit_formula='Sum abs(actual frozen Float64 coefficient_i)*(original slope_abs+slope_rel*abs(native_i response)), plus recorded serialized q versus independent q product and summation allowances. No ideal-zero substitution or post-capture retuning.',
        output_coordinate_abs=1e-10,output_coordinate_rel=1e-8,scientific_tolerance=0,
        numerical_consistency_not_true_network_derivative_error_enclosure=True)
    checks=dict(Wayne=dict(required_parameter_adjoint='Stable original E547 g dot actual rounded prospective direction versus saved E545 q dot new current JVP.',
        native3_checks='For each original native term compare original full173 response extraction against independent output-cotangent pairing. Preserve true native amplitude abs and original seam3x24 entries; no energy surrogate.',
        composite_checks='Compare actual saved q dot tangent, independent analytic q dot tangent, and weighted native responses with explicitly propagated existing budgets. Do not replace actual serialized q by ideal certificate cancellation.',
        native3_terms=terms,output_seed_binding=base['native3_seed_binding'],output_array_binding=base['native3_array_binding'],linear_seed_scalar=seed['linear_seed_dot_current_output'],native_violation_scalar=seed['native3_violation_scalar']),
        Scott=dict(required='All own173/native/5985 primitives/11970 sides/1440 floors/two stricter local caps/7 OR groups and13680 alternatives; both derivative orientations.',
        no_Wayne_seed_or_caps_transferred=True,no_independent_Scott_network_VJP_claim=True),
        both=dict(primal='All13 current E521 arrays byte/dtype exact for each own case; preserve Float32 first empty prefix and later Float64 history.',
        tangent='All9 tangent arrays, original20-frame known-prefix recurrence, masks and60-frame stitching;800 fields per network per case.',
        output_geometry='Existing Torch forward output geometry and independent analytic SO3/face geometry, all173 plus/minus and5985 responses; these share one network JVP, not two independent parameter derivatives.',
        numeric_binding=base['response_numeric_binding'],scientific_tolerance=0,original_branch_context_and_OR_alternatives_retained=True),numerical=numerical)
    denied=sorted(set(base['GPU_forbidden_scoring_and_old_outputs'])|{base['native3_array_binding']['path'],RUN+'/Wayne_GPU/checkpoint_primal_and_seed_v1.npz'})
    costs=[bind('logs/e538_strict_common_anchor_direction01_20261020/'+phase+'/GPU_worker_result_v1.json') for phase in ('Scott_GPU','Wayne_GPU')]
    design=dict(status='CPU_ONLY_MINIMAL_SAME_DIRECTION_TWO_CASE_RESPONSE_DESIGN',parameter_formula=formula,required_checks=checks,
        input_information_bindings=scope['input_bindings'],case_inventories=inventories,original_joint_contract_binding=base['joint_contract_binding'],
        original_AND_rows=necessary,original_aliases=84,original_OR_groups=14,original_OR_alternatives=27360,
        minimal_measurement=dict(new_mathematical_orientation=1,future_network_JVPs=2,future_parameter_VJPs=0,
            future_cases=[x['case_id'] for x in cases],why_two='Wayne-only cannot observe erosion of passed Scott protections. Use exactly same original rounded vector and unchanged E521 in both cases. No other cases or rerun old direction0/1.'),
        GPU_input_policy=dict(generation='Own case_features from GT-free generation archive only; original E521 reference is verification only.',
            additionally_CPU_only_or_GPU_denied_paths=denied,
            q_and_native_geometry_stay_CPU_only=True,shared_source_map_only_new_GPU_binary_material=gpu['map_row']['binding'],
            install_denied_audit_before_scientific_GPU_hashes=True,
            required_CPU_preflight='Exercise every actual GPU startup/postcheck path and exact declared denied set; derive count from set, never a fixed numeric count. Parent preserves all CPU-only integrity bindings before/after GPU.'),
        prospective_pipeline=dict(order=['CPU_full_stable_reference','Scott_GPU_JVP','Scott_CPU_full_response','Wayne_GPU_JVP','Wayne_CPU_full_response_and_native3_adjoint','parent_independent_readback_and_cleanup'],
            owner_seconds=2700,worker_seconds={'reference':180,'Scott_GPU':780,'Scott_CPU':120,'Wayne_GPU':780,'Wayne_CPU':120},
            watchdog_seconds={'reference':210,'Scott_GPU':810,'Scott_CPU':150,'Wayne_GPU':810,'Wayne_CPU':150},
            independent_readback_reserve_seconds=150,cleanup_reserve_seconds=120,
            required_actual_clock='A single2700-second monotonic descriptor shared by parent and children; validate2700 and real STOP/deadline before launch, never inherit an unchecked2100-second assertion.',
            minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30,
            actual_cost_bindings=costs,cost_is_not_guarantee=True,automatic_retries=0,resource_preflight_does_not_consume_case=True),
        decision_sequence=['First admit protocol/adjoints/restoration and original resource closure, or preserve stop.','Then describe native3 individual versus aggregate responses and all Scott protections, with raw signs distinguished from finite acceptance.','Only after full two-case column admission may a later scoped CPU stage examine information and joint first-order feasibility. No finite radius, coefficients, candidate point or training now.'],
        current_execution_entry_ready=False,current_GPU_execution_authorized_by_this_design=False,new_GPU_calls=0,new_AD_calls=0,
        new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_correction_coefficients=0,optimizer_updates=0,training_admitted=False)
    finish(scope,base,gpu,design,binary_attempts,began)


def finish(scope,base,gpu,design,binary_attempts,began):
    pipe=design['prospective_pipeline'];watch=pipe['watchdog_seconds'];reserve=pipe['independent_readback_reserve_seconds']+pipe['cleanup_reserve_seconds']
    c.require(sum(watch.values())+reserve==2400 and sum(pipe['worker_seconds'].values())+reserve<=pipe['owner_seconds']==2700,'All future phases, readback and cleanup fit one shared owner')
    c.require(design['minimal_measurement']['future_network_JVPs']==2 and design['minimal_measurement']['future_parameter_VJPs']==0
        and design['new_parameter_directions']==design['new_GPU_calls']==design['new_AD_calls']==0,'Math-only current stage and exact minimal pair')
    c.require(design['required_checks']['Wayne']['linear_seed_scalar']!=design['required_checks']['Wayne']['native_violation_scalar'],'Keep distinct linear q seed and nonlinear native scalar')
    c.framework_free();c.require(not binary_attempts and time.monotonic()-began<60,'JSON-only CPU design60s/no binary open')
    OUT.mkdir();db=save('minimal_two_case_current_gradient_response_design_v1.json',design)
    formula=save('prospective_negative_current_gradient_math_only_v1.json',design['parameter_formula'])
    check=save('independent_design_review_v1.json',dict(status='PASS_E549_CPU_ONLY_MINIMAL_RESPONSE_DESIGN',design_binding=db,
        math_only_formula_binding=formula,contract_binding=base['joint_contract_binding'],
        each_case_exact173_native5985_primitive11970_side1440_floor7_OR13680_alternatives=True,
        all_joint_AND_rows=design['original_AND_rows'],all_local_caps=2,all_canonical_aliases=84,
        fixed_current_point_and_source_gradient_bound=True,Decimal100_and_binary64_normalizer_agree=True,
        reference_before_any_GPU_required=True,all_cpu_only_bindings_parent_integrity_required=True,
        exact_denied_set_not_hardcoded_count_required=True,whole_phase_watchdog_plus_reserves=2400,proposed_owner_seconds=2700,
        no_parameter_checkpoint_or_array_content_open=True,no_parameter_vector_materialized=True,
        current_quality_native_counts=[x['current_quality_passed_native'] for x in design['case_inventories']],
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solver_calls=0,
        new_correction_coefficients=0,optimizer_updates=0,CPU_design_seconds=time.monotonic()-began))
    sources=[SOURCE,'assets/common_anchor_direction01_e537_v1.py','assets/execute_e538_strict_common_anchor_direction01_v1.py',
        'assets/case_response_e530_v1.py','assets/current_native3_parameter_review_e546_v1.py','assets/stable_parameter_dot_e406_r2_v1.py']
    next_scope=save('next_CPU_current_gradient_JVP_preparation_scope_v1.json',dict(status='CPU_ONLY_PREPARE_ONE_CURRENT_GRADIENT_TWO_CASE_RESPONSE_PIPELINE',
        input_bindings=[db,formula,check,bind(RUN+'/execution_plan_v1.json'),bind(RUN+'/Wayne_GPU/GPU_worker_result_v1.json'),
            bind(base['native3_seed_binding']['path']),bind(base['direction_catalog_binding']['path'])]+[bind(p) for p in sources],
        scope='CPU-only implement/preflight the fixed mathematical current-negative-native3-gradient JVP adapter and one reference-first two-case pipeline. Preserve exact E521 constructor and existing full-history RK4/noise/time forward AD body. Define shared normalization with raw-gradient named SHA and actual rounded named digest, stable g-dot-d reference before any later GPU phase, Wayne saved-q/native3 checks and both full case contracts. Preparation may test bounded actual input coordinates and historical real-record responses; do not construct/export a full new parameter direction, scan/materialize a new candidate point, run full reference or model/GPU/AD, solve or train. Exercise actual GPU startup/postcheck file lists and every declared CPU-only denial; parent preserves all original integrities. Freeze and actually test2700-second shared descriptor/real STOP/deadline and original native cleanup. No mock replacement of real modules, no automatic execution or retry.',
        future_shared_owner_seconds=2700,maximum_future_network_JVPs=2,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,
        new_parameter_points=0,new_solver_calls=0,new_correction_coefficients=0,optimizer_updates=0,automatic_GPU_execution=False))
    normal=design['parameter_formula']['positive_frozen_binary64_normalizer']
    report=['# E549：如何检验新增梯度信息是否有用','',
        '**已固定最少的下一次测量：同一当前参数点、同一数学候选方向，对 Scott 和 Wayne 各做一次完整历史 JVP。** 本轮只读取JSON与源码，没有打开参数图、模型或数组，没有构造方向张量/文件、参数点、GPU、AD或求解。','',
        '只测Wayne无法回答是否侵蚀已通过的Scott。两例必须使用同一候选数学定义，保留各自输入、目标、门槛与上下文；不扩大到其他案例，也不重跑方向0/1。','',
        '## 数学候选与首要真实性检查','',
        '候选只在数学上定义为当前native3完整参数梯度的负归一化向量。冻结正归一化常数为{:.17g}，其binary64字节另存；不减旧方向投影、不重新拟合、不设学习率或步长。当前尚未生成该向量。'.format(normal),'',
        '后续任何GPU启动之前，CPU必须完整流式读取原梯度图，计算真实舍入后的 `g·((-g)/c)`，并固定原名/形状/坐标顺序下的方向摘要。GPU必须复现相同舍入字节。理论值{:.12g}只是检查量，不能替代该实测参考。'.format(design['parameter_formula']['theoretical_self_pairing']),'',
        'Wayne测得的新输出JVP要同时通过：固定余切q的参数伴随；独立解析余切配对；三个原生条件分别的导数配对；以及原173项与全部物理保护。使用真实幅度绝对误差、原3×24面部速度接缝；不以能量替代原生幅度，不用理想证明零值代替序列化余切。','',
        'Scott没有当前这张组合梯度的独立网络VJP参考，不能虚构或搬Wayne余切。Scott完整原指标与解析输出几何仍须核对，检查同一方向如何消耗原有保护余量。输出几何两路复核共享一个网络JVP，不宣称独立参数导数。','',
        '## 原合同与隔离','',
        '保留27168个原AND义务、84区域别名、14个OR组/27360备选，以及Scott两项更严格局部上界；不选择OR见证，不删失败条件，不加科学容差。两例各自13个当前原始数组必须逐字节/类型一致，保留完整20帧生成历史和原9个切向数组。','',
        'GPU生成只取各自GT-free特征，当前起点归档只用于核对。评分GT、输出余切及新旧JVP归档由CPU读取；所有禁读绑定的完整性由父CPU在GPU前后保留。预检必须复放实际启动/末尾读取清单，并按真实禁读集合验收，避免再次写死数量。','',
        '## 执行准备边界','',
        '拟定顺序为CPU稳定参考→Scott GPU/CPU→Wayne GPU/CPU→独立读回和清理；每例每网络800次场调用，后续合计2次JVP、0次参数VJP。建议共享45分钟上限，全部阶段watchdog加独立读回和清理共40分钟；这只是未来执行方案，本轮没有启动。新共享2700秒时钟必须真实跨进程验收，不能直接沿用旧2100秒断言。','',
        '原资源门槛保留：空闲显存10240MiB、可用主存16GiB、磁盘16GiB；未达标不消费任务。阶段失败须停止并关闭原进程/Job/句柄，不自动重试。数值一致性预算按原规则预先固定，不将其当真实网络导数严格误差界。','',
        '下一只在CPU实现并预检上述执行器，允许有限原坐标/真实历史记录验证；不生成完整方向，不运行完整参考或GPU/模型/AD，不求修正系数。当前质量仍Scott173/173、Wayne75/173，新增信息尚未转化为质量提升。','',
        '[完整测量设计](minimal_two_case_current_gradient_response_design_v1.json) · [数学定义](prospective_negative_current_gradient_math_only_v1.json) · [独立设计检查](independent_design_review_v1.json) · [下一CPU准备](next_CPU_current_gradient_JVP_preparation_scope_v1.json)','']
    with (OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    publish(next_scope,check)


def publish(next_scope,check_binding):
    notice=('> **2026-10-20 E549新增信息的最小响应设计完成**：同E521数学负梯度方向需Scott/Wayne各一JVP；CPU稳定舍入参考先行、Wayne固定q/三原生伴随及双例完整原合同保持。'
        '45分钟共享计划待实际时钟验收；本轮JSON/源码只读，0参数图内容/0完整方向/0GPU/0AD/0求解。下一仅CPU执行器准备，质量173/75保持。见[测量设计]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E549新增信息的最小响应设计完成' not in raw.decode('utf8'),'Fresh E549 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    c.require(b'| E-549 |' not in raw and raw.count(b'| E-548 |')==1,'Fresh E549 row')
    row=('| E-549 | 当前新增信息的最小双案例响应设计 | 数学负梯度/稳定参考先行/两案例原合同/45分钟共享计划 | '
        '设计检查通过；JSON源码只读，无方向张量/图内容/AD/GPU | [测量设计](../'+NS+'/result_summary_zh.md) | '
        '理论下降非实测，Scott保护/有限质量仍未知 | 下一仅CPU真实执行器与时钟/边界验收 |')
    path.write_bytes(raw.replace(b'| E-548 |',(row+nl).encode('utf8')+b'| E-548 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS)
    c.require('broken links     : 0' in update['stdout'],'No broken links')
    c.framework_free()
    files=[p.relative_to(ROOT).as_posix() for p in sorted(OUT.rglob('*')) if p.is_file()]+[SOURCE]+DOCS
    save('post_delivery_check_v1.json',dict(status='PASS_E549_MINIMAL_TWO_CASE_RESPONSE_DESIGN_DELIVERED',bindings=[bind(p) for p in files],
        independent_design_review_binding=check_binding,next_scope_binding=next_scope,no_parameter_checkpoint_or_array_content_open=True,
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_solver_calls=0,new_correction_coefficients=0,
        optimizer_updates=0,actual_execution_entry_ready=False,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E549_DESIGN_DELIVERY',future_minimum_network_JVPs=2,new_GPU_calls=0,new_AD_calls=0,
        full_direction_materialized=False,broken_links=0)))


if __name__=='__main__':main()
