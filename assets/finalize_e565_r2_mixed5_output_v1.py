"""Admit the repaired one-call CPU mixed5 outputs after independent original readback."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e565_two_case_mixed5_cotangent_r2_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS=p.NS;SOURCE='assets/finalize_e565_r2_mixed5_output_v1.py'
ORIGINAL='logs/e565_two_case_mixed5_output_cotangent_20261020'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/CPU_plan_v1.json');token=p.read(NS+'/run_consumed_v1.json')
    p.check(token['plan_binding'])
    for b in plan['input_bindings']:p.check(b)
    need=p.c.require
    need(out['status']=='COMPLETE_TWO_CASE_MIXED5_OUTPUT_AD_AND_INDEPENDENT_READBACK' and not out['errors'] and out['resources_closed']
        and out['owned_phases']==2 and out['CPU_output_AD_calls']==1 and out['owner_seconds']<180,'Complete repaired named attempt with one CPU output AD')
    need(token['owner_deadline_ns']-token['owner_start_ns']==180*10**9,'Actual single180-second monotonic owner')
    consumed=p.read(NS+'/output_AD_call_consumed_v1.json');need(consumed['actual_call_index']==consumed['maximum_calls']==1
        and consumed['input_output_leaves']==2 and consumed['owner_nonce']==token['nonce'],'Original named R2 one-call consumption')
    original=p.read(ORIGINAL+'/actual_outcome_v1.json');old_receipt=p.read(ORIGINAL+'/post_delivery_check_v1.json')
    need(original['status']=='STOP_CPU_MIXED5_NO_RETRY' and original['CPU_output_AD_calls']==1 and not old_receipt['original_seed_admitted'],'Original failed task preserved, not silently rewritten as successful')
    for b in old_receipt['bindings']:
        if b['path'].startswith(ORIGINAL+'/'):p.check(b)
    exits=[]
    for folder,phases in ((p.PREP,('STOP','DEADLINE','ARCHIVE','NUMERIC')),(NS,('AD','READBACK'))):
        for phase in phases:
            row=p.read(folder+'/'+phase+'_owned_outcome_v1.json');need(not row['errors'] and row['resources_closed'] and p.closed(row['owned_cleanup']),'Every current original process/Job/physical handle closed')
            proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(dict(phase=phase,**not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))))
    worker=p.read(NS+'/CPU_worker_result_v1.json')
    for name in ('seed_binding','array_binding'):p.check(worker[name])
    capture=p.read(NS+'/unadmitted_output_AD_capture_v1.json');need(capture['array_binding']==worker['array_binding'] and not capture['postchecks_complete'],'Admitted bytes are original immediate provisional capture, never a recomputed archive')
    seed=p.read(worker['seed_binding']['path']);review=p.read(NS+'/independent_arrays_and_pairs_readback_v1.json');design=p.read(plan['design_binding']['path']);rules=plan['numeric_rules']
    need(worker['CPU_output_AD_calls']==seed['CPU_output_AD_calls']==1 and review['CPU_output_AD_calls']==0 and not review['Torch_imported']
        and review['original_primal_arrays_byte_exact']==104 and review['complete_tangent_arrays_validated']==72,'Fresh no-Torch independent entire capture/array readback')
    need(seed['fixed_point_state_hash']==design['fixed_point_state_hash'] and seed['full_shared_parameter_gradient_unknown'],'Same unchanged E521; no parameter-gradient claim')
    count=0;pair_count=0
    for case,actual,independent in zip(design['cases'],seed['cases'],review['cases']):
        need(actual['case_id']==independent['case_id']==case['case_id'] and actual['coordinate_count']==independent['coordinate_count']==11520,'Own original two-case output coordinates')
        need(actual['composite_JVP_pairs']==independent['composite_JVP_pairs'] and actual['primitive_JVP_pairs']==independent['primitive_JVP_pairs']
            and actual['maximum_coordinate_error']==independent['maximum_coordinate_error']
            and actual['maximum_coordinate_error_over_limit']==independent['maximum_coordinate_error_over_limit']<1,'Independent pairs and all coordinate checks agree')
        expected_pairs=len(case['primitive_terms'])*4;need(len(actual['primitive_JVP_pairs'])==expected_pairs
            and all(x['error']<=x['numeric_limit'] for x in actual['primitive_JVP_pairs']),'All20 original single-term directional products')
        need(len(actual['value_checks'])==len(case['primitive_terms']) and all(abs(x['torch']-x['expected'])<=x['numeric_limit']
            and abs(x['independent']-x['expected'])<=x['numeric_limit'] for x in actual['value_checks']),'All five actual original values and bounds')
        need(not actual['no_rotation_logs'] and actual['minimum_principal_log_pi_gap']>1e-8,'Both actual SO3 packets retain finite principal-log margin')
        for pair,want in zip(actual['composite_JVP_pairs'],case['Float64_case_four_JVP_moments_exact']):
            need(pair['expected_exact']==want and max(abs(float(F(pair['output_AD_exact_product'])-F(want))),
                abs(float(F(pair['independent_exact_product'])-F(want))))<=pair['numeric_limit'],'All eight own-case exact rounded-weight expectations')
        need(abs(actual['mixed_violation_scalar']-float(F(case['Float64_case_violation_exact'])))<=rules['value_abs']+rules['value_rel']*abs(actual['mixed_violation_scalar']), 'Original own mixed scalar')
        count+=len(case['primitive_terms']);pair_count+=expected_pairs
    need(count==5 and pair_count==20 and len(seed['combined_JVP_pairs'])==4 and seed['combined_JVP_pairs']==review['combined_JVP_pairs'],'All four shared products independently identical')
    for j,pair in enumerate(seed['combined_JVP_pairs']):
        want=design['expected_combined_four_JVP_products_exact'][j]
        need(pair['expected_exact']==want and max(abs(float(F(pair['output_AD_exact_product'])-F(want))),
            abs(float(F(pair['independent_exact_product'])-F(want))))<=pair['numeric_limit'],'Original four combined residuals kept, not filled zero')
    need(abs(seed['joint_mixed_violation_scalar']-float(F(design['expected_joint_violation_exact'])))<rules['value_abs']
        and seed['joint_linear_seed_dot_output']==math.fsum(r['linear_seed_dot_current_output'] for r in seed['cases']),'Keep true mixed violation separate from linear q dot Y')
    witness=seed['actual_output_support_witness'];need(witness==review['actual_output_support_witness'] and witness['actual_output_support_novelty_passed']
        and witness['old_Scott_facial_block_zero'] and witness['coordinate']==1912 and witness['actual_coordinate']>witness['coordinate_limit']
        and witness['actual_coordinate']==witness['expected_Float64_coordinate'] and witness['parameter_information_still_unknown'],'Actual resolved new output coordinate; no promotion to parameter novelty')
    save=lambda name,value:p.save(p.OUT,name,value)
    verified=save('independent_delivery_and_original_resource_review_v1.json',dict(status='PASS_E565_R2_MIXED_OUTPUT_COTANGENTS_ADMITTED',
        seed_binding=worker['seed_binding'],array_binding=worker['array_binding'],immediate_capture_binding=p.bind(NS+'/unadmitted_output_AD_capture_v1.json'),
        independent_array_readback_binding=p.bind(NS+'/independent_arrays_and_pairs_readback_v1.json'),output_coordinates=23040,mixed_value_checks=5,
        individual_primitive_JVP_pairs=20,own_case_composite_pairs=8,combined_pairs=4,original_primal_arrays_byte_exact=104,tangent_arrays_validated=72,
        actual_output_support_witness=witness,original_process_exit_facts=exits,original_failed_attempt_preserved=True,
        exactly_one_joint_CPU_output_AD_in_this_named_revision=True,new_GPU_calls=0,new_parameter_VJPs=0,full_shared_parameter_gradient_unknown=True))
    next_scope=save('next_CPU_parameter_information_benefit_cost_scope_v1.json',dict(status='CPU_ONLY_ADMITTED_OUTPUT_INFORMATION_BENEFIT_COST_ASSESSMENT',
        input_bindings=[worker['seed_binding'],verified,p.bind(NS+'/independent_arrays_and_pairs_readback_v1.json'),plan['design_binding'],
            p.bind('logs/e564_mixed_certificate_information_design_20261020/existing_information_costs_and_stop_gates_v1.json'),
            p.bind('logs/e563_four_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'),
            p.bind('logs/e561_shared_gradient_two_case_response_20261020/saved_four_column_two_case_response_registry_v1.json')],
        scope='CPU-only JSON/source assess genuinely admitted mixed5 output novelty, all four historical pairings, parameter-information question still unresolved, existing same-point map/seed inventory and measured acquisition costs. Decide smallest useful next information design or stop; do not automatically prepare/execute another gradient batch. Preserve own variable2/3 term scalar versus linear q dot Y, lower-bound negative sign and original all-native/physical/floor/local/OR constraints. Output-space novelty does not imply nonzero/new shared parameter gradient or finite quality. This assessment performs no arrays/maps/model/output AD/parameter AD/GPU, solver, correction direction/point/coefficients/step, training, new case or retry.',
        new_GPU_calls=0,new_AD_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    lines=['# E565 r2：五混合条件真实CPU输出求导完成','',
        '**修复版的一次真实CPU双输出求导、立即捕获、全部原始配对与独立无Torch读回已完成。两个案例的完整输出种子已保存并准入；没有启动GPU或参数回传。** 原E565失败记录及一次调用计数保留，本次是独立命名r2的一次调用。','',
        '## 实际核验结果','',
        '| 检查 | 结果 |','|---|---|','| 输出求导 | 本次1调用，2个独立CPU输出叶子 |',
        '| 完整输出梯度 | 23040坐标，独立解析转置逐项一致 |','| 五条件/四旧方向 | 5真实值、20单项、8自身组合、4联合配对均通过 |',
        '| 原始捕获 | 104个原始数组逐字节一致、72个切向/历史数组验证 |','| 独立复核 | 新CPU进程无Torch、无AD，重算解析梯度并读回归档 |','',
        '| 案例 | 坐标最大绝对差 | 输出梯度平方范数 | 混合违约标量 | 线性q·Y |','|---|---:|---:|---:|---:|']
    for label,r in zip(('Scott','Wayne'),seed['cases']):lines.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(label,r['maximum_coordinate_error'],r['cotangent_squared_norm'],r['mixed_violation_scalar'],r['linear_seed_dot_current_output']))
    lines+=['','## 新输出信号已实际核验','',
        'Scott第9帧mouthSmileLeft对应扁平输出坐标1912。旧已准入Scott种子的整个面部块实测为0；已登记Wayne专属种子在Scott块按定义为0。新实际余切该坐标为 **{:.15g}**，与自身face_std×冻结正系数相同，原坐标一致性限约{:.12g}；无Torch独立读回再次通过。'.format(witness['actual_coordinate'],witness['coordinate_limit']),
        '因此新保存输出种子确有已登记旧输出种子空间之外的分量。该结论只在输出空间成立；网络转置仍可能使参数梯度消失、抵消或落回已有信息。当前没有新的参数梯度、方向或质量改善结论。','',
        '角jerk保持原Log/dt再两次差分的物理定义及48×18向量均值；Scott max活动点和绝对值分支核验；Wayne实际物理下界与负系数保持，没有套用旧模板界限。每例2/3项及四个方向使用自身数据/原门槛。精确证明零、Float64舍入残差和实测配对分开记录，不把数值一致性限当作真实网络导数误差界。',
        '真实混合违约标量与线性q·Y不同。任何未来参数回传都必须使用本例分离GT的固定输出种子及实际线性参考，而不能拿混合违约标量充当q·Y。','',
        '## 成本、资源及后续范围','',
        '本次共享owner用时{:.3f}秒，AD进程峰值主存{:.2f}MiB，输出归档{}字节。立即写出的未准入捕获与最后已准入归档SHA相同；后续才完成数值、独立读回和资源准入。4个修复版预检进程、实际AD和读回进程共6组原进程/Job/物理句柄均关闭，并独立确认退出。'.format(out['owner_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20),worker['array_binding']['bytes']),
        '下一步仅CPU评估已确认的输出新信号是否值得采集共享参数信息，结合已保存四列配对、已有同点信息和真实历史成本决定最小检查或停止。当前不自动准备或启动新的GPU梯度批次。',
        '**本次0GPU、0参数VJP、0新参数方向/点、0更新。质量仍Scott173/173、Wayne75/173；输出导数核验完成不等于有限质量提升。**','',
        '[已准入输出种子](admitted_two_case_mixed5_output_seeds_v1.json) · [独立无Torch读回](independent_arrays_and_pairs_readback_v1.json) · [交付及资源复核](independent_delivery_and_original_resource_review_v1.json) · [下一CPU收益成本范围](next_CPU_parameter_information_benefit_cost_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E565r2五混合条件CPU输出求导完成**：本次一次双叶AD、23040坐标/五值20单项8自身4联合配对及无Torch读回通过；104原数组/72切向保持。'
        '新Scott嘴角余切0.00108329已实测、旧输出种子该块为0；仅输出空间新信息。原失败保留，6组本次原资源闭；0GPU/参数VJP/更新，质量173/75保持。下一仅CPU参数信息收益成本评估。见[真实结果]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();need('E565r2五混合条件CPU输出求导完成' not in raw.decode('utf8'),'Fresh E565r2 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    need(b'| E-565r2 |' not in raw and raw.count(b'| E-565 |')==1,'Fresh E565r2 ledger row')
    row=('| E-565r2 | 五混合条件真实CPU输出AD修复版 | 本次1双叶AD/即时捕获/独立无Torch读回 | 23040坐标、5值20单项8自身4联合通过；嘴角输出新分量实测、6原资源闭 | '
        '[真实结果](../'+NS+'/result_summary_zh.md) | 输出新分量不代表参数信息或有限质量；原失败记录保留 | 下一仅CPU收益成本评估，不自动GPU/梯度批次 |')
    path.write_bytes(raw.replace(b'| E-565 |',(row+nl).encode('utf8')+b'| E-565 |',1))
    def command(args):
        result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        need(result.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    sources=[SOURCE,p.SOURCE,'assets/mixed_output_worker_e565_r2_v1.py','assets/prepare_e565_two_case_mixed5_cotangent_r2_v1.py','assets/repair_e565_mixed5_postcheck_r2_v1.py','assets/mixed_output_geometry_e565_v1.py']
    diff=command(['git','diff','--check','--']+DOCS+sources);need('broken links     : 0' in update['stdout'],'No broken workbench links')
    for b in plan['input_bindings']:p.check(b)
    files=[x.relative_to(ROOT).as_posix() for folder in (p.OUT,ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+sources
    save('post_delivery_check_v1.json',dict(status='PASS_E565_R2_ACTUAL_MIXED_OUTPUT_COTANGENTS_DELIVERED',bindings=[p.bind(x) for x in files],
        independent_binding=verified,next_scope_binding=next_scope,actual_execution_complete=True,output_seed_admitted=True,CPU_output_AD_calls=1,
        original_failed_attempt_preserved=True,new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        original_process_exit_facts=exits,all_original_resources_closed=True,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E565_R2_DELIVERY',actual_output_AD_calls=1,output_coordinates=23040,output_support_novelty_admitted=True,new_GPU_calls=0,all_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
