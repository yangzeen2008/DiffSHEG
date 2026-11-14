"""Reconcile actual one-call CPU native4 seeds, independent readback and cleanup."""
from pathlib import Path
from fractions import Fraction as F
import json, math, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e555_two_case_native4_cotangent_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/finalize_e555_two_case_native4_cotangent_v1.py'
NS=p.NS
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();out=p.read(NS+'/actual_outcome_v1.json');plan=p.read(NS+'/CPU_plan_v1.json')
    for b in plan['input_bindings']:p.check(b)
    token=p.read(NS+'/run_consumed_v1.json');p.check(token['plan_binding'])
    need=p.c.require
    need(out['status']=='COMPLETE_TWO_CASE_NATIVE4_OUTPUT_AD_AND_INDEPENDENT_READBACK' and not out['errors']
        and out['resources_closed'] and out['CPU_output_AD_calls']==1 and out['owned_phases']==2,'Actual one output-AD attempt and independent readback completed')
    consumed=p.read(NS+'/output_AD_call_consumed_v1.json')
    need(consumed['actual_call_index']==consumed['maximum_calls']==1 and consumed['input_output_leaves']==2
        and consumed['owner_nonce']==token['nonce'],'Original one-call AD consumption')
    exit_facts=[]
    for folder,phase in ((p.PREP,'STOP'),(p.PREP,'DEADLINE'),(p.PREP,'ARCHIVE'),(NS,'AD'),(NS,'READBACK')):
        owned=p.read(folder+'/'+phase+'_owned_outcome_v1.json')
        need(not owned['errors'] and owned['resources_closed'] and p.closed(owned['owned_cleanup']),'Actual original process/Job/handle closure '+phase)
        proc=owned['owned_cleanup']['popen_close']['original_process']
        exit_facts.append(dict(phase=phase,**not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))))
    worker=p.read(NS+'/CPU_worker_result_v1.json')
    for key in ('array_binding','seed_binding'):p.check(worker[key])
    seed=p.read(worker['seed_binding']['path']);independent=p.read(NS+'/independent_arrays_and_pairs_readback_v1.json')
    design=p.read(plan['design_binding']['path'])
    need(worker['CPU_output_AD_calls']==seed['CPU_output_AD_calls']==1 and independent['CPU_output_AD_calls']==0
        and not independent['Torch_imported'] and independent['original_primal_arrays_byte_exact']==78
        and independent['complete_tangent_arrays_validated']==54,'Fresh no-Torch independent verification of all captures')
    need(seed['fixed_point_state_hash']==design['fixed_point_state_hash'] and seed['full_shared_parameter_gradient_unknown'],'Same anchor, no parameter-gradient claim')
    for record,other,case in zip(seed['cases'],independent['cases'],design['cases']):
        need(record['case_id']==other['case_id']==case['case_id'] and record['coordinate_count']==other['coordinate_count']==11520,'Own case output coordinates')
        need(record['composite_JVP_pairs']==other['composite_JVP_pairs'] and record['maximum_coordinate_error']==other['maximum_coordinate_error']
            and record['maximum_coordinate_error_over_limit']==other['maximum_coordinate_error_over_limit']<1,'Independent exact products and coordinate checks match')
        need(len(record['native_JVP_pairs'])==6 and all(r['error']<=r['numeric_limit'] for r in record['native_JVP_pairs']), 'All12 independent native products')
        need(record['no_rotation_logs']==(case['case_index']==1) and ((record['minimum_principal_log_pi_gap'] is None) if case['case_index']==1
            else record['minimum_principal_log_pi_gap']>1e-8),'Correct face-only / actual SO3 branch support')
        for pair,want in zip(record['composite_JVP_pairs'],case['Float64_weight_native_plus_moments_exact']):
            need(pair['expected_exact']==want and max(abs(float(F(pair['output_AD_exact_product'])-F(want))),
                abs(float(F(pair['independent_exact_product'])-F(want))))<=pair['numeric_limit'],'Own-case original rounded-weight expectation')
    need(seed['combined_JVP_pairs']==independent['combined_JVP_pairs'],'Three shared products independently identical')
    for j,pair in enumerate(seed['combined_JVP_pairs']):
        want=design['expected_combined_JVP_products_exact'][j]
        need(pair['expected_exact']==want and max(abs(float(F(pair['output_AD_exact_product'])-F(want))),
            abs(float(F(pair['independent_exact_product'])-F(want))))<=pair['numeric_limit'],'Combined original exact Float64 residuals, no zero filling')
    need(abs(seed['joint_native_violation_scalar']-float(F(design['expected_joint_native_violation_exact'])))<design['numeric_rules']['value_abs'], 'Actual joint true native scalar')
    need(seed['joint_linear_seed_dot_output']==math.fsum(r['linear_seed_dot_current_output'] for r in seed['cases']), 'Distinct actual linear seed reference')
    save=lambda name,value:p.save(ROOT/NS,name,value)
    verified=save('independent_delivery_and_original_resource_review_v1.json',dict(status='PASS_E555_ACTUAL_TWO_CASE_OUTPUT_AD_ADMITTED',
        seed_binding=worker['seed_binding'],array_binding=worker['array_binding'],independent_array_readback_binding=p.bind(NS+'/independent_arrays_and_pairs_readback_v1.json'),
        output_coordinates=23040,native_value_checks=4,independent_native_JVP_pairs=12,case_composite_JVP_pairs=6,combined_JVP_pairs=3,
        original_primal_arrays_byte_exact=78,complete_tangent_arrays_validated=54,original_process_exit_facts=exit_facts,
        exactly_one_joint_CPU_output_AD=True,new_GPU_calls=0,new_parameter_VJPs=0,full_shared_parameter_gradient_unknown=True))
    next_scope=save('next_CPU_two_case_parameter_VJP_pipeline_scope_v1.json',dict(status='CPU_ONLY_TWO_CASE_PARAMETER_VJP_PIPELINE_PREPARATION',
        input_bindings=[worker['seed_binding'],worker['array_binding'],verified,p.bind(NS+'/independent_arrays_and_pairs_readback_v1.json'),
            plan['design_binding'],p.bind('logs/e553_three_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'),
            p.bind('logs/e551_current_gradient_two_case_response_20261020/saved_three_column_two_case_response_registry_v1.json')],
        scope='Prepare and preflight one named sequential two-case current-E521 parameter-VJP pipeline using the two actually admitted detached native4 output seeds. Explicit own-case features/reference/seed and13 primal checks,552 names/shapes/offsets shared, full checkpoint histories/RNG/state restoration. Prepare both raw maps and stable per-case3direction plus shared-coordinate rounded-sum/norm/cancellation review. Do not concatenate parameter blocks or assume sum of norms. Keep actual native scalar separate from q dot Y. Validate original STOP/deadline/resource/IO boundaries before any GPU. This preparation itself runs no model/output AD/parameter AD, GPU, full new gradient map, solver, direction, parameter point, coefficient fit, training, extra case or automatic batch. A later actual task requires its own frozen ready plan and live resource admission; do not ask again for elapsed-time permission.',
        new_GPU_calls=0,new_parameter_VJPs=0,new_output_AD_calls=0,new_parameter_points=0,new_parameter_directions=0,new_coefficients=0,new_solver_calls=0,
        optimizer_updates=0,automatic_retries=0,full_original_two_case_contract_binding=design['full_original_two_case_contract_binding']))
    lines=['# E555：双案例四条件真实CPU输出梯度验证', '',
        '**一次真实CPU自动求导及独立无Torch读回全部通过。Scott和Wayne的输出余切均已完整保存；没有运行GPU或参数回传。**', '',
        '本次补齐原面部加速度的重复diff/dt及重叠帧转置，并正确处理Wayne只有面部项、没有旋转日志的情况。两个案例使用自身的GT、归一化尺度、目标与上界，同E521点的四项原生指标值均核验通过。', '',
        '| 检查 | 实际结果 |', '|---|---|', '| CPU自动求导 | 1次调用，2个独立输出叶子 |',
        '| 完整输出梯度 | 2×11520=23040坐标，与独立解析转置逐项一致性通过 |',
        '| 既有真实JVP配对 | 12个单指标、6个案例组合、3个联合配对均通过 |',
        '| 原输出与历史 | 78个原始数组字节/类型一致；54个切向/历史数组结构验证 |',
        '| 独立读回 | 新CPU进程，无Torch、无AD，重算解析梯度并核对已保存数组与配对 |', '',
        '| 案例 | 梯度坐标最大差 | 输出梯度平方范数 | 原生组合值 | 线性q·Y |', '|---|---:|---:|---:|---:|']
    for label,r in zip(('Scott','Wayne'),seed['cases']):
        lines.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(label,r['maximum_coordinate_error'],r['cotangent_squared_norm'],r['native_violation_scalar'],r['linear_seed_dot_current_output']))
    lines += ['', '原生组合值和线性q·Y是不同标量；未来参数回传使用各案例已保存且分离GT的固定输出种子，并只将线性q·Y与对应线性参考比较。精确证明的零投影、Float64权重残差和实际数值配对分别保存，没有把小残差填成0。', '',
        '所有原数值一致性限保持；它们没有被加到科学上界，也不是真实网络导数误差界。非零输出余切不保证共享参数合成梯度非零，两案例回传后可能抵消。', '',
        '## 实际成本和资源', '',
        '共享owner用时{:.3f}秒；实际AD工作进程峰值主存{:.2f}MiB。生产STOP、截止、10输入/唯一输出和6项禁止读写检查通过。3个预检进程、实际AD和独立读回进程的原进程、Job及物理句柄均核验关闭。归档{}字节，完整SHA256及独立读回通过。'.format(out['owner_seconds'],worker['CPU_peak_RSS_bytes']/(1<<20),worker['array_binding']['bytes']), '',
        '**0GPU、0参数VJP、0新参数方向/点、0更新。实际质量仍Scott173/173、Wayne75/173。** 这一步确认输出端四条件导数实现可靠，尚未取得新的共享网络参数梯度。', '',
        '下一步仅CPU准备两个顺序参数VJP及完整三列/跨案例稳定复核执行器，显式去除旧代码硬编码的Wayne引用。保留每例原参考、20帧历史及原状态恢复；共享参数梯度按同名坐标相加并核查抵消。准备完成并通过资源准入前无需开启GPU；不重做本次输出AD，不生成参数点或训练。', '',
        '[已准入双案例输出种子](admitted_two_case_native4_output_seeds_v1.json) · [独立无Torch读回](independent_arrays_and_pairs_readback_v1.json) · [资源及交付复核](independent_delivery_and_original_resource_review_v1.json) · [下一CPU执行器准备范围](next_CPU_two_case_parameter_VJP_pipeline_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E555双案例四条件真实输出梯度完成**：一次CPU双叶AD、23040坐标及12单项/6逐例/3联合配对通过；'
        '78原数组字节一致、54切向验证，独立无Torch读回及5原进程资源闭。0GPU/0参数VJP，质量173/75保持；'
        '下一仅CPU双案例顺序参数回传/稳定合成复核执行器准备。见[真实结果]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();need('E555双案例四条件真实输出梯度完成' not in raw.decode('utf8'),'Fresh E555 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    need(b'| E-555 |' not in raw and raw.count(b'| E-554 |')==1,'Fresh E555 experiment')
    row=('| E-555 | 双案例native4真实CPU输出梯度 | 加速度/面部独占分支、一次双叶AD、23040坐标及三现有方向配对 | '
        '4值/12单项/6逐例/3联合全通过；无Torch独立读回、5原资源闭 | [真实结果](../'+NS+'/result_summary_zh.md) | '
        '输出非零不代表合成参数梯度非零；0GPU/0参数VJP，质量173/75 | 下一CPU两案例顺序参数回传与稳定合成执行器准备 |')
    path.write_bytes(raw.replace(b'| E-554 |',(row+nl).encode('utf8')+b'| E-554 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        need(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    sources=[SOURCE,p.SOURCE,'assets/cross_case_output_worker_e555_v1.py','assets/cross_case_output_geometry_e555_v1.py',
        'assets/cpu_archive_boundary_e555_v1.py','assets/prepare_e555_two_case_native4_cotangent_v1.py']
    diff=command(['git','diff','--check','--']+DOCS+sources);need('broken links     : 0' in update['stdout'],'No broken links')
    for b in plan['input_bindings']:p.check(b)
    paths=[x.relative_to(ROOT).as_posix() for folder in (ROOT/NS,ROOT/p.PREP) for x in sorted(folder.iterdir()) if x.is_file()]+DOCS+sources
    save('post_delivery_check_v1.json',dict(status='PASS_E555_TWO_CASE_TRUE_CPU_OUTPUT_COTANGENTS_DELIVERED',bindings=[p.bind(x) for x in paths],
        independent_binding=verified,next_scope_binding=next_scope,CPU_output_AD_calls=1,new_GPU_calls=0,new_parameter_VJPs=0,
        new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,training_admitted=False,
        manuscript_or_default_changed=False,original_process_exit_facts=exit_facts,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E555_DELIVERY',CPU_output_AD_calls=1,coordinates=23040,all_original_resources_closed=True,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
