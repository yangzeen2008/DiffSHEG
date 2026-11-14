"""Deliver the actual bounded two-case VJP or its preserved original stop."""
from pathlib import Path
from fractions import Fraction as F
import json, math, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import two_case_native4_owned_runtime_e556_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e400_composite_output_v1 import arrays
from assets.shared_native4_parameter_review_e556_v1 import compare
SOURCE='assets/finalize_e557_two_case_native4_parameter_vjp_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
bind=lambda path:p.c.snapshot(path)['binding']


def main():
    p.c.framework_free();need=p.c.require
    need(not (p.OUT/'post_delivery_check_v1.json').exists(),'Fresh actual attempt delivery')
    plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    for row in plan['sources']+plan['protected']:p.c.verify(row)
    token=p.read(p.NS+'/run_consumed_v1.json')
    p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    inventory=p.read(token['resource_inventory_binding']['path']);phases=[];exits=[];phase_bindings=[];gpus=[]
    for phase in p.ORDER:
        path=p.NS+'/'+phase+'_owned_phase_outcome_v1.json'
        if not (ROOT/path).exists():continue
        owned=p.read(path);need(owned['resources_closed'] and p.closed(owned['owned_cleanup']),'All attempted original phase resources closed')
        proc=owned['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=owned['phase_seconds'],peak_RSS_bytes=owned['peak_RSS_bytes'],errors=owned['errors']));phase_bindings.append(bind(path))
    for phase in p.GPU_POINTS:
        path=p.NS+'/'+phase+'/GPU_worker_result_v1.json'
        if (ROOT/path).exists():gpus.append(p.read(path))
    complete=out['status']=='PASS_TWO_CASE_NATIVE4_PARAMETER_VJP' and not out['errors']
    need(phases,'At least one actual owned attempted phase')
    scientific=[];summary=None;details=None;review=None
    if complete:
        need(out['completed_phases']==p.ORDER and len(gpus)==2 and out['owner_seconds']<3600 and out['independent_binding'] is not None,'Full fixed actual sequence within shared bound')
        p.binding_check(out['independent_binding']);review=p.read(p.NS+'/SHARED_CPU/CPU_review_v1.json');p.binding_check(review['details_binding'])
        details=p.read(review['details_binding']['path']);seed=p.read(plan['native4_seed_binding']['path']);again=compare(details,seed,need)
        need(all(review[k]==v for k,v in again.items()) and details['coordinates']==156042224 and details['bytes_read']==6241688960
            and details['full_SHAs_verified'] and not details['prefix_only'] and details['original_handles_closed'],'Actual full five-map stable review, never prefix evidence')
        q=arrays(plan['native4_array_binding']['path']);case_rows=[]
        for i,(phase,gpu,label) in enumerate(zip(p.GPU_POINTS,gpus,('Scott','Wayne'))):
            need(gpu['case_id']==plan['case_specs'][i]['case_id'] and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),1600)
                and gpu['new_parameter_VJPs']==1 and gpu['new_output_AD_calls']==0 and gpu['prefix_grad_flags']==[False,True,True,True]
                and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521'] and gpu['source_probe_restored']
                and gpu['temporary_point_unchanged'] and gpu['all13_actual_E521_arrays_exact'],'Own case complete VJP and original state restored')
            for key in ('raw_binding','capture_binding','construction_binding'):p.binding_check(gpu[key])
            p.binding_check(gpu['map_row']['binding'])
            actual=arrays(gpu['raw_binding']['path']);reference=arrays(plan['case_specs'][i]['fixed_primal_reference_binding']['path'])
            need(len(actual)==15 and len(reference)==13,'All13 checkpoint arrays and two detached seeds')
            for key,(shape,value,dtype) in reference.items():
                got=actual['primal_'+key[len('fixed_candidate_'):]]
                need(got[0]==shape and got[2]==dtype and got[1].tobytes()==value.tobytes(),'Parent independent all26 actual primal arrays exact')
            for key in ('cotangent','independent_cotangent'):
                got=actual[key];want=q[label+'_'+key]
                need(got[0]==want[0] and got[2]==want[2] and got[1].tobytes()==want[1].tobytes(),'Parent independent both own-case detached seeds byte exact')
            need(gpu['linear_seed_dot_output']==seed['cases'][i]['linear_seed_dot_current_output'] or
                abs(gpu['linear_seed_dot_output']-seed['cases'][i]['linear_seed_dot_current_output'])<=1e-10+1e-9*abs(seed['cases'][i]['linear_seed_dot_current_output']), 'Own linear seed reference, never native violation value')
            case_rows.append(dict(case_id=gpu['case_id'],map_row=gpu['map_row'],parameter_tensors=gpu['gradient']['tensors'],
                parameter_coordinates=gpu['gradient']['coordinates'],connected_tensors=gpu['gradient']['connected_tensors'],
                stable_squared_norm=details['products'][label+'_norm2'],stable_norm_arithmetic_allowance=details['arithmetic_allowances'][label+'_norm2'],
                linear_seed_dot_output=gpu['linear_seed_dot_output'],new_parameter_VJPs=1))
            scientific.extend([bind(p.NS+'/'+phase+'/GPU_worker_result_v1.json'),gpu['map_row']['binding'],gpu['raw_binding']])
        unrounded_norm=(F(details['products']['rounded_sum_norm2'])+2*F(details['products']['rounded_sum_low'])+F(details['products']['rounding_low_norm2']))
        unrounded_limit=(F(details['arithmetic_allowances']['rounded_sum_norm2'])+2*F(details['arithmetic_allowances']['rounded_sum_low'])+F(details['arithmetic_allowances']['rounding_low_norm2']))
        summary=dict(status='COMPLETE_TWO_CASE_SHARED_PARAMETER_INFORMATION_NO_NEW_DIRECTION',fixed_point_state_hash=seed['fixed_point_state_hash'],
            case_maps=case_rows,products=details['products'],arithmetic_allowances=details['arithmetic_allowances'],
            per_case_three_direction_adjoint_pairs=review['per_case_adjoint_pairs'],
            rounded_shared_gradient_squared_norm=review['rounded_shared_gradient_squared_norm'],
            rounded_shared_gradient_nonzero_resolved=review['rounded_shared_gradient_nonzero_resolved'],
            unrounded_shared_covector_squared_norm_estimate_exact=str(unrounded_norm),unrounded_norm_arithmetic_limit_exact=str(unrounded_limit),
            unrounded_shared_covector_nonzero_resolved=unrounded_norm>unrounded_limit,
            cross_case_inner_product=details['products']['cross'],coordinate_add_rounding_explicit=True,
            shared_gradient_is_not_parameter_block_concatenation=True,
            existing_three_direction_span_relation='NOT_YET_CERTIFIED',full_joint_feasibility='UNKNOWN',
            exact_saved_binary_arithmetic_not_true_network_derivative_error_bound=True,
            new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0,quality='SCOTT173_WAYNE75_UNCHANGED',training_admitted=False)
        info=p.save('shared_current_parameter_information_summary_v1.json',summary)
        scientific.extend([out['independent_binding'],review['details_binding'],info])
    next_scope=p.save('next_CPU_shared_parameter_information_or_stop_scope_v1.json',dict(status='CPU_ONLY_SHARED_PARAMETER_INFORMATION_OR_ORIGINAL_STOP',
        input_bindings=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]+phase_bindings+scientific,
        scope=('CPU-only analyze the actual admitted two native4 parameter covectors, stable common-coordinate sum, cross-case cancellation, arithmetic resolution and all6 current adjoints. Preserve exact four-row certificate versus Float64 functional semantics and both cases original protections. Establish which existing complete same-anchor Gram evidence suffices for a rigorous saved-numerical three-direction span check; if insufficient, prepare a bounded stable old-map Gram read before any outside-span claim. Do not generate a normalized direction, full combined map, parameter point, coefficient fitting, solver, step radius, new GPU/AD, training, extra case or automatic batch.' if complete else
            'CPU-only inspect the preserved original execution error, original cleanup and any saved case checkpoints/maps. Incomplete or unreviewed maps remain unadmitted. No GPU/AD rerun, parameter reconstruction, new direction/point, solver or training. Do not discard the original stop.'),
        new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,automatic_retries=0))
    report=['# E557：双案例native4参数回传与共享稳定复核实际记录','']
    if complete:
        report += ['**Scott与Wayne两次真实参数VJP及完整共享CPU复核完成。** 两例均为同一固定E521点，使用自身已准入输出种子；没有生成参数方向、修正点或训练。', '',
            '每例四窗口checkpoint前向及一次回传，每网络实际1600次场调用。原13数组逐字节与自身E521参考相同；后续20帧历史保持梯度连接。源模型、B1、RNG、选项、对象/版本及临时参数状态恢复通过。独立父进程再次核对全部26数组与两案例各自两份种子，未将原生组合值当作线性q·Y。', '',
            '| 案例 | 张量 / 坐标 | 连接张量 | 稳定梯度平方范数 |', '|---|---|---:|---:|']
        for label,row in zip(('Scott','Wayne'),summary['case_maps']):report.append('| {} | {} / {} | {} | {:.17g} |'.format(label,row['parameter_tensors'],row['parameter_coordinates'],row['connected_tensors'],row['stable_squared_norm']))
        report += ['', '两个完整原始梯度图各1248337792字节。CPU完整读取两张新图和三张既有方向原图，共6241688960字节，全部SHA、名称/形状、原始句柄身份、完整EOF及三列原舍入归一化摘要通过；这里是完整扫描，不是此前262144坐标前缀预检。', '',
            '## 共享参数合成与抵消', '',
            '共享坐标Float64相加后的梯度平方范数为`{:.17g}`，算术分辨下非零：`{}`。两例梯度交叉内积为`{:.17g}`。完整记录逐坐标相加舍入余项、其范数及交叉项，并核对带余项的范数恒等式；没有用两份范数之和代替合成范数。'.format(summary['rounded_shared_gradient_squared_norm'],summary['rounded_shared_gradient_nonzero_resolved'],summary['cross_case_inner_product']), '',
            '未舍入坐标和的范数估计与算术 allowance 另行保存；这些只描述保存的二进制参数协向量，不是真实网络导数误差证书。即便合成梯度非零，也尚未认证它与现有三方向张成空间的关系，更不代表存在满足全部条件的有限修正。', '',
            '| 案例 | 现有方向 | 完整参数内积 | 实际输出q·JVP约值 | 绝对差 | 数值限 |','|---|---:|---:|---:|---:|---:|']
        for row in review['per_case_adjoint_pairs']:
            report.append('| {} | {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format('Scott' if row['case_id'].startswith('2_scott') else 'Wayne',row['direction_index'],row['parameter_dot'],float(F(row['exact_output_seed_reference'])),row['error'],row['numeric_limit']))
        report += ['', '六项逐例伴随以及三项联合伴随均通过原一致性预算加本次稳定算术allowance；联合配对显式包含坐标相加舍入余项，没有把理论零或Float64系数残差填成0。', '',
            '下一步只用CPU分析两图的合成信息、抵消及三方向重叠，确定是否需要补稳定Gram复核。暂不生成新方向、步长、系数、合成图或参数点，全部Scott/Wayne原生、物理侧、下限、严格局部及OR义务保持。', '',
            '[共享参数信息摘要](shared_current_parameter_information_summary_v1.json) · [完整五图稳定复核](SHARED_CPU/stable_five_map_shared_review_v1.json) · [独立读回](independent_two_case_parameter_VJP_readback_v1.json)', '']
        brief='两例同E521完整VJP、六逐例/三联合伴随及共享梯度舍入/抵消复核完成，原状态恢复'
    else:
        report += ['**本次真实尝试已停止；未完成或未通过完整复核的梯度不准入。** 原错误及停止记录保持，不自动重试GPU。', '',
            '已完成阶段：`'+str(out['completed_phases'])+'`。', '', '```json',json.dumps(out['errors'],ensure_ascii=False,indent=2),'```', '',
            '所有已尝试原进程、Job和物理句柄已核验关闭。下一步仅CPU查看原错误和已有捕获/梯度，不能将部分结果当作完整共享参数证据。', '']
        brief='真实双案例尝试停止，未完成或未复核梯度未准入，原停止保留，无GPU自动重试'
    report += ['## 实际资源与成本','',
        '启动空闲显存{}MiB、可用主存{:.3f}GiB；原3600秒共享owner实际用时{:.3f}秒。'.format(inventory['GPU_free_MiB'],inventory['host_available_bytes']/(1<<30),out['owner_seconds']), '',
        '| 阶段 | 秒 | 峰值主存MiB | 错误数 |','|---|---:|---:|---:|']
    for row in phases:report.append('| {} | {:.3f} | {:.2f} | {} |'.format(row['phase'],row['seconds'],row['peak_RSS_bytes']/(1<<20),len(row['errors'])))
    report += ['', '**参数更新0、新方向/参数点0；实际质量仍Scott173/173、Wayne75/173。** 本轮是参数导数信息采集，不是质量改善试验。', '',
        '[实际结果](actual_outcome_v1.json) · [固定执行计划](execution_plan_v1.json) · [下一CPU范围](next_CPU_shared_parameter_information_or_stop_scope_v1.json)', '']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E557双案例参数回传实际记录已归档**：'+brief+'；全部已尝试原资源闭。质量173/75保持，0方向/参数点/更新；'
        '下一仅CPU共享信息或原停止分析，不新GPU/训练。见[真实记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();need('E557双案例参数回传实际记录已归档' not in raw.decode('utf8'),'Fresh E557 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    need(b'| E-557 |' not in raw and raw.count(b'| E-556 |')==1,'Fresh E557 experiment')
    row=('| E-557 | 双案例native4参数VJP真实尝试 | 自身种子/完整历史、两图、五图稳定三伴随及共享抵消 | '+brief+' | [真实记录](../'+p.NS+'/result_summary_zh.md) | '
        '非有限质量/全空间可行性；未完成证据不准入 | 下一仅CPU共享信息或停止，不新方向/点/训练 |')
    path.write_bytes(raw.replace(b'| E-556 |',(row+nl).encode('utf8')+b'| E-556 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        need(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS+[SOURCE]);need('broken links     : 0' in update['stdout'],'No broken links')
    post_gpu=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    files=[x.relative_to(ROOT).as_posix() for x in sorted(p.OUT.rglob('*')) if x.is_file()]+DOCS+[SOURCE]
    p.save('post_delivery_check_v1.json',dict(status='PASS_E557_ACTUAL_TWO_CASE_PARAMETER_VJP_ATTEMPT_DELIVERED',bindings=[bind(x) for x in files],
        actual_execution_complete=complete,shared_parameter_information_admitted=complete,parameter_VJPs_completed=len(gpus),
        all_attempted_resources_closed=True,original_process_exit_facts=exits,original_stops_preserved=True,automatic_retries=0,
        new_parameter_directions=0,new_unique_parameter_points=0,optimizer_updates=0,quality='SCOTT173_WAYNE75_UNCHANGED',training_admitted=False,
        manuscript_or_default_changed=False,next_scope_binding=next_scope,workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=post_gpu))
    print(json.dumps(dict(status='PASS_E557_DELIVERY',actual_execution_complete=complete,parameter_VJPs_completed=len(gpus),all_attempted_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
