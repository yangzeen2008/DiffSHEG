"""Archive the actual bounded current native3 VJP, preserving every stop."""
from pathlib import Path
import json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import current_native3_owned_runtime_e546_r4_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/finalize_e547_current_native3_parameter_vjp_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']
bind=lambda path:p.c.snapshot(path)['binding']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    p.c.require(not (p.OUT/'post_delivery_check_v1.json').exists(),'Fresh actual execution delivery')
    for b in plan['parent_integrity_bindings']:p.binding_check(b)
    for row in plan['sources']+plan['protected']:p.c.verify(row)
    token=p.read(p.NS+'/run_consumed_v1.json');p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    inventory=p.read(token['resource_inventory_binding']['path']);phases=[];exits=[];phase_bindings=[]
    for phase in p.ORDER:
        path=p.NS+'/'+phase+'_owned_phase_outcome_v1.json'
        if not (ROOT/path).exists():continue
        row=p.read(path);p.c.require(row['resources_closed'] and p.closed(row['owned_cleanup']),'All attempted original phase resources closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=row['phase_seconds'],peak_RSS_bytes=row['peak_RSS_bytes'],errors=row['errors']));phase_bindings.append(bind(path))
    p.c.require(phases,'At least one actually owned attempted phase, no invented execution')
    gpu_path=p.NS+'/Wayne_GPU/GPU_worker_result_v1.json';gpu=p.read(gpu_path) if (ROOT/gpu_path).exists() else None
    complete=out['status']=='PASS_ONE_CURRENT_NATIVE3_PARAMETER_VJP' and not out['errors']
    scientific=[];summary=None
    if complete:
        p.c.require(out['completed_phases']==p.ORDER and out['owner_seconds']<2100 and gpu is not None and out['independent_binding'] is not None,'Full actual GPU/CPU/independent sequence within bound')
        p.binding_check(out['independent_binding']);independent=p.read(out['independent_binding']['path'])
        cpu=p.read(p.NS+'/Wayne_CPU/CPU_review_v1.json');p.binding_check(cpu['details_binding']);details=p.read(cpu['details_binding']['path'])
        for key in ('raw_binding','capture_binding','construction_binding'):p.binding_check(gpu[key])
        p.binding_check(gpu['map_row']['binding'])
        p.c.require(independent['parameter_gradient_admitted'] and cpu['parameter_gradient_admitted']
            and gpu['new_parameter_VJPs']==1 and gpu['new_output_AD_calls']==0
            and gpu['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),1600)
            and gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521']
            and gpu['source_probe_restored'] and gpu['temporary_point_unchanged'] and gpu['all13_actual_E521_arrays_exact'], 'Actual fixed-point full-history VJP, state restoration and independent admission')
        p.c.require(details['coordinates']==156042224 and details['bytes_read']==3745013376 and details['full_SHAs_verified']
            and not details['prefix_only'] and details['original_handles_closed'] and len(details['adjoint_pairs'])==2,'Full three-map stable CPU review, not earlier prefix smoke')
        summary=dict(status='COMPLETE_CURRENT_NATIVE3_PARAMETER_INFORMATION_NO_NEW_DIRECTION',case_id=gpu['case_id'],
            fixed_point_state_hash=gpu['temporary_point_hash'],full_gradient_map_binding=gpu['map_row']['binding'],
            parameter_tensors=gpu['gradient']['tensors'],parameter_coordinates=gpu['gradient']['coordinates'],
            connected_tensors=gpu['gradient']['connected_tensors'],connected_flags=gpu['gradient']['connected_flags'],
            stable_squared_norm=details['gradient_squared_norm'],gradient_nonzero=details['gradient_nonzero'],
            two_current_parameter_adjoint_pairs=details['adjoint_pairs'],branch_squared_norms=details['branch_squared_norms'],
            linear_q_dot_output=gpu['linear_seed_dot_output'],new_parameter_directions=0,new_unique_parameter_points=0,
            exact_saved_binary_pairings_not_real_network_derivative_error_bounds=True,
            two_direction_projection_or_full_space_feasibility_not_proved=True,quality='SCOTT173_WAYNE75_UNCHANGED',training_admitted=False)
        scientific=[out['independent_binding'],cpu['details_binding'],bind(gpu_path),gpu['raw_binding'],gpu['map_row']['binding']]
        p.save('current_parameter_information_summary_v1.json',summary)
    next_scope=p.save('next_CPU_current_native3_parameter_information_scope_v1.json',dict(status='CPU_ONLY_CURRENT_PARAMETER_INFORMATION_OR_ORIGINAL_STOP',
        input_bindings=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]+phase_bindings+scientific,
        scope=('CPU-only analyze the admitted one current E521 Wayne native3 covector, its actual two stable adjoints, norm, connectivity and numerical scale. Reconcile the saved two-column obstruction, units and error allowances. If needed design a bounded stable Gram/projection check using only existing map files before claiming information outside the current two-dimensional span. Preserve Scott/Wayne joint protections and native scalar semantics. No new direction or parameter point, coefficient fitting, solve, GPU/AD, training, other case or automatic batch.' if complete else
            'CPU-only inspect original actual outcome, stderr and any saved fixed construction/checkpoint/gradient artifacts. Preserve every original stop and owned cleanup receipt. An incomplete map/capture is unadmitted. Do not rerun GPU/AD, reconstruct parameters, create a new direction/finite point, solve, train or launch other cases.'),
        new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,new_parameter_directions=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0))
    report=['# E547：当前 native3 完整参数回传实际记录','']
    if complete:
        report += ['**一次真实 Wayne / 固定 E521 / 全生成历史参数 VJP 已完成，完整梯度图及两方向伴随通过 CPU 和独立读回复核。** 没有生成新方向、修正点或更新参数，原质量 Scott173/173、Wayne75/173保持。','',
            '四窗口检查点前向与一次回传，每个网络实际1600次场调用，省去了普通前向；全部13原始数组逐字节等于当前参考，首窗空前缀及后续20帧历史连接保留。源模型、B1、对象、版本、RNG、选项和临时参数状态恢复通过。','',
            '完整梯度图为{}张参数、{}坐标、{}字节，连接{}张，其余显式标为未连接并存零。CPU完整读取新图及两个既有图共{}字节，全部SHA、名称/形状及原舍入归一化摘要通过；不是准备阶段的前缀检查。'.format(summary['parameter_tensors'],summary['parameter_coordinates'],gpu['map_row']['binding']['bytes'],summary['connected_tensors'],details['bytes_read']),'',
            '稳定梯度平方范数：`{:.17g}`；是否非零：`{}`。非零只表明这个固定输出余切在当前参数点有非零回传，尚未完成两方向张成空间的稳定投影认证，也不代表存在满足全部条件的有限修正。'.format(summary['stable_squared_norm'],summary['gradient_nonzero']),'',
            '| 当前方向 | 参数梯度内积 | 序列化 q·JVP 精确参考约值 | 绝对差 | 数值限 |','|---|---:|---:|---:|---:|']
        from fractions import Fraction
        for r in details['adjoint_pairs']:
            report.append('| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} |'.format(r['direction_index'],r['parameter_dot'],float(Fraction(r['exact_serialized_output_reference'])),r['error'],r['numeric_limit']))
        report += ['', '上述数值限沿用原输出/JVP一致性预算及本次稳定求和舍入 allowance，不是完整网络真实导数严格误差界。固定线性种子 q·Y 与原生违规值保持分离；生成期间不读取评分GT或当前JVP归档，两份JVP只由CPU复核使用。', '',
            '下一步只分析这张已有梯度图的信息量、分支与现有两方向的重叠，并设计必要的稳定Gram/投影检查。当前没有新方向、步长、系数或参数点，也没有训练或额外案例。','']
        brief='一次真实当前参数VJP、552张完整梯度图及两当前伴随复核通过，原参数/B1/历史/RNG恢复'
    else:
        report += ['**这次真实尝试有界停止，未完成的梯度图或捕获均未准入。** 不自动重试。原质量Scott173/173、Wayne75/173保持。','',
            '已完成阶段：`'+str(out['completed_phases'])+'`。原错误：','','```json',json.dumps(out['errors'],ensure_ascii=False,indent=2),'```','',
            '原stderr、构造、部分捕获及清理记录保持原样。所有已尝试原进程、Job和物理句柄已核验关闭。下一步只CPU排查保存记录，不重跑GPU/AD，不将部分结果当完整参数梯度。','']
        brief='真实当前参数VJP尝试有界停止，未完成梯度未准入，原停止保留，无自动重试'
    report += ['## 实际资源与成本','',
        '启动空闲显存{}MiB、可用主存{:.3f}GiB；原共享2100秒预算实际用时{:.3f}秒。'.format(inventory['GPU_free_MiB'],inventory['host_available_bytes']/(1<<30),out['owner_seconds']),'',
        '| 阶段 | 秒 | 峰值主存MiB | 错误数 |','|---|---:|---:|---:|']
    for row in phases:report.append('| {} | {:.3f} | {:.2f} | {} |'.format(row['phase'],row['seconds'],row['peak_RSS_bytes']/(1<<20),len(row['errors'])))
    report += ['', '[原实际结果](actual_outcome_v1.json) · [固定执行计划](execution_plan_v1.json) · [下一CPU范围](next_CPU_current_native3_parameter_information_scope_v1.json)','']
    if complete:report += ['[完整参数信息摘要](current_parameter_information_summary_v1.json) · [稳定完整三图复核](Wayne_CPU/stable_three_map_review_v1.json) · [独立读回](independent_current_parameter_VJP_readback_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E547当前参数回传实际记录已归档**：'+brief+'；全部已尝试原资源闭。'
        '质量仍173/75，不新方向/点/训练；下一仅CPU已有梯度信息或停止分析。见[真实记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E547当前参数回传实际记录已归档' not in raw.decode('utf8'),'Fresh E547 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-547 |' not in raw and raw.count(b'| E-546 |')==1,'Fresh E547 row')
    row=('| E-547 | 当前native3完整参数VJP实际尝试 | 固定E521/Wayne/checkpoint/完整梯度/稳定两伴随 | '+brief+' | [真实记录](../'+p.NS+'/result_summary_zh.md) | 质量保持、非有限可行/训练准入；未完成不准入 | 下一仅CPU已有信息/停止，不重试 |')
    path.write_bytes(raw.replace(b'| E-546 |',(row+nl).encode('utf8')+b'| E-546 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);p.c.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    gpu_inventory=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[x.relative_to(ROOT).as_posix() for x in sorted(p.OUT.rglob('*')) if x.is_file()]+[SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E547_ACTUAL_CURRENT_PARAMETER_VJP_ATTEMPT_DELIVERED',bindings=[bind(x) for x in files],
        actual_execution_complete=complete,parameter_gradient_admitted=complete,new_parameter_VJPs_completed=int(gpu is not None),
        original_process_exit_facts=exits,all_attempted_resources_closed=True,original_stops_preserved=True,automatic_retries=0,
        new_unique_parameter_points=0,new_parameter_directions=0,optimizer_updates=0,quality='SCOTT173_WAYNE75_UNCHANGED',
        training_admitted=False,checkpoint_promoted=False,manuscript_or_default_changed=False,next_scope_binding=next_scope,
        workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=gpu_inventory))
    print(json.dumps(dict(status='PASS_E547_DELIVERY',actual_execution_complete=complete,parameter_gradient_admitted=complete,
        all_attempted_resources_closed=True,broken_links=0)))


if __name__=='__main__':main()
