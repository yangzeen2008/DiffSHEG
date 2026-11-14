# -*- coding: utf-8 -*-
"""Publish the completed CPU preparation; keep GPU acquisition explicitly pending."""
from pathlib import Path
import json, math, sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import preflight_e339_three_face_floors_v1 as p

def main():
    p.c.framework_free();plan=p.load('CPU_plan_v1.json');a=p.load('author_review_v1.json');o=p.load('actual_outcome_v1.json');b=p.load('prospective_three_cell_parameter_batch_v1.json');n=p.load('three_cell_cached_parameter_reference_v1.json')
    p.c.require(o['status']=='PASS_CPU_THREE_FLOORS_AND_ORIGINAL_HANDLE_CLOSED' and o['original_process_closed'] and not o['errors'],'Actual CPU success and original handle closed')
    p.c.require(a['passed_scalar_checks']==18 and a['passed_output_checks']==12 and a['passed_parameter_resolution_checks']==3 and a['passed_local_alias_checks']==4 and a['all11520_per_cell_coordinate_max_error']==[0.0]*3,'All three native scalars and output covectors passed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):p.c.verify(row)
    for key in ('cotangent_binding','numeric_reference_binding','prospective_batch_binding'):p.c.require(p.c.snapshot(a[key]['path'])['binding']==a[key],'Exact completed references and proposal')
    p.c.require(b['parameter_VJPs']==3 and b['field_cap_per_network']==sum(x['expected_field_calls_per_network'] for x in b['field_stages'])==4000,'Two forward stages and three complete backwards,800 each')
    p.c.require(b['expected_map_bytes']==3*156042224*8==3745013376 and b['expected_map_bytes']<b['map_export_cap_bytes']==4<<30,'Exact three map bytes within4GiB cap')
    p.c.require(b['expected_CPU_stream_files']['total']==sum(v for k,v in b['expected_CPU_stream_files'].items() if k!='total')==49 and b['expected_CPU_full_stream_bytes']==49*156042224*8==61168551808,'Exact full49-file streaming review')
    p.c.require(b['GPU_worker_seconds']<b['GPU_watchdog_seconds'] and b['GPU_watchdog_seconds']+b['CPU_review_seconds']+b['cleanup_reserve_seconds']==b['owner_seconds']==900,'Shared15min budget includes watchdog, CPU and cleanup')
    p.c.require(b['preserve_all1440_lower_floors'] and b['preserve_existential_min_upper_guard'] and not b['execution_allowed_now'] and not b['GPU_launch_authorized'] and b['actual_batch_cost_unmeasured'] and len(b['mandatory_startup_checks_pending'])==4,'Full finite range obligations retained; GPU execution remains pending')
    observations=[]
    for row in n['cells']:
        v=row['values'];d=row['cached_true_parameter_derivatives'];tol=plan['derivative_abs']+plan['derivative_rel']*max(map(abs,d.values()))
        p.c.require(abs(d['h']-d['half_h'])<=tol and d['h']<0 and d['half_h']<0,'All three cached direction derivatives negative')
        p.c.require(v['joint_Adam_h_plus']<v['anchor']<v['joint_Adam_h_minus'] and v['joint_Adam_half_h_plus']<v['anchor']<v['joint_Adam_half_h_minus'],'Both already evaluated positive parameter probes lower each physical coefficient')
        observations.append(dict(label=row['label'],anchor_value=v['anchor'],required_raw_floor=row['coordinate']['required_raw_floor'],positive_h_value=v['joint_Adam_h_plus'],positive_half_h_value=v['joint_Adam_half_h_plus'],cached_direction_derivatives=d,positive_cached_direction_worsens_this_floor=True))
    direction=p.save('cached_direction_floor_observation_v1.json',dict(status='ALL_THREE_SAVED_POSITIVE_DIRECTION_PROBES_WORSEN_CURRENT_PHYSICAL_FLOORS',cells=observations,reference_binding=a['numeric_reference_binding'],scope='Only the previously evaluated fixed positive/negative parameter direction at h and half_h; no new model point, no prediction of a different combined correction, no claim about global training.',new_parameter_points=0))
    summary=dict(a,status='PASS_THREE_FACE_FLOOR_CPU_PREPARATION_WITH_BOUNDED_ACQUISITION_SPEC',original_CPU_handle_closed=True,parent_seconds=o['whole_seconds'],review_binding=p.c.snapshot(p.NS+'/author_review_v1.json')['binding'],outcome_binding=p.c.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],cached_direction_observation_binding=direction,proposed_parameter_VJPs=3,proposed_field_cap_per_network=4000,proposed_complete_map_bytes=3745013376,proposed_owner_seconds=900,actual_three_VJP_cost_measured=False,GPU_started=False,
        next_step='Implement and preflight the fixed three-cell complete-reference GPU collector and49-file CPU reviewer against the bound15min specification; keep all original quality gates. No GPU execution is admitted by this CPU preparation. No new model point, correction, solve or training.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=f'> **2026-10-18 E339三处面部下界回传CPU准备完成**：27帧eyeLookDownRight及5/1帧eyeBlinkRight的原物理系数、11520坐标输出导数逐项一致；18/18标量、12/12输出差分、3/3双步长既有参数差分及4/4最小值别名关系通过。既有正向Adam微扰在两个步长下均压低这三处系数，会加重当前下界违规。已固定后续3张完整参数图、每网络4000场、3,745,013,376字节导出及共享15分钟（含CPU与关闭）的方案；三次回传实际耗时/参数秩未测，执行器启动前检查待完成，未获GPU执行准入。全部1440下界和存在性上界保留。CPU{a["CPU_seconds"]:.3f}秒、原句柄关闭，GPU/模型/新VJP/新参数点/求解/更新0；已知52条件/余121项保持，论文未改，质量STOP。见[三点参照与有界预算]({target})。'
    changed=[]
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        f=ROOT/path;text=f.read_text('utf8');p.c.require('E339三处面部下界回传CPU准备完成' not in text,'Unique operational record');pos=0 if path=='PROGRESS.md' else text.index('\n')+1;local=notice.replace('](logs/','](../logs/') if path.startswith('paper-workbench/') else notice;add='\n'+local+'\n\n'
        if path.endswith('tasks.md'):add+='- [x] P1 完成三处违规面部物理坐标的真实CPU标量/导数复核和既有参数微扰参照，固定3回传/4000场/共享15分钟方案；未启动GPU，执行器准入待补。\n\n'
        f.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(path)
    f=ROOT/'paper-workbench/experiments.md';lines=f.read_text('utf8').splitlines();p.c.require(not any(x.startswith('| E-339 |') for x in lines),'Unique experiment ID');i=next(i for i,x in enumerate(lines) if x.startswith('|---'));lines.insert(i+1,f'| E-339 | 三处面部物理下界参数回传CPU准备 | 原真实物理转换/6组既有输出，无模型运行 | 18标量/12输出差分/3参数双步长/4局部别名通过；既有正向微扰均加重下界违规 | [三点导数与共享15分钟预算](../{target}) | 固定3完整梯度图、每网络4000场、3.745GB导出和49文件CPU复核协议 | GPU执行器启动检查未完成；实际批次成本/参数秩与有限质量未测，完整1440下界及上界保留，无GPU/新点/训练/论文修改 |');f.write_text('\n'.join(lines)+'\n','utf8');changed.append('paper-workbench/experiments.md')
    for row in plan['protected']:p.c.verify(row)
    final=p.save('final_delivery_verification_v1.json',dict(status='PASS_THREE_CELL_CPU_PREPARATION_NO_GPU',summary_binding=binding,proposal_binding=a['prospective_batch_binding'],finalizer_binding=p.c.snapshot('assets/finalize_e339_three_face_floors_v1.py')['binding'],operational_bindings=[p.c.snapshot(x)['binding'] for x in changed],protected_bindings=[x['binding'] for x in plan['protected']],original_CPU_handle_closed=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_updates=0,paper_files_edited=False,finite_range_quality_certified=False))
    print(json.dumps(dict(status=summary['status'],binding=final,CPU_seconds=a['CPU_seconds'],parameter_VJPs_proposed=3,GPU_started=False)),flush=True)

if __name__=='__main__':main()
