# -*- coding: utf-8 -*-
"""Independently check serialized primitive data and deliver operational evidence."""
from pathlib import Path
import ast,json,math,struct,subprocess,sys,time,zipfile
from decimal import Decimal,localcontext
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e394_complete_response_v1 as p
c=p.c
SOURCE='assets/finalize_e394_complete_response_v1.py'
def main():
    c.framework_free();started=time.monotonic();plan=p.load('CPU_plan_v1.json');outcome=p.load('CPU_outcome_v1.json');review=p.load('CPU_review_v1.json')
    c.require(outcome['status']=='PASS_E394_CPU_AUDIT_AND_RESOURCES_CLOSED' and not outcome['errors'] and review['status']==p.STATUS,'Successful actual bounded CPU audit')
    cleanup=outcome['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
    c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts']
        and h['primary_failure'] is None and not h['secondary_failures'],'Original resources physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('model_binding','arrays_binding','future_scope_binding'):
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual serialized artifact SHA')
    model=p.read(review['model_binding']['path']);contract=p.read(plan['inputs']['contract']['binding']['path'])
    arrays={};shapes={}
    with zipfile.ZipFile(ROOT/review['arrays_binding']['path']) as z:
        for member in z.namelist():
            raw=z.read(member);c.require(raw[:8]==b'\x93NUMPY\x01\x00','Ordinary NPY1 archive')
            n=struct.unpack('<H',raw[8:10])[0];header=ast.literal_eval(raw[10:10+n].decode('latin1'))
            c.require(header['descr']=='<f8' and not header['fortran_order'] and sys.byteorder=='little','C-order binary64 arrays')
            name=member.removesuffix('.npy') if hasattr(member,'removesuffix') else member[:-4]
            values=memoryview(raw[10+n:]).cast('d');c.require(len(values)==math.prod(header['shape']) and all(math.isfinite(v) for v in values),'Finite complete serialized array')
            arrays[name]=values;shapes[name]=list(header['shape'])
    c.require(shapes==dict(native_plus=[173,20],native_minus=[173,20],primitive_base=[5985],primitive_response=[5985,20],
        conjunctive_matrix=[11970,20],conjunctive_rhs=[11970],unit_parameter_Gram=[20,20]),'Serialized dimensions')
    reg=p.read(plan['inputs']['registry']['binding']['path']);reports=[p.read(r['binding']['path']) for r in reg['original_column_reports']]
    native={r['metric']:r for r in contract['native_guard_rows']};midx={m:i for i,m in enumerate(reg['metric_order'])}
    local={r['metric']:r['local_prediction_upper'] for r in contract['existing_two_measured_passing_no_worsening_targets_retained']}
    D=lambda v:Decimal.from_float(float(v));families={};near_max=0.
    numeric=p.read(plan['inputs']['numeric']['binding']['path'])
    with localcontext() as ctx:
        ctx.prec=240
        for row in model['primitive_rows']:
            i=row['index'];family=row['family'];key=row['key'];families[family]=families.get(family,0)+1
            if family=='MSE':
                old=native[key];v=old['E346_value'];slopes=[r['native_rows'][midx[key]]['plus_unit_direction_derivative'] for r in reports]
                lo=Decimal(0);hi=D(min(old['proposal_required_native_upper'],local.get(key,math.inf)))
            elif family=='amplitude_energy':
                old=native[row['lineage']['native']];v=reports[0]['amplitude_energy_primitives'][key]['value'];slopes=[r['amplitude_energy_primitives'][key]['slope'] for r in reports]
                lo=max(Decimal(0),Decimal(old['exact_real_lower_amplitude']))**2;hi=Decimal(old['exact_real_upper_amplitude'])**2
                for j,r in enumerate(reports):
                    branch=r['native_rows'][midx[old['metric']]]['branch'];want=branch['abs_sign']*slopes[j]/(2*branch['amplitude'])
                    observed=r['native_rows'][midx[old['metric']]]['plus_unit_direction_derivative']
                    limit=numeric['slope_abs']+numeric['slope_rel']*max(abs(want),abs(observed));ratio=abs(want-observed)/limit
                    c.require(ratio<=1,'Every native amplitude chain agrees with compiled energy primitive');near_max=max(near_max,ratio)
            elif family=='transition_energy':
                k=i-152;r=reports[0]['peak_transitions'][k];v=r['energy'];slopes=[r['peak_transitions'][k]['energy_plus_derivative'] for r in reports]
                lo=Decimal(0);hi=D(contract['conjunctive_peak_transition_rows'][k]['effective_native_angle_cap'])**2
            else:
                c.require(family=='raw_face','Known smooth primitive family');k=i-2925;r=reports[0]['raw_face_coordinates'][k];guard=contract['conjunctive_raw_face_coordinate_rows'][k]
                v=r['value'];slopes=[r['raw_face_coordinates'][k]['raw_coordinate_plus_derivative'] for r in reports];lo=D(guard['effective_raw_lower']);hi=D(guard['effective_raw_upper'])
            c.require(row['base']==arrays['primitive_base'][i]==v and Decimal(row['lower_exact'])==lo and Decimal(row['upper_exact'])==hi,'Independent original primitive bases and unrelaxed bounds')
            for j,s in enumerate(slopes):
                c.require(arrays['primitive_response'][i*20+j]==s and arrays['conjunctive_matrix'][(2*i)*20+j]==s
                    and arrays['conjunctive_matrix'][(2*i+1)*20+j]==-s,'Independent original per-column values serialized in both sides')
            for side,rhs in enumerate((hi-D(v),D(v)-lo)):
                c.require(Decimal(model['conjunctive_rhs_exact'][2*i+side])==rhs and arrays['conjunctive_rhs'][2*i+side]==float(rhs),'Independent exact RHS and declared nearest-float representation')
        for j,r in enumerate(reports):
            for i,m in enumerate(reg['metric_order']):
                c.require(arrays['native_plus'][i*20+j]==reg['plus_response_rows'][i][j]==r['native_rows'][i]['plus_unit_direction_derivative']
                    and arrays['native_minus'][i*20+j]==reg['minus_response_rows'][i][j]==r['native_rows'][i]['minus_unit_direction_derivative'],'Independent serialized native matrices')
    c.require(families==dict(MSE=96,amplitude_energy=56,transition_energy=2773,raw_face=3060),'All four primitive families')
    c.require(model['native173_original_direct_guards']==contract['native_guard_rows'] and model['canonical42_original_direct_guards']==contract['canonical42_direct_native_predicates']
        and model['retained_two_local_targets']==contract['existing_two_measured_passing_no_worsening_targets_retained'],'Unchanged direct native guards and existing local targets')
    face={(r['lineage']['frame'],r['lineage']['channel_index']):r['index'] for r in model['primitive_rows'] if r['family']=='raw_face'}
    for group,original in zip(model['existential_obligations'],contract['existential_range_obligations']):
        c.require(group['operator']==original['operator'] and group['metric']==original['metric'] and Decimal(group['bound_exact'])==D(original['bound'])
            and group['candidate_primitive_indices']==[face[(frame,ch)] for frame in range(60) for ch in original['indices']] and not group['future_witness_selected'],'All original OR alternatives without witness selection')
    for row,old in zip(model['original1440_floor_links'],contract['original1440_other_face_floor_records']):
        c.require(row['original_floor']==old and row['primitive_index']==face[(old['frame'],old['channel_index'])],'All original floor lineage')
    verification=p.save('independent_serialization_review_v1.json',dict(status='PASS_INDEPENDENT_E394_SERIALIZED_MODEL_MATCHES_ORIGINAL_INPUTS',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observation=exited,serialized_shapes=shapes,primitive_family_counts=families,
        native_amplitude_chain_checks=1120,maximum_chain_error_fraction=near_max,original_OR_alternatives=13680,original_floor_links=1440,
        exact_bounds_and_RHS_independently_reconstructed=True,new_solves=0,new_GPU_calls=0,verification_seconds=time.monotonic()-started))
    summary=dict(status='PASS_E394_COMPLETE_CPU_ANALYSIS_AND_FUTURE_SCOPE_DELIVERED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],
        CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],independent_serialization_binding=verification,
        native_response_shape=[173,20],original28_adjoint_checks=560,diagnostic_rank=20,primitive_quantities=5985,conjunctive_sides=11970,
        existential_groups=7,all_existential_alternatives=13680,original_native_quality_passed=147,native_quality_total=173,
        CPU_worker_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,
        original_numeric_and_scientific_caps_retained=True,new_solves=0,new_parameter_points=0,new_GPU_calls=0,new_updates=0,
        training_authorized=False,paper_files_edited=False,feasibility_status='NOT_ASSESSED',
        future_scope_binding=review['future_scope_binding'],future_solver_executor_implemented=False,
        next_step='Implement and run one bounded CPU assessment of the prepared full primitive affine surrogate under the frozen prospective scope. Preserve all seven existential checks; no automatic finite point, GPU, training or witness search. Solver implementation/numeric configuration must be fixed before execution. Current data/rank is not feasibility or finite safety.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];title='E394完整20方向CPU矩阵核验与可行性方案准备完成'
    notice=(f'> **2026-10-18 {title}**：CPU{review["CPU_seconds"]:.3f}秒、峰值{review["CPU_peak_RSS_bytes"]}字节；原20列173×20真实响应、560伴随、全部原值/门限/42原生守卫及原子恒等式通过。原起点无极值并列/绝对值折点，正反导数精确相反；诊断秩20，不据此声称可行。整理96 MSE、56幅度能量、2773过渡能量、3060面部坐标，共5985量/11970侧界，保留1440下限、7存在组全部13680候选及既有两条更严局部上界；无新见证/取向/系数/权重/余量/半径选择。序列化矩阵、原始门限和精确RHS独立复核通过，原CPU Job/句柄关闭。未来最多两次LP的纯CPU可行性范围已准备，但执行器/求解尚未运行；仅合取条件有解但存在组失败须报未定，浮点不可行不是精确证明。无GPU/网络/新导数/新点/求解/更新/训练/holdout/论文修改，质量仍147/173、完整参数梯度仍28项；下一仅实现并有界评估完整局部模型，不自动真实点或训练。见[完整CPU核验与下一范围]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E394 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):add+='- [x] P1 完成E394完整20列CPU核验、5985量/11970侧约束与7存在组全候选整理及可行性范围；未求解/启动GPU。\n\n'
        path.write_text(text[:pos]+add+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-394 |' not in text,'Unique E394 ledger');pos=text.index('| E-393 |')
    row=f'| E-394 | 完整20方向CPU核验与可行性范围 | 173×20/560伴随；5985原子量/11970侧界/7存在组13680候选 | CPU{review["CPU_seconds"]:.3f}秒，原门限与序列化独立复核，诊断秩20，原资源关闭 | [CPU结果与后续范围](../{target}) | 仅完整局部模型准备；可行性未评估，非有限质量/安全证明 | 无GPU/求解/新点/训练，质量147/173；下一有界CPU评估 |\n'
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('27 open / 381 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Current delivered task and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 27 open tasks'],'Only previous warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E394_DELIVERY_AND_PROTECTED_SOURCES_UNCHANGED',summary_binding=binding,workbench_commands=commands,
        operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_sources_and_manuscripts_unchanged=True,
        no_solver_GPU_point_or_training_started=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'],quality='147/173',next='Bounded CPU affine feasibility only')),flush=True)
if __name__=='__main__':main()
