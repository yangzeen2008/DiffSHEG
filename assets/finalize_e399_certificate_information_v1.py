# -*- coding: utf-8 -*-
"""Independent formal witnesses and actual projected-pair checks, no network."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e399_certificate_information_v1 as p
c=p.c;SOURCE='assets/finalize_e399_certificate_information_v1.py'
def independent_features(row,native):
    family=row['family']
    if family=='MSE':
        r=native[row['key']];den=len(r['stencils'])*len(r['group_indices'])
        return {('M',r['component'],tuple(stencil),i):F(1,den) for stencil in r['stencils'] for i in r['group_indices']}
    if family=='transition_energy':
        r=row['lineage'];return {('P',r['frame_from'],r['frame_to'],r['joint_index']):F(1)}
    r=native[row['lineage']['native']];a,b=r['span'];gesture=r['amplitude_kind'].startswith('gesture')
    group=native['component_mse/%s/full/%s'%('gesture_pose' if gesture else 'face_reconstruction',r['group'])]['group_indices']
    numerator=2 if gesture else 1;den=(b-a)**2*len(group);tag='P' if gesture else 'F'
    return {(tag,i,j,k):F(numerator,den) for i in range(a,b) for j in range(i+1,b) for k in group}
def add(out,row,value):
    for k,v in row.items():
        q=out.get(k,F(0))+value*v
        if q:out[k]=q
        elif k in out:del out[k]
def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E399_BOUNDED_CPU_INFORMATION_AUDIT_COMPLETED' and outcome['status']=='PASS_E399_CPU_INFORMATION_AND_RESOURCES_CLOSED' and not outcome['errors'],'Actual bounded information audit completed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    cleanup=outcome['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
    c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job/process physically closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    for key in ('exact_support_information_binding','prospective_composite_math_packet_binding'):
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Original admitted small artifact SHA')
    audit=p.read(review['exact_support_information_binding']['path']);packet=p.read(review['prospective_composite_math_packet_binding']['path'])
    manifest=p.read(plan['inputs']['manifest']['binding']['path']);spec=p.read(plan['inputs']['spec']['binding']['path']);model=p.read(plan['inputs']['model']['binding']['path'])
    contract=p.read(plan['inputs']['contract']['binding']['path']);native={r['metric']:r for r in contract['native_guard_rows']}
    primitives={r['key']:r for r in model['primitive_rows']};amp={r['lineage']['native']:r for r in model['primitive_rows'] if r['family']=='amplitude_energy'}
    def known(m):return independent_features(amp[m] if native[m]['kind']=='native_absolute_amplitude_error' else primitives[m],native)
    known20=[known(m) for m in manifest['current28_metrics'][:20]];all_atoms=set().union(*(set(r) for r in known20))
    for row,m in zip(audit['all28_exact_support_recoveries'],manifest['current28_metrics']):
        reconstructed={}
        for coefficient,base in zip(row['exact_raw20_support_coordinates'],known20):add(reconstructed,base,p.unpack(coefficient))
        c.require(row['metric']==m and reconstructed==known(m),'Independent exact reassembly of every raw28 support row')
    # A linear functional annihilating all known rows but not a target is a
    # constructive witness of nonmembership in the audited formal row space.
    signatures={};atom_sig={}
    for atom in sorted(all_atoms):
        signature=tuple(r.get(atom,F(0)) for r in known20);atom_sig[atom]=signature;signatures.setdefault(signature,[]).append(atom)
    witnesses=[];aggregate={};recoverable=[]
    for row,term in zip(audit['certificate21_target_rows'],packet['primitive_terms']):
        primitive=model['primitive_rows'][row['original_side_index']//2];target=independent_features(primitive,native)
        add(aggregate,target,p.unpack(term['exact_certificate_multiplier'])*term['sign'])
        if row['exactly_recoverable_under_audited_identities']:
            reconstructed={}
            for coefficient,base in zip(row['raw20_coordinates'],known20):add(reconstructed,base,p.unpack(coefficient))
            c.require(reconstructed==target,'Independent exact recovered target recipe');recoverable.append(row['original_side_index']);continue
        witness=None
        for atom in sorted(target):
            if atom not in all_atoms:
                witness=dict(positive_atom=list(atom),negative_atom=None,target_functional_value=p.pack(target[atom]));break
            other=next((k for k in signatures[atom_sig[atom]] if target.get(k,F(0))!=target[atom]),None)
            if other is not None:
                c.require(all(r.get(atom,F(0))-r.get(other,F(0))==0 for r in known20),'Formal difference functional annihilates all20 known rows')
                witness=dict(positive_atom=list(atom),negative_atom=list(other),target_functional_value=p.pack(target[atom]-target.get(other,F(0))));break
        c.require(witness is not None,'Constructive formal nonmembership witness, not only name mismatch')
        witnesses.append(dict(original_side_index=row['original_side_index'],key=row['key'],witness=witness,
            scope='Only declared scalar/support identities. Not a parameter-Jacobian independence proof.'))
    c.require(len(recoverable)==5 and len(witnesses)==16,'All21 individually audited')
    aggregate_witness=next((k for k,v in aggregate.items() if k not in all_atoms and v),None)
    c.require(aggregate_witness is not None,'A nonzero aggregate formal atom absent from known support; aggregate not formally recoverable')
    reports=[p.read(plan['inputs']['report%02d'%j]['binding']['path']) for j in range(20)];exact=[F(0)]*20;machine=[F(0)]*20
    for term in packet['primitive_terms']:
        primitive=model['primitive_rows'][term['primitive_index']];coefficient=term['sign']*p.unpack(term['exact_certificate_multiplier']);rounded=F(float(term['actual_signed_Float64_scalar_coefficient']))
        c.require(rounded-coefficient==p.unpack(term['exact_machine_coefficient_rounding_difference']),'Exact actual-machine coefficient rounding bookkeeping')
        for j,report in enumerate(reports):
            if primitive['family']=='amplitude_energy':value=report['amplitude_energy_primitives'][primitive['key']]['slope']
            elif primitive['family']=='MSE':value=next(r['plus_unit_direction_derivative'] for r in report['native_rows'] if r['metric']==primitive['key'])
            else:
                t=primitive['lineage'];value=next(r['energy_plus_derivative'] for r in report['peak_transitions'] if (r['frame_to'],r['joint_index'])==(t['frame_to'],t['joint_index']))
            c.require(value==term['original20_primitive_response'][j],'All420 actual scalar direction observations in packet')
            exact[j]+=coefficient*F(float(value));machine[j]+=rounded*F(float(value))
    c.require(all(v==0 for v in exact) and machine==[p.unpack(v) for v in packet['actual_rounded_coefficient_projected_expectation_exact']],
        'Independent exact20 projected cancellations and actual rounded expectations')
    independent=p.save('independent_formal_witness_and_packet_review_v1.json',dict(status='PASS_E399_CONSTRUCTIVE_FORMAL_WITNESSES_AND_ACTUAL_PACKET',
        finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observation=exited,all28_recovery_formulas_reassembled_exactly=True,
        recoverable_target_sides=recoverable,formal_nonmembership_witnesses=witnesses,
        aggregate_formal_nonmembership_witness=dict(atom=list(aggregate_witness),coefficient=p.pack(aggregate[aggregate_witness])),
        original21_by20_actual_scalar_pairs_checked=420,original_exact_certificate20_sums_zero=True,
        actual_rounded_expectation_exact=[p.pack(v) for v in machine],actual_rounded_expectation_max_abs=max(abs(float(v)) for v in machine),
        no_claim_16_parameter_gradients_independent_or_16_VJPs_required=True,full_parameter_aggregate_orthogonal_component_unknown=True,
        verification_seconds=time.monotonic()-began))
    # Next CPU stage makes the one output-space cotangent concrete before any
    # network VJP. It is explicitly different from a new parameter derivative.
    old_protocol=p.read('logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json');bank=next(r['binding'] for r in old_protocol['materials'] if r['role']=='bank')
    captures=[]
    for entry,report in zip(p.read(plan['inputs']['registry']['binding']['path'])['original_column_reports'],reports):
        b=report.get('original_raw_capture_binding',report.get('original_capture_binding'));captures.append(dict(index=entry['index'],binding=b))
    future=p.save('next_CPU_composite_output_cotangent_scope_v1.json',dict(status='PREPARED_CPU_OUTPUT_SPACE_ONLY_NOT_RUN',
        composite_packet_binding=review['prospective_composite_math_packet_binding'],bank_binding=bank,original20_capture_bindings=captures,
        original_contract_binding=plan['inputs']['contract']['binding'],original_reference_scope_binding=plan['inputs']['original_numeric']['binding'],
        independent_information_review_binding=independent,
        scope='Construct one physical-output-space cotangent of the frozen21-term scalar using saved E346 output/GT/statistics only. CPU output geometry differentiation is allowed, network/model/parameter VJP is not. Check scalar/primitives independently, all11520 output coordinates, and all20 saved real JVP pairings including actual rounded coefficient residual. This is input preparation for a possible later full-network composite VJP, not a parameter gradient.',
        worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_LP_calls=0,
        maximum_CPU_output_gradient_evaluations=1,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,
        require_original_numeric_checks_frozen_before_run=True,automatic_retries=0,training_authorized=False,
        later_GPU_executor_and_budget_not_prepared_or_authorized=True))
    title='E399证书法向信息覆盖与单组合回传输入审计完成'
    lines=['# E399 主线信息审计结果','',
        '已核对原28项参数法向信息：20张直接参数图、8项解析恢复。精确重建全部28项支持公式，并保留原560项真实伴随核对。未重读约25GB大图内容，仅核对归档绑定与当前文件身份，不称为新的全文件SHA验证。',
        '', '证书21项中5项可精确复用：嘴颌重建内部、左手指姿态内部、右臂姿态内部、右手指姿态内部、右臂姿态接缝。其余16项在所核查的时间支持、解剖均值、对称帧对旋转距离与表情方差恒等式下，均有显式的形式空间不可恢复见证。证书组合本身亦存在此类见证。',
        '', '这些是标量恒等式的信息边界，不证明实际参数梯度独立、不排除参数Jacobian导致的额外抵消，也不意味着必须新增16次VJP。完整参数组合的范数和当前20方向之外的分量仍未知。',
        '', '已固定一个包含全部21项的组合标量及其物理来源。未来可针对这个标量申请一次组合VJP，不必先导出21张法向。一次VJP不等于一次场求值，其GPU时间、显存和重算成本尚未测量；执行器和预算未准备/未授权。',
        '', f'原精确证书对20列实际投影响应严格抵消。真正送入Float64计算的系数存在舍入差异，组合预期最大绝对值为{max(abs(float(v)) for v in machine):.12g}，已保存而非填零。',
        '', '下一步先在CPU上构造单个物理输出空间cotangent，并与20份已有真实JVP配对核验；这不调用网络，不产生新参数梯度。通过后再准备完整网络组合VJP的执行与成本协议。',
        '', f'本次CPU工作进程{review["CPU_seconds"]:.3f}秒、峰值RSS {review["CPU_peak_RSS_bytes"]}字节，原Job/进程句柄关闭。无LP、VJP、GPU、新参数方向或点、参数更新及训练，质量仍147/173。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E399_INFORMATION_AUDIT_AND_COMPOSITE_INPUTS_INDEPENDENTLY_ADMITTED',
        CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        independent_review_binding=independent,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        exact_support_information_binding=review['exact_support_information_binding'],composite_math_packet_binding=review['prospective_composite_math_packet_binding'],
        CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],direct_parameter_maps=20,analytic_recovery_rows=8,
        original28_support_formulas_exactly_reassembled=True,original560_adjoint_checks_retained=True,
        certificate_target_count=21,certified_recoverable=5,no_certified_recovery_under_checked_identities=16,
        individual_and_aggregate_formal_witnesses_independently_verified=True,actual_full_parameter_aggregate_unknown=True,
        no_minimum_VJP_count_or_parameter_independence_claim=True,actual_LP_calls=0,new_VJPs=0,new_GPU_calls=0,new_network_derivatives=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,
        large_parameter_maps_identity_only_not_new_full_SHA=True,original_resources_closed=True,original_quality='147/173',training_authorized=False,paper_files_edited=False,
        next_CPU_output_scope_binding=future,
        next_step='CPU-only construct one frozen21-term physical-output cotangent from saved E346 output and compare all20 saved real network JVP pairings. No network VJP/model/GPU/direction/point/solve/training. Only after CPU input admission prepare a separately bounded full-network composite VJP with measured resource/cost protocol.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path']
    notice=(f'> **2026-10-18 {title}**：CPU{review["CPU_seconds"]:.3f}秒，原20图+8恢复的28信息公式精确复算，560已有伴随保持；大图仅原绑定/当前身份核对，非新25GB全SHA。21证书项5可复用、16在所查恒等式下无恢复；逐项及组合形式空间见证独立核验，不宣称真实参数独立或至少16VJP。'
        '固定单个21项组合标量与20实测投影期待；精确乘子投影为0，实际Float64舍入残差保留。全参数组合范数/正交分量仍未知，未构造新方向。一次组合VJP不是一次场求值，GPU成本未知、执行器/预算未准备或授权。'
        '原CPU资源关闭，无LP/VJP/GPU/新网络导数/参数方向/真实点/更新/训练/holdout/正文修改，质量147/173。下一只CPU构造输出cotangent并与20已有真实JVP核验，通过后再准备完整网络回传协议。'
        f'见[信息审计与单组合输入]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E399 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local_notice=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;add_text='\n'+local_notice+'\n\n'
        if name.endswith('tasks.md'):add_text+='- [x] P1 完成E399原28信息/21证书项支持恒等式审计、5复用/16形式见证及单组合标量输入固定；不新增VJP/GPU/方向。\n\n'
        path.write_text(text[:pos]+add_text+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-399 |' not in text,'Unique E399 ledger');pos=text.index('| E-398 |')
    row=(f'| E-399 | 证书组合信息与单VJP输入准备 | 原28支持、21项形式恢复与20真实投影 | CPU{review["CPU_seconds"]:.3f}秒；5可复用/16形式见证，组合输入固定，原资源闭 | [CPU审计与边界](../{target}) | 无真实参数独立/VJP次数下界或质量主张，GPU成本未知 | 无LP/VJP/GPU/方向/训练，质量147/173；下一CPU输出cotangent核验 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('30 open / 387 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Mainline task delivered and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E399_MAINLINE_INFORMATION_AUDIT_DELIVERED_NO_NEW_VJP',summary_binding=binding,workbench_commands=commands,
        operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_sources_and_manuscripts_unchanged=True,
        no_new_VJP_GPU_direction_parameter_point_or_training=True))
    print(json.dumps(dict(status=summary['status'],binding=receipt,CPU_seconds=review['CPU_seconds'],quality='147/173')),flush=True)
if __name__=='__main__':main()
