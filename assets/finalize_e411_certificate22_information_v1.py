# -*- coding: utf-8 -*-
"""Independent exact recovery/witness review, no AD or new parameter derivative."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e411_certificate22_information_v1 as p
from assets.finalize_e399_certificate_information_v1 import independent_features,add
from assets.finalize_e400_composite_output_v1 import arrays
c=p.c;SOURCE='assets/finalize_e411_certificate22_information_v1.py'

def atom(value):return tuple(tuple(x) if isinstance(x,list) else x for x in value)

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');out=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='COMPLETE_E411_CPU22_INFORMATION_AUDIT_NO_NEW_DERIVATIVE' and out['status']=='PASS_E411_INFORMATION_AND_RESOURCES_CLOSED' and not out['errors'],'Actual completed bounded information audit')
    c.require(review['CPU_seconds']<90 and out['parent_seconds']<110 and review['CPU_peak_RSS_bytes']<2<<30,'CPU90/parent110/2GiB')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('information_binding','composite_math_packet_binding'):c.require(c.snapshot(review[key]['path'])['binding']==review[key],'Complete frozen actual information artifacts')
    audit=p.read(review['information_binding']['path']);packet=p.read(review['composite_math_packet_binding']['path']);get=lambda key:p.read(plan['inputs'][key]['binding']['path'])
    model=get('model');registry=get('registry');manifest=get('manifest');oldpacket=get('old_packet');certificate=get('certificate');native={row['metric']:row for row in model['native173_original_direct_guards']}
    primitives={row['key']:row for row in model['primitive_rows']};amps={row['lineage']['native']:row for row in model['primitive_rows'] if row['family']=='amplitude_energy'}
    known=lambda metric:independent_features(amps[metric] if native[metric]['kind']=='native_absolute_amplitude_error' else primitives[metric],native)
    raw20=[known(metric) for metric in manifest['current28_metrics'][:20]];old_composite={};seed=arrays(plan['inputs']['old_seed']['binding']['path'])
    stored_coefficients=seed['actual_scalar_coefficients'][1]
    c.require(len(stored_coefficients)==len(oldpacket['primitive_terms'])==21,'Actual previously acquired21-term output seed')
    for term,stored in zip(oldpacket['primitive_terms'],stored_coefficients):
        row=model['primitive_rows'][term['primitive_index']];c.require(row['key']==term['key'] and float(stored).hex()==float(term['actual_signed_Float64_scalar_coefficient']).hex(),'Old acquired composite uses its actual machine weights, not exact old multipliers')
        add(old_composite,independent_features(row,native),F(stored))
    acquired=raw20+[old_composite];all_raw_atoms=set().union(*(set(row) for row in raw20))
    old_extra_atom=next((key for key,value in old_composite.items() if value and key not in all_raw_atoms),None)
    c.require(old_extra_atom is not None,'Independent one-atom witness: acquired composite is an additional formal scalar row beyond raw20')
    c.require(audit['formal_scalar_rank']==21 and audit['direct_parameter_maps']==21,'Formal rank21 refers to universal scalar identities only')
    for row,metric in zip(audit['all28_raw_support_recipes'],manifest['current28_metrics']):
        reconstructed={}
        for coefficient,base in zip(row['raw20_coordinates'],raw20):add(reconstructed,base,p.unpack(coefficient))
        c.require(row['metric']==metric and reconstructed==known(metric),'All28 raw-support identities independently reassembled')
    def validate_coverage(target,result):
        if result['recoverable']:
            reconstructed={};c.require(len(result['coordinates'])==21,'All21 acquired scalar coordinates retained')
            for coefficient,base in zip(result['coordinates'],acquired):add(reconstructed,base,p.unpack(coefficient))
            c.require(reconstructed==target,'Independent positive exact recovery recipe')
            return True
        functional={atom(term['atom']):p.unpack(term['coefficient']) for term in result['witness']['terms']}
        c.require(len(functional)==len(result['witness']['terms'])<=22,'Complete explicit formal annihilator witness')
        evaluate=lambda row:sum((value*row.get(key,F(0)) for key,value in functional.items()),F(0))
        c.require(all(evaluate(base)==0 for base in acquired),'Witness annihilates all20 raw scalar supports plus actual acquired composite')
        c.require(evaluate(target)==p.unpack(result['witness']['target_value'])!=0,'Witness detects the target independently of elimination algorithm')
        return False
    c.require(validate_coverage(old_composite,audit['old_composite_formal_recipe']),'Actual21st acquired scalar included in audit')
    aggregate={};machine_aggregate={};covered=[];uncovered=[];exact=[F(0)]*21;machine=[F(0)]*21
    data=arrays(plan['inputs']['arrays']['binding']['path']);A=data['primitive_response'][1];c.require(data['primitive_response'][0]==(5985,21),'All21 actual primitive response columns')
    c.require(len(audit['certificate22_target_rows'])==len(packet['primitive_terms'])==len(certificate['multipliers'])==22,'Full new22-term certificate packet')
    for record,term,side,y_raw in zip(audit['certificate22_target_rows'],packet['primitive_terms'],certificate['original_side_indices'],certificate['multipliers']):
        primitive=model['primitive_rows'][side//2];target=independent_features(primitive,native);sign=1 if side%2==0 else -1;y=p.unpack(y_raw);rounded=F(term['actual_signed_Float64_scalar_coefficient'])
        c.require(record['original_side_index']==term['original_side_index']==side and term['primitive_index']==side//2 and term['key']==primitive['key'] and term['family']==primitive['family'] and term['sign']==sign and term['exact_certificate_multiplier']==y_raw,'Same original22 primitive sides, signs and positive certificate weights')
        c.require(float(sign*y).hex()==float(term['actual_signed_Float64_scalar_coefficient']).hex() and rounded-sign*y==p.unpack(term['exact_machine_coefficient_rounding_difference']),'Exact machine coefficient conversion and residual, never zero-filled')
        add(aggregate,target,sign*y);add(machine_aggregate,target,rounded)
        if validate_coverage(target,record['coverage_with_acquired21']):covered.append(side)
        else:uncovered.append(side)
        c.require(len(term['original21_primitive_response'])==21,'Every actual projected response retained')
        for j,value in enumerate(term['original21_primitive_response']):
            c.require(float(value).hex()==A[primitive['index']*21+j].hex(),'All462 actual scalar response pairs in packet')
            exact[j]+=sign*y*F(value);machine[j]+=rounded*F(value)
    c.require(len(covered)==audit['recoverable_with_acquired21']==review['recoverable_with_acquired21']==5 and len(uncovered)==17,'Observed5 exact recoveries and17 formal nonmembership witnesses')
    c.require(not validate_coverage(aggregate,audit['exact_certificate_aggregate_coverage']) and not validate_coverage(machine_aggregate,audit['actual_machine_scalar_aggregate_coverage']),'Both exact and actual machine-weight new aggregates formally unrecovered with acquired21')
    c.require(all(value==0 for value in exact) and machine==[p.unpack(value) for value in packet['actual_rounded_coefficient_projected_expectation_exact']],'Independent exact21 cancellations and preserved machine-rounding expectations')
    c.require(review['actual_machine_projected_max_abs']==max(abs(float(value)) for value in machine),'Machine residual summary retained')
    authority=get('map_authority')['big_files'][:20]+[get('all21_map_authority')['parameter_maps'][0]]
    c.require(len(audit['large_map_identity_observations'])==len(authority)==21 and authority[-1]['binding']==registry['new_direction']['source_gradient_binding'],'All actually acquired21 full-map identities covered')
    for row,observation in zip(authority,audit['large_map_identity_observations']):c.require(observation['binding']==row['binding'] and c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'] and not observation['new_full_SHA_read'],'Original map identities only, no new26GB read claimed')
    clean=out['owned_cleanup'];handle=clean['popen_close'];process=handle['original_process']
    c.require(clean['job_empty'] and clean['job_close']['closed'] and handle['physical_handle_closed'] and not clean['failure_facts'] and handle['primary_failure'] is None and not handle['secondary_failures'],'Original CPU process/Job/physical handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    independent=p.save('independent_formal21_witnesses_and22_packet_v1.json',dict(status='PASS_E411_INDEPENDENT_FORMAL21_RECOVERY_AND22_PACKET',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit=exited,all28_raw_support_recipes_exact=True,old_acquired_composite_formal_extra_atom_witness=dict(atom=list(old_extra_atom),coefficient=p.pack(old_composite[old_extra_atom])),acquired_composite_actual_Float64_weights_match_saved_seed=True,recovered_target_sides=covered,formal_nonmembership_target_sides=uncovered,all17_witnesses_annihilate_all21_acquired_formal_rows=True,exact_and_machine_aggregate_nonmembership_witnesses_passed=True,actual_scalar_pairs_checked=462,all21_exact_certificate_projections_zero=True,machine_projected_expectations_exact=[p.pack(value) for value in machine],machine_projected_max_abs=max(abs(float(value)) for value in machine),no_actual_parameter_independence_or_minimum_VJP_count_claim=True,actual_new_full_parameter_aggregate_unknown=True,verification_seconds=time.monotonic()-began))
    # Freeze next CPU output-only scope. Do not invoke output AD this turn.
    captures=[]
    for entry in registry['original_column_reports']:
        c.require(c.snapshot(entry['binding']['path'])['binding']==entry['binding'],'Actual report lineage SHA')
        report=p.read(entry['binding']['path']);binding=report.get('original_raw_capture_binding',report.get('original_capture_binding'))
        c.require(binding is not None and c.snapshot(binding['path'])['binding']==binding,'Saved genuine capture binding for prospective21 pairings')
        captures.append(dict(index=entry['index'],binding=binding))
    c.require([row['index'] for row in captures]==list(range(21)),'No missing21st actual JVP')
    old_output_plan=p.read('logs/e400_composite_output_cotangent_20261018/CPU_plan_v1.json')
    for key in ('bank','contract','original_protocol'):c.verify(old_output_plan['inputs'][key])
    numeric_keys=('value_abs','value_rel','normal_coordinate_abs','normal_coordinate_rel','primitive_slope_abs','primitive_slope_rel','composite_pairing_formula')
    future=p.save('next_CPU_certificate22_output_cotangent_scope_v1.json',dict(status='PREPARED_CPU_OUTPUT22_TERM_COTANGENT21_PAIRINGS_NOT_RUN',composite_packet_binding=review['composite_math_packet_binding'],independent_information_binding=independent,bank_binding=old_output_plan['inputs']['bank']['binding'],original_contract_binding=old_output_plan['inputs']['contract']['binding'],original_reference_scope_binding=old_output_plan['inputs']['original_protocol']['binding'],original21_capture_bindings=captures,old_composite_output_seed_binding=plan['inputs']['old_seed']['binding'],existing21_registry_binding=plan['inputs']['registry']['binding'],inherited_numeric_limits={key:old_output_plan[key] for key in numeric_keys},
        scope='Construct exactly one22-term physical-output cotangent at saved E346 output on CPU, with one output-leaf AD evaluation only. Independently check all22 primitive scalars and analytic physical cotangents, all11520 aggregate coordinates, exact13-primal parity across21 actual captures and all21 actual JVP pairings with real Float64 coefficient residuals. Reuse E400 numerical rules unchanged, do not relax scientific caps. Report relation to old output seed only as output-space information, not full parameter novelty. No network/model/parameter VJP, GPU, solver, full parameter map read, new parameter direction/point/radius/witness, update or training. At most prepare a later full-network composite VJP protocol after input admission; no automatic acquisition.',worker_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_CPU_output_gradient_evaluations=1,maximum_LP_calls=0,full_parameter_map_reads=0,new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False,later_GPU_executor_or_budget_not_authorized=True,required_dimension_checks='Old E400 capture loop20 and primitive count21 must become21 captures and22 terms. Test actual input dimensions/dependencies before consuming the one output-AD run.'))
    title='E411新22项证书信息覆盖核查完成，已纳入现有第21组合梯度'
    covered_names=[model['primitive_rows'][side//2]['key'] for side in covered]
    lines=['# E411 新22项证书的信息覆盖','',
        '本轮将已有20张原始参数图与已采集的第21张组合参数图一起纳入形式支持基底；第21项使用原保存输出种子的实际Float64系数，没有用精确旧证书权重冒充实际网络标量。全部28项原生信息的支持恢复公式独立重建通过。大参数文件只核对归档绑定和当前身份，未重读内容或声称新SHA全检。','',
        '新22项中5项可按已核验恒等式恢复，另17项均有显式形式不可恢复见证。每个见证独立验证为：对已有21个形式标量为0，对目标不为0。新增组合图没有使这17项中的任何一项获得恢复。新的完整证书组合和实际舍入系数组合也都有同类见证。','',
        '形式标量不可恢复不等于实际参数梯度独立；网络Jacobian仍可能产生额外抵消。新组合完整参数梯度的范数及现有21方向之外的分量仍未知，不能承诺一次新回传必然有效，也不意味着要采集17张梯度图。','',
        f'精确新证书对全部21列仍严格抵消。实际Float64标量系数有舍入残差，21列预期的最大绝对值为{max(abs(float(value)) for value in machine):.12g}，全部保留，未填零。未来参数内积必须延续E406/E407稳定计算规则。','',
        '可复用的5项为：','']+[f'- {name}' for name in covered_names]+['',
        '已固定一个22项组合标量的数学输入包。下一步先在CPU构造单个输出余切向量（cotangent），独立核对全部11520坐标和21份已有真实JVP配对；这不产生新参数梯度。通过后才评估是否值得准备一次完整网络组合回传，不自动启动GPU。','',
        f'本轮CPU工作进程{review["CPU_seconds"]:.3f}秒，观察最高RSS {review["CPU_peak_RSS_bytes"]}字节，原进程/Job/物理句柄均关闭。无LP、AD、网络、GPU、新参数方向/点、更新或训练，质量仍147/173。','',
        '下一CPU范围最多90秒、仅一次输出叶子求导；新执行器尚未运行。暂不需要开启GPU服务器。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=p.save('execution_summary_20261018_v1.json',dict(status='PASS_E411_NEW22_FORMAL_INFORMATION_AUDIT_INDEPENDENTLY_ADMITTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],information_binding=review['information_binding'],composite_math_packet_binding=review['composite_math_packet_binding'],independent_review_binding=independent,readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],CPU_seconds=review['CPU_seconds'],parent_seconds=out['parent_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],original_resources_closed=True,direct_parameter_maps=21,original_raw_maps=20,native_information_rows=28,certificate_terms=22,recoverable_with21=5,not_formally_recovered_with21=17,all17_independent_formal_witnesses_passed=True,aggregate_exact_and_machine_formally_unrecovered=True,actual_full_parameter_aggregate_unknown=True,no_parameter_independence_or_minimum_VJP_claim=True,actual_machine_projected_max_abs=max(abs(float(value)) for value in machine),full_parameter_map_reads=0,new_LP_calls=0,new_GPU_calls=0,new_network_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,training_authorized=False,paper_files_edited=False,original_quality='147/173',next_CPU_scope_binding=future))
    notice=f'> **2026-10-18 {title}**：20原图+实际Float64系数的第21组合图，28支持恢复精确重放；新22项5可复用/17形式不可恢复，逐项及新精确/机器组合的见证独立核对，不等于参数Jacobian独立或至少17次VJP。全部21实际投影精确证书为0，机器系数预期最大{max(abs(float(value)) for value in machine):.3g}保留。CPU{review["CPU_seconds"]:.3f}秒、资源闭，大图只身份核对；无LP/AD/GPU/网络/方向/点/更新/训练/正文修改，质量147/173。下一CPU单22项输出cotangent/21真实JVP配对，最多90秒、一次输出AD；不自动参数回传。见[信息覆盖与单组合输入](logs/e411_certificate22_information_20261018/execution_summary_20261018_v1.json)。'
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;body=path.read_text('utf8');c.require(title not in body,'Unique E411 delivery');position=0 if name=='PROGRESS.md' else body.index('\n')+1;local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E411现有21图对新22证书项的形式信息审计，5恢复/17显式见证及组合未恢复独立通过，固定单22项数学输入；未新增AD或GPU回传。\n\n'
        path.write_text(body[:position]+addition+body[position:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';body=path.read_text('utf8');c.require('| E-411 |' not in body,'Unique E411 ledger');position=body.index('| E-410 |');row=f'| E-411 | 新22证书信息覆盖/现有21图 | 原20图+实际系数的组合图，28支持公式与显式形式见证 | 5可恢复/17形式无恢复，组合亦无恢复；CPU{review["CPU_seconds"]:.3f}秒、资源闭；非参数独立证明 | [信息审计与组合包](../{summary["path"]}) | 实际新参数组合范数/新信息仍未知，质量147/173 | 下一CPU单22项输出cotangent+21真实JVP；无新LP/GPU/参数点/训练 |\n';path.write_text(body[:position]+row+body[position:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60);c.require(result.returncode==0,'Workbench refresh/check');commands.append(dict(action=action,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    c.require('broken links     : 0' in commands[0]['stdout'],'No broken workbench links')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E411_INFORMATION_AND22_PACKET_DELIVERED_NO_AD_OR_GPU',summary_binding=summary,workbench_commands=commands,operational_bindings=[c.snapshot(path)['binding'] for path in (*changed,'paper-workbench/DASHBOARD.md')],sources_and_protected_manuscripts_unchanged=True,no_following_output_AD_parameter_VJP_GPU_solve_or_training_started=True,independent_review_seconds=time.monotonic()-began))
    c.framework_free();print(json.dumps(dict(status='PASS_E411_5_RECOVERIES_17_FORMAL_GAPS_NO_NEW_DERIVATIVE',receipt=receipt,CPU_seconds=review['CPU_seconds'],covered=5,formal_gaps=17,actual_machine_projected_max_abs=max(abs(float(value)) for value in machine))),flush=True)

if __name__=='__main__':main()
