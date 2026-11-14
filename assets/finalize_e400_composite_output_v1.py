# -*- coding: utf-8 -*-
"""Serialized-output and saved-JVP admission, without importing a framework."""
from pathlib import Path
from fractions import Fraction
import ast,json,math,struct,subprocess,sys,time,zipfile
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import build_e400_composite_output_v1 as p
c=p.c;SOURCE='assets/finalize_e400_composite_output_v1.py'

def arrays(path):
    result={}
    with zipfile.ZipFile(ROOT/path) as z:
        for name in z.namelist():
            raw=z.read(name)
            c.require(raw[:8]==b'\x93NUMPY\x01\x00','Original NPY1 arrays')
            size=struct.unpack('<H',raw[8:10])[0];meta=ast.literal_eval(raw[10:10+size].decode('latin1'))
            formats={'<f8':'d','<f4':'f','|b1':'B'}
            c.require(meta['descr'] in formats and not meta['fortran_order'],'Original C-order floating arrays and boolean masks')
            values=memoryview(raw[10+size:]).cast(formats[meta['descr']])
            c.require(len(values)==math.prod(meta['shape']) and all(math.isfinite(v) for v in values),'Complete finite serialized array')
            result[name[:-4]]=(tuple(meta['shape']),values,meta['descr'])
    return result

def main():
    c.framework_free();began=time.monotonic();plan=p.load('CPU_plan_v1.json');review=p.load('CPU_review_v1.json');outcome=p.load('CPU_outcome_v1.json')
    c.require(review['status']=='PASS_E400_CPU_OUTPUT_COTANGENT_CONSTRUCTED_AND_ADMITTED' and outcome['status']=='PASS_E400_CPU_OUTPUT_AND_RESOURCES_CLOSED' and not outcome['errors'],'Actual bounded worker passed')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    for key in ('complete_review_binding','output_cotangent_binding'):
        b=review[key];c.require(c.snapshot(b['path'])['binding']==b,'Actual worker output SHA')
    cleanup=outcome['owned_cleanup'];h=cleanup['popen_close'];o=h['original_process']
    c.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and h['physical_handle_closed'] and not cleanup['failure_facts'] and h['primary_failure'] is None and not h['secondary_failures'],'Original CPU Job and physical process handle closed')
    from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
    exited=not_live(dict(pid=o['pid'],native_birth_100ns=o['native_create_time_100ns']))
    packet=p.read(plan['inputs']['packet']['binding']['path']);model=p.read(plan['inputs']['model']['binding']['path'])
    a=arrays(review['output_cotangent_binding']['path']);q=a['cotangent'][1];aq=a['independent_cotangent'][1];pq=a['independent_primitive_cotangents'][1]
    c.require(all(row[2]=='<f8' for row in a.values()),'All new output-seed arrays Float64')
    c.require(a['cotangent'][0]==a['independent_cotangent'][0]==a['original_anchor_committed'][0]==(1,60,192) and a['independent_primitive_cotangents'][0]==(21,1,60,192),'All full output shapes')
    for key in ('primitive_values','independent_primitive_values','actual_scalar_coefficients'):c.require(a[key][0]==(21,),'All primitive vector shapes')
    terms=packet['primitive_terms'];weights=a['actual_scalar_coefficients'][1];n=len(q)
    c.require(len(terms)==21 and n==11520 and any(q),'Complete nonzero output cotangent')
    coordinate_errors=[];value_checks=[]
    for x,y in zip(q,aq):
        error=abs(x-y);limit=plan['normal_coordinate_abs']+plan['normal_coordinate_rel']*abs(y)
        c.require(error<=limit,'Every serialized output coordinate agrees');coordinate_errors.append(error)
    for i,t in enumerate(terms):
        c.require(weights[i]==t['actual_signed_Float64_scalar_coefficient'],'Actual Float64 weight retained exactly')
        old=model['primitive_rows'][t['primitive_index']]
        c.require(old['key']==t['key'] and old['family']==t['family'],'Frozen original primitive identity')
        want=old['base'];limit=plan['value_abs']+plan['value_rel']*abs(want)
        errors=[abs(a[key][1][i]-want) for key in ('primitive_values','independent_primitive_values')]
        c.require(max(errors)<=limit,'Independent serialized21 original values');value_checks.append(dict(index=i,key=t['key'],expected=want,max_abs_error=max(errors),numeric_limit=limit))
    # Reassemble the serialized analytic composite from the separately stored21
    # primitive covectors using a distinct accurate summation implementation.
    recomposition_max=0.0
    for k,y in enumerate(aq):
        reconstructed=math.fsum(weights[i]*pq[i*n+k] for i in range(21));error=abs(reconstructed-y)
        c.require(error<=plan['normal_coordinate_abs']+plan['normal_coordinate_rel']*abs(y),'Serialized composite equals fixed weighted primitive adjoints')
        recomposition_max=max(recomposition_max,error)
    gamma=n*sys.float_info.epsilon/(1-n*sys.float_info.epsilon);pairs=[];primitive_checks=[];first=None;primal_count=0
    for j in range(20):
        saved=arrays(plan['inputs']['capture%02d'%j]['binding']['path']);v=saved['tangent_committed'][1]
        c.require(saved['tangent_committed'][0]==(1,60,192) and saved['tangent_committed'][2]=='<f8','Actual full saved Double JVP')
        primals={k:val for k,val in saved.items() if k.startswith('primal_')}
        if first is None:first=primals
        c.require(len(primals)==13 and set(primals)==set(first),'Original13 primal arrays')
        for k,(shape,values,dtype) in primals.items():
            c.require(shape==first[k][0] and dtype==first[k][2] and values.tobytes()==first[k][1].tobytes(),'All260 original primal arrays bit-identical');primal_count+=1
        c.require(saved['primal_committed'][1].tobytes()==a['original_anchor_committed'][1].tobytes(),'Serialized seed anchor equals actual committed output')
        observed=math.fsum(x*y for x,y in zip(q,v));analytic=math.fsum(x*y for x,y in zip(aq,v));expected=p.unpack(packet['actual_rounded_coefficient_projected_expectation_exact'][j])
        independent_expected=sum((Fraction(weights[i])*Fraction(t['original20_primitive_response'][j]) for i,t in enumerate(terms)),Fraction(0))
        c.require(expected==independent_expected,'Machine-coefficient residual retained as exact rational')
        inherited=math.fsum(abs(weights[i])*(plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(t['original20_primitive_response'][j])) for i,t in enumerate(terms))
        accumulation=gamma*math.fsum(abs(x*y) for x,y in zip(q,v));limit=inherited+accumulation
        error=max(abs(observed-float(expected)),abs(analytic-float(expected)))
        c.require(error<=limit,'All20 serialized real-JVP adjoints at original limits')
        pairs.append(dict(direction_index=j,actual_output_seed_pairing=observed,analytic_pairing=analytic,expected_exact=packet['actual_rounded_coefficient_projected_expectation_exact'][j],expected_float=float(expected),maximum_abs_error=error,numeric_limit=limit))
        for i,t in enumerate(terms):
            got=math.fsum(pq[i*n+k]*v[k] for k in range(n));want=t['original20_primitive_response'][j];tol=plan['primitive_slope_abs']+plan['primitive_slope_rel']*abs(want)
            c.require(abs(got-want)<=tol,'All420 serialized primitive-JVP adjoints')
            primitive_checks.append(dict(direction_index=j,term_index=i,absolute_error=abs(got-want),numeric_limit=tol))
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());grad_calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and ast.unparse(x.func)=='torch.autograd.grad']
    c.require(len(grad_calls)==review['CPU_autograd_calls']==1 and all(review[k]==0 for k in ('actual_LP_calls','new_network_VJPs','new_GPU_calls','new_parameter_directions','new_parameter_points','new_updates')),'Single output-gradient callsite and actual zero network actions')
    independent=p.save('independent_serialized_cotangent_review_v1.json',dict(status='PASS_E400_SERIALIZED_OUTPUT_SEED_AND20_REAL_JVPS',finalizer_binding=c.snapshot(SOURCE)['binding'],original_process_exit_observation=exited,
        coordinates_checked=n,maximum_coordinate_abs_error=max(coordinate_errors),primitive_values=value_checks,primitive_direction_checks=primitive_checks,real20_JVP_pairings=pairs,original_primal_arrays_verified=primal_count,
        maximum_composite_recomposition_abs_error=recomposition_max,output_cotangent_squared_norm=math.fsum(x*x for x in q),no_framework_imported=True,no_new_autograd_or_network_call=True,
        offline_parser_correction='Initial serialized review stopped on valid original Float32 first-prefix and boolean-mask arrays. Decoder now preserves their original types and bit identity; no numerical tolerance changed and no autograd/network rerun.',verification_seconds=time.monotonic()-began))
    future=p.save('next_CPU_network_composite_VJP_preparation_scope_v1.json',dict(status='PREPARED_CPU_EXECUTOR_AND_COST_PREPARATION_ONLY',
        output_cotangent_binding=review['output_cotangent_binding'],independent_seed_review_binding=independent,original_reference_protocol_binding=plan['inputs']['original_protocol']['binding'],composite_math_packet_binding=plan['inputs']['packet']['binding'],
        original20_capture_bindings=[plan['inputs']['capture%02d'%j]['binding'] for j in range(20)],
        scope='CPU-only inspect and prepare a bounded full-network composite VJP executor and startup/cost/stop protocol. No model construction or network execution, no VJP, GPU, solve, parameter direction/point, update, training or holdout.',
        future_network_operation='At the frozen E346 full conditional/generated-history reference, compute J_theta(Y)^T q once with the admitted output q held fixed. q dot Y is the linear seed objective, not the original nonlinear scalar away from the anchor.',
        future_required_primal_checks='Original13 primal arrays and original full conditional/generated-history graph; original3 live generated prefixes, reference parity, parameter/buffer/RNG/mode restoration.',
        future_export=dict(named_parameter_tensors=552,coordinates=156042224,raw_Float64_bytes=1248337792,raw_parameter_covectors=1,separate21_parameter_maps_required=False),
        future_adjoint_primary_targets=[dict(direction_index=r['direction_index'],actual_admitted_q_dot_saved_JVP=r['actual_output_seed_pairing']) for r in pairs],
        future_adjoint_secondary_reference='Separately report the original exact rational and actual Float64-coefficient projected expectations and their discrepancies. Never replace them with zero.',
        future_unknowns=['Full parameter aggregate norm and component outside current20 directions','Composite VJP field-evaluation count, measured time, peak memory and export/CPU review cost'],
        output_q_nonzero_does_not_prove_parameter_VJP_nonzero=True,automatic_parameter_direction_or_point_after_VJP=False,
        require_review_existing_E370_VJP_checkpoint_and_replay_executor=True,require_concrete_separately_reviewable_future_resource_budget=True,
        GPU_executor_and_budget_not_yet_prepared_or_authorized=True,maximum_CPU_preparation_seconds=90,parent_seconds=110,CPU_RSS_bytes=2<<30,
        new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False))
    lines=['# E400 单组合输出梯度结果','',
        '已在保存的E346真实起点上构造固定21项组合目标的输出空间梯度。只对1×60×192的CPU输出叶子做了一次自动微分，未调用网络。21项实际Float64权重与原物理量保持不变。','',
        '独立SO(3)转置公式逐坐标核对全部11,520个输出坐标，并核对21个原始标量、420项原子方向导数及20个已有真实网络JVP的组合配对。最终又直接读取保存的数组，以标准库独立复算上述配对、组合及260份原始数组一致性；全部通过。','',
        f'输出梯度与解析公式的最大坐标误差为{max(coordinate_errors):.12g}。输出梯度平方范数约{math.fsum(x*x for x in q):.12g}，为非零；这不证明完整参数梯度非零，也不证明它能扩展现有20个参数方向。精确证书与实际机器系数的微小差异分别保留，没有把实测残差填成零。','',
        f'主CPU工作进程耗时{review["CPU_seconds"]:.3f}秒，峰值RSS为{review["CPU_peak_RSS_bytes"]}字节；原Job与进程句柄已关闭，原进程退出复核通过。无网络VJP、GPU、新参数方向或点、求解、更新及训练。质量仍为147/173，没有新增质量改善证据。','',
        '该结果给下一次完整网络组合VJP提供了实际可读取的种子q。下一步只在CPU准备执行器、参考图一致性核验、成本与停止协议；未来网络阶段计算J_theta^T q，导出一张完整参数法向，不先导出21张。实际耗时、显存与重算成本尚未测量，GPU预算及执行尚未授权。','',
        '完整参数回传后仍需核验实际参数范数、与现有20方向的伴随关系及信息增量，才可讨论是否构造新方向。原42区域、173指标、1440幅度保护和OR条件保持不变。','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    summary=dict(status='PASS_E400_COMPOSITE_OUTPUT_SEED_INDEPENDENTLY_ADMITTED',CPU_review_binding=c.snapshot(p.NS+'/CPU_review_v1.json')['binding'],CPU_outcome_binding=c.snapshot(p.NS+'/CPU_outcome_v1.json')['binding'],
        independent_review_binding=independent,output_cotangent_binding=review['output_cotangent_binding'],readable_result_binding=c.snapshot(p.NS+'/result_summary_zh.md')['binding'],
        CPU_seconds=review['CPU_seconds'],CPU_peak_RSS_bytes=review['CPU_peak_RSS_bytes'],CPU_output_autograd_calls=1,full_output_coordinates_checked=n,primitive_values_checked=21,primitive_JVP_pairs_checked=420,real_network_JVP_pairs_checked=20,
        maximum_coordinate_abs_error=max(coordinate_errors),maximum_composite_pair_abs_error=max(r['maximum_abs_error'] for r in pairs),output_cotangent_squared_norm=math.fsum(x*x for x in q),
        new_network_VJPs=0,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_updates=0,actual_LP_calls=0,training_authorized=False,original_resources_closed=True,original_quality='147/173',
        actual_full_parameter_gradient_unknown=True,no_new_quality_improvement_claim=True,paper_files_edited=False,next_CPU_scope_binding=future,
        next_step='CPU-only prepare full-network composite VJP executor/reference/cost/stop protocol, with separately reviewable future GPU budget; no automatic GPU or new parameter direction.')
    binding=p.save('execution_summary_20261018_v1.json',summary);target=binding['path'];title='E400单组合输出梯度与20真实方向配对复核完成'
    notice=(f'> **2026-10-18 {title}**：CPU{review["CPU_seconds"]:.3f}秒，一次CPU输出自动微分构造固定21项组合种子q；11,520坐标、21原值、420原子导数及20已有真实JVP配对全部通过，保存文件独立复核，原260数组一致、资源关闭。实际Float64系数残差保留，未填零。q非零不证明完整参数梯度非零或可扩展20方向。无网络VJP/GPU/新方向/真实点/LP/更新/训练/holdout/正文修改，质量147/173。下一只CPU准备完整网络组合VJP执行器、参考一致性、成本与停止协议，GPU预算尚未准备或授权。'
        f'见[输出种子与独立复核]({target})。')
    changed=[]
    for name in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/name;text=path.read_text('utf8');c.require(title not in text,'Unique E400 delivery');pos=0 if name=='PROGRESS.md' else text.index('\n')+1
        local=notice.replace('](logs/','](../logs/') if name.startswith('paper-workbench/') else notice;addition='\n'+local+'\n\n'
        if name.endswith('tasks.md'):addition+='- [x] P1 完成E400固定21项组合输出梯度、11,520坐标/420导数/20真实JVP及保存文件独立复核；不新增网络VJP或GPU。\n\n'
        path.write_text(text[:pos]+addition+text[pos:],'utf8');changed.append(name)
    path=ROOT/'paper-workbench/experiments.md';text=path.read_text('utf8');c.require('| E-400 |' not in text,'Unique E400 experiment');pos=text.index('| E-399 |')
    row=(f'| E-400 | 单组合输出空间梯度构造 | 固定21项、11520坐标、20已有真实JVP | CPU{review["CPU_seconds"]:.3f}秒；21原值/420导数/20配对通过，序列化独立复核、原资源闭 | [输出种子与复核](../{target}) | 为未来单组合参数VJP提供种子，未证明参数信息增量或质量改善 | 无网络VJP/GPU/方向/训练，质量147/173；下一CPU执行与成本协议 |\n')
    path.write_text(text[:pos]+row+text[pos:],'utf8');changed.append('paper-workbench/experiments.md')
    commands=[]
    for action in ('update','check'):
        r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(ROOT/'paper-workbench/tools/workbench.py'),action],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=60)
        commands.append(dict(action=action,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr));c.require(r.returncode==0,'Workbench update/check')
    c.require('30 open / 388 done' in commands[0]['stdout'] and 'broken links     : 0' in commands[0]['stdout'],'Delivered task and intact links')
    c.require(commands[1]['stdout'].splitlines()[1:]==['  - missing chapter: 致谢','  - task board contains 30 open tasks'],'Only existing workbench warnings')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row)
    receipt=p.save('post_delivery_checks_v1.json',dict(status='PASS_E400_MAINLINE_OUTPUT_SEED_DELIVERED',summary_binding=binding,workbench_commands=commands,operational_bindings=[c.snapshot(x)['binding'] for x in (*changed,'paper-workbench/DASHBOARD.md')],protected_inputs_sources_and_manuscripts_unchanged=True,no_GPU_or_network_derivative_started=True))
    c.framework_free();print(json.dumps(dict(status=summary['status'],receipt=receipt,CPU_seconds=review['CPU_seconds'],quality='147/173')),flush=True)
if __name__=='__main__':main()
