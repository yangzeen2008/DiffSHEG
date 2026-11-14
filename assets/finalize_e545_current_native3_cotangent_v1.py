"""Framework-free readback of the actual native3 seed and stable current pairs."""
from pathlib import Path
from fractions import Fraction as F
import json,math,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e545_current_native3_cotangent_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
from assets.audit_e273_single_real_field_precision_v1 import not_live
c=p.c;NS=p.NS
SOURCE='assets/finalize_e545_current_native3_cotangent_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def exact_dot(first,second):
    return sum((F(x)*F(y) for x,y in zip(first,second)),F(0))


def main():
    c.framework_free();began=time.monotonic();plan=p.read(NS+'/CPU_plan_v1.json');worker=p.read(NS+'/CPU_worker_result_v1.json');owned=p.read(NS+'/CPU_owned_outcome_v1.json')
    for b in plan['input_bindings']:p.check(b)
    for key in ('seed_binding','array_binding','review_binding'):p.check(worker[key])
    c.require(worker['status']=='COMPLETE_CURRENT_NATIVE3_OUTPUT_COTANGENT' and worker['CPU_output_AD_calls']==1
        and not owned['errors'] and owned['resources_closed'] and p.p.closed(owned['owned_cleanup']),'Complete single output AD and original resource closure')
    proc=owned['owned_cleanup']['popen_close']['original_process'];exit_fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    seed=p.read(worker['seed_binding']['path']);review=p.read(worker['review_binding']['path']);packet=p.read(plan['scalar_packet_binding']['path'])
    a=arrays(worker['array_binding']['path']);n=11520
    c.require(set(a)=={'cotangent','independent_cotangent','independent_native_cotangents','original_anchor_committed','native_values'}
        and all(r[2]=='<f8' for r in a.values()),'Exactly full Float64 cotangent and native arrays')
    c.require(a['cotangent'][0]==a['independent_cotangent'][0]==a['original_anchor_committed'][0]==(1,60,192)
        and a['independent_native_cotangents'][0]==(3,1,60,192) and a['native_values'][0]==(3,),'Exact complete array shapes')
    q=a['cotangent'][1];aq=a['independent_cotangent'][1];pq=a['independent_native_cotangents'][1];y=a['original_anchor_committed'][1]
    rules=plan['numeric_rules'];terms=packet['primitive_terms'];weights=[r['actual_signed_Float64_scalar_coefficient'] for r in terms]
    coordinate=[];recomposition=[]
    for k,(x,other) in enumerate(zip(q,aq)):
        limit=rules['normal_coordinate_abs']+rules['normal_coordinate_rel']*abs(other)
        c.require(abs(x-other)<=limit,'Every serialized actual/analytic output coordinate')
        reassembled=math.fsum(weights[i]*pq[i*n+k] for i in range(3))
        c.require(abs(reassembled-other)<=limit,'Independent accurate recomposition of three serialized native covectors')
        coordinate.append(abs(x-other));recomposition.append(abs(reassembled-other))
    scalar=math.fsum(w*(v-t['native_cap']) for w,v,t in zip(weights,a['native_values'][1],terms))
    limit=rules['value_abs']+rules['value_rel']*abs(seed['native3_violation_scalar'])
    c.require(abs(scalar-seed['native3_violation_scalar'])<=limit,'Serialized true native3 violation scalar')
    reference=arrays(plan['array_bindings'][0]['path']);pairs=[];term_pairs=[];primal_count=0
    gamma=n*sys.float_info.epsilon/(1-n*sys.float_info.epsilon)
    for j,b in enumerate(plan['array_bindings'][2:]):
        p.check(b);capture=arrays(b['path']);v=capture['tangent_committed'][1]
        c.require(capture['tangent_committed'][0]==(1,60,192) and capture['tangent_committed'][2]=='<f8','Actual full current JVP shape and dtype')
        for name,(shape,value,dtype) in reference.items():
            label=name[len('fixed_candidate_'):];raw=capture['primal_'+label]
            c.require(raw[0]==shape and raw[2]==dtype and raw[1].tobytes()==value.tobytes(),'Every original13 case primal byte preserved')
            primal_count+=1
        c.require(capture['primal_committed'][1].tobytes()==y.tobytes(),'Seed belongs to exactly current E521 Wayne output')
        response=p.read(plan['current_response_bindings'][j]['path']);by_key={r['metric']:r for r in response['native_rows']};slopes=[]
        for i,t in enumerate(terms):
            want=by_key[t['key']]['plus_derivative'];got=math.fsum(pq[i*n+k]*v[k] for k in range(n))
            bound=rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(want)
            c.require(abs(got-want)<=bound,'All six serialized analytic native/current-JVP products')
            slopes.append(want);term_pairs.append(dict(term_index=i,direction_index=j,stable_product=got,expected=want,error=abs(got-want),numeric_limit=bound))
        wanted=sum((F(w)*F(s) for w,s in zip(weights,slopes)),F(0))
        exact=exact_dot(q,v);analytic_exact=exact_dot(aq,v)
        stable=math.fsum(x*z for x,z in zip(q,v));stable_analytic=math.fsum(x*z for x,z in zip(aq,v))
        budget=sum(abs(w)*(rules['primitive_slope_abs']+rules['primitive_slope_rel']*abs(s)) for w,s in zip(weights,slopes))
        allowance=gamma*max(math.fsum(abs(x*z) for x,z in zip(q,v)),math.fsum(abs(x*z) for x,z in zip(aq,v)))
        c.require(max(abs(float(exact-wanted)),abs(float(analytic_exact-wanted)))<=budget+allowance,'Stable exact binary products respect unchanged inherited pairing rules')
        pairs.append(dict(direction_index=j,actual_current_JVP_binding=b,serialized_cotangent_exact_binary_product=str(exact),
            independent_cotangent_exact_binary_product=str(analytic_exact),serialized_native_coefficient_moment_exact=str(wanted),
            stable_fsum_product=stable,exact_product_float=float(exact),stable_fsum_independent=stable_analytic,
            native_coefficient_moment_float=float(wanted),inherited_numeric_budget=budget,binary64_accumulation_allowance=allowance,
            future_parameter_adjoint_reference='serialized_cotangent_exact_binary_product; never zero or old-anchor native moments',
            exact_binary_sum_is_not_a_real_derivative_error_certificate=True))
    norm=math.fsum(x*x for x in q);linear_exact=exact_dot(q,y)
    c.require(primal_count==26 and norm>0 and abs(norm-seed['cotangent_squared_norm'])<=1e-10
        and abs(float(linear_exact)-seed['linear_seed_dot_current_output'])<=rules['value_abs']+rules['value_rel']*abs(seed['linear_seed_dot_current_output']),'Complete primal count, nonzero output gradient and distinct linear seed value')
    stable_binding=p.save('stable_current_native3_output_seed_and_two_JVP_reference_v1.json',dict(status='PASS_FRAMEWORK_FREE_SERIALIZED_NATIVE3_OUTPUT_AND_TWO_CURRENT_JVPS',
        seed_binding=worker['seed_binding'],array_binding=worker['array_binding'],output_coordinate_count=n,
        maximum_coordinate_abs_error=max(coordinate),maximum_independent_recomposition_error=max(recomposition),
        all26_primal_arrays_byte_exact=True,six_independent_native_JVP_pairs=term_pairs,two_stable_composite_references=pairs,
        cotangent_squared_norm=norm,native3_violation_scalar=seed['native3_violation_scalar'],
        linear_seed_exact_binary_product_with_current_output=str(linear_exact),linear_seed_dot_current_output=seed['linear_seed_dot_current_output'],
        nonzero_output_cotangent_not_a_nonzero_parameter_gradient_proof=True,original_process_exit_fact=exit_fact,
        new_AD_calls=0,new_parameter_VJPs=0,new_GPU_calls=0,frameworks_imported=False,readback_seconds=time.monotonic()-began))
    next_scope=p.save('next_CPU_current_native3_parameter_VJP_preparation_scope_v1.json',dict(status='CPU_ONLY_ONE_CURRENT_NATIVE3_PARAMETER_VJP_EXECUTION_PREPARATION',
        input_bindings=[worker['seed_binding'],worker['array_binding'],worker['review_binding'],stable_binding,plan['design_binding'],plan['scalar_packet_binding']]
            +plan['array_bindings']+[p.bind(NS+'/CPU_plan_v1.json')],
        scope='Prepare one owned current-E521 Wayne parameter-VJP executor for the admitted detached native3 output seed. Reconstruct identical fixed E521 point and generated-history checkpoint forward, require all13 current primals byte-exact, use q dot Y with the saved linear seed scalar rather than native3 violation value, preserve source/B1/RNG/options/state and full known-prefix gradients. At most one full552-tensor/156042224-coordinate raw gradient map; no new parameter direction or finite point. Design streaming hash/norm/two current-direction parameter adjoints against stable serialized q dot JVP references and independent output-seed checks. Inspect actual checkpoint field counts and allow at most1600 per network only after source validation; no ordinary primal rerun. Scoring GT remains outside generation, only admitted detached cotangent may seed reverse AD. Freeze budgets, input/output ownership and real STOP/deadline/cleanup before any GPU run. This CPU preparation does not run model/parameter AD, GPU, another output AD, solver, training or other cases.',
        future_parameter_VJPs=1,expected_one_raw_gradient_map_bytes=1248337792,maximum_new_parameter_points=0,maximum_new_parameter_directions=0,
        new_GPU_calls=0,new_parameter_VJPs_this_preparation=0,new_output_AD_calls=0,new_coefficients=0,optimizer_updates=0,automatic_GPU_execution=False))
    report=['# E545：当前三条件真实输出导数完成', '',
        '**完整11520维当前Wayne输出导数已保存并准入为CPU输出余切，独立坐标及两份真实JVP复核全部通过。** 本轮只有一次CPU输出叶AD，无模型/参数AD、GPU、新方向或参数更新；不把它当作完整参数梯度。', '',
        '已复核三项原生值、六个独立解析原生导数/JVP配对、两项组合配对，以及两份捕获的全部26原始数组字节。完整归档554360字节，输出AD和独立SO3/面部速度解析结果逐坐标最大差{:.12g}，均满足原数值限。'.format(max(coordinate)), '',
        '输出导数平方范数为{:.12g}，非零。这只说明输出空间有非零导数；网络参数空间的组合梯度是否非零、是否提供现有两方向之外的信息，仍须真实参数回传验证。'.format(norm), '',
        '## 后续回传必须区分的量', '',
        '原三条件组合违约标量为{:.12g}；固定余切与当前输出的线性内积为{:.12g}。后续GPU种子目标是后者，不能把两个不同标量混为一谈。'.format(seed['native3_violation_scalar'],seed['linear_seed_dot_current_output']), '',
        '| 当前方向 | 完整序列化余切×JVP精确二进制和的约值 | 序列化原生系数投影约值 |', '|---|---:|---:|']
    for row in pairs:report.append('| {} | {:.12g} | {:.12g} |'.format(row['direction_index'],row['exact_product_float'],row['native_coefficient_moment_float']))
    report += ['', '接近零的实际残差已用全部11520个二进制浮点乘积的精确有理数和保存，没有填0。未来参数梯度与这两个方向的配对要比较当前序列化余切的真实参考，不使用旧参数点斜率，也不使用仅从证明乘子推导的理想零值。精确二进制求和只消除本次求和不确定性，不是整个网络真实导数误差界。', '',
        '归档修复实际生效：唯一新输出独占写入、哈希及读回成功，四个原输入SHA保持。原E543停止及E544修复记录保持，没有将其回写为成功。当前CPU进程、Job及句柄均关闭。', '',
        '下一步只在CPU准备一次当前Wayne参数VJP执行器：复用已保存E521参考，保留全历史checkpoint回传与完整恢复，计划输出一个完整参数梯度图并核对当前两方向；此阶段不启动GPU、不创建修正方向、有限参数点或训练。Scott173/173、Wayne75/173保持。', '',
        '[完整CPU工作记录](CPU_worker_result_v1.json) · [坐标与真实JVP复核](actual_native3_output_coordinate_and_current_JVP_review_v1.json) · [独立序列化稳定参考](stable_current_native3_output_seed_and_two_JVP_reference_v1.json) · [下一CPU执行器准备](next_CPU_current_native3_parameter_VJP_preparation_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E545当前native3输出余切完成**：真实一次CPU输出AD，11520坐标/3值/6原生及2组合JVP配对全通过，26原始数组字节一致；'
        '序列化二进制配对精确和已固定，非零输出梯度不等于参数梯度。完整归档已保存，原E543停止保持，原资源闭。'
        '下一仅CPU准备一次当前参数VJP，无新方向/参数点/训练。见[完整结果](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();c.require('E545当前native3输出余切完成' not in raw.decode('utf8'),'Fresh E545 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    c.require(b'| E-545 |' not in raw and raw.count(b'| E-544 |')==1,'Fresh E545 row')
    row=('| E-545 | 当前native3真实输出导数与稳定参考 | 一次CPU输出AD/独立SO3及face_velocity、26原始数组/2当前JVP | '
        '11520坐标通过，输出范数非零，归档554360字节；0参数AD/0GPU | [完整结果](../'+NS+'/result_summary_zh.md) | '
        '输出梯度非完整参数信息；精确配对和非真实网络误差界 | 下一CPU准备一次当前参数VJP/完整恢复，无新方向/点/训练 |')
    path.write_bytes(raw.replace(b'| E-544 |',(row+nl).encode('utf8')+b'| E-544 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);c.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in plan['input_bindings']:p.check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).rglob('*')) if x.is_file()]+[SOURCE,p.SOURCE,p.GEOMETRY]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E545_CURRENT_NATIVE3_OUTPUT_COTANGENT_DELIVERED',bindings=[p.bind(x) for x in paths],
        independent_readback_binding=stable_binding,next_scope_binding=next_scope,original_process_exit_fact=exit_fact,
        actual_CPU_output_AD_calls=1,new_parameter_VJPs=0,new_GPU_calls=0,new_directions=0,new_parameter_points=0,optimizer_updates=0,
        original_E543_stop_preserved=True,full_output_seed_admitted=True,parameter_gradient_admitted=False,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E545_DELIVERY',output_coordinates=11520,maximum_coordinate_error=max(coordinate),output_seed_admitted=True,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
