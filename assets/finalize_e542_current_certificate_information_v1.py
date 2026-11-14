"""Independently freeze corrected native3 semantics and the next CPU-only design."""
from pathlib import Path
from fractions import Fraction as F
import copy,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e542_current_certificate_information_v1 as d
e=d.e;NS=d.NS
SOURCE='assets/finalize_e542_current_certificate_information_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    complete=e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['attribution_binding'],complete['route_comparison_binding'],complete['cotangent_design_binding']]:e.check(b)
    proof=e.read(d.PREV+'/exact_necessary_conjunction_obstruction_v1.json')
    attribution=e.read(complete['attribution_binding']['path']);design=e.read(complete['cotangent_design_binding']['path'])
    current=e.read('logs/e538_strict_common_anchor_direction01_20261020/Wayne_CPU/case173_and5985_directional_response_v1.json')
    native={r['metric']:r for r in current['native_rows']};context={r['metric']:r for r in current['current_branch_context']['native_guard_rows']}
    exact=[F(0),F(0)];machine=[F(0),F(0)]
    for i,(term,row,weight) in enumerate(zip(attribution['terms'],proof['support_rows'],proof['proof_weights_exact'])):
        key=term['metric'];lam=F(weight);m=F(float(lam));e.require(key==row['metric'] and term['current_metric_context']==context[key],'Own current metric semantic identity')
        e.require(F(term['exact_deficit'])==-F(row['constant_exact']) and term['own_Wayne_cap']==native[key]['cap'],'Own current cap/deficit, no old cap transfer')
        e.require(F(term['serialized_weight_exact'])==m and F(term['weight_rounding_exact'])==m-lam,'Exact multiplier Float64 rounding')
        for j,value in enumerate(term['native_plus_slopes']):exact[j]+=lam*F(value);machine[j]+=m*F(value)
        if i<2:e.require(term['amplitude']<term['target_amplitude'] and context[key]['current_abs_sign']==-1,'Both arm amplitudes below target')
    e.require(exact==[F(0),F(0)] and list(map(str,machine))==attribution['serialized_weight_native_plus_moments_exact'],'Independent zero/exact and nonzero/machine moments kept separate')
    face=attribution['terms'][2];ctx=context[face['metric']]
    count=len(ctx['group_indices']);frames=len(ctx['committed_endpoints'])
    e.require(count==24 and frames==3 and ctx['stencils']==[[29,30],[39,40],[49,50]],'Exact actual24 channels and3 velocity seams')
    # The design draft contained a channel-count typo in prose only. Preserve it and publish v2 before any AD.
    attribution2=copy.deepcopy(attribution)
    attribution2['terms'][2]['output_cotangent_chain_rule']='Physical face first differences /dt at original three stencils; transpose adds right endpoint and subtracts left endpoint, then original face_std. Mean exactly3 stencils x24 original channels =72 entries.'
    attribution2['terms'][2].update(actual_channel_count=count,actual_stencil_count=frames,mean_denominator=count*frames)
    ab=d.save('three_condition_semantics_and_rounding_v2.json',attribution2)
    design2=copy.deepcopy(design);design2['terms']=attribution2['terms'];design2['attribution_binding']=ab
    design2.update(semantic_review='V2 corrects the draft text original25 channels to actual24; original group_indices, values, caps and proof unchanged. No arrays/AD/GPU executed.',
        actual_face_velocity_channel_count=count,actual_face_velocity_stencil_count=frames,actual_face_velocity_mean_denominator=count*frames)
    db=d.save('current_Wayne_native3_output_cotangent_preparation_design_v2.json',design2)
    correction=d.save('independent_native3_semantic_review_v1.json',dict(status='PASS_E542_CURRENT_NATIVE3_SEMANTICS_AND_ROUNDING',
        original_draft_binding=complete['cotangent_design_binding'],admitted_design_binding=db,admitted_attribution_binding=ab,
        actual_face_channels=24,actual_seam_stencils=3,actual_mean_entries=72,
        draft_prose_25_corrected_to_actual24_before_any_AD=True,original_group_indices_values_caps_proof_not_changed=True,
        actual_machine_moments_exact=list(map(str,machine)),exact_certificate_moments=list(map(str,exact)),
        current_parameter_gradient_unknown=True,historical_runtime_not_current_prediction=True,new_AD_calls=0,new_GPU_calls=0))
    old_scope=e.read(NS+'/next_CPU_current_Wayne_native3_cotangent_preparation_scope_v1.json')
    next_scope=copy.deepcopy(old_scope)
    next_scope['input_bindings']=[db,ab,complete['route_comparison_binding'],correction]+complete['input_bindings']
    next_scope['status']='CPU_ONLY_NATIVE3_COTANGENT_PREPARATION_V2_ACTUAL24_CHANNELS'
    next_scope['supersedes']='next_CPU_current_Wayne_native3_cotangent_preparation_scope_v1.json'
    nb=d.save('next_CPU_current_Wayne_native3_cotangent_preparation_scope_v2.json',next_scope)
    report=ROOT/NS/'result_summary_zh.md';text=report.read_text('utf8')
    text=text.replace('(three_condition_semantics_and_rounding_v1.json)','(three_condition_semantics_and_rounding_v2.json)').replace('(current_Wayne_native3_output_cotangent_preparation_design_v1.json)','(current_Wayne_native3_output_cotangent_preparation_design_v2.json)')
    text+='\n独立语义复核确认面部速度均值为3个接缝×24个原通道=72项。初稿链式法则说明中的“25通道”已在V2更正；原24项group_indices、数值、门槛及证明均未变化，原稿保留，尚未执行AD或生成余切。后续仅使用[已核验V2准备范围](next_CPU_current_Wayne_native3_cotangent_preparation_scope_v2.json)。\n'
    with report.open('w',encoding='utf8',newline='\n') as f:f.write(text)
    notice=('> **2026-10-20 E542当前三条件信息路线已固定**：右臂末段/整段幅度偏低，与other_face接缝速度MSE形成当前局部取舍；'
        '优先CPU准备真实native3输出余切及两当前JVP配对，暂不盲目扩方向。精确/Float64乘子残差分开；面部速度严格3×24=72，V2更正初稿通道说明。'
        '本轮0AD/0GPU，参数梯度仍未知。见[信息设计](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E542当前三条件信息路线已固定' not in raw.decode('utf8'),'Fresh E542 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-542 |' not in raw and raw.count(b'| E-541 |')==1,'Fresh E542 row')
    row=('| E-542 | 当前三条件归因/最小信息路线 | 原Wayne幅度目标与速度接缝、精确及机器乘子、既有方向/当前VJP成本 | '
        '优先CPU native3输出余切；3×24语义V2通过；0AD/0GPU | [信息设计](../'+NS+'/result_summary_zh.md) | '
        '输出余切不保证参数梯度非零或全条件可行；历史成本非当前预测 | 下一CPU一次输出AD及独立解析配对，无参数AD/新方向/训练 |')
    path.write_bytes(raw.replace(b'| E-541 |',(row+nl).encode('utf8')+b'| E-541 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in complete['input_bindings']:e.check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).rglob('*')) if x.is_file()]+[d.SOURCE,SOURCE]+DOCS
    d.save('post_delivery_check_v1.json',dict(status='PASS_E542_CURRENT_CERTIFICATE_INFORMATION_DESIGN_DELIVERED',bindings=[e.binding(x) for x in paths],
        independent_binding=correction,next_scope_binding=nb,admitted_scalar_design_binding=db,admitted_semantics_binding=ab,
        new_AD_calls=0,new_parameter_VJPs=0,new_GPU_calls=0,new_solver_calls=0,new_coefficients=0,new_parameter_points=0,
        optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E542_DELIVERY',admitted_design_version=2,face_channels=24,new_AD_calls=0,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
