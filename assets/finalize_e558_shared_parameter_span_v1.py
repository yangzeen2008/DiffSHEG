"""Independent rational readback of the three-direction information bounds."""
from pathlib import Path
from fractions import Fraction as F
import json, subprocess, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e558_shared_parameter_span_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e558_shared_parameter_span_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    done=e.read(NS+'/CPU_completion_v1.json')
    for b in done['input_bindings']+[done['independent_review_binding'],done['next_scope_binding']]:e.check(b)
    e.require(done['new_map_content_bytes_read']==done['new_array_content_bytes_read']==0 and done['CPU_seconds']<90
        and done['CPU_peak_RSS_bytes']<2<<30,'Actual small JSON-only analysis')
    for key in ('new_GPU_calls','new_AD_calls','new_solver_calls','new_parameter_directions','new_parameter_points','new_coefficients','optimizer_updates'):
        e.require(done[key]==0,'No new computation or model action '+key)
    result=e.read(done['independent_review_binding']['path']);gram=e.read(result['input_Gram_binding']['path'])
    old=e.read(result['input_prior_gradient_binding']['path']);third=e.read(result['input_third_reference_binding']['path']);shared=e.read(result['input_shared_review_binding']['path'])
    plan=e.read(a.PREV+'/execution_plan_v1.json');seed=e.read(plan['native4_seed_binding']['path'])
    # Reconcile with original delivery hashes, checking only relevant JSON/source, never raw arrays/maps.
    provenance=[]
    wanted={b['path'] for b in done['input_bindings']}|{result['original_four_row_obstruction_binding']['path']}
    for previous in ('logs/e547_current_native3_parameter_vjp_20261020','logs/e548_current_parameter_span_information_20261020',
        'logs/e551_current_gradient_two_case_response_20261020','logs/e553_three_column_necessary_obstruction_20261020',a.PREV):
        receipt=e.read(previous+'/post_delivery_check_v1.json')
        for b in receipt['bindings']:
            if b['path'] in wanted and Path(b['path']).suffix in ('.json','.py'):
                e.check(b);provenance.append(b)
    required={result[k]['path'] for k in ('input_Gram_binding','input_prior_gradient_binding','input_third_reference_binding','input_shared_review_binding','original_four_row_obstruction_binding')}
    e.require(required<={b['path'] for b in provenance},'All original scalar records match their delivered complete-run hashes')
    N=156042224;n=F(third['normalizer']);u=F(1,2**53);eta=F(1,2**1075)
    old_norm_hi=F(old['products'][2])+F(old['arithmetic_allowances'][2])
    e.require(old_norm_hi<4*n*n and all(F(gram['products'][i])+F(gram['arithmetic_allowances'][i])<4 for i in (0,2)),'Independent norm bounds used in rounding Cauchy estimate')
    division_error=2*u+N*eta
    cross_hi=[(abs(F(old['products'][i]))+F(old['arithmetic_allowances'][i]))/n+2*division_error for i in (0,1)]
    off01=abs(F(gram['products'][1]))+F(gram['arithmetic_allowances'][1])
    lower_rows=[F(gram['products'][0])-F(gram['arithmetic_allowances'][0])-off01-cross_hi[0],
        F(gram['products'][2])-F(gram['arithmetic_allowances'][2])-off01-cross_hi[1],
        F(third['rounded_direction_squared_norm'])-F(third['norm_arithmetic_allowance'])-sum(cross_hi)]
    mu=min(lower_rows);e.require(mu>0 and str(mu)==result['three_Gram_minimum_eigenvalue_lower_exact'],'Independent three-row Gershgorin bound')
    e.require(list(map(str,cross_hi))==result['third_cross_inner_product_absolute_upper_exact'] and str(division_error)==result['division_rounding']['Euclidean_rounding_error_upper_exact'],'Independent division-rounding treatment')
    norm_low=F(shared['products']['rounded_sum_norm2'])-F(shared['arithmetic_allowances']['rounded_sum_norm2'])
    b_hi=[abs(F(shared['products']['rounded_sum_d'+str(i)]))+F(shared['arithmetic_allowances']['rounded_sum_d'+str(i)]) for i in range(3)]
    projected_hi=sum((x*x for x in b_hi),F(0))/mu;outside_low=norm_low-projected_hi
    e.require(norm_low>0 and outside_low>0 and str(projected_hi)==result['inside_span_squared_norm_upper_exact']
        and str(outside_low)==result['outside_span_squared_norm_lower_exact']
        and str(projected_hi/norm_low)==result['inside_span_squared_norm_fraction_upper_exact'],'Independent exact projection/outside inequalities, no coefficient solve')
    widened=sum(((b_hi[i]+F(seed['combined_JVP_pairs'][i]['numeric_limit']))**2 for i in range(3)),F(0))/mu/norm_low
    e.require(str(widened)==result['sensitivity_if_only_shared_pairings_widened_by_inherited_numeric_limits']['inside_squared_norm_fraction_upper_exact'],'Inherited budget sensitivity is separate')
    obstruction=e.read(result['original_four_row_obstruction_binding']['path'])
    e.require(obstruction['column_residuals_exact']==['0']*3 and F(obstruction['weighted_constant_exact'])<0,'Original four-row local obstruction preserved')
    for row in result['current_map_identity_checks']:
        e.require(a.c.identity(a.c.plain(ROOT/row['binding']['path']))==row['identity'] and row['content_not_reopened'],'All five prior-complete raw map identities retained')
    independent=a.save('independent_rational_span_and_original_provenance_v1.json',dict(status='PASS_E558_SHARED_THREE_DIRECTION_SPAN_READBACK',
        source_result_binding=done['independent_review_binding'],original_delivered_scalar_bindings_checked=provenance,
        independent_Gram_eigenvalue_lower_exact=str(mu),independent_inside_squared_norm_upper_exact=str(projected_hi),
        independent_outside_squared_norm_lower_exact=str(outside_low),additional_map_or_array_bytes_read=0,
        finite_or_true_network_derivative_claim=False,new_parameter_coefficients_or_vector=False))
    lines=['# E558：合成梯度提供现有三方向之外的信息', '',
        '**空间检查通过：在已保存Float64参数协向量及声明的稳定算术误差界内，两案例的合成梯度确有现有三方向无法表达的分量。** 本轮只读取JSON/源码并计算精确标量不等式，没有重读大图、构造新方向或启动GPU。', '',
        '这回答了“新增回传是否只是已有方向的重复”：对当前保存的参数坐标信息，答案是否定的。它没有回答下一步有限移动能否同时改善四个单项和保护所有原条件。', '',
        '## 三方向独立性与第三列舍入', '',
        '复用E548完整两方向Gram、E547旧梯度与前两方向的完整内积，以及E551完整第三方向归一化参考。三份记录均与E557使用的原文件哈希、命名布局、归一化摘要及方向符号相符。', '',
        '第三方向实际是逐坐标Float64舍入的−g/n，不能假定与精确−g/n完全一致。以u=2^-53、eta=2^-1075，对每个有限二进制64除法采用 `|RN(x)-x| ≤ u|x|+eta`。原完整范数证据确认||g/n||<2，故方向舍入的Euclidean误差不超过2u+N·eta（使用sqrt(N)≤N的保守界），再通过Cauchy得到第三列与前两列交叉内积的绝对上界。这里是声明的二进制算术模型，不是真实网络导数误差界。', '',
        '包含这些舍入和原稳定运算余量后，三方向Gram矩阵的Gershgorin最小特征值下界为 **{:.12g}**，严格为正。未把理论正交当作精确正交，也没有调用特征值求解器或矩阵逆。'.format(float(mu)), '',
        '## 合成梯度的空间外信息', '',
        '使用E557真实逐坐标Float64相加定义的合成协向量h，其平方范数下界约 **{:.17g}**。对三列D，`||P_span h||² ≤ ||Dᵀh||² / lambda_min(DᵀD)`。代入全部稳定内积及算术界，旧空间能解释的平方范数占比至多 **{:.12g}**，空间外平方范数下界严格为正。未求投影系数，也未生成残差或完整合成向量文件。'.format(float(norm_low),float(projected_hi/norm_low)), '',
        '若仅把三项共享内积分别按继承的原伴随一致性预算放宽，空间内占比上界仍为{:.12g}。这只是该预算的敏感性检查，不是整个真实参数梯度的误差认证。'.format(float(widened)), '',
        '两案例交叉内积为负，确有少量反向抵消；它对未舍入合成范数平方相对两份范数之和的减少比例约 **{:.8f}%**。这个量只描述当前参数坐标中的合成，不代表模块物理重要性或质量贡献。'.format(sum(result['partial_cancellation_norm_fraction_interval'])/2*100), '',
        '## 下一步与边界', '',
        '下一步仅CPU设计最小响应检查：在同E521点，沿合成协向量所定义的拟议负归一化方向，对Scott与Wayne分别采集响应。设计必须先固定逐坐标相加/归一化舍入及完整参考；未来组合伴随需用两图与实际舍入方向的稳定内积，不能直接把−范数写作精确参考。', '',
        '需要分别保留四个单项导数、各案例和联合组合导数，以及全部原生/物理侧/下限/严格局部/OR保护；组合下降不保证每项下降。该方向目前没有生成，GPU响应没有执行，也没有步长、参数点、系数拟合、求解或训练。', '',
        '**本轮0GPU/0AD/0求解/0大图或数组内容读取，质量仍Scott173/173、Wayne75/173。** 全部标量输入与原完成记录哈希复核一致，五个原图身份保持。结论限于保存的数值协向量及算术包络；真实网络导数误差、有限步质量、全合同可行性与泛化均未获证。', '',
        '[精确空间界限](shared_covector_outside_three_direction_span_v1.json) · [独立有理数与原完成记录复核](independent_rational_span_and_original_provenance_v1.json) · [下一CPU最小响应设计范围](next_CPU_shared_information_response_design_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E558合成参数信息三方向空间复核完成**：复用完整Gram/内积及第三列舍入关系，三Gram特征值下界严格正；'
        '保存合成协向量确有空间外分量，少量抵消不消失。原完成哈希/有理数独立复核，0大图读取/0GPU/0AD/0求解。'
        '质量173/75保持；下一仅CPU最小双案例响应设计，不生成方向/点。见[空间信息](\u007blink\u007d)。')
    # Keep the interpolation placeholder literal while preserving ordinary source text.
    notice=notice.replace('\\u007b','{').replace('\\u007d','}')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E558合成参数信息三方向空间复核完成' not in raw.decode('utf8'),'Fresh E558 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-558 |' not in raw and raw.count(b'| E-557 |')==1,'Fresh E558 row')
    row=('| E-558 | 合成参数信息与三方向空间 | 原完整Gram/内积、逐坐标除法舍入界、Gershgorin和投影范数不等式 | '
        '保存合成梯度存在三列外分量；原记录/有理数复核，0大图读取/0GPU/0AD | [空间信息](../'+NS+'/result_summary_zh.md) | '
        '限保存数值与声明算术误差，非真实导数/有限质量/可行性 | 下一仅CPU最小共同响应设计，不生成方向/点/训练 |')
    path.write_bytes(raw.replace(b'| E-557 |',(row+nl).encode('utf8')+b'| E-557 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update']);check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS+[SOURCE,a.SOURCE,a.MATH]);e.require('broken links     : 0' in update['stdout'],'No broken links')
    for b in done['input_bindings']:e.check(b)
    files=[p.relative_to(ROOT).as_posix() for p in sorted((ROOT/NS).iterdir()) if p.is_file()]+DOCS+[SOURCE,a.SOURCE,a.MATH]
    a.save('post_delivery_check_v1.json',dict(status='PASS_E558_SHARED_THREE_DIRECTION_INFORMATION_DELIVERED',bindings=[e.binding(p) for p in files],
        independent_binding=independent,next_scope_binding=done['next_scope_binding'],new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,
        new_map_content_bytes_read=0,new_array_content_bytes_read=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E558_DELIVERY',saved_three_direction_outside_information=True,inside_span_fraction_upper=float(projected_hi/norm_low),
        new_GPU_calls=0,new_map_bytes_read=0,broken_links=0)))


if __name__=='__main__':main()
