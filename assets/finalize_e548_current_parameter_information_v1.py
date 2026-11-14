"""Deliver existing-map information bounds, with no GPU/AD/solve or new vector."""
from pathlib import Path
from fractions import Fraction as F
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import audit_e548_current_parameter_information_v1 as p
SOURCE='assets/finalize_e548_current_parameter_information_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();completion=p.read(p.NS+'/completion_v1.json');plan=p.read(p.NS+'/CPU_plan_v1.json')
    p.c.require(completion['status']=='PASS_E548_CPU_PARAMETER_INFORMATION','Actual bounded CPU work passed')
    for b in plan['source_bindings']+plan['small_inputs']:p.check(b)
    p.check(completion['independent_review_binding']);p.check(completion['next_scope_binding'])
    result=p.read(completion['independent_review_binding']['path']);gram=p.read(p.NS+'/actual_two_map_stable_Gram_v1.json')
    prior=p.read(p.PREV+'/Wayne_CPU/stable_three_map_review_v1.json')
    independent=p.analyze(gram,prior)
    p.c.require(all(result[k]==v for k,v in independent.items()),'Independent exact rational re-evaluation of all scalar bounds')
    p.c.require(F(result['saved_outside_span_squared_norm_lower_exact'])>0
        and F(result['Gershgorin_minimum_eigenvalue_lower_exact'])>0,'Strictly positive saved-vector bounds')
    outcome=p.read(p.NS+'/owned_CPU_outcome_v1.json');p.c.require(not outcome['errors'] and outcome['resources_closed'] and p.closed(outcome['owned_cleanup']),'Original CPU process/Job/physical handles closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process'];exit_fact=p.not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    for row in plan['rows']:p.c.require(p.c.identity(p.c.plain(ROOT/row['binding']['path']))==row['identity'],'Both original raw parameter map identities unchanged')
    g=result['Gram_matrix'];sens=result['sensitivity_if_only_pairings_widened_by_inherited_adjoint_numeric_limits']
    report=['# E548：当前非零梯度提供了旧两方向之外的信息','',
        '**在已保存的Float64参数向量及原稳定乘积算法声明的舍入余量下，当前native3组合梯度存在超出现有两个方向张成空间的分量。** 这次只做已有文件的CPU读取和标量不等式复核，0模型、0GPU、0AD、0求解、0新方向、0参数点。','',
        '这回答了主线的一项具体疑问：此前三个Wayne条件在两方向一阶模型中形成矛盾，并不意味着完整网络中没有梯度信息。现有梯度几乎不投向这两列，旧两列不足以表达它；但尚未证明某一步能同时修好三个单项，更未验证Scott保护或有限步质量。','',
        '| 已有向量内积 | 稳定计算值 |','|---|---:|',
        '| d0·d0 | {:.17g} |'.format(g[0][0]),'| d0·d1 | {:.17g} |'.format(g[0][1]),'| d1·d1 | {:.17g} |'.format(g[1][1]),'',
        'Gershgorin最小特征值下界为{:.12g}，严格为正。两个已有向量没有因几乎共线而让微小配对失去解释力。'.format(result['Gershgorin_minimum_eigenvalue_lower']),'',
        '原完整梯度平方范数的下界为{:.17g}。利用 `||P_span g||² ≤ ||Dᵀg||² / λ_min(DᵀD)`，旧两方向可解释的平方范数至多{:.12g}，占比至多{:.12g}；空间外平方范数的下界为{:.17g}，严格为正。没有求投影系数、矩阵逆或构造残差向量。'.format(
            result['saved_gradient_squared_norm_lower'],result['saved_span_projection_squared_norm_upper'],
            result['saved_inside_span_squared_norm_fraction_upper'],result['saved_outside_span_squared_norm_lower']),'',
        '若只把两项内积按继承的伴随数值一致性预算分别放宽，旧空间解释占比上界仍为{:.12g}。这是对所声明内积预算的敏感性检查；该预算不是整个真实网络导数误差界，不能因此认证真实数学梯度每个坐标或有限步结果。'.format(sens['inside_fraction_upper']),'',
        '## 梯度位于哪些参数分支','',
        '| 分支 | 保存梯度平方范数占比 |','|---|---:|']
    for name,value in result['branch_squared_norm_fractions'].items():report.append('| {} | {:.8f}% |'.format(name,value*100))
    report += ['', '这些占比依赖当前参数化及坐标尺度，只描述保存梯度的分布，不是各模块物理重要性或消融贡献。','',
        '## 证据与边界','',
        '实际完整读取两个原图共{}字节、156042224坐标/552张参数；两个原始SHA、名称/形状摘要及两个原舍入归一化摘要全部一致。首块768个高低乘积样本与精确二进制乘积核对，全部原文件句柄关闭。梯度范数及其两个方向内积复用E547已经完整三图检查并准入的记录，没有重复GPU回传。'.format(gram['actual_bytes_read']),'',
        '原三条件精确两列矛盾及全部Scott/Wayne合同保持，未改门槛、未选择OR见证、未删物理/下限/局部保护。此结论只针对保存数值模型中的已有两方向；不是完整网络真实导数误差认证、全部约束可行性、泛化或训练准入。原质量Scott173/173、Wayne75/173保持。','',
        'CPU工作{:.3f}秒，原owner{:.3f}秒，峰值主存{:.2f}MiB；原进程、Job及物理句柄关闭，退出已独立确认。'.format(gram['CPU_seconds'],outcome['owner_seconds'],outcome['peak_RSS_bytes']/(1<<20)),'',
        '下一只做CPU测量设计：明确最少还需哪些当前响应，才能判断这张梯度信息能否改善Wayne原条件并保护Scott。先固定独立伴随与完整合同，再准备任何实际JVP；本阶段不产生新方向、步长或参数点。','',
        '[独立信息界限](independent_saved_parameter_span_information_v1.json) · [完整Gram实测](actual_two_map_stable_Gram_v1.json) · [下一CPU测量设计](next_CPU_information_to_single_response_design_scope_v1.json)','']
    with (p.OUT/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(report))
    notice=('> **2026-10-20 E548当前参数信息空间外分量复核完成**：CPU完整两图/原归一化摘要及稳定Gram通过，正特征值下界与标量范数不等式表明保存梯度超出现有两方向；'
        '不求系数/新向量，真实导数误差与有限可行性仍未知。0GPU/0AD/0求解，原资源闭；质量173/75保持。下一仅CPU最小响应设计。见[信息复核]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E548当前参数信息空间外分量复核完成' not in raw.decode('utf8'),'Fresh E548 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    p.c.require(b'| E-548 |' not in raw and raw.count(b'| E-547 |')==1,'Fresh E548 row')
    row=('| E-548 | 当前参数信息与旧两方向空间复核 | 完整2496675584字节/稳定Gram、Gershgorin与范数上界 | '
        '保存梯度存在空间外分量；0GPU/0AD/0求解/原资源闭 | [信息复核](../'+p.NS+'/result_summary_zh.md) | '
        '限保存数值及舍入余量，非真实网络误差/有限可行性 | 下一仅CPU最小当前响应设计 |')
    path.write_bytes(raw.replace(b'| E-547 |',(row+nl).encode('utf8')+b'| E-547 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    files=[x.relative_to(ROOT).as_posix() for x in sorted(p.OUT.rglob('*')) if x.is_file()]+[p.SOURCE,SOURCE]+DOCS
    p.save('post_delivery_check_v1.json',dict(status='PASS_E548_CURRENT_PARAMETER_INFORMATION_DELIVERED',bindings=[p.bind(x) for x in files],
        independent_review_binding=completion['independent_review_binding'],next_scope_binding=completion['next_scope_binding'],
        original_process_exit_fact=exit_fact,all_original_resources_closed=True,full_two_map_Gram_read=True,new_GPU_calls=0,new_AD_calls=0,
        new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        true_network_derivative_error_not_certified=True,finite_feasibility_unknown=True,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E548_DELIVERY',saved_parameter_information_outside_two_direction_span=True,
        saved_inside_span_squared_norm_fraction_upper=result['saved_inside_span_squared_norm_fraction_upper'],new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
