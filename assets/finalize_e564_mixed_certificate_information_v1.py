"""Independent metadata/lineage/pairing/cost readback; no AD or binary archives."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import design_e564_mixed_certificate_information_v1 as a
e=a.e;NS=a.NS;SOURCE='assets/finalize_e564_mixed_certificate_information_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    complete=e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete[k] for k in ('attribution_binding','witness_binding','comparison_binding','design_binding','next_scope_binding')]:e.check(b)
    e.require(not complete['arrays_or_parameter_maps_read'] and complete['CPU_seconds']<90 and complete['CPU_peak_RSS_bytes']<2<<30,'Actual JSON/source-only CPU design')
    for key in ('new_GPU_calls','new_AD_calls','new_parameter_VJPs','new_parameter_directions','new_parameter_points','new_coefficients','new_solver_calls','optimizer_updates'):
        e.require(complete[key]==0,'No actual new scientific execution '+key)
    proof=e.read(a.PREV+'/exact_necessary_conjunction_obstruction_v1.json');prior=e.read(a.PREV+'/actual_five_condition_semantics_and_rounding_v1.json')
    design=e.read(complete['design_binding']['path']);attribution=e.read(complete['attribution_binding']['path']);witness=e.read(complete['witness_binding']['path']);cost=e.read(complete['comparison_binding']['path'])
    plan=e.read(a.RUN+'/execution_plan_v1.json');registry=e.read(a.RUN+'/saved_four_column_two_case_response_registry_v1.json')
    contract=e.read(plan['joint_contract_binding']['path']);template=e.read(plan['physical_template_binding']['path'])
    old4=e.read('logs/e557_two_case_native4_parameter_vjp_20261020/execution_plan_v1.json');seed=e.read(old4['native4_seed_binding']['path']);old_design=e.read(seed['design_binding']['path'])
    checked=[]
    delivered=e.read(a.PREV+'/post_delivery_check_v1.json');input_paths={b['path'] for b in complete['input_bindings']}
    for b in delivered['bindings']:
        if b['path'] in input_paths and Path(b['path']).suffix=='.json':e.check(b);checked.append(b)
    totals=[F(0)]*4;machine_totals=[F(0)]*4;scalar=F(0);scalar64=F(0);counts=[];seen=[];details=[]
    for ci,(case,packet,entry) in enumerate(zip(contract['cases'],design['cases'],registry['cases'])):
        e.require(case['case_id']==packet['case_id']==entry['case_id'] and packet==attribution['cases'][ci],'Own exact case packet and shared attribution')
        raw=[]
        for column in entry['columns']:e.check(column['response_binding']);raw.append(e.read(column['response_binding']['path']))
        native=[{r['metric']:r for r in d['native_rows']} for d in raw]
        case_exact=[F(0)]*4;case64=[F(0)]*4;case_scalar=F(0);case_scalar64=F(0)
        for term in packet['primitive_terms']:
            si=term['support_index'];seen.append(si);support=proof['support_rows'][si];weight=F(proof['proof_weights_exact'][si]);sgn=1 if support['kind']=='native' else -1
            e.require(support['case_index']==ci and term['exact_certificate_multiplier']==str(weight) and term['scalar_orientation']==sgn
                and F(term['coefficient_binary_exact'])==F(sgn*float(weight))
                and F(term['coefficient_rounding_exact'])==F(term['coefficient_binary_exact'])-sgn*weight,'Signed exact/machine mixed multiplier')
            if support['kind']=='native':
                rr=[n[support['metric']] for n in native];cap=next(r['cap'] for r in case['native173'] if r['metric']==support['metric']);bound=F(cap)
                e.require(all(r['value']==term['actual_value'] and r['cap']==cap for r in rr),'Original own native values and caps')
                if term['family']=='amplitude_energy':
                    start,stop=term['current_metric_context']['span'];e.require(term['mean_entries']==(stop-start)**2*len(term['group_indices']),'Ordered amplitude support including self pairs')
                    e.require((term['mean_entries'],term['current_metric_context']['current_abs_sign'])==((400,1) if ci==0 else (64800,-1)),'Actual right-arm30:40/full left-finger supports and abs branches')
                elif term['family']=='native_face_extreme':
                    e.require(ci==0 and term['active_branch']['unique_active'] and term['active_branch']['active_cells']==[dict(frame=9,channel_index=43)]
                        and term['active_raw_coordinate_lineage']['normalized_output_index']==9*192+141+43==1912,'Unique own Scott max and normalized coordinate')
                else:
                    ctx=term['current_metric_context'];frames=[i for i in range(3,60) if all(not (i-3<b<=i) for b in (30,40,50))]
                    e.require(ctx['component']=='gesture_jerk' and ctx['committed_endpoints']==frames and len(frames)==48 and len(term['group_indices'])==18
                        and ctx['stencils']==[list(range(i-3,i+1)) for i in frames] and term['mean_entries']==864,'Independent original jerk support, no vector-dimension averaging')
            else:
                i=support['primitive_index'];rr=[x['primitive_rows'][i] for x in raw];bound=F(Decimal(case['physical_primitives'][i]['lower_exact']))
                old=template['primitive_rows'][i]
                e.require(ci==1 and support['original_side_index']==2*i+1 and support['primitive_key']==term['key']=='raw_face/14/30'
                    and term['physical_primitive_lineage']==old['lineage'] and F(term['reference_cap_exact'])==bound
                    and bound!=F(Decimal(old['lower_exact'])) and term['actual_signed_Float64_scalar_coefficient']<0,'Actual Wayne lower boundary/sign; old template boundary explicitly excluded')
            slopes=[F(r['plus_derivative']) for r in rr];value=F(rr[0]['value'])
            e.require(F(term['reference_cap_exact'])==bound and F(support['constant_exact'])==sgn*(bound-value)
                and slopes==list(map(F,term['primitive_plus_slopes'])) and list(map(F,support['slack_derivatives_exact']))==[-sgn*d for d in slopes], 'Independent exact mixed scalar and four responses')
            coefficient=F(term['coefficient_binary_exact'])
            for j,d in enumerate(slopes):case_exact[j]+=sgn*weight*d;case64[j]+=coefficient*d
            case_scalar+=sgn*weight*(value-bound);case_scalar64+=coefficient*(value-bound)
            details.append(dict(case_index=ci,key=term['key'],orientation=sgn,mean_entries=term['mean_entries']))
        e.require(list(map(str,case_exact))==packet['exact_case_four_JVP_moments'] and list(map(str,case64))==packet['Float64_case_four_JVP_moments_exact']
            and str(case_scalar)==packet['exact_case_violation'] and str(case_scalar64)==packet['Float64_case_violation_exact'],'Own case moments and violations recomputed independently')
        totals=[x+y for x,y in zip(totals,case_exact)];machine_totals=[x+y for x,y in zip(machine_totals,case64)];scalar+=case_scalar;scalar64+=case_scalar64;counts.append(len(packet['primitive_terms']))
    e.require(sorted(seen)==list(range(5)) and counts==[2,3] and totals==[F(0)]*4 and scalar==-F(proof['weighted_constant_exact'])>0
        and machine_totals==[-F(x) for x in prior['Float64_weight_column_residuals_exact']]
        and scalar64==F(design['expected_joint_violation_exact'])==-F(prior['Float64_weighted_slack_exact']),'Exact proof zeros versus machine residuals and native/physical scalar')
    for term in old_design['cases'][0]['primitive_terms']:
        ctx=term['current_metric_context']
        e.require((term['family']=='amplitude_energy' and ctx['amplitude_kind'].startswith('gesture'))
            or (term['family']=='MSE' and ctx['component']=='gesture_pose'),'Named old Scott seed truly has no facial dependency')
    tree=ast.parse((ROOT/'utils/rollout_objectives.py').read_text('utf8'));physical=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_physical')
    e.require(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_stat'
        and any(isinstance(x,ast.Constant) and x.value=='face_std' for x in n.args)
        and any(k.arg=='positive' and isinstance(k.value,ast.Constant) and k.value.value is True for k in n.keywords) for n in ast.walk(physical)), 'Original physical contract strictly positive own face scale')
    e.require(witness['flattened_case_coordinate']==1912 and witness['actual_new_output_covector_NOT_evaluated']
        and witness['new_shared_parameter_gradient_may_still_vanish_or_cancel'] and witness['old_template_scale_not_assumed_own_case_scale'],'Symbolic candidate witness never promoted to actual parameter novelty')
    arrays=design['future_array_bindings'];e.require(len(arrays)==len({b['path'] for b in arrays})==13 and seed['array_binding'] in arrays,'Exact prospective13 archives, references only')
    e.require(design['owner_seconds']==180 and design['worker_seconds']==120 and design['worker_watchdog_seconds']==150
        and design['worker_watchdog_seconds']+design['independent_readback_reserve_seconds']+design['cleanup_reserve_seconds']==180
        and design['maximum_CPU_output_autograd_calls']==1 and design['output_AD_inputs']==2 and design['total_output_coordinates']==23040,'One future CPU output-only measurement design and full reserve')
    e.require(design['all_AND_rows']==27168 and design['canonical_aliases']==84 and design['OR_groups']==14 and design['OR_alternatives']==27360
        and not cost['current_or_next_GPU_authorized'] and not cost['current_or_next_parameter_AD_authorized'],'All original conditions preserved; no automatic GPU authorization')
    independent=a.save('independent_mixed_information_design_readback_v1.json',dict(status='PASS_E564_FIVE_TERM_SIGN_SUPPORT_PAIRING_AND_COST_DESIGN',
        own_term_counts=counts,independent_term_supports=details,exact_joint_four_pairings=list(map(str,totals)),Float64_joint_four_pairings_exact=list(map(str,machine_totals)),
        exact_joint_violation=str(scalar),Float64_joint_violation_exact=str(scalar64),original_delivered_JSON_bindings_checked=checked,
        actual_lower_bound_not_template=True,output_novelty_is_symbolic_not_actual_parameter_information=True,
        future_archive_count=13,all_original_conditions_preserved=True,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0))
    publish(complete,design,cost,independent)


def publish(complete,design,cost,independent):
    lines=['# E564：五项混合条件的最小信息检查设计','',
        '**下一步先在本机CPU验证新输出信号，不立即追加GPU梯度批次。** 当前四列保存模型已被精确证据排除；重复调四列坐标没有价值。新条件确有不同输出支持的线索，但是否转成新的共享参数信息仍未知。','',
        '## 固定的五项真实条件','',
        '| 案例 | 原条件 | 关键支持与符号 |','|---|---|---|',
        '| Scott | 右臂30:40幅度误差 | 10×10×4=400个有序帧对/关节，含自身帧对；当前绝对值符号+1 |',
        '| Scott | mouth_jaw最大范围误差 | 自身60帧×27通道重新取max；当前唯一活动点为第9帧channel43（mouthSmileLeft），绝对值符号+1 |',
        '| Wayne | 整段左手指幅度误差 | 60×60×18=64800个有序帧对/关节；当前绝对值符号−1 |',
        '| Wayne | 内部左手指jerk MSE | 原48个四帧模板×18关节=864个向量平方范数；不额外除以3 |',
        '| Wayne | raw_face/14/30物理下界 | 自身第14帧mouthFrownRight；混合违约项为lambda×(当前原下界−原始坐标)，负输出系数 |','',
        '原五行证明乘子保持精确值，Float64副本不再归一化。两案例分别2项和3项，不能沿用每例固定2项的检查器。上界项为lambda×(原生值−自身cap)，下界项的符号相反；整体恰好对应负的证明加权余量。','',
        'Wayne实际合同下界为−0.03145475285950283，而旧模板lineage中的effective lower约−0.024460091494346137，两者不同。模板只提供坐标/尺度来源，不能替代当前自身科学界限。','',
        'jerk必须沿原物理角速度链：相邻旋转Log/dt，再连续两次diff/dt。反向依次对两次差分scatter-add、对Log/dt和旋转/轴角作独立转置。不得把它改成归一化轴角的三次差分。','',
        '## 低成本新增信息线索','',
        '已核验登记的旧Scott种子仅来自手指幅度与右臂姿态，输出面部块无依赖；两个Wayne专属旧种子嵌入双案例输出后，在Scott块按定义为0。新Scott最大值项在当前唯一活动点（第9帧mouthSmileLeft、输出特征184、扁平坐标1912）有正系数×自身正face_std的解析导数。',
        '这是数学支持模式的线索，本轮没有生成新余切。下一CPU检查必须核验旧保存Scott余切的面部块为0、当前自身尺度与活动点不变，并验证新AD与独立解析在1912处一致且实际Float64非零；不借用模板尺度数值。即使新输出余切超出已登记种子的输出空间，网络转置仍可能使参数梯度消失或两案例抵消，不能据此宣称参数新方向或质量提升。','',
        '## 冻结的下一CPU范围','',
        '只准备并预检一个混合输出检查器，预检通过后最多一次CPU双叶output-only AD。使用13个已有归档：2份自身参考、2份自身GT/统计、8份四方向真实捕获及1份旧双案例余切；不读取模型、检查点或参数图。',
        '跨8次捕获逐字节核对104个原始数组，验证72个切向及完整20帧历史/掩码/拼接。复算5个真实标量与20个单项配对，再比较23040个新余切坐标、8个自身组合与4个联合配对。保留精确证明零和Float64舍入残差；真实非线性混合违约标量与线性q·Y分开。',
        '角jerk、唯一活动max和raw_face下界的标量/独立转置都需扩展；使用原数值一致性限，不能调整科学阈值。统一180秒owner、120秒worker、150秒watchdog、20秒独立读回与10秒清理、2GiB主存，真实STOP/截止/原进程Job句柄预检必需。失败保留原记录并停止，不自动重试。','',
        '## 成本与停止条件','',
        '上一轮双案例参数回传owner为{:.1f}秒，完整参考加两次JVP为{:.1f}秒，合计约{:.1f}分钟。历史成本不保证未来耗时。若以后确有必要采集参数信息，仍需两例真实VJP和约2.50GB原图导出；本轮和下一CPU阶段均未授权自动启动这些GPU工作。'.format(cost['prior_two_case_parameter_VJP_owner_seconds'],cost['prior_full_reference_and_two_JVP_owner_seconds'],cost['prior_combined_owner_minutes']),
        '边界/符号/模板/值/活动分支或归档有误时在输出AD前停止；新余切坐标/四方向配对/实际支持见证不过则不进入参数阶段；CPU准入后也先仅CPU评估未解决的参数问题及采集收益，不自动追加梯度。未来若发现共享参数信息为零、抵消或没有有用新信息，应停止方向扩张。',
        '当前没有冻结有限参数点或步长，也没有分支稳定性/网络真实导数误差界，不能用一阶矛盾直接宣称有限非线性无解或可行。原27168AND、84别名、14OR及27360备选始终保留。','',
        '**本轮只读JSON/源码：0归档数组/参数图读取，0AD/求解器/GPU，0参数点或更新。质量仍Scott173/173、Wayne75/173。**','',
        '[混合条件与配对](mixed_five_condition_semantics_and_four_column_pairings_v1.json) · [候选输出支持见证](prospective_output_support_novelty_witness_v1.json) · [成本和停止门槛](existing_information_costs_and_stop_gates_v1.json) · [独立设计复核](independent_mixed_information_design_readback_v1.json) · [下一CPU范围](next_CPU_mixed5_output_preparation_scope_v1.json)','']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    notice=('> **2026-10-20 E564五项混合条件最小信息设计完成**：2/3项、400/64800幅度支持、48×18角jerk、唯一嘴角max与实际物理下界负号已固定；旧模板界不替代自身界。'
        '发现候选输出新支持，先CPU验证而不自动追加GPU（既往两阶段约38分钟）。0数组/图读取/AD/求解，质量173/75保持；下一仅CPU混合输出执行器准备与最多一次双叶输出AD。见[信息设计]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E564五项混合条件最小信息设计完成' not in raw.decode('utf8'),'Fresh E564 notice')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-564 |' not in raw and raw.count(b'| E-563 |')==1,'Fresh E564 row')
    row=('| E-564 | 五混合条件最小信息与成本设计 | 原幅度/jerk/max/物理下界及四列配对，候选输出支持 | 元数据独立复核、实际下界符号与可变项数固定；0GPU/AD/数组读取 | '
        '[信息设计](../'+NS+'/result_summary_zh.md) | 输出新支持非参数新信息/有限质量；GPU收益待定 | 下一仅CPU输出执行器预检及最多一次双叶AD，不自动参数批次 |')
    path.write_bytes(raw.replace(b'| E-563 |',(row+nl).encode('utf8')+b'| E-563 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe');update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check']);diff=command(['git','diff','--check','--']+DOCS+[a.SOURCE,SOURCE])
    e.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    for b in complete['input_bindings']:e.check(b)
    files=[v.relative_to(ROOT).as_posix() for v in sorted((ROOT/NS).iterdir()) if v.is_file()]+[a.SOURCE,SOURCE]+DOCS
    a.save('post_delivery_check_v1.json',dict(status='PASS_E564_MIXED_CONDITION_INFORMATION_DESIGN_DELIVERED',bindings=[e.binding(x) for x in files],
        independent_binding=independent,next_scope_binding=complete['next_scope_binding'],metadata_only=True,actual_new_output_or_parameter_cotangent_generated=False,
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_VJPs=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        automatic_GPU_or_parameter_batch_authorized=False,training_admitted=False,manuscript_or_default_changed=False,workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E564_DELIVERY',own_term_counts=[2,3],actual_current_lower_preserved=True,new_GPU_calls=0,new_AD_calls=0,broken_links=0)))


if __name__=='__main__':main()
