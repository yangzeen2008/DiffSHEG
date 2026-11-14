"""Saved two-column responses, exact margins and fixed response-rank witnesses."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from collections import Counter,defaultdict
import json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e539_two_current_direction_information_20261020'
PREV='logs/e538_strict_common_anchor_direction01_20261020'
SOURCE='assets/analyze_e539_two_current_directions_v1.py'
WITNESS_KEYS=('component_mse/face_reconstruction/seam/mouth_jaw','component_mse/gesture_velocity/seam/right_fingers')


def save(name,value):
    e.budget()
    raw=(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf8')
    e.require(len(raw)<24<<20,'Bounded JSON artifact')
    with (ROOT/NS/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def determinant(values):return values[0]*values[3]-values[1]*values[2]


def product_interval(first,second):
    endpoints=[x*y for x in first for y in second]
    return min(endpoints),max(endpoints)


def witness(first,second,rules):
    actual=[];independent=[];intervals=[];rows=[]
    for key in WITNESS_KEYS:
        a,b=first[key],second[key];cap=F(a['cap']);e.require(cap>0,'Positive own-case unit scale')
        cells=[]
        for row in (a,b):
            d,i=row['plus_derivative'],row['independent_plus'];limit=rules['slope_abs']+rules['slope_rel']*abs(i)
            e.require(abs(d-i)<=limit,'Original derivative agreement')
            actual.append(F(d)/cap);independent.append(F(i)/cap)
            intervals.append(((F(i)-F(limit))/cap,(F(i)+F(limit))/cap))
            cells.append(dict(plus=d,independent_plus=i,agreement_scale=limit))
        rows.append(dict(metric=key,own_native_cap=a['cap'],direction00=cells[0],direction01=cells[1]))
    p=product_interval(intervals[0],intervals[3]);q=product_interval(intervals[1],intervals[2])
    lower,upper=p[0]-q[1],p[1]-q[0];a,i=determinant(actual),determinant(independent)
    return dict(fixed_rows=rows,unit_scaling='Each row divided by its own unchanged native cap, in the same units as its derivative; no cross-unit vector norm.',
        actual_saved_normalized_determinant_exact=str(a),actual_saved_normalized_determinant_float=float(a),
        independent_formula_normalized_determinant_exact=str(i),saved_matrix_rank_two=a!=0,independent_formula_rank_two=i!=0,
        original_agreement_box_determinant_interval_exact=[str(lower),str(upper)],agreement_box_excludes_zero=lower>0 or upper<0,
        agreement_box_is_not_a_network_derivative_error_bound=True,no_parameter_vector_independence_or_full_Jacobian_rank_claim=True)


def branch_identity(row):return {k:v for k,v in row['branch'].items() if k!='energy_slope'}


def pair_pattern(d0,d1):return e.sign(d0)+'/'+e.sign(d1)


def main():
    scope_path=PREV+'/next_CPU_saved_direction01_analysis_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']
    for b in inputs:e.check(b)
    registry=e.read(PREV+'/saved_direction00_01_response_registry_v1.json')
    plan=e.read(PREV+'/execution_plan_v1.json')
    for k in ('joint_contract_binding','response_numeric_binding'):e.check(plan[k]);inputs.append(plan[k])
    contract=e.read(plan['joint_contract_binding']['path']);rules=e.read(plan['response_numeric_binding']['path'])
    e.require(registry['fixed_point_state_hash']==contract['fixed_diagnostic_point_state_hash'] and registry['direction_indices']==[0,1],'Same fixed E521 point and directions')
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.npz','.bin','.tar','.pth','.pt'),'Saved JSON only; no model or map reads')
    sys.addaudithook(audit)
    (ROOT/NS).mkdir(exist_ok=False)
    summaries=[];witnesses=[];local=[];floors=[];all_OR=[];artifacts=[]
    for case,columns in zip(contract['cases'],registry['columns']):
        e.require(case['case_id']==columns['case_id'] and case['scientific_tolerance']==0,'Each original case and scientific threshold')
        bindings=[columns['direction00_response_binding'],columns['direction01_response_binding']]
        for b in bindings:e.check(b);inputs.append(b)
        old,new=[e.read(b['path']) for b in bindings]
        e.require(old['actual_case_decision']==new['actual_case_decision'],'Same scientific decisions for both columns')
        first={r['metric']:r for r in old['native_rows']};second={r['metric']:r for r in new['native_rows']}
        caps={r['metric']:r['cap'] for r in case['native173']}
        e.require(set(first)==set(second)==set(caps) and len(first)==173,'All native row identities')
        native=[];branch_types=Counter();patterns=defaultdict(Counter)
        for key in sorted(first):
            a,b=first[key],second[key];branch=branch_identity(a)
            e.require(branch==branch_identity(b) and a['value']==b['value'] and a['cap']==b['cap']==caps[key],'Same values/caps/active branches')
            kind=branch['type'];branch_types[kind]+=1
            e.require(not branch.get('at_abs_kink',False) and branch.get('unique_active',True),'Observed current native branch is smooth/unique')
            for row in (a,b):
                e.require(row['minus_derivative']==-row['plus_derivative'] and row['independent_minus']==-row['independent_plus'],'Observed unique branch gives antisymmetric responses')
                e.screened(row['plus_derivative'],row['independent_plus'],rules)
            slack=F(caps[key])-F(a['value']);e.require((slack>=0)==a['passed']==b['passed'],'Exact native slack')
            patterns['failed' if slack<0 else 'passed'][pair_pattern(a['plus_derivative'],b['plus_derivative'])]+=1
            native.append(dict(metric=key,value=a['value'],cap=caps[key],exact_slack=str(slack),failed=slack<0,current_branch=branch,
                plus_direction00=a['plus_derivative'],plus_direction01=b['plus_derivative'],
                independent_plus_direction00=a['independent_plus'],independent_plus_direction01=b['independent_plus']))
        w=witness(first,second,rules);witnesses.append(dict(case_id=case['case_id'],**w))
        e.require(w['saved_matrix_rank_two'] and w['independent_formula_rank_two'],'Fixed response rows witness two distinct saved response columns')
        primitives=[];side_patterns=defaultdict(Counter)
        for i,(a,b,physical) in enumerate(zip(old['primitive_rows'],new['primitive_rows'],case['physical_primitives'])):
            if i%128==0:e.budget()
            e.require(a['index']==b['index']==i and a['key']==b['key']==physical['key'] and a['value']==b['value'],'Same original primitive values')
            for row in (a,b):e.screened(row['plus_derivative'],row['independent_plus'],rules)
            lower=F(a['value'])-F(Decimal(physical['lower_exact']));upper=F(Decimal(physical['upper_exact']))-F(a['value'])
            for side,slack,sign in ((2*i,upper,-1),(2*i+1,lower,1)):
                for response,row in ((old,a),(new,b)):
                    s=response['physical_sides'][side]
                    e.require(s['original_side_index']==side and F(s['current_exact_slack'])==slack and s['failed']==(slack<0)
                        and s['plus_slack_derivative']==sign*row['plus_derivative'],'Every original physical side and derivative')
                side_patterns['failed' if slack<0 else 'passed'][pair_pattern(sign*a['plus_derivative'],sign*b['plus_derivative'])]+=1
            primitives.append(dict(index=i,key=a['key'],value=a['value'],family=physical['family'],exact_lower_slack=str(lower),exact_upper_slack=str(upper),
                plus_direction00=a['plus_derivative'],plus_direction01=b['plus_derivative'],independent_plus_direction00=a['independent_plus'],independent_plus_direction01=b['independent_plus']))
        e.require(len(primitives)==5985 and len(old['physical_sides'])==len(new['physical_sides'])==11970,'All original primitive sides')
        for row in case['local_caps']:
            a,b=first[row['metric']],second[row['metric']];slack=F(row['local_prediction_upper'])-F(a['value'])
            local.append(dict(case_id=case['case_id'],**row,value=a['value'],exact_slack=str(slack),passed=slack>=0,
                plus_direction00=a['plus_derivative'],plus_direction01=b['plus_derivative']))
        floor_count=0
        for link in case['floor1440']:
            i=link['primitive_index'];p=primitives[i];slack=F(p['value'])-F(link['original_floor']['required_raw_floor']);floor_count+=1
            if slack<0:floors.append(dict(case_id=case['case_id'],**link,value=p['value'],exact_slack=str(slack),
                plus_direction00=p['plus_direction00'],plus_direction01=p['plus_direction01']))
        e.require(floor_count==1440,'All original floor links')
        position=0
        for group in case['OR7']:
            bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';current=0;or_patterns=Counter()
            for i in group['candidate_primitive_indices']:
                a,b=old['OR_alternatives'][position],new['OR_alternatives'][position];position+=1;p=primitives[i]
                slack=bound-F(p['value']) if le else F(p['value'])-bound;sign=-1 if le else 1
                e.require(a['metric']==b['metric']==group['metric'] and a['primitive_index']==b['primitive_index']==i
                    and F(a['exact_slack'])==F(b['exact_slack'])==slack and a['satisfied']==b['satisfied']==(slack>=0)
                    and a['plus_slack_derivative']==sign*p['plus_direction00'] and b['plus_slack_derivative']==sign*p['plus_direction01'],'All OR identities, exact margins and two responses')
                if slack>=0:current+=1;or_patterns[pair_pattern(a['plus_slack_derivative'],b['plus_slack_derivative'])]+=1
            all_OR.append(dict(case_id=case['case_id'],metric=group['metric'],candidate_count=len(group['candidate_primitive_indices']),
                current_satisfying_count=current,satisfied_plus_slack_sign_patterns=dict(or_patterns),witness_selected=False))
        e.require(position==13680 and len(old['OR_alternatives'])==len(new['OR_alternatives'])==13680,'Every original OR alternative')
        summaries.append(dict(case_id=case['case_id'],native_sign_patterns={k:dict(v) for k,v in patterns.items()},
            physical_slack_sign_patterns={k:dict(v) for k,v in side_patterns.items()},native_current_branch_types=dict(branch_types),
            observed_unique_current_branches=173,native_count=173,primitive_count=5985,side_count=11970,floor_count=floor_count,OR_alternative_count=position))
        artifacts.append(save(('Scott' if len(summaries)==1 else 'Wayne')+'_two_column_native_and_primitive_rows_v1.json',
            dict(case_id=case['case_id'],source_response_bindings=bindings,native_rows=native,primitive_rows=primitives)))
    e.require(len(local)==2 and all(r['passed'] for r in local) and len(floors)==1 and len(all_OR)==14,'All original local/floor/OR obligations retained')
    result=save('two_current_direction_information_review_v1.json',dict(status='COMPLETE_E539_TWO_SAVED_COLUMN_INFORMATION_REVIEW',
        registry_binding=e.binding(PREV+'/saved_direction00_01_response_registry_v1.json'),case_summaries=summaries,
        fixed_response_rank_witnesses=witnesses,all_two_column_row_bindings=artifacts,all_stricter_local_rows=local,
        original_failed_floor_rows=floors,all_OR_group_summaries=all_OR,
        response_columns_not_merely_duplicate_in_saved_data=True,normalized_rows_do_not_mix_physical_units=True,
        response_rank_not_a_network_error_or_parameter_rank_certificate=True,unique_current_branch_does_not_guarantee_finite_step_branch_stability=True,
        scientific_tolerance=0,full_OR_disjunction_retained=True,no_fixed_OR_witness_chosen=True,
        joint_feasibility='UNKNOWN_NO_TWO_COLUMN_FEASIBILITY_ANALYSIS',new_GPU_calls=0,new_network_AD_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    save('next_CPU_two_column_first_order_design_scope_v1.json',dict(status='CPU_ONLY_TWO_COLUMN_FIRST_ORDER_FEASIBILITY_DESIGN',
        input_bindings=[result]+artifacts+[plan['joint_contract_binding'],plan['response_numeric_binding']],
        scope='Design a CPU-only first-order feasibility check using exactly the two saved same-E521 response columns. Preserve every native and smooth primitive/physical constraint, original floor links, stricter Scott caps and all OR disjunctions without selecting a convenient fixed witness. Verify local branch expressions rather than assuming arbitrary combinations of signed columns at a kink. Define exact arithmetic and numerical-agreement screening boundaries; a result would concern only this two-direction local model, never full parameter space or finite-step quality. This design does not solve or fit coefficients, select a finite step, run GPU/AD, collect further directions/cases or train.',
        new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_GPU_execution=False))
    lines=['# E539：双案例两方向的信息与保护检查', '',
        '**方向1在已保存响应中提供了不同于方向0的信息。两案例各自的两列响应都可用预先指定的两项保护指标形成非零二阶行列式。** 这是保存的局部响应矩阵性质，不是参数向量独立性、真实Jacobian误差认证或联合可行性证明。', '',
        '固定检查行是嘴部接缝重建MSE、右手指接缝速度MSE；每行只除以本案例自身原生上界，避免把不同物理单位混成一个范数。保存值和独立输出几何公式分别计算，原一致性误差尺度的行列式区间也明确记录；该尺度不是真实参数导数误差界。', '',
        '| 案例 | 保存响应归一化行列式 | 原一致性尺度区间排除0 |', '|---|---:|---|']
    for w in witnesses:lines.append('| {} | {:.12g} | {} |'.format(w['case_id'],w['actual_saved_normalized_determinant_float'],w['agreement_box_excludes_zero']))
    lines += ['', '## 两项Scott更严格局部保护', '', '| 指标 | 精确余量约值 | 方向0正向导数 | 方向1正向导数 |', '|---|---:|---:|---:|']
    for r in local:lines.append('| {} | {:.12g} | {:.12g} | {:.12g} |'.format(r['metric'],float(F(r['exact_slack'])),r['plus_direction00'],r['plus_direction01']))
    f=floors[0]
    lines += ['', '方向1正向改善右手指接缝速度、恶化嘴部接缝重建；方向0正向对两项均呈恶化趋势。两项当前余量仍为正，单看符号不能判定是否兼容。', '',
        'Wayne唯一原下限失败仍是第{}帧{}。两方向正向对该下限的余量导数分别为{:.12g}、{:.12g}，均呈改善趋势；这不能单独保证全部条件通过，也没有据此求组合系数或选步长。'.format(f['original_floor']['frame'],f['original_floor']['channel_name'],f['plus_direction00'],f['plus_direction01']), '',
        '两案例共346个当前原生分支一致：幅度/极值绝对值没有处于已保存的折点，极值/最大角活动项唯一，正反向导数严格互为负数。因此本次不存在把两列不同活动分支拼接的问题；有限移动后活动项仍可能改变。', '',
        '所有原生值和精确余量、11970物理侧/案例、1440下限/案例、Scott两项局部上界及每例7组全部13680个OR备选逐项核对保留，没有选择有利OR见证。指标、区域、下限等存在重叠，不能相加当作独立样本。', '',
        '下一步不需要立即追加GPU列，先设计只针对这两个既有方向的一阶可行性检查。设计需保留OR析取、局部分支及精确算术边界；本轮尚未求解可行性、拟合系数、生成参数点或训练。Scott173/173、Wayne75/173保持；两例仍是开发证据。', '',
        '[完整联合信息检查](two_current_direction_information_review_v1.json) · [下一CPU检查设计范围](next_CPU_two_column_first_order_design_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E539_CPU_INFORMATION_REVIEW',input_bindings=inputs,result_binding=result,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,framework_imported=False,parameter_material_read=False,
        new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E539_CPU_INFORMATION_REVIEW',rank_two_saved_cases=2,agreement_box_excludes_zero=[w['agreement_box_excludes_zero'] for w in witnesses],
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,new_GPU_calls=0)))


if __name__=='__main__':main()
