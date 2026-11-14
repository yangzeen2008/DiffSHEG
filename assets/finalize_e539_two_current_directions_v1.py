"""Independently read saved two-column rank witnesses and publish CPU results."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e539_two_current_directions_v1 as a
e=a.e;NS=a.NS
SOURCE='assets/finalize_e539_two_current_directions_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    complete=e.read(NS+'/CPU_completion_v1.json')
    for b in complete['input_bindings']+[complete['result_binding']]:e.check(b)
    e.require(complete['status']=='COMPLETE_E539_CPU_INFORMATION_REVIEW' and complete['CPU_seconds']<90
        and complete['CPU_peak_RSS_bytes']<2<<30 and not complete['framework_imported'] and not complete['parameter_material_read'],'Actual bounded saved-JSON review')
    for previous in (a.PREV,'logs/e534_strict_common_anchor_direction00_20261020'):
        receipt=e.read(previous+'/post_delivery_check_v1.json')
        for b in receipt['bindings']:
            if b['path'].startswith(previous+'/'):e.check(b)
    result=e.read(complete['result_binding']['path']);plan=e.read(a.PREV+'/execution_plan_v1.json')
    contract=e.read(plan['joint_contract_binding']['path']);proofs=[];counts=[]
    for case,b,w in zip(contract['cases'],result['all_two_column_row_bindings'],result['fixed_response_rank_witnesses']):
        e.check(b);data=e.read(b['path']);native={r['metric']:r for r in data['native_rows']};primitives=data['primitive_rows']
        e.require(data['case_id']==case['case_id']==w['case_id'] and len(native)==173 and len(primitives)==5985,'All case identities and rows')
        originals=[]
        for bound in data['source_response_bindings']:e.check(bound);originals.append(e.read(bound['path']))
        for direction,raw in enumerate(originals):
            for row in raw['native_rows']:
                r=native[row['metric']];label='direction00' if direction==0 else 'direction01'
                e.require(r['plus_'+label]==row['plus_derivative'] and r['independent_plus_'+label]==row['independent_plus']
                    and r['value']==row['value'] and r['cap']==row['cap'] and F(r['exact_slack'])==F(r['cap'])-F(r['value']), 'Every exact native row')
        x,y=(native[key] for key in a.WITNESS_KEYS)
        exact=(F(x['plus_direction00'])*F(y['plus_direction01'])-F(x['plus_direction01'])*F(y['plus_direction00']))/(F(x['cap'])*F(y['cap']))
        other=(F(x['independent_plus_direction00'])*F(y['independent_plus_direction01'])-F(x['independent_plus_direction01'])*F(y['independent_plus_direction00']))/(F(x['cap'])*F(y['cap']))
        e.require(exact!=0 and other!=0 and str(exact)==w['actual_saved_normalized_determinant_exact']
            and str(other)==w['independent_formula_normalized_determinant_exact'],'Independent exact two-by-two cross products')
        interval=list(map(F,w['original_agreement_box_determinant_interval_exact']))
        e.require(interval[0]<=exact<=interval[1] and w['agreement_box_excludes_zero']==(interval[0]>0 or interval[1]<0),'Saved determinant lies in reported descriptive consistency box')
        proofs.append(dict(case_id=case['case_id'],exact_normalized_saved_determinant=str(exact),
            exact_independent_formula_determinant=str(other),saved_response_rank_two=True,not_certified_network_derivative_rank=True))
        for i,p in enumerate(primitives):
            physical=case['physical_primitives'][i]
            e.require(p['index']==i and p['key']==physical['key'] and F(p['exact_upper_slack'])==F(Decimal(physical['upper_exact']))-F(p['value'])
                and F(p['exact_lower_slack'])==F(p['value'])-F(Decimal(physical['lower_exact'])),'Every exact primitive margin')
            for label,raw in zip(('direction00','direction01'),originals):
                e.require(p['value']==raw['primitive_rows'][i]['value'] and p['plus_'+label]==raw['primitive_rows'][i]['plus_derivative'],'Every physical response retained')
        floor_failed=sum(F(primitives[r['primitive_index']]['value'])<F(r['original_floor']['required_raw_floor']) for r in case['floor1440'])
        groups=[r for r in result['all_OR_group_summaries'] if r['case_id']==case['case_id']]
        for group in case['OR7']:
            bound=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le'
            current=sum(F(primitives[i]['value'])<=bound if le else F(primitives[i]['value'])>=bound for i in group['candidate_primitive_indices'])
            recorded=next(r for r in groups if r['metric']==group['metric'])
            e.require(recorded['current_satisfying_count']==current and recorded['candidate_count']==len(group['candidate_primitive_indices'])
                and not recorded['witness_selected'],'Complete OR support retained, no selected witness')
        counts.append(dict(case_id=case['case_id'],native_passed=sum(not r['failed'] for r in native.values()),floor_failed=floor_failed,
            physical_failed=sum(F(p[s])<0 for p in primitives for s in ('exact_lower_slack','exact_upper_slack')),
            original_OR_alternatives=sum(r['candidate_count'] for r in groups)))
    e.require([r['native_passed'] for r in counts]==[173,75] and [r['floor_failed'] for r in counts]==[0,1]
        and [r['physical_failed'] for r in counts]==[0,100] and all(r['original_OR_alternatives']==13680 for r in counts),'Original case quality decisions unchanged')
    next_scope=e.read(NS+'/next_CPU_two_column_first_order_design_scope_v1.json')
    e.require(not next_scope['automatic_GPU_execution'] and next_scope['new_coefficients']==0
        and result['joint_feasibility']=='UNKNOWN_NO_TWO_COLUMN_FEASIBILITY_ANALYSIS','Only first-order design next, no solve or GPU')
    independent=a.save('independent_two_column_information_readback_v1.json',dict(status='PASS_E539_EXACT_SAVED_RESPONSE_INFORMATION_READBACK',
        source_analysis_binding=complete['result_binding'],fixed_exact_witnesses=proofs,case_counts=counts,
        native_metrics=346,physical_sides=23940,floor_links=2880,Scott_local_caps=2,OR_groups=14,OR_alternatives=27360,
        original_E534_E538_artifacts_unchanged=True,parameter_rank_or_feasibility_certificate=False))
    report=ROOT/NS/'result_summary_zh.md';text=report.read_text('utf8')
    text=text.replace('第29帧eyeLookDownRight','相对帧索引29（从0开始）的eyeLookDownRight')
    with report.open('w',encoding='utf8',newline='\n') as f:f.write(text)
    notice=('> **2026-10-20 E539双案例两方向联合信息复核完成**：固定两项保护指标的保存响应行列式在两例均非零，方向1并非方向0的同比例响应。'
        '全部精确余量/原侧/下限/局部上界/OR保留，当前分支一致且唯一；此为保存的局部矩阵性质，非参数秩/联合可行性或有限步保证。'
        '本轮0GPU/0求解，下一仅CPU设计双列一阶可行性检查。见[联合信息](\u007blink\u007d)。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E539双案例两方向联合信息复核完成' not in raw.decode('utf8'),'Fresh E539 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md';addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-539 |' not in raw and raw.count(b'| E-538 |')==1,'Fresh experiment row')
    row=('| E-539 | 双案例两当前列的信息检查 | 原E521响应0/1、单位内行缩放、固定两保护行精确行列式、全部余量与OR | '
        '两例保存响应秩2，独立公式一致；0GPU/0求解 | [联合信息](../'+NS+'/result_summary_zh.md) | '
        '数值一致性尺度非网络误差界；非可行/不可行或有限步证书 | 下一CPU设计双列局部一阶可行性，保留OR析取及全部保护 |')
    path.write_bytes(raw.replace(b'| E-538 |',(row+nl).encode('utf8')+b'| E-538 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS);e.require('broken links     : 0' in update['stdout'],'Zero broken links')
    for b in complete['input_bindings']:e.check(b)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/NS).rglob('*')) if x.is_file()]+[a.SOURCE,SOURCE]+DOCS
    a.save('post_delivery_check_v1.json',dict(status='PASS_E539_TWO_CURRENT_DIRECTION_INFORMATION_DELIVERED',bindings=[e.binding(x) for x in paths],
        independent_binding=independent,original_E534_E538_artifacts_unchanged=True,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,
        optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff,next_work='CPU two-column first-order feasibility design without solving'))
    print(json.dumps(dict(status='PASS_E539_DELIVERY',two_saved_response_rank_cases=2,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
