"""Reconcile the saved-margin analysis and publish operational progress."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import json, subprocess, sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
SOURCE='assets/finalize_e535_saved_two_case_direction00_v1.py'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    completion=e.read(e.NS+'/CPU_completion_v1.json')
    e.require(completion['status']=='COMPLETE_E535_CPU_ANALYSIS' and completion['no_framework_or_model']
        and completion['CPU_seconds']<90 and completion['CPU_peak_RSS_bytes']<2<<30,'Bounded actual CPU analysis')
    for row in completion['input_bindings']+[completion['result_binding']]:e.check(row)
    previous=e.read(e.PREV+'/post_delivery_check_v1.json')
    for row in previous['bindings']:
        if row['path'].startswith(e.PREV+'/'):e.check(row)
    result=e.read(completion['result_binding']['path']);tables=[];sides=[]
    plan=e.read(e.PREV+'/execution_plan_v1.json');contract=e.read(plan['joint_contract_binding']['path'])
    for label,case in zip(('Scott','Wayne'),contract['cases']):
        d=e.read(e.NS+'/'+label+'_all_native_and_physical_margins_v1.json')
        raw=e.read(e.PREV+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')
        e.require(d['case_id']==case['case_id'] and len(d['native_rows'])==173 and len(d['physical_sides'])==11970,'Complete case tables')
        original={r['metric']:r for r in raw['native_rows']};guards={r['metric']:r['cap'] for r in case['native173']}
        for r in d['native_rows']:
            e.require({k:r[k] for k in original[r['metric']]}==original[r['metric']]
                and F(r['exact_slack'])==F(guards[r['metric']])-F(r['value']),'Native rows and exact margins independently reconciled')
        for r,old in zip(d['physical_sides'],raw['physical_sides']):
            e.require({k:r[k] for k in old}==old and r['failed']==(F(r['current_exact_slack'])<0),'Every saved physical side retained')
        tables.append({r['metric']:r for r in d['native_rows']});sides.append(d['physical_sides'])
        summary=next(r for r in result['cases'] if r['case_id']==case['case_id'])
        for o in ('plus','minus'):
            counts=Counter(('failed' if r['failed'] else 'passed')+'/'+('improves' if r[o+'_derivative']<0 else 'worsens' if r[o+'_derivative']>0 else 'zero') for r in d['native_rows'])
            physical=Counter(('failed' if r['failed'] else 'passed')+'/'+('improves' if r[o+'_slack_derivative']>0 else 'worsens' if r[o+'_slack_derivative']<0 else 'zero') for r in d['physical_sides'])
            e.require(dict(counts)==summary['native_orientation_counts'][o] and dict(physical)==summary['physical_orientation_counts'][o],'Independent counts')
    native_failures=sum(r['failed'] for r in tables[1].values())
    physical_failures=sum(r['failed'] for r in sides[1])
    expected={}
    for o in ('plus','minus'):
        expected[o]={k for k,r in tables[1].items() if r['failed'] and r[o+'_derivative']<0 and tables[0][k][o+'_derivative']>0}
        actual={r['metric'] for r in result['all_benefit_protection_tradeoffs'] if r['orientation']==o}
        e.require(actual==expected[o],'All native benefit/protection identities')
        e.require(all(F(r['Scott_exact_slack'])>0 for r in result['all_benefit_protection_tradeoffs'] if r['orientation']==o),'Positive Scott margins preserved')
    e.require(native_failures==98 and physical_failures==100 and len(expected['plus'])==29 and len(expected['minus'])==6,'Expected original decisions and tradeoffs')
    e.require(len(result['local_protection_rows'])==2 and all(r['passed'] for r in result['local_protection_rows']),'Two local caps retained')
    for r in result['local_protection_rows']:
        source=tables[0][r['metric']]
        e.require(F(r['exact_local_slack'])==F(r['local_prediction_upper'])-F(source['value'])
            and r['plus_derivative']==source['plus_derivative'],'Independent local exact margin')
    e.require(len(result['all_floor_links'])==2880 and sum(r['failed'] for r in result['all_floor_links'])==1,'All original floor links')
    for case in contract['cases']:
        floor=[r for r in result['all_floor_links'] if r['case_id']==case['case_id']]
        groups=[r for r in result['all_OR_group_summaries'] if r['case_id']==case['case_id']]
        e.require(len(floor)==1440 and len(groups)==7 and sum(r['candidate_count'] for r in groups)==13680,'Per-case floors and all OR supports')
        raw=e.read(e.PREV+('/Scott_CPU/' if case is contract['cases'][0] else '/Wayne_CPU/')+'case173_and5985_directional_response_v1.json')
        for group in case['OR7']:
            alternatives=[r for r in raw['OR_alternatives'] if r['metric']==group['metric']]
            row=next(r for r in groups if r['metric']==group['metric'])
            e.require(len(alternatives)==len(group['candidate_primitive_indices'])
                and {r['primitive_index'] for r in alternatives}==set(group['candidate_primitive_indices'])
                and row['satisfying_count']==sum(r['satisfied'] for r in alternatives),'Complete OR set without fixed witness')
    next_scope=e.read(e.NS+'/next_CPU_common_anchor_information_scope_v1.json')
    e.require(not next_scope['automatic_GPU_execution'] and next_scope['new_GPU_calls']==0
        and result['joint_feasibility']=='UNKNOWN_ONE_COLUMN_ONLY' and not result['finite_step_selected'],'No unsupported solve or execution')
    independent=e.save('independent_margin_and_count_readback_v1.json',dict(status='PASS_E535_INDEPENDENT_SAVED_MARGIN_COUNTS',
        analysis_binding=completion['result_binding'],native_metrics=346,physical_sides=23940,floor_links=2880,local_caps=2,OR_groups=14,OR_alternatives=27360,
        Wayne_failed_native=98,Wayne_failed_physical=100,benefit_protection_counts={o:len(expected[o]) for o in expected},
        original_E534_artifacts_unchanged=True,finite_step_selected=False,strict_sign_or_feasibility_certificate=False))
    notice=('> **2026-10-20 E535双案例方向0余量分析完成**：反向改善/恶化Wayne失败指标61/37项，仍侵蚀Scott同名6项；'
        '正向为37/61、侵蚀29项。两项Scott更严格局部余量均为正，全部原生/物理/下限/OR义务保留。'
        '这是当前导数描述，未选步长或求解；下一仅CPU明确缺失同点跨案例响应。见[余量与取舍]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();e.require('E535双案例方向0余量分析完成' not in raw.decode('utf8'),'Fresh E535 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+e.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();nl='\r\n' if b'\r\n' in raw else '\n'
    e.require(b'| E-535 |' not in raw and raw.count(b'| E-534 |')==1,'Fresh E535 experiment')
    row=('| E-535 | 保存的双案例方向0余量/取舍 | 全346原生、23940侧、2880下限、2局部、14OR/27360备选，无模型 | '
        '反向Wayne61改善/37恶化、Scott6项侵蚀；正向37/61及29；0GPU | [完整分析](../'+e.NS+'/result_summary_zh.md) | '
        '原始符号/一致性尺度非严格误差界，单列非联合可行性证明 | 下一CPU明确缺失同E521响应，不求解/新点/自动GPU |')
    path.write_bytes(raw.replace(b'| E-534 |',(row+nl).encode('utf8')+b'| E-534 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        e.require(r.returncode==0,'Delivery command '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','diff','--check','--']+DOCS)
    e.require('broken links     : 0' in update['stdout'],'Zero broken links')
    for row in completion['input_bindings']:e.check(row)
    paths=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/e.NS).rglob('*')) if x.is_file()]+[e.SOURCE,SOURCE]+DOCS
    e.save('post_delivery_check_v1.json',dict(status='PASS_E535_SAVED_DIRECTION00_ANALYSIS_DELIVERED',bindings=[e.binding(x) for x in paths],
        independent_binding=independent,original_E534_artifacts_unchanged=True,new_GPU_calls=0,new_network_AD_calls=0,new_coefficients=0,
        new_parameter_points=0,optimizer_updates=0,training_admitted=False,manuscript_or_default_changed=False,
        workbench_update=update,workbench_check=check,diff_check=diff,next_work='CPU missing common-anchor information design'))
    print(json.dumps(dict(status='PASS_E535_DELIVERY',native_metrics=346,physical_sides=23940,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
