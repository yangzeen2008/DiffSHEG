# -*- coding: utf-8 -*-
"""Verify every projected source guard before publishing the two-case contract."""
from pathlib import Path
import json, subprocess, sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e528_two_case_contract_r2_v1 as e
p,a=e.p,e.a
SOURCE='assets/finalize_e528_two_case_contract_v1.py'
STOP_NS='logs/e528_two_case_finite_contract_20261020'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    a.budget();completion=p.read(e.NS+'/CPU_completion_v1.json')
    p.c.require(completion['status']=='COMPLETE_E528_TWO_CASE_CONTRACT_PREPARATION'
        and not completion['framework_imported'] and not completion['model_loaded']
        and completion['CPU_seconds']<90 and completion['CPU_peak_RSS_bytes']<2<<30,'Closed bounded CPU preparation')
    for row in completion['input_bindings']+[completion[k] for k in ('contract_binding','review_binding','response_gap_binding','next_scope_binding')]:
        p.binding_check(row,a.budget)
    contract=p.read(completion['contract_binding']['path']);review=p.read(completion['review_binding']['path'])
    scope=p.read(e.PRIOR+'/next_CPU_two_case_acceptance_preparation_scope_v1.json')
    originals=[p.read(scope['input_bindings'][i]['path']) for i in (2,1)]
    for case,source in zip(contract['cases'],originals):
        p.c.require(case['native173']==[dict(metric=r['metric'],cap=r['original_native_cap']) for r in source['native173_original_direct_guards']],
            'Every case native cap preserved')
        p.c.require(case['physical_primitives']==[{k:r[k] for k in ('index','key','family','lower_exact','upper_exact')} for r in source['primitive_rows']],
            'All original physical row positions, families and exact bounds preserved')
        p.c.require(case['floor1440']==source['original1440_floor_links']
            and case['canonical42']==[dict(region=r['region'],metric=r['metric']) for r in source['canonical42_original_direct_guards']]
            and case['OR7']==[{k:r[k] for k in ('metric','operator','bound_exact','candidate_primitive_indices')} for r in source['existential_obligations']],
            'Every original floor identity, canonical alias and OR support retained')
        p.c.require(case['local_caps']==source.get('retained_two_local_targets',[]),'Original case-specific stricter targets')
    totals=dict(native=sum(len(c['native173']) for c in contract['cases']),
        canonical=sum(len(c['canonical42']) for c in contract['cases']),
        floor=sum(len(c['floor1440']) for c in contract['cases']),
        physical_sides=sum(2*len(c['physical_primitives']) for c in contract['cases']),
        OR_groups=sum(len(c['OR7']) for c in contract['cases']),
        OR_alternatives=sum(len(g['candidate_primitive_indices']) for c in contract['cases'] for g in c['OR7']))
    p.c.require(totals==dict(native=346,canonical=84,floor=2880,physical_sides=23940,OR_groups=14,OR_alternatives=27360),
        'Whole conjunction counts')
    # The metadata interface repair must not change even one scientific contract byte.
    equal=[]
    for name in ('two_case_finite_acceptance_contract_v1.json','saved_fixed_E521_joint_review_v1.json'):
        old_binding=e.bind(STOP_NS+'/'+name);new_binding=e.bind(e.NS+'/'+name)
        if name=='two_case_finite_acceptance_contract_v1.json':
            p.c.require(old_binding['sha256']==new_binding['sha256'] and old_binding['bytes']==new_binding['bytes'],
                'Before/after metadata repair contract byte identity')
            equal.append(dict(original=old_binding,repaired=new_binding,byte_identical=True))
        else:
            before=p.read(old_binding['path']);after=p.read(new_binding['path'])
            p.c.require({k:v for k,v in before.items() if k!='contract_binding'}=={
                k:v for k,v in after.items() if k!='contract_binding'}
                and before['contract_binding']['sha256']==after['contract_binding']['sha256']
                and before['contract_binding']['bytes']==after['contract_binding']['bytes'],
                'Saved replay differs only in the namespace path of the identical bound contract')
            equal.append(dict(original=old_binding,repaired=new_binding,byte_identical=False,
                exact_saved_results_identical=True,only_changed_field='contract_binding.path'))
    candidate=review['result'];missing=review['passing_Scott_only_completeness_check']
    p.c.require(not candidate['joint_passed'] and [r['all_guards_passed'] for r in candidate['cases']]==[True,False]
        and not missing['joint_passed'] and missing['status']=='INCOMPLETE_NO_ADMISSION', 'No admission from one passing case')
    old=p.read(scope['input_bindings'][3]['path'])
    actual=[old['native']['profiles']['fixed_candidate'],p.read(contract['cases'][1]['saved_native_values_binding']['path'])['native_profile']]
    for case,values,result in zip(contract['cases'],actual,candidate['cases']):
        caps={r['metric']:r['cap'] for r in case['native173']}
        p.c.require(len(result['all173_native_rows'])==173 and all(r==dict(metric=r['metric'],value=values[r['metric']],
            cap=caps[r['metric']],passed=values[r['metric']]<=caps[r['metric']]) for r in result['all173_native_rows']),
            'Every admitted saved native value/decision independently checked')
    gap=p.read(completion['response_gap_binding']['path']);registries=gap['all23_registered_responses']
    p.c.require(len(registries)==23 and all(r['source_case_id']==contract['cases'][0]['case_id']
        and r['source_anchor_state_hash']!=contract['fixed_diagnostic_point_state_hash']
        and not r['derivative_reuse_admitted'] for r in registries), 'No old-anchor derivative transfer')
    next_scope=p.read(completion['next_scope_binding']['path'])
    p.c.require(next_scope['direction_index']==0 and not next_scope['automatic_GPU_execution']
        and not next_scope['future_network_execution_prepared'],'Next is bounded CPU design for fixed existing direction0')
    independent=e.save('independent_two_case_contract_readback_v1.json',dict(
        status='PASS_E528_COMPLETE_ORIGINAL_GUARD_PROJECTION_AND_SAVED_CASE_REPLAY',
        contract_binding=completion['contract_binding'],review_binding=completion['review_binding'],
        response_gap_binding=completion['response_gap_binding'],totals=totals,
        stopped_and_repaired_scientific_artifacts=equal,case_passes=[True,False],joint_passed=False,
        delivery_precheck_correction='The first delivery check incorrectly required replay JSON byte identity despite a changed contract_binding.path. Contract bytes and all actual results are identical; only the bound namespace path differs.',
        missing_case_prevents_admission=True,Scott_two_stricter_local_caps_retained=True,
        Wayne_old_derivatives_or_caps_not_imported=True,
        registered_common_E521_response_counts=gap['admitted_E521_response_counts'],new_GPU_calls=0,
        new_solver_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    with (e.OUT/'result_summary_zh.md').open('a',encoding='utf8',newline='\n') as f:
        f.write('\nCPU目录检查曾误用文件校验接口而停止，修正为约定的元数据身份检查后完成。原停止和源码保留；修正前后验收合同逐字节一致，回放文件仅合同绑定路径不同，全部实际数值和判断一致，未放宽任何科学条件。交付检查最初也误要求含新绑定路径的回放文件字节一致，现已明确只允许该路径差异。见[原停止记录](../e528_two_case_finite_contract_20261020/CPU_stop_v1.json)、[独立读回](independent_two_case_contract_readback_v1.json)。\n')
    notice=('> **2026-10-20 E528两开发案例共同验收合同完成**：保留346原生/84区域/2880下限/23940侧/14 OR及Scott两项更严格限制；'
        '保存E521回放为Scott通过/Wayne失败，共同不通过，缺任一案例禁止准入。冻结23方向均为Scott/E346，若在E521继续则两案例都缺共同锚点响应，禁止搬旧导数或补零求解。'
        'CPU接口停止保留，修正前后合同字节一致、回放仅绑定路径不同；下一仅CPU准备固定已有方向0的两案例同锚点JVP方案，无GPU/求解/训练。见[合同与响应缺口]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();p.c.require('E528两开发案例共同验收合同完成' not in raw.decode('utf8'),'Fresh E528 publication')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+e.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes()
    p.c.require(b'| E-528 |' not in raw and raw.count(b'| E-527 |')==1,'One E528 row')
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-528 | 两开发案例有限值共同验收合同 | 各例原门/OR/Scott局部限制保持，现有E521保存值回放，23协议锚点审计 | '
        'Scott173/Wayne75，共同不通过；346原生/23940侧完整；E521共同锚点响应0/23+0/23；0GPU | '
        '[合同与缺口](../'+e.NS+'/result_summary_zh.md) | 旧Scott/E346响应不能搬至E521或Wayne；非联合可行性证明 | '
        'CPU停止原件保留，合同字节/实际判断一致；下一CPU固定方向0两例同锚点JVP准备，无求解/训练 |')
    path.write_bytes(raw.replace(b'| E-527 |',(row+nl).encode('utf8')+b'| E-527 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery command passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    python=str(ROOT/'.venv/Scripts/python.exe')
    update=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([python,'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    paths=[x.relative_to(ROOT).as_posix() for namespace in (e.NS,STOP_NS) for x in sorted((ROOT/namespace).rglob('*')) if x.is_file()]
    paths += [SOURCE,e.SOURCE,e.EVALUATOR,'assets/prepare_e528_two_case_contract_v1.py','assets/repair_e528_metadata_only_catalog_v1.py']+DOCS
    p.c.require(not any(x.endswith('/post_delivery_check_v1.json') for x in paths),'Fresh E528 delivery')
    for row in completion['input_bindings']:p.binding_check(row,a.budget)
    e.save('post_delivery_check_v1.json',dict(status='PASS_E528_TWO_CASE_CONTRACT_AND_RESPONSE_GAP_DELIVERED',
        bindings=[e.bind(x) for x in paths],independent_binding=independent,
        original_outputs_coefficients_model_manuscript_preserved=True,stopped_CPU_attempt_preserved=True,
        joint_passed=False,new_GPU_calls=0,new_outputs=0,new_JVP_calls=0,new_VJP_calls=0,new_solver_calls=0,
        new_parameter_points=0,new_coefficients=0,optimizer_updates=0,remaining_cases_started=False,
        checkpoint_promoted=False,training_admitted=False,default_changed=False,
        next_work='CPU preparation: one existing direction0, both cases, same frozen E521 anchor',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E528_DELIVERY',joint_passed=False,original_guards=totals,
        old_derivatives_transferred=False,new_GPU_calls=0,broken_links=0)))


if __name__=='__main__':main()
