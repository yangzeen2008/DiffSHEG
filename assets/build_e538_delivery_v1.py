"""Prepare outcome delivery for the fixed direction1 attempt; no runtime edits."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGET='assets/finalize_e538_strict_common_anchor_direction01_v1.py'


def build():
    source=(ROOT/'assets/finalize_e534_strict_common_anchor_direction00_v1.py').read_text('utf8')
    source=source.replace('assets import strict_common_anchor_runtime_e533_v1','assets import strict_common_anchor_runtime_e537_v1')
    source=source.replace('finalize_e534_strict_common_anchor_direction00_v1.py','finalize_e538_strict_common_anchor_direction01_v1.py')
    source=source.replace('E534','E538').replace('E-534','E-538').replace('E-533','E-537')
    source=source.replace('direction00','direction01').replace('DIRECTION00','DIRECTION01').replace('direction0 columns','direction1 columns').replace('direction0 responses','direction1 responses').replace('方向0','方向1')
    source=source.replace('UNKNOWN_ONE_COLUMN_ONLY','UNKNOWN_DIRECTION01_NOT_YET_COMBINED_WITH_SAVED00')
    before="    inputs=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]"
    registry="""    prior_registry=None
    if complete:
        previous='logs/e534_strict_common_anchor_direction00_20261020'
        old=p.read(previous+'/post_delivery_check_v1.json')
        for b in old['bindings']:
            if b['path'].startswith(previous+'/'):p.binding_check(b)
        old_plan=p.read(previous+'/execution_plan_v1.json');columns=[];floor=[]
        for phase,index in (('Scott_CPU',0),('Wayne_CPU',1)):
            old_receipt=p.read(previous+'/'+phase+'/CPU_review_v1.json');p.binding_check(old_receipt['details_binding'])
            current=p.read(response_bindings[index]['path']);prior=p.read(old_receipt['details_binding']['path'])
            p.c.require(current['case_id']==prior['case_id'] and current['actual_case_decision']==prior['actual_case_decision'],'Same actual values and case across saved directions0 and1')
            for label in ('Scott_GPU','Wayne_GPU'):
                new_gpu=p.read(p.NS+'/'+label+'/GPU_worker_result_v1.json');old_gpu=p.read(previous+'/'+label+'/GPU_worker_result_v1.json')
                p.c.require(new_gpu['temporary_point_hash']==old_gpu['temporary_point_hash']==plan['expected_point_state_hashes']['fixed_E521']
                    and new_gpu['construction_binding']['sha256']==old_gpu['construction_binding']['sha256'],'Both saved directions on exact same E521 definition')
            columns.append(dict(case_id=current['case_id'],direction00_response_binding=old_receipt['details_binding'],direction01_response_binding=response_bindings[index]))
            case=p.read(plan['joint_contract_binding']['path'])['cases'][index]
            for link in case['floor1440']:
                i=link['primitive_index'];value=current['primitive_rows'][i]['value']
                if value<link['original_floor']['required_raw_floor']:
                    floor.append(dict(case_id=current['case_id'],original_floor=link['original_floor'],actual_value=value,
                        direction00_plus=prior['primitive_rows'][i]['plus_derivative'],direction01_plus=current['primitive_rows'][i]['plus_derivative'],
                        raw_signs_only_not_finite_step_prediction=True))
        prior_registry=p.save('saved_direction00_01_response_registry_v1.json',dict(status='COMPLETE_SAVED_TWO_CASE_TWO_DIRECTION_BINDING_REGISTRY',
            fixed_point_state_hash=plan['expected_point_state_hashes']['fixed_E521'],columns=columns,
            direction_indices=[0,1],normalized_direction_named_digests=[old_plan['normalized_direction0_digest'],plan['normalized_direction1_digest']],
            exact_current_quality_decisions_unchanged=True,original_direction00_artifacts_unchanged=True,
            failed_original_floor_responses=floor,response_nonredundancy_not_yet_assessed=True,
            joint_feasibility='UNKNOWN_TWO_COLUMNS_NOT_YET_ANALYZED',new_GPU_calls_in_registry=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
"""
    assert source.count(before)==1;source=source.replace(before,registry+before,1)
    before="    if complete:inputs += [out['independent_binding'],bind(p.NS+'/two_case_raw_direction01_response_description_v1.json')]+response_bindings"
    assert source.count(before)==1;source=source.replace(before,before+"\n    if prior_registry:inputs += [prior_registry]",1)
    source=source.replace('CPU-only examine both saved common-E521 direction1 columns, exact current slacks, all original native/physical/OR obligations, and cross-case benefit/protection tradeoffs. Separate raw sign patterns from numerical resolution and finite-step claims; establish what one column can or cannot show before preparing any further measurement. No solver, coefficient refit, finite point, new direction, GPU/AD, training or automatic batch.',
        'CPU-only jointly examine saved direction0 and direction1 responses for both cases at identical E521. Preserve all native, physical, floor, stricter local and OR obligations. Assess response nonredundancy with explicit units/numerical scale and raw benefit/protection/floor tradeoffs before deciding information sufficiency. No solver, coefficient fitting, finite step or point, new direction, GPU/AD, training or automatic batch.')
    before="    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\\n') as f:f.write('\\n'.join(report))"
    after="""    if complete:
        report += ['方向0的E534原记录已逐文件核验保持；方向0与1、Scott与Wayne均使用完全相同的E521参数身份。现有两方向×两案例的响应绑定已汇总，尚未评估第二列新增信息或联合可行性。下一仅CPU联合分析这四格，方向0不重跑。', '', '[两方向双案例响应目录](saved_direction00_01_response_registry_v1.json)', '']
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\\n') as f:f.write('\\n'.join(report))"""
    assert source.count(before)==1;source=source.replace(before,after,1)
    source=source.replace("next_work='CPU saved direction1 responses or exact stop analysis'","next_work='CPU saved direction0 and1 two-case response information analysis or exact stop'")
    compile(source,TARGET,'exec');return source


if __name__=='__main__':
    value=build();path=ROOT/TARGET
    assert not path.exists() or path.stat().st_size==0, 'Only fresh or empty unexecuted draft'
    with path.open('w' if path.exists() else 'x',encoding='utf8',newline='\n') as f:f.write(value)
    print('Prepared direction1 outcome delivery without changing live runtime')
