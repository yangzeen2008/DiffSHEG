"""Metadata-only information requirements for one additional common-anchor pair."""
from pathlib import Path
from fractions import Fraction as F
import json, os, sys, time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e536_common_anchor_information_design_20261020'
SOURCE='assets/design_e536_common_anchor_information_v1.py'
PREV=e.NS


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def identity(path):
    s=path.stat()
    return dict(ctime_ns=s.st_ctime_ns,device=s.st_dev,inode=s.st_ino,mtime_ns=s.st_mtime_ns,size=s.st_size)


def main():
    scope_path=PREV+'/next_CPU_common_anchor_information_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE)]+scope['input_bindings']
    for b in inputs:e.check(b)
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No computation children or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.tar','.pt','.pth'),'Metadata JSON only, no scientific arrays or parameter materials')
    sys.addaudithook(audit)
    plan=e.read(e.PREV+'/execution_plan_v1.json')
    for key in ('direction_catalog_binding','current_registry_binding','joint_contract_binding'):
        e.check(plan[key]);inputs.append(plan[key])
    catalog=e.read(plan['direction_catalog_binding']['path']);registry=e.read(plan['current_registry_binding']['path'])
    contract=e.read(plan['joint_contract_binding']['path']);analysis=e.read(scope['input_bindings'][0]['path'])
    target=contract['fixed_diagnostic_point_state_hash'];old=registry['point']['temporary_point_hash']
    e.require(target!=old and target==plan['expected_point_state_hashes']['fixed_E521'],'Exact current anchor distinct from historical registry')
    e.require(catalog['direction_count']==23 and len(catalog['directions'])==23 and catalog['parameter_coordinates']==156042224
        and catalog['named_parameter_tensors']==552,'Frozen existing23 parameter directions')
    e.require([r['index'] for r in catalog['directions']]==list(range(23)),'Original stable index order')
    e.require(len(plan['normalized_direction_named_digests'])==23,'Existing normalized byte identities')
    outcomes=e.read(e.PREV+'/actual_outcome_v1.json')
    e.check(outcomes['independent_binding']);independent=e.read(outcomes['independent_binding']['path'])
    e.require(outcomes['new_JVPs_completed']==2 and all(r['response_admitted'] for r in independent['cases']),'Both current direction0 responses admitted')
    (ROOT/NS).mkdir(exist_ok=False)
    directions=[]
    for direction in catalog['directions']:
        e.budget();e.check(direction['protocol_binding']);inputs.append(direction['protocol_binding'])
        protocol=e.read(direction['protocol_binding']['path']);row=direction['raw_gradient']
        e.require(identity(ROOT/row['binding']['path'])==row['identity'],'Existing raw map metadata unchanged')
        e.require(protocol['temporary_anchor_hash']!=target,'Historical derivative cannot be silently attached to E521')
        e.require(direction['direction_sign'] in (-1,1) and direction['raw_normalizer']>0,'Unchanged normalized direction recipe')
        cases=[]
        for index,case in enumerate(contract['cases']):
            binding=None
            if direction['index']==0:
                label='Scott' if index==0 else 'Wayne'
                binding=e.binding(e.PREV+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')
                e.require(binding in scope['input_bindings'],'Admitted exact case response belongs to bound previous scope')
            cases.append(dict(case_id=case['case_id'],target_parameter_state_hash=target,
                status='ADMITTED_COMMON_E521_RESPONSE' if binding else 'MISSING_IN_FROZEN_BOUND_EVIDENCE',response_binding=binding))
        directions.append(dict(index=direction['index'],historical_metric_label=direction['metric'],
            existing_raw_gradient=row,raw_map_content_rehashed_this_stage=False,metadata_identity_verified=True,
            direction_sign=direction['direction_sign'],raw_normalizer=direction['raw_normalizer'],actual_direction_recipe=direction['actual_direction_recipe'],
            direction_raw_named_digest=direction['direction_raw_named_digest'],normalized_direction_named_digest=plan['normalized_direction_named_digests'][direction['index']],
            historical_protocol_binding=direction['protocol_binding'],historical_JVP_anchor=protocol['temporary_anchor_hash'],
            historical_JVP_capture_binding=direction['JVP_capture_binding'],historical_JVP_not_current=True,
            old_E470_registry_has_Scott_response=direction['index'] in registry['point']['existing_direction_indices'],
            old_E470_response_not_current=True,cases=cases))
    cells=[c for d in directions for c in d['cases']]
    e.require(sum(c['response_binding'] is not None for c in cells)==2 and len(cells)==46,'Two available of46 bounded catalog/case response cells')
    inventory=save('existing_directions_and_missing_common_anchor_cells_v1.json',dict(status='COMPLETE_E536_BOUND_EVIDENCE_INVENTORY',
        target_parameter_state_hash=target,direction_count=23,case_count=2,response_cells=46,admitted_cells=2,missing_cells=44,
        directions=directions,coverage_limited_to_explicit_frozen_inputs=True,not_an_exhaustive_filesystem_search=True,
        missing_count_is_not_a_requirement_to_execute_all=True,old_E470_registry_binding=plan['current_registry_binding'],
        old_E470_anchor=old,old_E470_current_direction_indices=registry['point']['existing_direction_indices'],
        parameter_vectors_reusable_but_older_responses_not_reusable=True,no_large_map_content_read=True))
    floor=next(r for r in analysis['all_floor_links'] if r['failed'])
    e.require(floor['plus_slack_derivative']>0 and floor['minus_slack_derivative']<0,'Current direction0 eye-floor tradeoff retained')
    selected=next(d for d in directions if any(c['response_binding'] is None for c in d['cases']))
    e.require(selected['index']==1,'Smallest missing original index, no response/norm ranking')
    design=save('next_direction01_two_case_measurement_design_v1.json',dict(status='CPU_DESIGN_NOT_EXECUTABLE_GPU_PLAN',
        inventory_binding=inventory,selection_rule='Smallest original existing catalog index lacking a complete two-case E521 response; no old coefficient, norm, metric label or response-sign ranking.',
        selected_existing_direction=selected,selected_metric_label_does_not_predict_Wayne_benefit=True,
        parameter_vector_independence_not_proven_by_metadata=True,second_response_column_may_be_redundant=True,
        target_parameter_state_hash=target,case_order=[c['case_id'] for c in contract['cases']],
        proposed_phases=['Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU','independent_readback'],
        maximum_new_parameter_JVPs=2,maximum_new_parameter_points=0,maximum_new_direction_vectors=0,
        field_calls_per_case_per_network=800,reuse_current_direction00_without_rerun=True,
        full_protection=dict(native_metrics=346,canonical_regions=84,floor_links=2880,physical_sides=23940,
            Scott_stricter_local_caps=2,OR_groups=14,OR_alternatives=27360,OR_witness_selected=False,scientific_tolerance=0),
        required_before_GPU=['Generalize only the existing-direction materialization to frozen direction01 and bind its historical raw/normalized byte identities.',
            'Preserve exact E521 construction, per-case GT-free generation views, strict GPU denied-read audit before hashes and parent CPU full integrity checks.',
            'CPU replay an actual historical direction01 capture at its own anchor and reject it as either E521 case primal; preserve all13 primal/9 tangent arrays and dtype/history contracts.',
            'Compare RK4/history/numeric response code to E534; compile explicit entry, validate actual resource/STOP/deadline/cleanup requirements before launch.'],
        required_after_GPU=['Both13-array current primals byte-exact to own saved E521 references; fixed parameter hash, positive normalized direction1 bytes identical on both cases.',
            'All173 native signed responses and5985 physical responses per case through same independent output-geometry rules, plus native/physical/floor/OR/local margins.',
            'Review direction0 and1 response nonredundancy using same units and explicit numerical scale, including Wayne eye floor and all Scott protections; no presumed rank or helpful orientation.',
            'Reassess information sufficiency on CPU before any additional measurement or solve; no automatic remaining22-direction batch.'],
        current_failed_floor=floor,numerical_agreement_does_not_certify_parameter_derivative_error=True,
        independent_network_parameter_VJP_not_yet_obtained=True,finite_step_error_not_measured=True,
        automatic_GPU_execution=False,automatic_retries=0,new_GPU_calls=0,new_coefficients=0,optimizer_updates=0,
        training_authorized=False,remaining_seven_cases_authorized=False))
    save('next_CPU_direction01_adapter_preparation_scope_v1.json',dict(status='CPU_ONLY_DIRECTION01_ADAPTER_AND_PREFLIGHT_PREPARATION',
        input_bindings=[design,inventory]+inputs,scope='Prepare and CPU-verify a direction01 adapter and strict two-case fixed-E521 execution plan using the actual direction0 pipeline. Keep frozen direction1 vector/normalization, per-case contracts and all protections. Replay genuine historical capture and negative current-reference checks. No GPU launch, model forward/AD, new parameter/direction, coefficient fitting, training or other cases in this preparation.',
        automatic_GPU_execution=False,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    lines=['# E536：下一列同参数点信息需求', '',
        '**下一次最小信息扩展：既有方向1，固定E521参数，Scott和Wayne各一次完整JVP。** 当前只完成CPU设计，没有启动GPU或生成新方向。', '',
        '在本次明确绑定的23方向×2案例目录中，只有方向0的两格具有完整E521响应，其余44格缺失。这个数字是信息库存，并不要求把44格全部执行。', '',
        '旧23方向JVP来自E346；另外13列Scott响应来自E470。两者参数状态摘要均不同于E521，不能作为E521斜率。方向向量本身及归一化配方可复用；本轮只核验大文件元数据，未重读或宣称重验其内容哈希。', '',
        '方向1按最小缺失原目录编号选定，不使用旧系数、梯度范数、指标标签或符号排序。其历史标签为`'+selected['historical_metric_label']+'`，这不代表它一定改善Wayne或眼部下限，也不保证第二列与第一列独立。', '',
        '方向0反向虽改善Wayne更多失败指标，却使第29帧eyeLookDownRight下限继续恶化。下一列应实测其对这一下限及所有原指标的响应，同时保留Scott全部保护，不能只测眼部、只挑有利指标或只测Wayne。', '',
        '执行准备需沿用E534严格读取边界、同一E521构造、同一方向1字节身份、逐案例原始数组一致性、完整历史传播和全部数值规则；保留346原生/84区域/2880下限/23940物理侧/2项局部/14组OR全部27360备选。已完成方向0不重跑。', '',
        '本次只定义两个新JVP的潜在范围。下一步先在CPU完成适配与历史真实捕获复核；实际启动另有资源预检和固定执行计划。得到第二列后先检查新增信息与数值分辨率，再决定是否需要更多测量，不自动求解或跑剩余方向。', '',
        '单列或两列均不自动构成联合可行、不可行或有限步质量保证。当前独立核验是输出几何计算一致性，尚无独立网络参数VJP或有限步误差证书；Scott和Wayne均为开发案例。', '',
        '[46格信息库存](existing_directions_and_missing_common_anchor_cells_v1.json) · [方向1最小测量设计](next_direction01_two_case_measurement_design_v1.json) · [下一CPU准备范围](next_CPU_direction01_adapter_preparation_scope_v1.json)', '']
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E536_INFORMATION_DESIGN',input_bindings=inputs,
        inventory_binding=inventory,design_binding=design,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        framework_imported=False,large_parameter_material_read=False,new_GPU_calls=0,new_coefficients=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E536_INFORMATION_DESIGN',admitted_response_cells=2,missing_bound_cells=44,selected_index=1,new_GPU_calls=0)))


if __name__=='__main__':main()
