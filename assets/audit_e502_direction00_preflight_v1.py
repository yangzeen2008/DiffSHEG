"""Independent source-index and immutable-material audit before direction00 JVP."""
from pathlib import Path
import ast, json, sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e502_existing_direction00_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free()
    design=p.read(p.NS+'/one_same_point_direction00_JVP_design_v1.json')
    generation=p.read(p.NS+'/source_generation_v1.json')
    scope=p.read('logs/e501_ten_current_column_feasibility_20261020/next_CPU_existing_direction_preparation_scope_v1.json')
    result=p.read(p.NS+'/CPU_preparation_result_v1.json')
    outcome=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    for key in ('accepted_scope_binding','design_binding','adapter_binding','reviewer_binding','executor_binding','preparer_binding','finalizer_binding'):
        p.verify(generation[key])
    for b in generation['original_source_bindings']+scope['input_bindings']:
        p.verify(b)
    for key in ('certificate_binding','selection_binding','current_ten_column_registry_binding'):
        p.verify(scope[key])
    catalog=p.read(design['catalog_binding']['path'])
    selected=catalog['directions'][0]
    p.c.require(design['existing_direction_index']==selected['index']==0
                and selected==design['existing_direction']==scope['selected_existing_direction']
                and selected['metric']=='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/right_fingers'
                and selected['direction_sign']==design['raw_normalization_sign']==1
                and design['existing_sign']==scope['existing_orientation']==1
                and design['normalized_direction_named_digest']==scope['original_normalized_direction_named_digest'],
                'Actual existing00 material, sign, normalization and original named digest')
    catalog_indices=[];replay_columns=[]
    for file in (generation['adapter_binding']['path'],generation['preparer_binding']['path']):
        tree=ast.parse((ROOT/file).read_bytes())
        for node in ast.walk(tree):
            if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Subscript):
                inner=node.value
                if isinstance(inner.slice,ast.Constant) and inner.slice.value=='directions' and isinstance(node.slice,ast.Constant):
                    catalog_indices.append(node.slice.value)
    tree=ast.parse((ROOT/generation['reviewer_binding']['path']).read_bytes())
    for node in ast.walk(tree):
        if isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Tuple):
            parts=node.slice.elts
            if len(parts)==2 and isinstance(parts[0],ast.Name) and parts[0].id=='i' and isinstance(parts[1],ast.Constant):
                replay_columns.append(parts[1].value)
    p.c.require(catalog_indices==[0,0,0] and replay_columns==[0,0,0],
                'Every three actual catalog accesses and three old response indexes are00')
    replay=p.read(p.NS+'/CPU_real_analytic_replay_v1.json')
    p.c.require(replay['native_rows']==173 and replay['primitive_rows']==5985
                and not replay['CUDA_initialized'] and not replay['actual_current_JVP_executed']
                and replay['historical_capture_binding']==selected['JVP_capture_binding'], 'Actual historical replay only')
    plan=p.read(result['prepared_plan_binding']['path'])
    shared=p.read('logs/e500_same_point_direction22_20261020/execution_plan_v1.json')['response_numeric_binding']
    p.verify(shared)
    p.c.require(design['response_numeric_binding']==plan['response_numeric_binding']==shared
                and shared['sha256']=='84e0f65ce462af85db2ba43fd6d7d969fc30707d78ede42ad95f9e2ce215edb3',
                'Original00 legacy protocol uses unchanged E383 shared numeric review plan')
    p.c.require(plan['owner_seconds']==2100 and plan['field_cap']==800
                and plan['maximum_new_parameter_points']==0 and plan['maximum_parameter_JVPs']==1
                and plan['automatic_retries']==0 and not plan['training_authorized'], 'Original bounded single-case protocol')
    p.c.require(not outcome['errors'] and p.closed(outcome['owned_cleanup']), 'CPU original resources closed')
    proc=outcome['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    p.save('independent_direction00_preflight_readback_v1.json',dict(
        status='PASS_EXISTING00_ALL_SOURCE_INDICES_SIGNS_REAL_REPLAY_AND_ORIGINAL_RESOURCE_GATES',
        existing_direction_index=0,raw_normalization_sign=1,existing_orientation=1,
        catalog_access_indices=catalog_indices,old_response_indices=replay_columns,
        current_response_available=False,new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,
        original_CPU_process_exit_fact=fact,original_time_authorization_retained=True,
        legacy_protocol_numeric_plan_role_absent=True,unchanged_shared_numeric_binding=shared,
        minimum_GPU_free_MiB=10240,minimum_host_available_GiB=16,
    ))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E502_DIRECTION00_PREFLIGHT',exit_fact=fact)))


if __name__=='__main__':main()
