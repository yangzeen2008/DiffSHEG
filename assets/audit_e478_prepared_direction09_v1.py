"""Independent framework-free readback of the prepared, unconsumed direction09 case."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e479_same_point_direction09_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free()
    prep=ROOT/p.PREP
    def read(name):return json.loads((prep/name).read_bytes())
    def verify(b):p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen preparation binding '+b['path'])
    generation=read('source_generation_v1.json')
    for key,b in generation.items():
        if key.endswith('_binding'):verify(b)
    for b in generation['original_source_bindings']:verify(b)
    design=read('one_same_point_direction09_JVP_design_v1.json')
    scope=p.read(generation['accepted_scope_binding']['path'])
    selected=scope['selected_existing_direction']
    p.require(design['existing_direction_index']==9 and design['existing_sign']==1
              and design['raw_normalization_sign']==1 and selected==design['existing_direction']
              and selected['direction_sign']==1 and selected['actual_direction_recipe']=='Float64(raw/normalizer)',
              'Existing column09 raw sign and positive orientation')
    for key in ('certificate_binding','selection_binding','current_two_column_registry_binding'):
        verify(scope[key])
    registry=p.read(scope['current_two_column_registry_binding']['path'])
    certificate=p.read(scope['certificate_binding']['path'])
    p.require(certificate['existing_direction_indices']==[6,21]
              and certificate['exact_column_residuals']==['0','0'], 'No fabricated current09 response')
    # Read the actual indexed expressions, not just file names or receipt labels.
    modules=('assets/current_point_response_e478_v1.py','assets/prepare_e478_existing_direction09_v1.py')
    observed={}
    for path in modules:
        tree=ast.parse((ROOT/path).read_text('utf8'));indices=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Tuple):
                dims=node.slice.elts
                if len(dims)==2 and isinstance(dims[0],ast.Name) and dims[0].id=='i' and isinstance(dims[1],ast.Constant):
                    indices.append(dims[1].value)
        p.require(indices==[9,9,9], 'All three actual old-response index expressions select09')
        observed[path]=indices
    plan=read('prepared_same_point_JVP_execution_plan_v1.json')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    p.require(plan['owner_seconds']==2100 and plan['GPU_worker_seconds']==1800
              and plan['GPU_watchdog_seconds']==1860 and plan['CPU_review_seconds']==120
              and plan['field_cap']==800 and plan['maximum_parameter_JVPs']==1
              and plan['maximum_new_parameter_points']==0, 'Original single-case budgets')
    replay=read('CPU_real_analytic_replay_v1.json');outcome=read('CPU_owned_outcome_v1.json')
    p.require(not outcome['errors'] and outcome['resources_closed'] and closed(outcome['owned_cleanup'])
              and replay['native_rows']==173 and replay['primitive_rows']==5985
              and not replay['CUDA_initialized'] and not replay['actual_current_JVP_executed']
              and replay['historical_capture_binding']==selected['JVP_capture_binding'], 'Real historical CPU replay, never current measurement')
    original=outcome['owned_cleanup']['popen_close']['original_process']
    exit_fact=not_live(dict(pid=original['pid'],native_birth_100ns=original['native_create_time_100ns']))
    p.require(not p.OUT.exists(), 'Actual case namespace absent; no GPU attempt consumed')
    inventories=sorted(prep.glob('runtime_resource_inventory_*.json'))
    p.require(len(inventories)==1,'One resource inspection this preparation')
    inventory=json.loads(inventories[0].read_bytes())
    p.require(not inventory['ready'] and not inventory['actual_case_consumed']
              and not inventory['GPU_initialized'] and inventory['model_calls']==0,'Resource block before case/worker consumption')
    result=dict(status='PASS_E478_PREPARED09_REAL_CPU_REPLAY_GPU_RESOURCE_BLOCK_UNCONSUMED',
        actual_index_expressions=observed,existing_direction_index=9,raw_normalization_sign=1,existing_orientation=1,
        actual_current_existing_columns=[6,21],current_column09_available=False,
        CPU_original_process_exit_fact=exit_fact,CPU_native_resources_closed=True,
        CPU_replay_seconds=replay['seconds'],CPU_replay_peak_RSS_bytes=replay['peak_RSS_bytes'],
        resource_inventory_binding=p.c.snapshot(str(inventories[0]))['binding'],
        required_GPU_free_MiB=10240,required_host_available_bytes=16<<30,
        actual_case_consumed=False,new_GPU_calls=0,new_model_calls=0,new_parameter_AD_calls=0,
        new_unique_parameter_points=0,new_solver_calls=0,optimizer_updates=0,
        same_point_quality='163/173_UNCHANGED_REJECTED',time_reauthorization_required=False,
        next_action='Run the existing E479 single-case entry when original resource gates pass; no CPU replay rewrite or new minute permission needed.')
    with (prep/'independent_direction09_preflight_readback_v1.json').open('x',encoding='utf8') as f:
        json.dump(result,f,sort_keys=True,separators=(',',':'),allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__':main()
