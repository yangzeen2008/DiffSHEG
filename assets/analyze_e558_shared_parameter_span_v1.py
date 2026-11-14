"""JSON-only audit of existing shared-gradient information; no map/array reads."""
from pathlib import Path
import json, os, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.three_direction_span_e558_v1 import prove
NS='logs/e558_shared_parameter_three_direction_span_20261020'
PREV='logs/e557_two_case_native4_parameter_vjp_20261020'
SOURCE='assets/analyze_e558_shared_parameter_span_v1.py'
MATH='assets/three_direction_span_e558_v1.py'


def save(name,value):
    e.budget()
    with (ROOT/NS/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No child, solver or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.npy','.tar','.pt','.pth'),'Existing JSON/scalar arithmetic only')
    sys.addaudithook(audit)
    scope_path=PREV+'/next_CPU_shared_parameter_information_or_stop_scope_v1.json';scope=e.read(scope_path)
    inputs=[e.binding(scope_path),e.binding(SOURCE),e.binding(MATH)]+[b for b in scope['input_bindings'] if Path(b['path']).suffix=='.json']
    old_gram_plan_path='logs/e548_current_parameter_span_information_20261020/CPU_plan_v1.json'
    gram_path='logs/e548_current_parameter_span_information_20261020/actual_two_map_stable_Gram_v1.json'
    old_plan_path='logs/e547_current_native3_parameter_vjp_20261020/execution_plan_v1.json'
    old_gradient_path='logs/e547_current_native3_parameter_vjp_20261020/Wayne_CPU/stable_three_map_review_v1.json'
    third_path='logs/e551_current_gradient_two_case_response_20261020/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json'
    recipe_path='assets/current_gradient_reference_e550_v1.py'
    inputs += [e.binding(x) for x in (old_gram_plan_path,gram_path,old_plan_path,old_gradient_path,third_path,recipe_path)]
    plan=e.read(PREV+'/execution_plan_v1.json');seed=e.read(plan['native4_seed_binding']['path']);inputs.append(plan['native4_seed_binding'])
    for b in inputs:e.check(b)
    out=e.read(PREV+'/actual_outcome_v1.json');summary=e.read(PREV+'/shared_current_parameter_information_summary_v1.json')
    e.require(out['status']=='PASS_TWO_CASE_NATIVE4_PARAMETER_VJP' and not out['errors'] and out['completed_phases']==['Scott_GPU','Wayne_GPU','SHARED_CPU'],'Actually admitted two-case shared derivative')
    old_gram_plan=e.read(old_gram_plan_path);old_plan=e.read(old_plan_path);gram=e.read(gram_path);old_gradient=e.read(old_gradient_path);third=e.read(third_path)
    current_review=e.read(PREV+'/SHARED_CPU/CPU_review_v1.json');e.check(current_review['details_binding']);shared=e.read(current_review['details_binding']['path'])
    for i in range(2):
        current=plan['review_directions'][i]
        for previous in (old_gram_plan['directions'][i],old_plan['review_directions'][i]):
            e.require(all(current[k]==previous[k] for k in ('raw_gradient','raw_normalizer','direction_sign','direction_raw_named_digest','direction_normalized_named_digest')),'Same actual first two rounded vectors across complete prior reviews')
    d2=plan['review_directions'][2]
    e.require(d2['raw_gradient']['binding']==third['source_gradient_binding'] and d2['direction_raw_named_digest']==third['source_gradient_named_digest']
        and d2['raw_normalizer']==third['normalizer'] and d2['direction_normalized_named_digest']==third['rounded_direction_named_digest']
        and d2['direction_sign']==third['direction_sign']==-1,'Actual third direction is the fully verified rounded negative prior gradient')
    old_gpu=e.read('logs/e547_current_native3_parameter_vjp_20261020/Wayne_GPU/GPU_worker_result_v1.json')
    inputs.append(e.binding('logs/e547_current_native3_parameter_vjp_20261020/Wayne_GPU/GPU_worker_result_v1.json'))
    e.require(old_gpu['map_row']['binding']==d2['raw_gradient']['binding'] and old_gpu['temporary_point_hash']==summary['fixed_point_state_hash']==seed['fixed_point_state_hash'], 'Same old source gradient and current fixed point')
    e.require('def rounded_direction(value,normalizer):return -value/normalizer' in (ROOT/recipe_path).read_text('utf8'),'Original unary-negation then binary64 division recipe')
    maps=[r['map_row'] for r in summary['case_maps']]+[d['raw_gradient'] for d in plan['review_directions']]
    identities=[]
    for row in maps:
        actual=c.identity(c.plain(ROOT/row['binding']['path']));e.require(actual==row['identity'],'Complete previously hashed original map identity remains unchanged')
        identities.append(dict(binding=row['binding'],identity=actual,content_not_reopened=True))
    e.require(shared['products']==summary['products'] and shared['arithmetic_allowances']==summary['arithmetic_allowances'],'Summary matches full stable scalar results')
    (ROOT/NS).mkdir(exist_ok=False)
    result=prove(gram,old_gradient,third,shared,seed)
    review=save('shared_covector_outside_three_direction_span_v1.json',dict(result,
        input_Gram_binding=e.binding(gram_path),input_prior_gradient_binding=e.binding(old_gradient_path),input_third_reference_binding=e.binding(third_path),
        input_shared_review_binding=current_review['details_binding'],current_map_identity_checks=identities,
        no_additional_full_Gram_or_parameter_map_scan_needed=True,new_map_content_bytes_read=0,new_array_content_bytes_read=0,
        original_four_row_obstruction_binding=e.binding('logs/e553_three_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json')))
    next_scope=save('next_CPU_shared_information_response_design_scope_v1.json',dict(status='CPU_ONLY_MINIMUM_SHARED_GRADIENT_RESPONSE_DESIGN',
        input_bindings=[review,e.binding(PREV+'/shared_current_parameter_information_summary_v1.json'),e.binding(PREV+'/execution_plan_v1.json'),
            e.binding('logs/e553_three_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'),plan['native4_seed_binding']],
        scope='Design the smallest bounded same-E521 two-case directional-response check of the actually admitted shared native4 gradient information. Specify stable coordinate-add rounding and full-map reference first, prospective negative-normalized shared covector recipe only, each case own fixed seed/reference and all3 old columns, all4 individual native slopes and cross-case composite adjoint. Preserve all original native/physical/floor/local/OR protections. This CPU design constructs no combined/normalized map or parameter direction, chooses no step, fits no coefficient, calls no solver/GPU/AD, generates no parameter point and starts no training/extra case/batch. Nonzero shared gradient and saved-model outside-span result do not imply all4 individual native conditions improve.',
        new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E558_JSON_ONLY_SHARED_THREE_DIRECTION_INFORMATION',input_bindings=inputs,
        independent_review_binding=review,next_scope_binding=next_scope,CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,
        new_map_content_bytes_read=0,new_array_content_bytes_read=0,new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,
        new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_E558_SHARED_SPAN_BOUND',three_direction_Gram_eigenvalue_lower=result['three_Gram_minimum_eigenvalue_lower'],
        saved_inside_span_fraction_upper=result['inside_span_squared_norm_fraction_upper'],new_GPU_calls=0,new_map_bytes_read=0)))


if __name__=='__main__':main()
