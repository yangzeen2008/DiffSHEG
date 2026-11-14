"""Generate immutable direction22 preparation from actual direction06 sources.

Only existing column selection, its original raw sign and case bindings change;
the E475 source and outputs are never modified. No ML imports or execution.
"""
from pathlib import Path
import ast,copy,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e499_existing_direction22_preparation_20261020'
SCOPE='logs/e498_nine_current_column_feasibility_20261020/next_CPU_existing_direction_preparation_scope_v1.json'


def binding(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):return json.loads((ROOT/path).read_bytes())


def write(path,text):
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    return binding(path)


def save(name,obj):
    return write(NS+'/'+name,json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')


def replace_once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new,1)


def execution_source():
    text=(ROOT/'assets/execute_e475_same_point_direction06_v1.py').read_text('utf8')
    return (text.replace('execute_e475_same_point_direction06_v1.py','execute_e500_same_point_direction22_v1.py')
            .replace('logs/e475_same_point_direction06_20261020','logs/e500_same_point_direction22_20261020')
            .replace('logs/e474_current_jvp_pipeline_20261020',NS)
            .replace('E475_NONCE','E500_NONCE').replace('E475_PHASE','E500_PHASE')
            .replace('same_point_direction06_jvp_e473_v1','same_point_direction22_jvp_e499_v1')
            .replace('current_point_response_e474_v1','current_point_response_e499_v1')
            .replace('direction06','direction22').replace('DIRECTION06','DIRECTION22'))


def main():
    assert not (ROOT/NS).exists(),'Fresh CPU generation namespace'
    scope=read(SCOPE)
    for b in scope['input_bindings']:assert binding(b['path'])==b
    original_design=read('logs/e472_original23_sensitivity_20261020/one_same_point_direction06_JVP_design_v1.json')
    
    for key in ('certificate_binding','selection_binding','current_nine_column_registry_binding'):
        assert binding(scope[key]['path'])==scope[key]
    assert original_design['fixed_primal_reference_binding']==read('logs/e476_complementary_direction21_20261020/one_same_point_direction21_JVP_design_v1.json')['fixed_primal_reference_binding']
    catalog=read(original_design['catalog_binding']['path']);selected=catalog['directions'][22]
    assert selected==scope['selected_existing_direction'] and selected['direction_sign']==-1
    assert selected['actual_direction_recipe']=='Float64(-raw/normalizer)'
    (ROOT/NS).mkdir()
    design=copy.deepcopy(original_design)
    design.update(status='CPU_DESIGN_ONE_EXISTING_DIRECTION22_JVP_AT_SAME_E470_POINT',
        objective='Measure existing direction22 at unchanged E470 after an exact ten-side full-system obstruction in current columns06,21,09,20,01,13,02,10,04, including five passed protections. Original raw normalization is negative while existing orientation is positive. Old projection prioritizes measurement only; no correction point.',
        existing_direction=selected,existing_direction_index=22,existing_sign=1,
        raw_normalization_sign=-1,
        normalized_direction_named_digest=scope['original_normalized_direction_named_digest'],
        current_nine_column_registry_binding=scope['current_nine_column_registry_binding'])
    design['execution_prerequisites'][0]='Build/review the direction22 binding and raw sign; preserve actual E475 same-point forward AD, environment and owned GPU/CPU lifecycle.'
    db=save('one_same_point_direction22_JVP_design_v1.json',design)
    text=(ROOT/'assets/same_point_direction06_jvp_e473_v1.py').read_text('utf8')
    tree=ast.parse(text);assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='DESIGN_BINDING' for t in n.targets))
    lines=text.splitlines(keepends=True)
    text=''.join(lines[:assignment.lineno-1])+'DESIGN_BINDING = '+repr(db)+'\n'+''.join(lines[assignment.end_lineno:])
    text=text.replace('direction06','direction22')
    text=replace_once(text,"value['existing_direction_index'] == 6","value['existing_direction_index'] == 22")
    text=replace_once(text,"catalog['directions'][6]","catalog['directions'][22]")
    text=replace_once(text,"selected['direction_sign'] == 1","selected['direction_sign'] == -1")
    text=replace_once(text,"normalized_chunk(np, value, selected['raw_normalizer'], 1, require)",
                      "normalized_chunk(np, value, selected['raw_normalizer'], selected['direction_sign'], require)")
    text=replace_once(text,'dict(existing_direction_index=6, sign=1,','dict(existing_direction_index=22, sign=1, raw_normalization_sign=-1,')
    text=replace_once(text,"direction_receipt['existing_direction_index'] == 6 and direction_receipt['sign'] == 1",
                      "direction_receipt['existing_direction_index'] == 22 and direction_receipt['sign'] == 1\n            and direction_receipt['raw_normalization_sign'] == -1")
    compile(text,'assets/same_point_direction22_jvp_e499_v1.py','exec')
    adapter=write('assets/same_point_direction22_jvp_e499_v1.py',text)
    reviewer=(ROOT/'assets/current_point_response_e474_v1.py').read_text('utf8')
    reviewer=reviewer.replace('direction06','direction22').replace('DIRECTION06','DIRECTION22')
    assert reviewer.count('[i, 6]')==3
    reviewer=reviewer.replace('[i, 6]','[i, 22]')
    compile(reviewer,'assets/current_point_response_e499_v1.py','exec')
    rb=write('assets/current_point_response_e499_v1.py',reviewer)
    executor=execution_source();compile(executor,'assets/execute_e500_same_point_direction22_v1.py','exec')
    eb=write('assets/execute_e500_same_point_direction22_v1.py',executor)
    derived=save('CPU_preparation_scope_v1.json',dict(status='CPU_PREPARE_EXISTING22_AFTER_EXACT_FULL_NINE_COLUMN_OBSTRUCTION',
        scope=scope['scope'],input_bindings=scope['input_bindings']+[scope[k] for k in ('certificate_binding','selection_binding','current_nine_column_registry_binding')]+[binding(SCOPE)],adapter_binding=adapter,design_binding=db))
    prep=(ROOT/'assets/prepare_e474_current_jvp_pipeline_v1.py').read_text('utf8')
    prep=prep.replace('prepare_e474_current_jvp_pipeline_v1.py','prepare_e499_existing_direction22_v1.py')
    prep=prep.replace('execute_e475_same_point_direction06_v1.py','execute_e500_same_point_direction22_v1.py')
    prep=prep.replace('current_point_response_e474_v1.py','current_point_response_e499_v1.py')
    prep=prep.replace('from assets.current_point_response_e474_v1 import',
                      'from assets.current_point_response_e499_v1 import')
    prep=prep.replace('logs/e474_current_jvp_pipeline_20261020',NS)
    prep=replace_once(prep,"SCOPE='logs/e473_same_point_jvp_adapter_20261020/next_CPU_owned_current_JVP_pipeline_scope_v1.json'","SCOPE='"+NS+"/CPU_preparation_scope_v1.json'")
    prep=replace_once(prep,"SHA='ef92bb197c3c7f0241ff3f3cc4f4137f45399c491a90c16dff655695cd3dd0f5'","SHA='"+derived['sha256']+"'")
    prep=prep.replace('E474_NONCE','E499_NONCE').replace('E474','E499')
    prep=prep.replace('catalog[\'directions\'][6]',"catalog['directions'][22]")
    prep=prep.replace('[i,6]','[i,22]').replace('direction06','direction22').replace('DIRECTION06','DIRECTION22')
    prep=prep.replace('same_point_direction22_jvp_e473_v1.py','same_point_direction22_jvp_e499_v1.py')
    prep=replace_once(prep,"c.require(not OUT.exists(),'Fresh E499 CPU-only preparation')",
                      "c.require(OUT.exists() and not (OUT/'CPU_preflight_plan_v1.json').exists(),'Fresh E499 CPU preparation not yet consumed')")
    prep=replace_once(prep,"prior=read('logs/e473_same_point_jvp_adapter_20261020/CPU_owned_outcome_v1.json')",
                      "prior=read('logs/e497_same_point_direction04_20261020/CPU_owned_phase_outcome_v1.json')")
    prep=replace_once(prep,'from assets.build_e474_current_jvp_executor_v1 import build',
                      'from assets.build_e499_existing_direction22_v1 import execution_source as build')
    prep=prep.replace('assets/build_e474_current_jvp_executor_v1.py','assets/build_e499_existing_direction22_v1.py')
    prep=replace_once(prep,'    OUT.mkdir()','    OUT.mkdir(exist_ok=True)')
    compile(prep,'assets/prepare_e499_existing_direction22_v1.py','exec')
    pb=write('assets/prepare_e499_existing_direction22_v1.py',prep)
    final=(ROOT/'assets/finalize_e475_same_point_direction06_v1.py').read_text('utf8')
    final=final.replace('execute_e475_same_point_direction06_v1','execute_e500_same_point_direction22_v1')
    final=final.replace('logs/e472_original23_sensitivity_20261020/one_same_point_direction06_JVP_design_v1.json',NS+'/one_same_point_direction22_JVP_design_v1.json')
    final=final.replace("direction['existing_direction_index']==6","direction['existing_direction_index']==22 and direction['raw_normalization_sign']==-1")
    final=final.replace('old_row[6]','old_row[22]').replace('direction06','direction22').replace('DIRECTION06','DIRECTION22').replace('E475','E500')
    compile(final,'assets/finalize_e500_same_point_direction22_v1.py','exec')
    fb=write('assets/finalize_e500_same_point_direction22_v1.py',final)
    save('source_generation_v1.json',dict(status='FROZEN_EXISTING22_ORIENTATION_AND_RAW_SIGN_SEPARATED_CPU_ONLY',
        accepted_scope_binding=binding(SCOPE),design_binding=db,adapter_binding=adapter,reviewer_binding=rb,
        executor_binding=eb,preparer_binding=pb,finalizer_binding=fb,
        original_source_bindings=[binding(p) for p in ('assets/same_point_direction06_jvp_e473_v1.py',
            'assets/current_point_response_e474_v1.py','assets/execute_e475_same_point_direction06_v1.py',
            'assets/prepare_e474_current_jvp_pipeline_v1.py','assets/finalize_e475_same_point_direction06_v1.py')],
        existing_direction_index=22,existing_orientation=1,raw_normalization_sign=-1,
        no_historical_source_modified=True,new_GPU_calls=0,new_model_calls=0,new_AD_calls=0))
    print('Prepared direction22 CPU replay and separate unexecuted E500 pipeline')


if __name__=='__main__':main()
