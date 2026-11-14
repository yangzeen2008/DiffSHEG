"""Independent IEEE-bit rational readback and additive-error guard verification."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,hashlib,json,struct,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e513_serialized_affine_witness_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def ieee_rational(raw):
    bits=int.from_bytes(raw,'little');sign=-1 if bits>>63 else 1
    exponent=(bits>>52)&2047;mantissa=bits&((1<<52)-1)
    p.c.require(exponent!=2047,'Finite serialized IEEE coefficient')
    if exponent:mantissa+=1<<52;power=exponent-1023-52
    else:power=-1074
    return F(sign*mantissa)*(F(2)**power)


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.p.verify(b)
    b=result['serialized_coefficient_contract_binding'];p.p.verify(b);contract=p.read(b['path'])
    scope=p.read(plan['scope_binding']['path']);w=p.read(scope['existing_coefficient_binding']['path'])
    search=p.read(plan['search_plan_binding']['path']);model=p.read(search['model_binding']['path'])
    registry=p.read(scope['current_thirteen_column_registry_binding']['path']);data=p.read(search['current_details_bindings'][-1]['path'])
    blob=bytes.fromhex(contract['coefficient_bytes_hex'])
    p.c.require(len(blob)==104 and hashlib.sha256(blob).hexdigest()==contract['coefficient_bytes_sha256']
                and struct.pack('<13d',*contract['serialized_coefficients'])==blob,'Serialized scalar bytes and JSON independently read back')
    rounded=[ieee_rational(blob[j*8:(j+1)*8]) for j in range(13)]
    exact=[F(x) for x in w['exact_affine_coefficients']];errors=[r-e for r,e in zip(rounded,exact)]
    p.c.require(rounded==[F(x) for x in contract['exact_serialized_coefficients']]
                and errors==[F(x) for x in contract['exact_coefficient_errors']],
                'IEEE sign/exponent/mantissa independently match rational scalar serialization')
    digest=hashlib.sha256();predicted=[];failed=[];maximum=F(0);minimum=None
    for i,definition in enumerate(model['primitive_rows']):
        d=[F(x) for x in registry['primitive_plus_response_rows'][i]];v=F(data['primitive_rows'][i]['value'])
        original_prediction=v+sum(x*y for x,y in zip(d,exact))
        change=sum(x*y for x,y in zip(d,errors));bound=sum(abs(x*y) for x,y in zip(d,errors))
        p.c.require(abs(change)<=bound,'Exact additive scalar perturbation within rigorous L1 bound')
        predicted.append(original_prediction+change)
        for offset,sign,name in ((0,1,'upper_exact'),(1,-1,'lower_exact')):
            side=2*i+offset;limit=F(Decimal(definition[name]));base=sign*(limit-v)
            slack=sign*(limit-original_prediction)-sign*change
            scale=F(max(1.0,abs(float(base)),max(abs(float(x)) for x in d)))
            maximum=max(maximum,bound/scale);scaled=slack/scale
            if minimum is None or scaled<minimum:minimum=scaled
            if slack<0:failed.append(side)
            digest.update(('{}|{}|{}\n'.format(side,slack,bound)).encode('ascii'))
    retained=F(w['exact_uniform_scaled_margin'])-maximum
    p.c.require(digest.hexdigest()==contract['exact_side_check_sha256'] and not failed
                and maximum==F(contract['exact_maximum_scaled_rounding_loss_bound'])
                and retained==F(contract['exact_guaranteed_retained_scaled_margin'])>0
                and minimum==F(contract['exact_actual_minimum_scaled_slack'])>=retained,
                'All11970 independently perturbed sides and positive rounding guarantee')
    or_hash=hashlib.sha256();groups=[];count=0
    for group in model['existential_obligations']:
        limit=F(Decimal(group['bound_exact']));le=group['operator']=='some_cell_le';good=0
        for i in group['candidate_primitive_indices']:
            slack=limit-predicted[i] if le else predicted[i]-limit;good+=slack>=0;count+=1
            or_hash.update(('{}|{}|{}\n'.format(group['metric'],i,slack)).encode('ascii'))
        groups.append(dict(metric=group['metric'],candidate_count=len(group['candidate_primitive_indices']),satisfied_count=good,passed=good>0))
    p.c.require(groups==contract['OR_groups'] and len(groups)==7 and all(g['passed'] for g in groups)
                and count==13680 and or_hash.hexdigest()==contract['OR_check_sha256'],
                'All seven original OR groups and every alternative checked independently')
    source=(ROOT/p.HELPER).read_bytes();tree=ast.parse(source)
    p.c.require(all(isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) or
                    isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)
                    for n in tree.body),'Construction module has imports and definitions only')
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stream_corrected_E470_state')
    ids=next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ids' for t in n.targets))
    p.c.require(ast.literal_eval(ids.value)==contract['current_existing_direction_indices'],'Future construction uses fixed current13 order')
    text=source.decode('utf8')
    p.c.require('base_receipt==expected_E470_receipt' in text and 'base.pop(name)' in text
                and 'corrected=np.add(origin,increment)' in text
                and "d['coefficient']" not in text and 'torch.save' not in text and 'np.save' not in text,
                'Prepared construction checks exact original E470 receipt, adds to E470 bytes and cannot export checkpoints')
    compile(source,p.HELPER,'exec')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original scalar CPU resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    original=p.read(scope['original_execution_plan_binding']['path'])
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    p.save('independent_serialization_construction_readback_v1.json',dict(
        status='PASS_INDEPENDENT_IEEE_BITS_EXACT_PERTURBATION_ALL_ORIGINAL_GUARDS_AND_CONSTRUCTION_SOURCE_REVIEW',
        serialized_coefficient_contract_binding=b,coefficient_bytes_sha256=hashlib.sha256(blob).hexdigest(),
        independently_decoded_IEEE_coefficients=True,original_conjunctive_sides=11970,OR_alternatives=13680,OR_groups=groups,
        exact_maximum_scaled_rounding_loss_bound=str(maximum),exact_guaranteed_retained_scaled_margin=str(retained),
        actual_minimum_scaled_slack_exact=str(minimum),full_serialized_affine_contract_passed=True,
        helper_source_binding=plan['construction_helper_binding'],helper_fixed_existing_direction_indices=ast.literal_eval(ids.value),
        helper_source_review_only=True,helper_runtime_exercised=False,complete_GPU_executor_prepared=False,
        parameter_product_sum_and_network_errors_certified=False,actual_parameter_point_constructed=False,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,original_CPU_exit_fact=fact,
        same_point_quality='163/173_UNCHANGED_REJECTED',new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,
        new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E513',rounding_bound=float(maximum),retained_margin=float(retained),exit_fact=fact)))


if __name__=='__main__':main()
