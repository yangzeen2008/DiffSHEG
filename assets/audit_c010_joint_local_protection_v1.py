"""Independent Decimal gate/coverage and formal-witness readback, JSON only."""
from decimal import Decimal,localcontext
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_joint_local_protection_design_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
D=lambda v:Decimal(str(v))


def main():
    started=time.monotonic();result=read(OUT/'CPU_result_v1.json');plan=read(OUT/'frozen_plan_v1.json')
    for b in plan['inputs']+result['output_bindings']+[result['plan_binding']]:
        require(file_binding(b['path'])==b,'Frozen joint-design sources and outputs')
    registry=read(OUT/'constraint_registry_v1.json');proof=read(OUT/'information_limit_v1.json')
    actual=read(ROOT/'logs/c010_common_finite_real_20261026T002847Z/actual_run/CPU_readback_v1.json')
    rows=registry['rows'];checks=0
    def check(ok,message):
        nonlocal checks
        checks+=1;require(ok,message)
    known=[];missing=[];violations=[]
    with localcontext() as ctx:
        ctx.prec=80
        for i,s in enumerate(actual['source_results']):
            rr=[r for r in rows if r['index']==i]
            check(len(rr)==19 and all(r['identity']==s['identity'] for r in rr),'Exact source19 support')
            check(sum(r['kind']=='range_objective' for r in rr)==1 and sum(r['kind']=='core_cost' for r in rr)==4 and sum(r['kind']=='native_amplitude_cost' for r in rr)==14,'Original metric and amplitude counts')
            for r in rr:
                if r['kind']=='native_amplitude_cost':
                    original=next(a for a in s['native_rows'] if [a['start'],a['stop']]==r['span'] and a['group']==r['side'])
                    b=D(original['absolute_GT_errors_radians']['baseline']);q=D(original['absolute_GT_errors_radians']['plus'])
                    ok=q<=b
                    check(r['finite_allowed_change']==0 and r['finite_comparator']=='less_equal','No native tolerance added')
                    check(r['target_amplitude_reused']==original['amplitude_radians']['target'],'Exact archived target scalar')
                    if r['gradient_status']=='KNOWN_COMPLETE':
                        check(i==0 and r['span']==[40,50] and r['gradient_reference']['name'].startswith('Wayne_'),'Only actual Wayne two native normals')
                else:
                    e=s['decision']['metric_effects'][r['metric']]
                    b=D(e['baseline']);q=D(e['plus']);tau=D(e['tau'])
                    ok=(q-b < -tau) if r['kind']=='range_objective' else (q-b<=tau)
                    check(D(r['finite_allowed_change'])==(-tau if r['kind']=='range_objective' else tau),'Original five numeric tolerance')
                check(abs((q-b)-D(r['observed_change']))<D('1e-12'),'Saved finite delta consistent with original scalar difference')
                check(ok==r['observed_pass'],'Independent original finite gate')
                if not ok:violations.append(r)
                if r['gradient_status']=='KNOWN_COMPLETE':
                    check(r['known_projection']<0 and r['gradient_reference']['source_identity']==r['identity'],'Existing full normal identity and projection')
                    known.append(r)
                else:
                    check(r['gradient_reference'] is None and r['known_projection'] is None,'Unknown derivative never zero-filled')
                    missing.append(r)
        check((len(rows),len(known),len(missing),len(violations))==(76,10,66,24),'Independent coverage counts')
        check(all(x in missing for x in violations),'All actual failures belong to missing-normal support')
        selected=max((x for x in violations if x['kind']=='native_amplitude_cost'),key=lambda r:D(r['observed_change']))
        next_spec=read(OUT/'disabled_next_single_cost_information_v1.json')
        check(next_spec['selected_coordinate']==selected['key']==proof['incompatible_row'],'Declared largest native-cost information priority')
        check(selected['finite_allowed_change']==0 and D(selected['observed_change'])>0,'Incompatible witness must use positive zero-tolerance amplitude cost')
        a=D(proof['known_projection']);s=D(proof['failed_projection']);c=D(proof['positive_c'])
        check(a<0 and s>0 and c>0 and abs(-c*a-s)<D('1e-70'),'Opposite known range normal fits single failed projection')
        check(proof['parameter_coordinates']-proof['known_rows']-proof['additional_delta_orthogonality_rows']==proof['common_nullspace_dimension_lower_bound']==3085,'Rank upper bound gives nonzero common orthogonal direction')
        for r in missing:
            w=next(x for x in proof['compatible_witness_scalars'] if x['key']==r['key'])
            si=D(w['hypothetical_projection_on_saved_delta']);bi=D(w['free_null_component_coefficient'])
            check(si==D(r['observed_change']) and bi>0 and si-bi==D(w['hypothetical_projection_on_delta_plus_z']) and si-bi<0,'Formal compatible completion agrees with saved projection and permits tangent signs')
        check(not next_spec['execution_enabled'] and not next_spec['execution_ready'] and next_spec['entrypoint'] is None and not next_spec['new_AD_authorized'] and not next_spec['queued_actions'],'No new derivative or execution admission')
    require('numpy' not in sys.modules and 'torch' not in sys.modules and time.monotonic()-started<60,'CPU JSON-only audit')
    audit=dict(status='INDEPENDENT76_GATE_COVERAGE_AND_FORMAL_INFORMATION_LIMIT_PASS',checks=checks,
        CPU_seconds=time.monotonic()-started,new_model_calls=0,AD=0,updates=0,target_or_array_payload_reads=0,
        actual_joint_feasibility='NOT_IDENTIFIED',formal_witnesses_are_actual_model_gradients=False,
        result_binding=file_binding(OUT/'CPU_result_v1.json'),source_binding=file_binding(__file__),queued_actions=[])
    bounded_json(OUT/'independent_readback_v1.json',audit);print(json.dumps(audit))


if __name__=='__main__':main()
