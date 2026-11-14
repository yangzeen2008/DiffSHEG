"""Verify supplied witnesses/certificates without repeating elimination."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_two_direction_screen_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started=time.monotonic();r=read(OUT/'CPU_result_v1.json');plan=read(OUT/'frozen_plan_v1.json')
    for b in plan['inputs']+r['source_bindings']:require(file_binding(b['path'])==b,'Frozen input/result binding')
    rows=read(OUT/'projections_and_response_rows_v1.json');systems=read(OUT/'linear_systems_and_certificates_v1.json')['systems']
    source=ROOT/'logs/c010_fixed11_finite_real_20261026T010503Z';spec=read(source/'disabled_next_two_direction_CPU_v1.json')
    registry=read(spec['eleven_registry_binding']['path']);checks=0
    def check(ok,message):
        nonlocal checks
        checks+=1;require(ok,message)
    def integers(values):
        ratios=[float(v).as_integer_ratio() for v in values];den=max(q for _,q in ratios)
        return [p*(den//q) for p,q in ratios],den
    points=[]
    for key in ('previous_parameter_packet_binding','current_parameter_packet_binding'):
        with np.load(spec[key]['path'],allow_pickle=False) as z:
            delta=np.concatenate([(z['plus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64)).ravel() for k in ('DC','AC')])
        points.append(integers(delta))
    for original,projection in zip(registry['rows'],rows['known_exact_projections']):
        b=original['binding'];check(file_binding(b['path'])==b,'Original true normal bytes')
        with np.load(b['path'],allow_pickle=False) as z:g=np.concatenate([z[k].astype(np.float64).ravel() for k in original['keys']])
        num,den=integers(g)
        for k,(pp,pden) in enumerate(points):
            exact=F(sum(a*b for a,b in zip(num,pp)),den*pden)
            check(exact==F(projection['projection_exact'][k]),'Independent common-denominator integer projection')
    table={x['key']:x for x in rows['rows']};check(len(table)==76 and sum(x['known_projection'] is not None for x in table.values())==11,'Original76 support and11 exact rows')
    for name,system in systems.items():
        actual=system['rows'];result=system['result']
        check(len(actual)==(11 if name=='known11_tangent_affine' else 78 if name.endswith('_nonnegative') else 76),'Fixed system support')
        for row in actual:
            if row['origin']=='coefficient_domain':
                check(not row['strict'] and row['C']=='0' and row['key'] in ('nonnegative_a','nonnegative_b'),'Only named coefficient-domain rows')
                continue
            old=table[row['key']];expected=old['known_projection'] if name!='all76_finite_secant' and old['known_projection'] is not None else old['secant']
            check([row['A'],row['B']]==expected and row['C']==old['C'] and row['strict']==old['strict'],'No row dropping,gate change or secant-to-gradient substitution')
            if old['kind']=='native_amplitude':check(row['C']=='0' and not row['strict'],'Original zero native tolerance')
        if result['feasible']:
            a,b=map(F,result['algebraic_coefficients'])
            for row in actual:
                value=F(row['A'])*a+F(row['B'])*b;rhs=F(row['C'])
                check(value<rhs if row['strict'] else value<=rhs,'Independent algebraic witness inequality')
        else:
            cert=result['certificate'];coeff=[F(0),F(0)];rhs=F(0);strict=False
            for item in cert['support']:
                row=actual[item['index']];weight=F(item['multiplier'])
                check(row['key']==item['key'] and weight>=0,'Original constraint and nonnegative multiplier')
                coeff=[a+weight*F(row[k]) for a,k in zip(coeff,('A','B'))];rhs+=weight*F(row['C'])
                strict=strict or (weight>0 and row['strict'])
            check(coeff==[0,0] and str(rhs)==cert['weighted_rhs'] and strict==cert['strict'],'Independent exact cancellation and RHS')
            check(rhs<0 or (rhs==0 and strict),'Contradiction with weak/strict inequalities')
    require('torch' not in sys.modules and time.monotonic()-started<60,'CPU-only bounded independent audit')
    result=dict(status='INDEPENDENT_INTEGER22_PROJECTIONS_AND_EXACT_CERTIFICATES_PASS',checks=checks,
        independent_exact_projection_products=22,eliminator_rerun=False,CPU_seconds=time.monotonic()-started,
        new_model_calls=0,new_sampling=0,AD=0,updates=0,new_target_or_label_reads=0,combination_parameters_created=0,
        actual_model_feasibility='NOT_CERTIFIED',source_binding=file_binding(__file__),result_binding=file_binding(OUT/'CPU_result_v1.json'),queued_actions=[])
    bounded_json(OUT/'independent_readback_v1.json',result);print(json.dumps(result))


if __name__=='__main__':main()
