"""Exact two-variable inequality screen, actual11 projections vs65 secants.

No model/target access or combination parameter point. Rational elimination
certifies only the supplied linear system, never the nonlinear motion model.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import time
import math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from utils.c010_es_owned_process import bounded_json,file_binding,require
SOURCE=ROOT/'logs/c010_fixed11_finite_real_20261026T010503Z'
OUT=ROOT/'logs/c010_two_direction_screen_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
fraction=lambda v:F.from_float(float(v))


def combine(u,v,cu,cv):
    weights={k:q*cu for k,q in u['weights'].items()}
    for k,q in v['weights'].items():weights[k]=weights.get(k,F(0))+q*cv
    return dict(B=u['B']*cu+v['B']*cv,C=u['C']*cu+v['C']*cv,
        strict=(u['strict'] and cu>0) or (v['strict'] and cv>0),weights=weights)


def interval(bounds):
    lower=None;upper=None
    for row in bounds:
        B,C=row['B'],row['C']
        if B==0:
            if C<0 or (C==0 and row['strict']):return None,row
            continue
        value=C/B;item=(value,row)
        if B<0:
            if lower is None or value>lower[0] or (value==lower[0] and row['strict']):lower=item
        else:
            if upper is None or value<upper[0] or (value==upper[0] and row['strict']):upper=item
    if lower and upper and (lower[0]>upper[0] or (lower[0]==upper[0] and (lower[1]['strict'] or upper[1]['strict']))):
        # Positive weights cancel the remaining b coefficient exactly.
        return None,combine(lower[1],upper[1],-1/lower[1]['B'],1/upper[1]['B'])
    if lower and upper:value=(lower[0]+upper[0])/2
    elif lower:value=lower[0]+(1 if lower[1]['strict'] else 0)
    elif upper:value=upper[0]-(1 if upper[1]['strict'] else 0)
    else:value=F(0)
    return value,None


def solve(rows):
    positive=[];negative=[];eliminated=[]
    for i,row in enumerate(rows):
        u=dict(A=F(row['A']),B=F(row['B']),C=F(row['C']),strict=row['strict'],weights={i:F(1)})
        if u['A']>0:positive.append(u)
        elif u['A']<0:negative.append(u)
        else:eliminated.append(u)
    for pos in positive:
        for neg in negative:eliminated.append(combine(pos,neg,1/pos['A'],-1/neg['A']))
    b,conflict=interval(eliminated)
    if conflict is not None:
        weights=conflict['weights']
        lhs=[sum((w*F(rows[i][key]) for i,w in weights.items()),F(0)) for key in ('A','B')]
        rhs=sum((w*F(rows[i]['C']) for i,w in weights.items()),F(0))
        require(lhs==[0,0] and (rhs<0 or (rhs==0 and conflict['strict'])) and all(w>=0 for w in weights.values()),'Exact nonnegative contradiction certificate')
        return dict(feasible=False,eliminated_inequalities=len(eliminated),certificate=dict(
            support=[dict(index=i,key=rows[i]['key'],multiplier=str(w)) for i,w in weights.items() if w],
            weighted_lhs=[str(x) for x in lhs],weighted_rhs=str(rhs),strict=conflict['strict']))
    aa=[dict(B=F(r['A']),C=F(r['C'])-F(r['B'])*b,strict=r['strict'],weights={i:F(1)}) for i,r in enumerate(rows)]
    a,conflict=interval(aa);require(conflict is None,'Elimination feasible reconstruction')
    require(all((F(r['A'])*a+F(r['B'])*b<F(r['C'])) if r['strict'] else (F(r['A'])*a+F(r['B'])*b<=F(r['C'])) for r in rows),'Exact algebraic coefficient witness')
    return dict(feasible=True,eliminated_inequalities=len(eliminated),algebraic_coefficients=[str(a),str(b)],
        coefficients_are_not_a_selected_parameter_step=True)


def fixtures():
    row=lambda a,b,c,strict=False:dict(key='fixture',A=str(a),B=str(b),C=str(c),strict=strict)
    cases=[([row(-1,0,-1),row(1,0,2),row(0,-1,-1),row(0,1,2)],True),
        ([row(1,0,0,True),row(-1,0,0)],False),
        ([row(0,1,0,True),row(0,-1,0)],False),
        ([row(0,0,-1)],False),
        ([row(1,1,-1,True),row(-1,0,0),row(0,-1,0)],False)]
    for rows,expected in cases:require(solve(rows)['feasible']==expected,'New two-variable elimination fixture')
    return len(cases)


def main():
    started=time.monotonic();fixture_count=fixtures();plan=read(SOURCE/'disabled_next_two_direction_CPU_v1.json');bindings=[]
    for key in ('previous_parameter_packet_binding','current_parameter_packet_binding','eleven_registry_binding','old_readback_binding','current_readback_binding'):
        b=plan[key];require(file_binding(b['path'])==b,'Saved bounded input unchanged');bindings.append(b)
    handoff=read(SOURCE/'final_handoff_v1.json');require(handoff['resources_closed'] and handoff['committed_updates']==0 and not plan['execution_enabled'],'Previous finite test closed; CPU-only scope')
    old=read(plan['old_readback_binding']['path']);new=read(plan['current_readback_binding']['path'])
    registry=read(plan['eleven_registry_binding']['path']);require(len(registry['rows'])==11,'Existing complete eleven-normal registry')
    points=[];bases=[]
    for key in ('previous_parameter_packet_binding','current_parameter_packet_binding'):
        with np.load(plan[key]['path'],allow_pickle=False) as z:
            base=np.concatenate([z['baseline_'+k].astype(np.float64).ravel() for k in ('DC','AC')]);plus=np.concatenate([z['plus_'+k].astype(np.float64).ravel() for k in ('DC','AC')])
        bases.append(base);points.append(plus-base)
    require(np.array_equal(*bases) and all(x.shape==(3096,) and np.isfinite(x).all() and np.linalg.norm(x)>0 for x in points),'Same original point and two finite displacements')
    point_norms=[float(np.linalg.norm(x)) for x in points];cosine=float(points[0]@points[1]/np.prod(point_norms))
    require(abs(cosine)<1,'Two independent saved parameter directions')
    known={};cache={};projections=[]
    for row in registry['rows']:
        b=row['binding'];require(file_binding(b['path'])==b,'Existing gradient binding');bindings.append(b)
        if b['path'] not in cache:
            with np.load(b['path'],allow_pickle=False) as z:cache[b['path']]={k:z[k].copy() for k in z.files}
        g=np.concatenate([cache[b['path']][k].astype(np.float64).ravel() for k in row['keys']])
        require(g.shape==(3096,) and np.isfinite(g).all(),'Complete named parameter normal')
        gg=[fraction(v) for v in g]
        pair=[sum((v*fraction(q) for v,q in zip(gg,d)),F(0)) for d in points]
        key=row.get('objective_key',row['name'])
        if '40_50_amplitude_error' in row['name']:
            who=row['name'].split('_',1)[0];side='right_arm' if '_right40' in row['name'] else 'left_arm';key=who+'_'+side+'_amplitude_error_40_50'
        known[key]=pair;projections.append(dict(key=key,projection_exact=[str(q) for q in pair],normals_binding=b))
    table=[];names=('Wayne','Scott','Solomon','Lawrence')
    for i,(before,after) in enumerate(zip(old['source_results'],new['source_results'])):
        require(before['identity']==after['identity'] and before['metrics']['baseline']==after['metrics']['baseline'],'Same original ordered source/baseline')
        for metric,e in before['decision']['metric_effects'].items():
            key=names[i]+'_'+metric;other=after['decision']['metric_effects'][metric]
            pair=[fraction(e['change']),fraction(other['change'])];rhs=-fraction(e['tau']) if metric=='range' else fraction(e['tau'])
            table.append(dict(key=key,index=i,kind='range' if metric=='range' else 'core_cost',
                C=str(rhs),strict=metric=='range',secant=[str(v) for v in pair],known_projection=[str(v) for v in known[key]] if key in known else None))
        old_native={(r['start'],r['stop'],r['group']):r for r in before['native_rows']}
        for row in after['native_rows']:
            a,b,side=row['start'],row['stop'],row['group'];previous=old_native[a,b,side]
            require(previous['amplitude_radians']['baseline']==row['amplitude_radians']['baseline'] and previous['amplitude_radians']['target']==row['amplitude_radians']['target'],'Same archived native baseline/target scalar')
            key=names[i]+'_'+side+f'_amplitude_error_{a}_{b}'
            table.append(dict(key=key,index=i,kind='native_amplitude',C='0',strict=False,
                secant=[str(fraction(previous['plus_error_change'])),str(fraction(row['plus_error_change']))],
                known_projection=[str(v) for v in known[key]] if key in known else None))
    require(len(table)==76 and len({r['key'] for r in table})==76 and sum(r['known_projection'] is not None for r in table)==11,'All original76 and known11,unknown65')
    OUT.mkdir(exist_ok=False)
    bindings += [file_binding(__file__),file_binding(ROOT/'utils/c010_es_owned_process.py'),file_binding(SOURCE/'disabled_next_two_direction_CPU_v1.json'),
        file_binding(SOURCE/'final_handoff_v1.json'),file_binding(ROOT/'assets/analyze_e317_directional_interval_feasibility_v1.py')]
    bindings=list({b['path']:b for b in bindings}.values())
    bounded_json(OUT/'frozen_plan_v1.json',dict(inputs=bindings,method='Exact rational two-variable Fourier-Motzkin elimination; nonnegative contradiction weights or algebraic coefficient witness.',
        previous_method_reused='Prior scalar affine interval/certificate principle. New two-variable eliminator and new W544 data only, no old E317 datasets or tests.',
        original_gates_preserved=True,CPU_seconds=60,output_bytes=8<<20,new_model_calls=0,new_sampling=0,AD=0,updates=0,target_payload_reads=0,combination_parameter_points_created=0,queued_actions=[]))
    bounded_json(OUT/'projections_and_response_rows_v1.json',dict(rows=table,known_exact_projections=projections,
        point_norms=point_norms,point_cosine=cosine,unique_gradient_archives_reused=len(cache),
        known_coefficients='Exact rational dot products of saved binary parameter gradients with actual FP32 displacements; actual model derivative accuracy remains conditional.',
        unknown_coefficients='65 saved one-sided finite differences, not gradients or assumed additive physical effects. Linear combination only defines a surrogate screen.'))
    systems={}
    for name in ('known11_tangent_affine','all76_finite_secant','all76_hybrid','all76_hybrid_nonnegative'):
        rows=[]
        for r in table:
            if name=='known11_tangent_affine' and r['known_projection'] is None:continue
            coeff=r['secant'] if name=='all76_finite_secant' or r['known_projection'] is None else r['known_projection']
            rows.append(dict(key=r['key'],A=coeff[0],B=coeff[1],C=r['C'],strict=r['strict'],
                origin='known_saved_gradient_projection' if coeff is r['known_projection'] else 'finite_secant_surrogate'))
        if name.endswith('_nonnegative'):
            rows.extend([dict(key='nonnegative_a',A='-1',B='0',C='0',strict=False,origin='coefficient_domain'),dict(key='nonnegative_b',A='0',B='-1',C='0',strict=False,origin='coefficient_domain')])
        systems[name]=dict(rows=rows,result=solve(rows),actual_model_feasibility='NOT_CERTIFIED')
    bounded_json(OUT/'linear_systems_and_certificates_v1.json',dict(status='EXACT_SAVED_COEFFICIENT_TWO_DIRECTION_SCREEN',systems=systems))
    for b in bindings:require(file_binding(b['path'])==b,'Frozen saved inputs preserved')
    require(time.monotonic()-started<60 and 'torch' not in sys.modules,'CPU bounded; no model/AD')
    result=dict(status='TWO_DIRECTION_LINEAR_SCREEN_COMPLETE_NOT_MODEL_FEASIBILITY',new_elimination_fixtures=fixture_count,
        source_count=4,original_coordinates=76,known_exact_projection_rows=11,unknown_secant_rows=65,
        point_norms=point_norms,point_cosine=cosine,feasibility={k:s['result']['feasible'] for k,s in systems.items()},
        certificate_supports={k:[x['key'] for x in s['result'].get('certificate',{}).get('support',[])] for k,s in systems.items()},
        mathematical_coefficients_not_selected_parameter_step=True,combination_parameters_or_motions_created=0,
        new_model_calls=0,new_sampling=0,new_parameter_VJPs=0,AD=0,updates=0,target_or_label_payload_reads=0,
        CPU_seconds=time.monotonic()-started,training_admitted=False,
        source_bindings=[file_binding(OUT/x) for x in ('frozen_plan_v1.json','projections_and_response_rows_v1.json','linear_systems_and_certificates_v1.json')],queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
