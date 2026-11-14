"""Independent scalar summation of saved geometry allocations; no target parse."""
import json
import math
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from utils.c010_es_owned_process import bounded_json, file_binding, require

OUT = ROOT/'logs/c010_common_saved_costs_v2_20261026'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started = time.monotonic(); r = read(OUT/'analysis_result_v1.json')
    plan = read(r['plan_binding']['path'])
    for b in plan['inputs']+[r['plan_binding'], r['geometry_binding']]:
        require(file_binding(b['path']) == b, 'Saved inputs and derived geometry intact')
    count = 0; max_error = 0.
    def eq(a, b):
        nonlocal count, max_error
        error = abs(a-b)/max(1., abs(b)); count += 1; max_error = max(max_error, error)
        require(error < 1e-10, 'Independent scalar geometry readback')
    with np.load(r['geometry_binding']['path'], allow_pickle=False) as z:
        for row in r['amplitude_rows']:
            i = row['index']; a,b = row['span']; ids = r['groups'][row['side']]
            P = {tag:z[f'c{i}_{tag}_pair2'] for tag in ('baseline','plus')}
            for tag in P:
                A = math.sqrt(math.fsum(float(P[tag][t,u,j]) for t in range(a,b) for u in range(a,b) for j in ids)/((b-a)**2*4))
                eq(A, row['amplitudes'][tag])
            denom = (b-a)**2*4*sum(row['amplitudes'].values())
            for j, q in zip(ids, row['joint_contributions']):
                for s,(x,y) in enumerate(row['segments']):
                    for t,(u,v) in enumerate(row['segments']):
                        D = math.fsum(float(P['plus'][f,g,j])-float(P['baseline'][f,g,j]) for f in range(x,y) for g in range(u,v))
                        eq(row['secant_factor']*D/denom, q['pair_contributions'][s][t])
                eq(math.fsum(v for rr in q['pair_contributions'] for v in rr), q['error_contribution'])
            eq(math.fsum(q['error_contribution'] for q in row['joint_contributions']), row['error_delta'])
            eq(row['within_error_contribution']+row['cross_error_contribution'],row['error_delta'])
        times = r['jerk_times']; offsets = [t-3 for t in times]
        for row in r['jerk_rows']:
            i = row['index']; ids = [r['joint_order'].index(q['joint']) for q in row['joints']]
            J = {tag:z[f'c{i}_{tag}_jerk'] for tag in ('baseline','plus')}
            for tag in J:
                E = math.fsum(float(J[tag][t,j,c])**2 for t in offsets for j in ids for c in range(3))/(48*len(ids))
                eq(E,row['energies'][tag]); eq(math.sqrt(E),row['RMS'][tag])
            denom = 48*len(ids)*sum(row['RMS'].values())
            for j,q in zip(ids,row['joints']):
                for s,(a,b) in enumerate(r['segments']):
                    D = math.fsum(float(J['plus'][t-3,j,c])**2-float(J['baseline'][t-3,j,c])**2 for t in times if a<=t<b for c in range(3))
                    eq(D/denom,q['segment_contributions'][s])
                eq(math.fsum(q['segment_contributions']),q['RMS_contribution'])
            eq(math.fsum(q['RMS_contribution'] for q in row['joints']),row['change'])
        for row in r['range_rows']:
            i=row['index']; T=z[f'c{i}_target_features']; deltas=[]
            for c in row['cells']:
                j=r['joint_order'].index(c['joint']); f=('LArm1','RArm1').index(c['joint'])
                a,b=c['segment_pair'][0]; u,v=c['segment_pair'][1]
                segment_ids=[tuple(x) for x in r['segments']]
                unordered=[(s,t) for s in range(4) for t in range(s+1,4)]
                k=unordered.index((segment_ids.index((a,b)),segment_ids.index((u,v))))
                errors={}
                for tag in ('baseline','plus'):
                    P=z[f'c{i}_{tag}_pair2']
                    mean=math.fsum(float(P[t,g,j]) for t in range(a,b) for g in range(u,v))/((b-a)*(v-u))
                    errors[tag]=mean-float(T[f,k]); eq(errors[tag],c['squared_feature_errors'][tag])
                weight=2*(b-a)*(v-u)/2400
                d=.5*weight*(errors['plus']**2-errors['baseline']**2)
                eq(d,c['loss_change']); deltas.append(d)
            eq(math.fsum(deltas),row['loss_change'])
    require('torch' not in sys.modules and time.monotonic()-started<180,'CPU scalar readback only')
    payload=dict(status='SAVED_GEOMETRY_SCALAR_ALLOCATIONS_INDEPENDENT_SUM_PASS',checks=count,
        max_relative_or_unit_absolute_error=max_error,CPU_seconds=time.monotonic()-started,
        geometry_recomputed=False, target_archive_parses=0, new_model_calls=0,AD=0,updates=0,
        source_binding=file_binding(__file__),result_binding=file_binding(OUT/'analysis_result_v1.json'),queued_actions=[])
    bounded_json(OUT/'scalar_readback_v1.json',payload)
    print(json.dumps(payload))


if __name__=='__main__':main()
