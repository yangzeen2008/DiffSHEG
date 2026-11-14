"""CPU-only complete binary-map review after actual original process exit."""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e294_real_activity_pullback_r2 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    started=time.monotonic();protocol=p.load('protocol_v1.json');outcome=p.load('actual_outcome_v1.json')
    p.require(outcome['status']=='COMPLETE_REAL_ACTIVITY_PULLBACK_ZERO_UPDATE' and not outcome['errors'],'Actual completed job')
    cleanup=outcome['owned_cleanup']
    p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'],'Owned job physically closed')
    r=p.load('worker_result_v1.json');exit_observation=not_live(r)
    p.require(r['state_hash_before']==r['state_hash_after']==protocol['derived_encoder_hash'] and
              r['execution_hash_before']==r['execution_hash_after'] and r['optimizer_updates']==0,
              'Actual full model state and execution state unchanged')
    p.require(r['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),4000) and
              [x['stage'] for x in r['records']]==['ordinary_cold_four_window','checkpoint_cold_four_window',
              'parameter_VJP_original','parameter_VJP_projected','parameter_VJP_energy'], 'Full original actual counts')
    p.require(r['parameter_VJPs']==3 and not r['optimizer_created'] and
              not r['original_CFM_included'] and not r['Adam_measured'],'Only stated parameter diagnostic')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:
        p.verify({key:row[key] for key in ('binding','identity')})
    p.require(outcome['result']['parent_popen_close']['physical_handle_closed'],'Original Popen physically closed')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require('torch' not in sys.modules,'No Torch in CPU review')
    N=r['parameter_coordinates'];layout=r['named_layout'];offset=0
    old_path='logs/e289_reconstruction_local_trial_20261014/worker_result_v1.json'
    old=json.loads((ROOT/old_path).read_bytes())['source_receipts'][0]['parameters']
    p.require(len(layout)==len(old)==552 and N==156042224,'All original parameters')
    for row,reference in zip(layout,old):
        p.require(row['name']==reference['name'] and row['shape']==reference['shape'] and
                  row['count']==math.prod(row['shape']) and row['offset']==offset,'Actual original topology/order')
        offset+=row['count']
    p.require(offset==N,'Every coordinate addressed')
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'Complete raw array binding')
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z, np.load(ROOT/material['raw_outputs'],allow_pickle=False) as oldraw:
        p.require(set(z.files)=={'ordinary','checkpoint','original_cotangent','projected_cotangent','energy_cotangent'},'Full actual arrays')
        for key in ('ordinary','checkpoint'):
            p.require(z[key].shape==(1,60,192) and np.array_equal(z[key],oldraw['initial_cold_start_commit']),'Full archived60frame parity')
        with np.load(ROOT/material['base_arrays'],allow_pickle=False) as base, np.load(ROOT/material['projection_arrays'],allow_pickle=False) as proj:
            keys=protocol['design']['gradient_keys'];fr=protocol['finger_row']
            energy=np.zeros((1,60,192),dtype=np.float64)
            energy[:,:,fr['coordinates']]=proj[keys['energy']]
            for key,reference in [('original_cotangent',base[keys['original_E292']]),
                                  ('projected_cotangent',proj[keys['projected']]),('energy_cotangent',energy)]:
                p.require(np.array_equal(z[key],reference),'Exact full actual cotangent injection')
        output_pairings=dict(original=float(np.sum(z['energy_cotangent']*z['original_cotangent'])),
                             projected=float(np.sum(z['energy_cotangent']*z['projected_cotangent'])))
    maps={};connections={}
    for item in r['gradient_maps']:
        b=item['binding'];p.require(p.snapshot(b['path'])['binding']==b and b['bytes']==N*8,'All full actual map SHA/bytes')
        p.require(len(item['connected'])==552 and sum(item['connected'])==item['connected_parameter_count'],'All connection metadata')
        maps[item['label']]=np.memmap(ROOT/b['path'],dtype=np.float64,mode='r',shape=(N,));connections[item['label']]=item['connected']
    sums={key:[] for key in r['actual_parameter_products']};rows=[]
    for j,row in enumerate(layout):
        values={label:maps[label][row['offset']:row['offset']+row['count']] for label in maps}
        for label,value in values.items():
            p.require(np.isfinite(value).all(),'Every raw parameter coordinate finite')
            if not connections[label][j]:p.require(np.count_nonzero(value)==0,'Explicit None materialized zero')
        per={key:[] for key in sums}
        for start in range(0,row['count'],65536):
            a=values['energy'][start:start+65536];b=values['original'][start:start+65536];c=values['projected'][start:start+65536]
            for key,u,v in [('energy_original',a,b),('energy_projected',a,c),('energy_energy',a,a),
                             ('original_original',b,b),('projected_projected',c,c)]:
                per[key].append(float(np.sum(u*v,dtype=np.float64)))
        totals={key:math.fsum(value) for key,value in per.items()}
        for key,total in totals.items():sums[key].append(total)
        rows.append(dict(name=row['name'],shape=row['shape'],coordinates=row['count'],products=totals,
                         connected={label:flags[j] for label,flags in connections.items()}))
    products={key:math.fsum(value) for key,value in sums.items()}
    del values,a,b,c,u,v
    for value in maps.values():value._mmap.close()
    del maps
    for key,total in products.items():
        p.require(math.isclose(total,r['actual_parameter_products'][key],rel_tol=1e-8,abs_tol=1e-10),'Different reduction/chunks complete dot replay')
    p.require(abs(output_pairings['projected'])<1e-12 and output_pairings['original']>0,'Verified output protection')
    pairing=products['energy_projected'];tolerance=1e-10+1e-8*abs(pairing)
    status=('REAL_PARAMETER_ACTIVITY_CONTRACTION_DESPITE_OUTPUT_PROJECTION' if pairing>tolerance
            else 'LOCAL_PARAMETER_NONCONTRACTION_DIRECTION_ONLY' if pairing<-tolerance
            else 'REAL_PARAMETER_PAIRING_NUMERICALLY_UNRESOLVED')
    result=dict(status=status,actual_result_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],
        worker_binding=p.snapshot(p.NS+'/worker_result_v1.json')['binding'],
        source_binding=p.snapshot('assets/audit_e294_real_activity_pullback_v1.py')['binding'],
        old_topology_source_binding=p.snapshot(old_path)['binding'],native_worker_exit=exit_observation,
        map_bindings=[x['binding'] for x in r['gradient_maps']],all_parameter_coordinates=N,
        all_three_maps_complete_finite=True,per_parameter_rows=rows,independent_products=products,
        raw_output_pairings=output_pairings,negative_gradient_activity_derivative=-pairing,
        pairing_reduction_tolerances=dict(abs=1e-10,rel=1e-8),
        model_state_unchanged=True,full_normal_checkpoint_archive_parity=True,actual_field_calls=4000,
        parameter_VJPs=3,optimizer_updates=0,cumulative_prior_actual_updates=6,
        original_CFM_included=False,Adam_measured=False,quality='NOT_EVALUATED',training_admitted=False,
        CPU_review_seconds=time.monotonic()-started,independent_reviewer=False,
        scope='Complete real E9 single cold/full right-finger physical activity constraint; '
              'actual parameter negative-gradient direction, not an executed step, Adam '
              'update, new animation quality or evidence for other cases')
    print(json.dumps(dict(status=status,products=products,output_pairings=output_pairings,
        binding=p.save('author_review_v1.json',result))))


if __name__=='__main__':main()
