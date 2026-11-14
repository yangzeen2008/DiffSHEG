"""Independent SO3 matrix-log and Decimal audit, no neural execution."""
import hashlib
import json
import math
import os
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_common_state_20261102'
PRIOR=ROOT/'logs/c010_e095_regional_jerk_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    raw=Path(p).read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    import psutil
    p=read(OUT/'protocol_v1.json');w=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    result=read(OUT/'common_state_result_v1.json');definitions=read(PRIOR/'region_definition_v1.json')
    assert owner['exit_code']==0 and owner['worker_tree_exited'] and w['model_calls']==2400
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_PHYSICAL_AUDIT',
        inputs=[binding(Path(__file__)),binding(OUT/'common_state_result_v1.json'),binding(OUT/'common_state_energy_rows_v1.json')],
        method='SciPy matrices, relative R^T R log and second time difference, all12600 saved energy rows; Decimal aggregation all summaries',
        physical_absolute=1e-9,physical_relative=1e-7,seconds_cap=120,new_model_calls=0,parameter_updates=0,queued_actions=[]))
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        x=z['reference_full_state'];history=z['reference_history'];mask=z['history_mask'];times=z['model_times'][0]
        old_field=z['reference_field'];grid=z['solver_grid'].astype(np.float64)
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    groups={r:definitions['groups'][r] for r in p['regions']}
    rows=read(OUT/'common_state_energy_rows_v1.json')['records']
    lookup={tuple(r[k] for k in ('model','window','step','stage','phase','region')):r for r in rows}
    assert len(lookup)==len(rows)==12600
    physical_checks=0;physical_max=0.;replay_max=0.
    independent=[];saved_fields={}
    for cap in w['captures']:
        assert binding(Path(cap['output']['path']))==cap['output']
        with np.load(cap['output']['path'],allow_pickle=False) as z:field=z['field']
        saved_fields[cap['model']]=field
        if cap['model']=='e9':replay_max=float(np.max(np.abs(field[...,p['arm_coordinates']]-old_field)))
        pred=np.where(mask[:,None,None],history[:,None,None],x-times[...,None,None]*field)
        aa=(pred[...,:141]*std+mean).astype(np.float64)
        matrices=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(4,50,4,34,47,3,3)
        rel=np.swapaxes(matrices[:,:,:,:-1],-1,-2)@matrices[:,:,:,1:]
        velocity=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(4,50,4,33,47,3)
        jerk=velocity[:,:, :,2:]-2*velocity[:,:,:,1:-1]+velocity[:,:,:,:-2]
        for window in range(4):
            phases=[('cold_committed',slice(0,27))] if window==0 else [
                ('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
            for phase,sl in phases:
                for region,ids in groups.items():
                    energy=np.mean(np.sum(jerk[window,:,:,sl][:,:,:,ids]**2,axis=-1),axis=(-1,-2))
                    for step in range(50):
                        for stage in range(4):
                            key=(cap['model'],window,step,stage,phase,region)
                            old=lookup[key];new=float(energy[step,stage]);gap=abs(old['self_energy']-new)
                            physical_max=max(physical_max,gap);physical_checks+=1
                            assert math.isclose(old['self_energy'],new,rel_tol=1e-7,abs_tol=1e-9),(key,new,old['self_energy'])
                            independent.append({k:old[k] for k in ('model','window','step','stage','phase','region')}|dict(self_energy=new))
        assert time.monotonic()-began<120
    assert replay_max==read(OUT/'E9_replay_gate_v1.json')['max_absolute_difference']
    scalar_checks=0;arithmetic_max=0.
    def verify(a,b):
        nonlocal scalar_checks,arithmetic_max
        a=float(a);b=float(b);scalar_checks+=1;arithmetic_max=max(arithmetic_max,abs(a-b))
        assert math.isclose(a,b,rel_tol=4e-12,abs_tol=2e-11),(a,b)
    # Decode JSON decimal tokens directly, independently of prior float means.
    decimal_rows=json.loads((OUT/'common_state_energy_rows_v1.json').read_text('utf8'),parse_float=Decimal)['records']
    grouped=defaultdict(list)
    for r in decimal_rows:grouped[tuple(r[k] for k in ('model','window','phase','region'))].append(r)
    def energy(key,low=None,high=None):
        selected=grouped[key]
        if low is not None:selected=[r for r in selected if Decimal(str(low))<=r['flow_time'] and (r['flow_time']<Decimal(str(high)) or high==1 and r['flow_time']==1)]
        mass=sum((r['quadrature_weight'] for r in selected),Decimal(0));assert mass>0
        return sum((r['self_energy']*r['quadrature_weight'] for r in selected),Decimal(0))/mass
    def comparison(r,a,b):
        verify(r['baseline_energy'],a);verify(r['candidate_energy'],b);verify(r['delta'],b-a)
        verify(r['energy_percent_change'],100*(b/a-1));verify(r['RMS_percent_change'],100*((b/a).sqrt()-1))
    with localcontext() as context:
        context.prec=48
        for r in result['windows']:
            key=(r['window'],r['phase'],r['region'])
            comparison(r,energy(('e9',)+key),energy((r['candidate'],)+key))
        for category in ('pooled','time_bins'):
            for r in result[category]:
                windows=[0] if r['phase']=='cold_committed' else [1,2,3]
                avg=lambda m:sum((energy((m,i,r['phase'],r['region']),r.get('low'),r.get('high')) for i in windows),Decimal(0))/len(windows)
                comparison(r,avg('e9'),avg(r['candidate']))
    for r in result['raw_field_response']:
        window=r['window'];start=0 if window==0 else 20
        base=saved_fields['e9'][window,:,:,start:30][... ,p['arm_coordinates']].astype(np.float64)
        other=saved_fields[r['candidate']][window,:,:,start:30][... ,p['arm_coordinates']].astype(np.float64)
        delta=other-base;dc=np.mean(delta,axis=2,keepdims=True);ac=delta-dc
        bac=base-np.mean(base,axis=2,keepdims=True)
        tw=np.abs(np.diff(grid))[:,None]*np.array([[1,2,2,1]])/6
        energy=lambda value:float(np.sum(np.mean(value*value,axis=(-1,-2))*tw))
        for tag,value in [('field_delta_RMS',delta),('field_delta_DC_RMS',dc),('field_delta_AC_RMS',ac),('E9_field_AC_RMS',bac)]:verify(r[tag],math.sqrt(energy(value)))
        verify(r['delta_AC_to_E9_AC_RMS'],math.sqrt(energy(ac)/energy(bac)))
        verify(r['signed_AC_projection'],float(np.sum(np.mean(bac*ac,axis=(-1,-2))*tw))/energy(bac))
    calls=[json.loads(line) for line in (OUT/'model_calls_v1.jsonl').read_text('utf8').splitlines()]
    assert [r['call'] for r in calls]==list(range(1,2401))
    assert [r['model'] for r in calls]==['e9']*800+['control']*800+['low_lr']*800
    remaining=[]
    for pid,created in owner['observed_processes'].items():
        try:
            proc=psutil.Process(int(pid))
            if proc.create_time()==created and proc.is_running():remaining.append(pid)
        except psutil.NoSuchProcess:pass
    assert not remaining and len(w['states'])==3 and all(r['frozen'] for r in w['states'])
    save('independent_energy_rows_v1.json',dict(records=independent))
    receipt=dict(status='PASS',physical_energy_checks=physical_checks,maximum_physical_absolute_difference=physical_max,
        Decimal_summary_scalar_checks=scalar_checks,maximum_arithmetic_absolute_difference=arithmetic_max,
        E9_replay_max_absolute=replay_max,model_call_ledger=2400,process_identities_still_running=remaining,
        seconds=time.monotonic()-began,new_model_calls=0,labels_read=0,parameter_updates=0,queued_actions=[])
    save('independent_audit_v1.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
