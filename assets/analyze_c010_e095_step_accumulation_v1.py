"""Saved actual RK4 node/step energy accounting; no model or artificial path."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
DEFS=ROOT/'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'
OUT=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive saved-step analysis, no overwrite'
    began=time.monotonic()
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    p=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    assert read(SOURCE/'independent_audit_v1.json')['status']=='PASS'
    assert read(SOURCE/'CPU_closure_recovery_v1.json')['resources_closed_now']
    previous=read(SOURCE/'own_path_result_v1.json');definitions=read(DEFS)
    bindings=[p['trace'],p['raw']]+[r['output'] for r in p['old_fields']]+[r['output'] for r in worker['captures']]
    bindings += [binding(x) for x in (Path(__file__),DEFS,SOURCE/'protocol_v1.json',SOURCE/'worker_result_v1.json',
        SOURCE/'own_path_result_v1.json',SOURCE/'independent_audit_v1.json',SOURCE/'CPU_closure_recovery_v1.json',SOURCE/'final_handoff_v1.json',
        ROOT/'paper-workbench/records/2026-10-27-c010-E64-actual-increment-jerk-account.md')]
    for b in bindings:assert binding(b['path'])==b
    OUT.mkdir()
    save('plan_v1.json',dict(status='FROZEN_BEFORE_ACTUAL_NODE_ENERGIES',inputs=bindings,case=p['case'],
        selected_primary=dict(model='control',window=3,region='right_arm',phase='conditioned_interior',reason='Already exposed final excess in immediately preceding same-case study, not independent confirmation'),
        support='All3 existing models,all4 windows,all51 actual solver nodes,all50 net steps; left/right/combined arms and all8 individual arm joints',
        nodes='Saved first actual state at each step plus reconstructed full RK4 step endpoint, clamp known state at actual next time; final actual windows. No new ODE/model query.',
        energy='Local SO3 adjacent-log then two frame differences, vector jerk energy rad^2/frame^6, same prior definition; intermediate noisy states are not clean animations',
        phases=dict(cold_committed='window0 jerk indices0:27',conditioned_boundary='windows1..3 indices17:20',conditioned_interior='windows1..3 indices20:27'),
        exact_step_identity='E_next-E_before=mean||deltaJ||^2+2mean dot(J_before,deltaJ); compare candidate-minus-E9 terms, telescope all50 actual steps',
        raw_step_account='Reuse saved M/S/H/I fields, signed RK4 step integral on free committed coordinates; compare actual normalized update difference. No SO3 jerk attribution to raw-coordinate terms.',
        bins='Fixed5 consecutive10-step blocks: nodes0,10,20,30,40,50, all reported; not a selected low-t intervention',
        persistence='First point above abs1e-8+rel1e-6*max(two energies), and first point with all later nodes above their resolutions; descriptive retrospective statistic only',
        model_calls=0,labels_read=0,feature_payload_reads=0,checkpoint_reads=0,parameter_updates=0,new_sampling=0,
        CPU_seconds=120,RSS_cap_bytes=4<<30,output_bytes_cap=64<<20,automatic_retries=0,queued_actions=[]))
    def budget():assert time.monotonic()-began<120 and psutil.Process().memory_info().rss<4<<30
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        refstate=z['reference_full_state'];rh=z['reference_history'];mask=z['history_mask'];grid=z['solver_grid']
    with np.load(p['raw']['path'],allow_pickle=False) as z:
        raw={k:z[k] for k in z.files if k.startswith(('reference_','noise_'))}
    fields={}
    for r in p['old_fields']:
        with np.load(r['output']['path'],allow_pickle=False) as z:fields[r['model']]=z['field']
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    arm_ids=definitions['groups']['arms'];groups={k:definitions['groups'][k] for k in ('arms','left_arm','right_arm')}
    groups.update({definitions['joint_names'][i]:[i] for i in arm_ids})
    phase=lambda w:[('cold_committed',slice(0,27))] if w==0 else [('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
    nodes={};jerks={};state_checks=0;state_exact=0;state_max=0.;raw_steps=[]
    def equal(a,b):
        nonlocal state_checks,state_exact,state_max
        state_checks+=a.size;state_exact+=int(np.array_equal(a,b));gap=float(np.max(np.abs(a-b)));state_max=max(state_max,gap)
        assert gap==0.,'Actual saved-node reconstruction must be exact'
    def reconstruct(states,cc,history,windows):
        result=np.empty((4,51,34,192),dtype=np.float32)
        result[:,0]=states[:,0,0]
        for w in range(4):
            for step in range(50):
                dt=float(grid[step+1])-float(grid[step]);f=cc[w,step]
                end=states[w,step,0]+(dt/6.)*(f[0]+2*f[1]+2*f[2]+f[3])
                t=float(grid[step+1]);end=np.where(mask[w],(1.-t)*history[w]+t*raw[f'noise_prefix_{w}'][0],end)
                result[w,step+1]=end
                equal(end,states[w,step+1,0] if step<49 else windows[w])
        return result
    def jerk(values):
        aa=(values[...,:141]*std+mean).astype(np.float64);shape=aa.shape[:-1]+(47,)
        q=Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(shape+(4,))
        a=q[...,:-1,:,:].copy();a[...,:3]*=-1;b=q[...,1:,:,:]
        v=a[...,3,None]*b[...,:3]+b[...,3,None]*a[...,:3]+np.cross(a[...,:3],b[...,:3])
        ww=a[...,3]*b[...,3]-np.sum(a[...,:3]*b[...,:3],axis=-1)
        sign=np.where(ww<0,-1.,1.);v*=sign[...,None];ww*=sign;n=np.linalg.norm(v,axis=-1);scale=np.full_like(n,2.)
        np.divide(2*np.arctan2(n,ww),n,out=scale,where=n>1e-12)
        return np.diff(v*scale[...,None],n=2,axis=-3)
    rw=np.stack([raw[f'reference_window_{i}'][0] for i in range(4)])
    nodes['e9']=reconstruct(refstate,fields['e9'],rh,rw);jerks['e9']=jerk(nodes['e9'])
    raw_closure_max=0.
    for cap in worker['captures']:
        budget();model=cap['model']
        with np.load(cap['output']['path'],allow_pickle=False) as z:d={k:z[k] for k in z.files}
        own=reconstruct(d['own_state'],d['field_CC'],d['own_history'],d['own_windows'])
        equal(own[:,0],nodes['e9'][:,0]);nodes[model]=own;jerks[model]=jerk(own)
        for w in range(4):
            start=0 if w==0 else 20
            for step in range(50):
                dt=float(grid[step+1])-float(grid[step]);weights=dt*np.array([1,2,2,1])/6
                rr=fields[model][w,step].astype(np.float64);old=fields['e9'][w,step].astype(np.float64)
                cc=d['field_CC'][w,step].astype(np.float64);cr=d['field_CR'][w,step].astype(np.float64);rc=d['field_RC'][w,step].astype(np.float64)
                terms=dict(M=rr-old,S=cr-rr,H=rc-rr,I=cc-cr-rc+rr)
                integrated={k:np.sum(v*weights[:,None,None],axis=0) for k,v in terms.items()}
                actual=(own[w,step+1].astype(np.float64)-own[w,step].astype(np.float64))-(nodes['e9'][w,step+1].astype(np.float64)-nodes['e9'][w,step].astype(np.float64))
                gap=float(np.max(np.abs(sum(integrated.values())[start:30]-actual[start:30])));raw_closure_max=max(raw_closure_max,gap);assert gap<1e-5
                for region in ('arms','left_arm','right_arm'):
                    ids=[3*i+j for i in groups[region] for j in range(3)]
                    a=actual[start:30][:,ids];ac=a-a.mean(axis=0,keepdims=True)
                    record=dict(model=model,window=w,region=region,step=step+1,flow_time_start=float(grid[step]),flow_time_end=float(grid[step+1]),
                        actual_update_difference_RMS=float(np.sqrt(np.mean(a*a))),actual_update_difference_AC_energy=float(np.mean(ac*ac)),closure_max=gap,terms={})
                    for name,v in integrated.items():
                        v=v[start:30][:,ids];vc=v-v.mean(axis=0,keepdims=True)
                        record['terms'][name]=dict(RMS=float(np.sqrt(np.mean(v*v))),AC_RMS=float(np.sqrt(np.mean(vc*vc))),signed_AC_inner_product=float(np.mean(vc*ac)))
                    raw_steps.append(record)
        del d
    node_rows=[];step_rows=[];series=[];block_rows=[];energy_lookup={};identity_max=0.
    for model in ('e9','control','low_lr'):
        j=jerks[model]
        for w in range(4):
            for ph,sl in phase(w):
                for region,ids in groups.items():
                    x=j[w,:,sl][:,:,ids]
                    e=np.mean(np.sum(x*x,axis=-1),axis=(-1,-2));change=x[1:]-x[:-1]
                    self_term=np.mean(np.sum(change*change,axis=-1),axis=(-1,-2))
                    align_term=2*np.mean(np.sum(x[:-1]*change,axis=-1),axis=(-1,-2))
                    identity_max=max(identity_max,float(np.max(np.abs(np.diff(e)-self_term-align_term))))
                    assert np.allclose(np.diff(e),self_term+align_term,rtol=1e-10,atol=1e-11)
                    energy_lookup[model,w,ph,region]=(e,self_term,align_term)
                    for node in range(51):node_rows.append(dict(model=model,window=w,phase=ph,region=region,node=node,t=float(grid[node]),energy=float(e[node])))
                    for step in range(50):step_rows.append(dict(model=model,window=w,phase=ph,region=region,step=step+1,
                        energy_change=float(e[step+1]-e[step]),jerk_increment_self=float(self_term[step]),jerk_increment_alignment=float(align_term[step])))
    for model in ('control','low_lr'):
        for w in range(4):
            for ph,sl in phase(w):
                for region in groups:
                    b,bs,ba=energy_lookup['e9',w,ph,region];c,cs,ca=energy_lookup[model,w,ph,region]
                    diff=c-b;assert diff[0]==0
                    tolerance=1e-8+1e-6*np.maximum(b,c);flags=diff>tolerance
                    first=next((i for i,v in enumerate(flags) if v),None)
                    persistent=next((i for i in range(51) if flags[i:].all()),None)
                    series.append(dict(model=model,window=w,phase=ph,region=region,baseline_final=float(b[-1]),candidate_final=float(c[-1]),
                        final_excess=float(diff[-1]),final_energy_percent=100*float(c[-1]/b[-1]-1),
                        first_excess_node=first,first_excess_t=float(grid[first]) if first is not None else None,
                        retrospectively_persistent_node=persistent,retrospectively_persistent_t=float(grid[persistent]) if persistent is not None else None,
                        maximum_excess_node=int(np.argmax(diff)),maximum_excess=float(diff.max()),minimum_excess_node=int(np.argmin(diff)),minimum_excess=float(diff.min())))
                    for start in (0,10,20,30,40):
                        stop=start+10
                        block_rows.append(dict(model=model,window=w,phase=ph,region=region,start_node=start,stop_node=stop,
                            t_start=float(grid[start]),t_stop=float(grid[stop]),baseline_start=float(b[start]),baseline_stop=float(b[stop]),
                            candidate_start=float(c[start]),candidate_stop=float(c[stop]),excess_start=float(diff[start]),excess_stop=float(diff[stop]),
                            excess_change=float(diff[stop]-diff[start]),baseline_energy_change=float(b[stop]-b[start]),candidate_energy_change=float(c[stop]-c[start]),
                            self_term_difference=float(np.sum(cs[start:stop]-bs[start:stop])),alignment_term_difference=float(np.sum(ca[start:stop]-ba[start:stop]))))
    terminal_parity=[]
    for r in previous['actual_output_windows']:
        key=r['model'],r['window'],r['phase'],r['region'];a=energy_lookup[('e9',)+key[1:]][0][-1];b=energy_lookup[key][0][-1]
        for actual,expected in ((a,r['baseline_energy']),(b,r['candidate_energy'])):
            gap=abs(float(actual)-expected);terminal_parity.append(gap);assert gap<1e-12
    assert len(node_rows)==11781 and len(step_rows)==11550 and len(series)==154 and len(block_rows)==770 and len(raw_steps)==1200
    with (OUT/'actual_nodes_v1.npz').open('xb') as f:np.savez_compressed(f,**nodes,solver_grid=grid)
    save('node_energies_v1.json',dict(records=node_rows));save('step_energy_identity_v1.json',dict(records=step_rows));save('raw_step_account_v1.json',dict(records=raw_steps))
    result=dict(status='COMPLETE_SAVED_ACTUAL_STEP_ENERGY_ACCOUNT_NOT_REPAIR',series=series,blocks=block_rows,
        exact_node_reconstruction_scalars=state_checks,exact_node_reconstruction_arrays=state_exact,node_reconstruction_max=state_max,
        step_energy_identity_max=identity_max,raw_update_closure_max=raw_closure_max,terminal_old_metric_checks=len(terminal_parity),terminal_old_metric_max=max(terminal_parity),
        seconds=time.monotonic()-began,model_calls=0,labels_read=0,feature_payload_reads=0,parameter_updates=0,new_sampling=0,queued_actions=[])
    save('step_accumulation_result_v1.json',result)
    for b in bindings:assert binding(b['path'])==b
    assert sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<64<<20
    primary=lambda r:r['model']=='control' and r['window']==3 and r['phase']=='conditioned_interior' and r['region']=='right_arm'
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],primary=[r for r in series if primary(r)],blocks=[r for r in block_rows if primary(r)]),ensure_ascii=False))


if __name__=='__main__':main()
