"""Independent saved-node matrix-log and Decimal energy accounting audit."""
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
OUT=ROOT/'logs/c010_e095_step_accumulation_CPU_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
DEFS=ROOT/'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json');plan=read(OUT/'plan_v1.json')
    result=read(OUT/'step_accumulation_result_v1.json');definitions=read(DEFS)
    for b in plan['inputs']:assert binding(b['path'])==b
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_NODE_AUDIT',
        inputs=[binding(Path(__file__)),binding(OUT/'step_accumulation_result_v1.json'),binding(OUT/'actual_nodes_v1.npz')],
        method='Read saved original stage0 states directly, append actual final output; independently compare all612 node arrays. Matrix log jerk for all11781 energies and11550 exact step identities. Decimal block telescoping and group additivity.',
        physical_absolute=1e-10,physical_relative=1e-9,seconds_cap=120,model_calls=0,labels_read=0,parameter_updates=0,queued_actions=[]))
    with np.load(p['trace']['path'],allow_pickle=False) as z:ref=z['reference_full_state']
    with np.load(p['raw']['path'],allow_pickle=False) as z:rw=np.stack([z[f'reference_window_{i}'][0] for i in range(4)])
    direct={'e9':np.concatenate((ref[:,:,0],rw[:,None]),axis=1)}
    for cap in worker['captures']:
        with np.load(cap['output']['path'],allow_pickle=False) as z:direct[cap['model']]=np.concatenate((z['own_state'][:,:,0],z['own_windows'][:,None]),axis=1)
    with np.load(OUT/'actual_nodes_v1.npz',allow_pickle=False) as z:
        for model in direct:assert np.array_equal(direct[model],z[model])
        grid=z['solver_grid']
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    groups={k:definitions['groups'][k] for k in ('arms','left_arm','right_arm')}
    groups.update({definitions['joint_names'][i]:[i] for i in groups['arms']})
    node_rows=read(OUT/'node_energies_v1.json')['records'];steps=read(OUT/'step_energy_identity_v1.json')['records']
    nlookup={tuple(r[k] for k in ('model','window','phase','region','node')):r['energy'] for r in node_rows}
    slookup={tuple(r[k] for k in ('model','window','phase','region','step')):r for r in steps}
    assert len(nlookup)==11781 and len(slookup)==11550
    energy_checks=0;step_checks=0;physical_max=0.
    def physical(a,b):
        nonlocal physical_max
        gap=abs(float(a)-float(b));physical_max=max(physical_max,gap);assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10),(a,b)
    for model,values in direct.items():
        aa=(values[...,:141]*std+mean).astype(np.float64)
        matrices=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(4,51,34,47,3,3)
        relative=np.swapaxes(matrices[:,:,:-1],-1,-2)@matrices[:,:,1:]
        velocity=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(4,51,33,47,3)
        j=velocity[:,:,2:]-2*velocity[:,:,1:-1]+velocity[:,:,:-2]
        for w in range(4):
            phases=[('cold_committed',slice(0,27))] if w==0 else [('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
            for phase,sl in phases:
                for region,ids in groups.items():
                    a=j[w,:,sl][:,:,ids];energies=np.mean(np.sum(a*a,axis=-1),axis=(-1,-2));d=a[1:]-a[:-1]
                    ss=np.mean(np.sum(d*d,axis=-1),axis=(-1,-2));cross=2*np.mean(np.sum(a[:-1]*d,axis=-1),axis=(-1,-2))
                    for node,e in enumerate(energies):physical(e,nlookup[model,w,phase,region,node]);energy_checks+=1
                    for step in range(50):
                        saved=slookup[model,w,phase,region,step+1]
                        physical(ss[step],saved['jerk_increment_self']);physical(cross[step],saved['jerk_increment_alignment'])
                        physical(energies[step+1]-energies[step],saved['energy_change']);step_checks+=3
        assert time.monotonic()-began<120
    nodes_d=json.loads((OUT/'node_energies_v1.json').read_text('utf8'),parse_float=Decimal)['records']
    steps_d=json.loads((OUT/'step_energy_identity_v1.json').read_text('utf8'),parse_float=Decimal)['records']
    nd={tuple(r[k] for k in ('model','window','phase','region','node')):r['energy'] for r in nodes_d}
    sd={tuple(r[k] for k in ('model','window','phase','region','step')):r for r in steps_d}
    count=0;arithmetic_max=0.
    def verify(a,b):
        nonlocal count,arithmetic_max
        a=float(a);b=float(b);count+=1;arithmetic_max=max(arithmetic_max,abs(a-b));assert math.isclose(a,b,rel_tol=1e-10,abs_tol=2e-11),(a,b)
    with localcontext() as ctx:
        ctx.prec=48
        for r in result['series']:
            key=r['window'],r['phase'],r['region']
            b=[nd[('e9',)+key+(i,)] for i in range(51)];c=[nd[(r['model'],)+key+(i,)] for i in range(51)];d=[a-z for a,z in zip(c,b)]
            for k,v in dict(baseline_final=b[-1],candidate_final=c[-1],final_excess=d[-1],final_energy_percent=100*(c[-1]/b[-1]-1),maximum_excess=max(d),minimum_excess=min(d)).items():verify(r[k],v)
            assert r['maximum_excess_node']==d.index(max(d)) and r['minimum_excess_node']==d.index(min(d))
            flags=[v>Decimal('1e-8')+Decimal('1e-6')*max(a,z) for v,a,z in zip(d,b,c)]
            assert r['first_excess_node']==next((i for i,v in enumerate(flags) if v),None)
            assert r['retrospectively_persistent_node']==next((i for i in range(51) if all(flags[i:])),None)
        for r in result['blocks']:
            key=r['window'],r['phase'],r['region'];a=r['start_node'];b=r['stop_node']
            e0,e1=nd[('e9',)+key+(a,)],nd[('e9',)+key+(b,)];c0,c1=nd[(r['model'],)+key+(a,)],nd[(r['model'],)+key+(b,)]
            values=dict(baseline_start=e0,baseline_stop=e1,candidate_start=c0,candidate_stop=c1,excess_start=c0-e0,excess_stop=c1-e1,
                excess_change=c1-e1-c0+e0,baseline_energy_change=e1-e0,candidate_energy_change=c1-c0)
            for f,label in [('jerk_increment_self','self_term_difference'),('jerk_increment_alignment','alignment_term_difference')]:
                values[label]=sum((sd[(r['model'],)+key+(i,)][f]-sd[('e9',)+key+(i,)][f] for i in range(a+1,b+1)),Decimal(0))
            for tag,value in values.items():verify(r[tag],value)
            verify(r['excess_change'],values['self_term_difference']+values['alignment_term_difference'])
        for model in ('e9','control','low_lr'):
            for w in range(4):
                for phase in (['cold_committed'] if w==0 else ['conditioned_boundary','conditioned_interior']):
                    for node in range(51):
                        for region in ('arms','left_arm','right_arm'):
                            names=[definitions['joint_names'][i] for i in groups[region]]
                            verify(nd[model,w,phase,region,node],sum((nd[model,w,phase,name,node] for name in names),Decimal(0))/len(names))
    # Independently verify every saved raw update/field component scalar.
    raw=read(OUT/'raw_step_account_v1.json')['records'];rl={tuple(r[k] for k in ('model','window','step','region')):r for r in raw}
    old={}
    for cap in p['old_fields']:
        with np.load(cap['output']['path'],allow_pickle=False) as z:old[cap['model']]=z['field']
    raw_count=0
    for cap in worker['captures']:
        model=cap['model']
        with np.load(cap['output']['path'],allow_pickle=False) as z:data={k:z[k] for k in ('field_CC','field_CR','field_RC')}
        for w in range(4):
            start=0 if w==0 else 20
            for step in range(50):
                dt=float(grid[step+1])-float(grid[step]);coef=np.array([1,2,2,1])*dt/6
                rr=old[model][w,step].astype(np.float64);base=old['e9'][w,step].astype(np.float64)
                cc=data['field_CC'][w,step].astype(np.float64);cr=data['field_CR'][w,step].astype(np.float64);rc=data['field_RC'][w,step].astype(np.float64)
                terms={name:np.einsum('s,stf->tf',coef,value) for name,value in dict(M=rr-base,S=cr-rr,H=rc-rr,I=cc-cr-rc+rr).items()}
                actual=(direct[model][w,step+1].astype(np.float64)-direct[model][w,step].astype(np.float64))-(direct['e9'][w,step+1].astype(np.float64)-direct['e9'][w,step].astype(np.float64))
                gap=float(np.max(np.abs(sum(terms.values())[start:30]-actual[start:30])))
                for region in ('arms','left_arm','right_arm'):
                    r=rl[model,w,step+1,region];ids=[3*i+j for i in groups[region] for j in range(3)];a=actual[start:30][:,ids];ac=a-a.mean(0,keepdims=True)
                    verify(r['closure_max'],gap);verify(r['actual_update_difference_RMS'],np.sqrt(np.mean(a*a)));verify(r['actual_update_difference_AC_energy'],np.mean(ac*ac));raw_count+=3
                    for name,value in terms.items():
                        v=value[start:30][:,ids];vc=v-v.mean(0,keepdims=True)
                        for tag,target in [('RMS',np.sqrt(np.mean(v*v))),('AC_RMS',np.sqrt(np.mean(vc*vc))),('signed_AC_inner_product',np.mean(vc*ac))]:verify(r['terms'][name][tag],target);raw_count+=1
        assert time.monotonic()-began<120
    for b in plan['inputs']:assert binding(b['path'])==b
    receipt=dict(status='PASS',saved_node_array_count=612,saved_node_scalar_count=sum(v.size for v in direct.values()),node_byte_equality=True,
        physical_node_energy_checks=energy_checks,physical_step_identity_scalar_checks=step_checks,maximum_physical_absolute_difference=physical_max,
        scalar_aggregation_checks=count,raw_update_scalar_checks=raw_count,maximum_arithmetic_absolute_difference=arithmetic_max,
        seconds=time.monotonic()-began,model_calls=0,labels_read=0,feature_payload_reads=0,parameter_updates=0,new_sampling=0,queued_actions=[])
    save('independent_readback_v1.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
