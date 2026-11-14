"""Independent quaternion FK and unordered-pair Gram readback, saved CPU data."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_e095_world_path_CPU_20261102'
MODELS = ('e9','control','low_lr')
HANDS = ('LeftHand','RightHand')
SPANS = [(0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30)]


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p = Path(p)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not (OUT/'audit_plan_v1.json').exists()
    began = time.monotonic()
    write('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_FULL_NODE_QUATERNION_READBACK',
        inputs=[binding(Path(__file__)),binding(OUT/'world_path_arrays_v1.npz'),binding(OUT/'geometry_definition_v1.json'),
                binding(OUT/'world_path_result_v1.json'),binding(OUT/'all24_gap_summaries_v1.json')],
        method='Own rotvec-to-quaternion and Hamilton FK for all612 saved window/node states; all unordered10-frame bone-pair differences for Gram; all scalar gaps/chunks read back',
        no_label_payload_reads=True,new_model_calls=0,new_sampling=0,parameter_updates=0))
    import numpy as np
    plan = read(OUT/'plan_v1.json')
    for b in plan['inputs']:
        assert binding(b['path']) == b
    d = read(OUT/'geometry_definition_v1.json')
    source,paths = d['source'],d['hand_paths']
    mean,std = np.asarray(d['mean']),np.asarray(d['std'])
    arrays = np.load(OUT/'world_path_arrays_v1.npz',allow_pickle=False)
    nodes = np.load(ROOT/'logs/c010_e095_step_accumulation_CPU_20261102/actual_nodes_v1.npz',allow_pickle=False)
    C = np.asarray(d['basis'])
    def multiply(q,r):
        a,b = q[...,:3],r[...,:3]
        return np.concatenate((q[...,3:]*b+r[...,3:]*a+np.cross(a,b),
                               q[...,3:]*r[...,3:]-np.sum(a*b,axis=-1,keepdims=True)),axis=-1)
    def rotate(q,v):
        return v+2*np.cross(q[...,:3],np.cross(q[...,:3],v)+q[...,3:]*v)
    physical_checks,physical_max = 0,0.
    for mi,model in enumerate(MODELS):
        for w in range(4):
            aa=(nodes[model][w].astype(np.float64)[...,:141]*std+mean).reshape(-1,47,3)
            theta=np.linalg.norm(aa,axis=-1,keepdims=True)
            q=np.concatenate((aa*(.5*np.sinc(theta/(2*np.pi))),np.cos(theta/2)),axis=-1)
            local=np.zeros((len(aa),len(source['nodes']),4));local[...,3]=1
            local[:,source['joint_nodes']]=q
            world=np.empty_like(local)
            p=np.zeros((len(aa),len(source['nodes']),3));bone=np.zeros_like(p)
            for ni,node in enumerate(source['nodes']):
                parent=node['parent']
                if parent<0:
                    world[:,ni]=local[:,ni]
                else:
                    world[:,ni]=multiply(world[:,parent],local[:,ni])
                    bone[:,ni]=rotate(world[:,parent],np.asarray(node['offset'])/100)
                    p[:,ni]=p[:,parent]+bone[:,ni]
            for hi,path in enumerate(paths):
                for actual,expected in (((p[:,path[-1]]@C.T).reshape(51,34,3),arrays['hand_positions'][mi,w,:,:,hi]),
                                        ((bone[:,path]@C.T).reshape(51,34,8,3),arrays['hand_bones'][mi,w,:,:,hi])):
                    delta=float(np.max(np.abs(actual-expected)))
                    assert delta<1e-12,delta
                    physical_max=max(physical_max,delta);physical_checks+=actual.size
    grams=arrays['gram'];energies=arrays['energy'];bones=arrays['hand_bones'];positions=arrays['hand_positions']
    ii,jj=np.triu_indices(10,1)
    gram_checks,gram_max=0,0.
    energy_checks,energy_max=0,0.
    for mi in range(3):
        for si,(w,a,b) in enumerate(SPANS):
            for hi in range(2):
                v=bones[mi,w,:,a:b,hi]
                dv=v[:,ii]-v[:,jj]
                g=np.einsum('spix,spjx->sij',dv,dv)/45*10000
                error=float(np.max(np.abs(g-grams[mi,si,:,hi])))
                assert error<1e-8,error
                gram_max=max(gram_max,error);gram_checks+=g.size
                p=positions[mi,w,:,a:b,hi];dp=p[:,ii]-p[:,jj]
                pair=np.mean(np.sum(dp*dp,axis=-1),axis=1)*10000
                diagonal=np.trace(g,axis1=1,axis2=2);cross=g.sum(axis=(1,2))-diagonal
                vals=np.stack((diagonal,cross,pair),axis=-1)
                error=float(np.max(np.abs(vals-energies[mi,si,:,hi])))
                assert error<1e-8,error
                energy_max=max(energy_max,error);energy_checks+=vals.size
    arithmetic_checks=0
    summaries=read(OUT/'all24_gap_summaries_v1.json')['records']
    for r in summaries:
        mi=MODELS.index(r['model']);si=r['global_start']//10;hi=HANDS.index(r['hand'])
        gap=energies[mi,si,:,hi]-energies[0,si,:,hi]
        for point in r['fixed_node_gaps']:
            for k,j in (('diagonal_cm2',0),('cross_cm2',1),('total_cm2',2)):
                assert abs(point[k]-float(gap[point['node'],j]))<1e-10;arithmetic_checks+=1
        for block in r['all_five_step_chunks']:
            a,b=block['first_step']-1,block['last_step']
            for k,j in (('delta_diagonal_cm2',0),('delta_cross_cm2',1),('delta_total_cm2',2)):
                assert abs(block[k]-float(gap[b,j]-gap[a,j]))<1e-10;arithmetic_checks+=1
        sign=np.sign(gap[-1,2])
        persistent=next((k for k in range(51) if all(v*sign>0 for v in gap[k:,2])),None) if sign else None
        assert persistent==r['first_persistent_endpoint_sign_node'];arithmetic_checks+=1
        assert abs(sum(x['delta_total_cm2'] for x in r['all_five_step_chunks'])-(gap[-1,2]-gap[0,2]))<1e-9;arithmetic_checks+=1
    result=dict(status='PASS_ALL_SAVED_NODES_WORLD_GEOMETRY_NOT_MODEL_OR_QUALITY_EVIDENCE',
        quaternion_FK_scalar_checks=physical_checks,quaternion_FK_max_meters=physical_max,
        unordered_pair_Gram_scalar_checks=gram_checks,Gram_max_difference_cm2=gram_max,
        energy_scalar_checks=energy_checks,energy_max_difference_cm2=energy_max,
        summary_arithmetic_checks=arithmetic_checks,total_scalar_and_arithmetic_checks=physical_checks+gram_checks+energy_checks+arithmetic_checks,
        new_model_calls=0,new_sampling=0,parameter_updates=0,new_metric_producer_calls=0,label_payload_reads=0,
        seconds=time.monotonic()-began,old_quality_STOP=True,queued_actions=[])
    write('independent_readback_v1.json',result)
    print(json.dumps(result,ensure_ascii=False))
    print(json.dumps([dict(model=r['model'],hand=r['hand'],span=str(r['global_start'])+':'+str(r['global_stop']),
        final_gap=r['final_energy_gap_cm2'],persistent=r['first_persistent_endpoint_sign_node'],last10=r['all_five_step_chunks'][-1]['delta_total_cm2'])
        for r in summaries],ensure_ascii=False))


if __name__=='__main__':
    main()
