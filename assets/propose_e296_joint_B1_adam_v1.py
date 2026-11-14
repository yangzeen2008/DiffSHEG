"""Full original CFM + frozen centered B1 auxiliary Adam proposal, no step.

Streaming native Tensor arithmetic and independent NumPy parity. Only the
preselected low-activity B1 right-finger halfspace is constrained at the end.
"""
from pathlib import Path
import gc,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as p
GPU_NS='logs/e296_original_cfm_B1_20261014'
NS='logs/e296_joint_B1_proposal_20261014';OUT=ROOT/NS
SOURCE='assets/propose_e296_joint_B1_adam_v1.py'


def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']


def main():
    started=time.monotonic();r=load(GPU_NS+'/worker_result_v1.json');review=load(GPU_NS+'/author_review_v1.json')
    protocol=load(GPU_NS+'/protocol_v1.json')
    p.require(review['status']=='PASS_REAL_CFM_B1_FULL_MAPS_AND_FRESH_PHYSICAL_COTANGENTS','Actual CFM/B1 maps reviewed')
    paths={x['label']:x['binding']['path'] for x in r['gradient_maps']}
    checkpoint=next(x['binding'] for x in protocol['materials'] if x['role']=='checkpoint')
    old=load('logs/e289_reconstruction_local_trial_20261014/protocol_v1.json')
    sources=[p.snapshot(x)['binding'] for x in (SOURCE,'assets/probe_development_sampling_source_cost_v7.py',
        '.venv/Lib/site-packages/torch/optim/adam.py','.venv/Lib/site-packages/torch/nn/utils/clip_grad.py')]
    inputs=[x['binding'] for x in r['gradient_maps']]+[checkpoint,
        p.snapshot(GPU_NS+'/worker_result_v1.json')['binding'],p.snapshot(GPU_NS+'/author_review_v1.json')['binding']]
    protected=[x['binding'] for x in protocol['protected'] if x['binding']['path'].startswith(('article/','models/','trainers/'))]
    for b in sources+inputs+protected:p.require(p.snapshot(b['path'])['binding']==b,'Input/source content fixed')
    p.require(not OUT.exists(),'One finite joint CPU proposal namespace');OUT.mkdir()
    coefficient=protocol['auxiliary_coefficient'];p.require(coefficient==.125,'No coefficient choice after GPU results')
    active=review['B1_low_activity_constraint_active'];N=r['parameter_coordinates'];layout=r['named_layout']
    plan=dict(status='FROZEN_ORIGINAL_CFM_B1_JOINT_ADAM_PROPOSAL',source_bindings=sources,
        material_bindings=inputs,protected_bindings=protected,
        original_CFM_map=paths['original_CFM'],B1_auxiliary_map=paths['B1_centered_auxiliary'],
        B1_energy_map=paths['B1_right_fingers_energy'],joint_coefficient=coefficient,
        source_Adam_hash=old['expected_source_Adam_hash'],source_step=1510,proposed_step=1511,
        global_clip=.5,clip_denominator_offset=1e-6,lr=.0002,betas=[.9,.999],eps=1e-8,
        final_rule='If B1 P<G and a.dot(u_joint)<0: v=u_joint-(a.dot(u_joint)/a.dot(a))*a; otherwise unchanged',
        physical_constraint_active=active,finite_step_guarantee=False,
        proposed_directions=['original_CFM_only','original_CFM_plus_0.125_B1_auxiliary','final_displacement_projection'],
        CPU_cooperative_seconds=180,CPU_cooperative_RSS_bytes=6<<30,export_cap_bytes=4<<30,
        independent_coordinate_abs=1e-12,independent_coordinate_rel=1e-10,
        proposal_dot_abs=1e-10,proposal_dot_rel=1e-8,parameter_coordinates=N,
        parameter_tensors=552,GPU=False,new_model_updates=0,optimizer_step_called=False,
        training_admitted=False,source_B0_gradient_NOT_used_for_B1_constraint=True)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch;import psutil
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU only')
    peak=0;process=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-started<180 and peak<=6<<30,'CPU cooperative budget')
        p.require(sum(x.stat().st_size for x in OUT.glob('*.bin'))<=4<<30,'Proposal map cap')
    def handles():return {key:(ROOT/path).open('rb') for key,path in paths.items()}
    def close(files):
        for f in files.values():f.close()
    def read(files,count):
        values={key:np.fromfile(f,dtype=np.float64,count=count) for key,f in files.items()}
        p.require(all(x.size==count and np.isfinite(x).all() for x in values.values()),'All native gradient coordinates finite')
        return values['original_CFM'],values['B1_centered_auxiliary'],values['B1_right_fingers_energy']
    norms={key:[] for key in ('CFM','joint')};qnorms=[];files=handles()
    try:
        for row in layout:
            budget();f,g,a=read(files,row['count']);h=f+coefficient*g
            norms['CFM'].append(torch.linalg.vector_norm(torch.from_numpy(f)))
            norms['joint'].append(torch.linalg.vector_norm(torch.from_numpy(h)))
            qnorms.append(float(np.sum(a*a)))
    finally:close(files)
    gradient_norms={key:float(torch.linalg.vector_norm(torch.stack(values))) for key,values in norms.items()}
    coefs={key:min(1.,.5/(value+1e-6)) for key,value in gradient_norms.items()}
    qnorm2=math.fsum(qnorms);p.require(qnorm2>0,'Nonzero current B1 physical constraint gradient')
    from assets import probe_development_sampling_source_cost_v7 as hasher
    source=torch.load(str(ROOT/checkpoint['path']),map_location='cpu',mmap=True,weights_only=True)
    state=source['opt_encoder'];group=state['param_groups'][0];ids=group['params']
    before=hasher.nested_tensor_hash(state,torch,check=budget)
    p.require(before==plan['source_Adam_hash'] and len(ids)==len(layout)==len(state['state'])==552,'Complete actual source optimizer state')
    p.require(all(group[k]==v for k,v in dict(lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False).items())
              and not group.get('maximize') and not group.get('capturable') and not group.get('differentiable'),'Original Adam formula settings')
    references=load('logs/e289_reconstruction_local_trial_20261014/worker_result_v1.json')['source_receipts'][0]['parameters']
    bias1=1-.9**1511;bias2=math.sqrt(1-.999**1511)
    def delta(gradient,moment,clip):
        grad=torch.from_numpy(np.array(gradient,copy=True)).mul_(clip)
        m=moment['exp_avg'].reshape(-1).double().clone();v=moment['exp_avg_sq'].reshape(-1).double().clone()
        p.require(torch.isfinite(m).all() and torch.isfinite(v).all() and (v>=0).all(),'Finite source moments')
        m.lerp_(grad,1-.9);v.mul_(.999).addcmul_(grad,grad,value=1-.999)
        denom=v.sqrt().div_(bias2).add_(1e-8)
        return torch.zeros_like(m).addcdiv_(m,denom,value=-.0002/bias1).numpy().copy()
    pairings={label:{key:[] for key in ('activity','CFM_loss','joint_loss','squared_norm')} for label in ('CFM','joint')}
    errors=dict(CFM=0.,joint=0.);over=dict(CFM=0,joint=0);rows=[];files=handles()
    try:
        with (OUT/'CFM_only_displacement.bin').open('xb') as of,(OUT/'joint_B1_displacement.bin').open('xb') as oj:
            for row,reference,pid in zip(layout,references,ids):
                budget();p.require(row['name']==reference['name'] and row['shape']==reference['shape'] and pid==reference['saved_id'],'Source moment topology')
                moment=state['state'][pid];p.require(int(moment['step'])==1510,'All source counters1510')
                f,g,a=read(files,row['count']);h=f+coefficient*g;m0=moment['exp_avg'].numpy().reshape(-1).astype(np.float64);v0=moment['exp_avg_sq'].numpy().reshape(-1).astype(np.float64)
                local={}
                for label,gradient,out in (('CFM',f,of),('joint',h,oj)):
                    u=delta(gradient,moment,coefs[label]);p.require(np.isfinite(u).all(),'Finite proposed native Adam displacement')
                    out.write(memoryview(u).cast('B'))
                    c=gradient*coefs[label];expected=(-.0002/bias1)*(.9*m0+(1-.9)*c)/(np.sqrt(.999*v0+(1-.999)*c*c)/bias2+1e-8)
                    diff=np.abs(u-expected);errors[label]=max(errors[label],float(diff.max()))
                    over[label]+=int(np.count_nonzero(diff>1e-12+1e-10*np.abs(expected)))
                    local[label]={key:float(np.sum(x*y)) for key,x,y in
                        [('activity',a,u),('CFM_loss',f,u),('joint_loss',h,u),('squared_norm',u,u)]}
                    for key,value in local[label].items():pairings[label][key].append(value)
                rows.append(dict(name=row['name'],shape=row['shape'],coordinates=row['count'],proposal_products=local))
            for out in (of,oj):out.flush();os.fsync(out.fileno())
    finally:close(files)
    p.require(not any(over.values()),'Both312M native proposal coordinates match independent NumPy')
    products={label:{key:math.fsum(value) for key,value in fields.items()} for label,fields in pairings.items()}
    eta=min(products['joint']['activity'],0.)/qnorm2 if active else 0.
    final={key:[] for key in ('activity','CFM_loss','joint_loss','squared_norm','correction_squared_norm')};files=handles()
    try:
        with (OUT/'joint_B1_displacement.bin').open('rb') as uf,(OUT/'final_B1_displacement.bin').open('xb') as output:
            for start in range(0,N,65536):
                budget();count=min(65536,N-start);f,g,a=read(files,count);h=f+coefficient*g
                u=np.fromfile(uf,dtype=np.float64,count=count);v=u-eta*a
                p.require(v.size==count and np.isfinite(v).all(),'Complete finite final map')
                output.write(memoryview(v).cast('B'))
                for key,x,y in [('activity',a,v),('CFM_loss',f,v),('joint_loss',h,v),('squared_norm',v,v),('correction_squared_norm',v-u,v-u)]:
                    final[key].append(float(np.sum(x*y)))
            output.flush();os.fsync(output.fileno());p.require(output.tell()==N*8,'Complete final coordinate map')
    finally:close(files)
    final={key:math.fsum(value) for key,value in final.items()}
    if active:p.require(final['activity']>=-1e-10,'B1 one-constraint final feasibility')
    after=hasher.nested_tensor_hash(state,torch,check=budget)
    p.require(after==before and all(int(x['step'])==1510 for x in state['state'].values()),'Source full moments/counters unchanged')
    for b in sources+inputs+protected:p.require(p.snapshot(b['path'])['binding']==b,'All source/material/protected files unchanged')
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model/CUDA in CPU proposal')
    budget()
    status=('B1_SINGLE_ACTIVITY_AND_CFM_JOINT_DESCENT_DIRECTION_ONLY' if active and final['activity']>=-1e-10
            and final['CFM_loss']<=1e-10 and final['joint_loss']<=1e-10 else
            'B1_ACTIVITY_FEASIBLE_BUT_LOSS_DIRECTION_CONFLICT' if active else 'B1_PRESELECTED_LOW_ACTIVITY_CONSTRAINT_INACTIVE')
    result=dict(status=status,plan_binding=plan_binding,source_binding=p.snapshot(SOURCE)['binding'],
        gradient_norms=gradient_norms,global_clip_coefficients=coefs,proposal_products=products,
        final_products=final,final_projection_multiplier=eta,final_projection_active=eta<0,
        B1_physical_constraint_active=active,B1_objective=r['B1_objective'],auxiliary_coefficient=coefficient,
        source_Adam_hash_before=before,source_Adam_hash_after=after,source_step=1510,
        proposed_step_NOT_committed=1511,independent_Adam_max_errors=errors,independent_Adam_over_tolerance=over,
        native_Adam_coordinates_checked=2*N,parameter_rows=rows,
        proposal_bindings=[p.snapshot(NS+'/'+name)['binding'] for name in
            ('CFM_only_displacement.bin','joint_B1_displacement.bin','final_B1_displacement.bin')],
        wall_seconds=time.monotonic()-started,observed_RSS_bytes=peak,cooperative_budget_NOT_native_stop_proof=True,
        original_CFM_included=True,original_B1_state_used=True,old_B0_energy_gradient_used=False,
        actual_updates=0,cumulative_prior_actual_updates=6,GPU=False,model_loaded=False,
        optimizer_step_called=False,training_admitted=False,quality='NOT_EVALUATED',independent_reviewer=False,
        scope='One seen E9 cold/full/right-finger constraint at actual post-CFM B1. '
              'Proposed displacement only; no finite-step inference, multi-group protection '
              'or new learning/quality claim. OriginalCFM gradient is train B0, B1 activity '
              'gradient is eval with fixed actual committed B1, matching the sequential lifecycle.')
    print(json.dumps(dict(status=status,products=products,final=final,projection_active=eta<0,
        binding=save('proposal_review_v1.json',result))))


if __name__=='__main__':main()
