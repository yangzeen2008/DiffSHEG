"""CPU proposal arithmetic on full real gradient maps and source Adam state.

No model/optimizer construction or step. Auxiliary-only gradient with source
E9 moments is a diagnostic scenario, NOT the complete original CFM update.
"""
from pathlib import Path
import gc,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as p
NS='logs/e295_parameter_adam_projection_20261014';OUT=ROOT/NS
PRIOR='logs/e294_real_activity_pullback_20261014_r2'
SOURCE='assets/probe_e295_parameter_and_adam_projection_v1.py'


def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']


def main():
    started=time.monotonic();previous=load(PRIOR+'/author_review_v1.json')
    real=load(PRIOR+'/worker_result_v1.json');protocol=load(PRIOR+'/protocol_v1.json')
    old=load('logs/e289_reconstruction_local_trial_20261014/worker_result_v1.json')
    old_protocol=load('logs/e289_reconstruction_local_trial_20261014/protocol_v1.json')
    p.require(previous['status']=='REAL_PARAMETER_ACTIVITY_CONTRACTION_DESPITE_OUTPUT_PROJECTION'
              and real['optimizer_updates']==0,'Reviewed actual contraction')
    layout=real['named_layout'];N=real['parameter_coordinates']
    selected={x['label']:x['binding'] for x in real['gradient_maps']}
    checkpoint=next(x for x in protocol['materials'] if x['role']=='checkpoint')
    sources=[p.snapshot(x)['binding'] for x in (SOURCE,
        'assets/probe_development_sampling_source_cost_v7.py',
        '.venv/Lib/site-packages/torch/optim/adam.py',
        '.venv/Lib/site-packages/torch/nn/utils/clip_grad.py')]
    protected=[x['binding'] for x in protocol['protected'] if x['binding']['path'] in
        ('article/thesis_draft.md','article/thesis_draft_2026-10-14_rollout_ablation.md',
         'models/flow_matching.py','models/transformer.py','trainers/ddpm_beat_trainer.py')]
    materials=[selected['projected'],selected['energy'],checkpoint['binding']]
    materials += [p.snapshot(x)['binding'] for x in (PRIOR+'/author_review_v1.json',
        PRIOR+'/worker_result_v1.json','logs/e289_reconstruction_local_trial_20261014/worker_result_v1.json')]
    for b in sources+protected+materials:p.require(p.snapshot(b['path'])['binding']==b,'Bound native arithmetic/input content')
    p.require(not OUT.exists(),'New finite CPU-only namespace');OUT.mkdir()
    norm2=previous['independent_products']['energy_energy']
    pairing=previous['independent_products']['energy_projected']
    mu=max(pairing,0.)/norm2
    plan=dict(status='FROZEN_FULL_PARAMETER_AND_ADAM_DISPLACEMENT_CPU_PROPOSAL',
        source_bindings=sources,protected_bindings=protected,material_bindings=materials,
        scope='Exactly E294 E9 initial/cold/full right-finger constraint; fixed '
              'output-projected auxiliary gradient, NOT original CFM combined gradient',
        parameter_gradient='a=J.T q, c=J.T projected output gradient; '
            'h=c-max(a.dot(c),0)/(a.dot(a))*a, for this one low-activity constraint',
        Adam_scenarios=['source Adam moments with clipped c',
                        'same source moments with clipped h'],
        final_displacement='Given the second proposed signed Adam displacement u, '
            'v=u-min(a.dot(u),0)/(a.dot(a))*a; constraint a.dot(v)>=0',
        coefficients='KKT multipliers only; no fitted loss coefficient or epsilon',
        native_source_Adam_hash=old_protocol['expected_source_Adam_hash'],
        Adam=dict(lr=.0002,beta1=.9,beta2=.999,eps=1e-8,weight_decay=0,
                  amsgrad=False,foreach=False,source_step=1510,proposed_step=1511),
        global_clip=dict(max_norm=.5,denominator_offset=1e-6,
                         norm_rule='CPU torch per-tensor vector norms then stack vector norm'),
        proposal_arithmetic='Native Torch lerp/mul/addcmul/sqrt/div/add/addcdiv on '
            'detached temporary CPU tensors; no optimizer function or actual theta access',
        parameter_tensors=552,parameter_coordinates=N,
        parameter_projection_multiplier=mu,energy_squared_norm=norm2,
        gradient_pairing=pairing,CPU_cooperative_seconds=180,
        CPU_cooperative_RSS_bytes=6<<30,proposal_export_bytes=6<<30,
        pairing_abs=1e-10,pairing_rel=1e-8,
        independent_Adam_coordinate_abs=1e-12,independent_Adam_coordinate_rel=1e-10,
        source_moments_losslessly_promoted_float32_to_float64=True,
        new_parameter_updates=0,GPU=False,model_constructed=False,
        optimizer_constructed=False,optimizer_step_called=False,original_CFM_included=False,
        training_admitted=False,no_finite_step_activity_guarantee=True)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch;import psutil
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'No CUDA initialization')
    process=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-started<180 and peak<=6<<30,'Cooperative CPU budget')
        p.require(sum(x.stat().st_size for x in OUT.glob('*.bin'))<=6<<30,'Separate proposal export cap')
    from assets import probe_development_sampling_source_cost_v7 as hasher
    source=torch.load(str(ROOT/checkpoint['binding']['path']),map_location='cpu',mmap=True,weights_only=True)
    state=source['opt_encoder'];group=state['param_groups'][0];ids=group['params']
    p.require(len(state['param_groups'])==1 and len(ids)==len(state['state'])==len(layout)==552,
              'Complete actual source optimizer topology')
    wanted=dict(lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False)
    p.require(all(group[k]==value for k,value in wanted.items()),'Original source Adam settings')
    before=hasher.nested_tensor_hash(state,torch,check=check)
    p.require(before==plan['native_source_Adam_hash'],'Complete actual source1510 state identity')
    correspondence=old['source_receipts'][0]['parameters']
    maps={key:np.memmap(ROOT/selected[key]['path'],dtype=np.float64,mode='r',shape=(N,))
          for key in ('projected','energy')}
    per_norm_c=[];per_norm_h=[];projected_pairings=[];native_layout=[]
    with (OUT/'parameter_projected_gradient.bin').open('xb') as output:
        for row,reference,pid in zip(layout,correspondence,ids):
            check();moment=state['state'][pid]
            p.require(row['name']==reference['name'] and row['shape']==reference['shape'] and
                      pid==reference['saved_id'],'Named source moment/parameter correspondence')
            p.require(set(moment)=={'step','exp_avg','exp_avg_sq'} and int(moment['step'])==1510
                and all(moment[k].dtype==torch.float32 and list(moment[k].shape)==row['shape']
                        for k in ('exp_avg','exp_avg_sq')),'Source counters, shapes andFloat32 moments')
            s,e=row['offset'],row['offset']+row['count'];c=maps['projected'][s:e];a=maps['energy'][s:e]
            h=np.asarray(c-mu*a,dtype=np.float64)
            p.require(np.isfinite(h).all(),'Finite proposed parameter gradient')
            output.write(memoryview(h).cast('B'))
            per_norm_c.append(torch.linalg.vector_norm(torch.from_numpy(c.copy())))
            per_norm_h.append(torch.linalg.vector_norm(torch.from_numpy(h)))
            projected_pairings.append(float(np.sum(a*h)))
            native_layout.append(dict(**row,saved_id=pid))
        output.flush();os.fsync(output.fileno())
    hnorm=float(torch.linalg.vector_norm(torch.stack(per_norm_h)));cnorm=float(torch.linalg.vector_norm(torch.stack(per_norm_c)))
    coefficients=dict(auxiliary=min(1.,.5/(cnorm+1e-6)),parameter_projected=min(1.,.5/(hnorm+1e-6)))
    hpair=math.fsum(projected_pairings)
    p.require(abs(hpair)<=1e-10,'Full parameter halfspace boundary')
    hmap=np.memmap(OUT/'parameter_projected_gradient.bin',dtype=np.float64,mode='r',shape=(N,))
    bias1=1-.9**1511;bias2sqrt=math.sqrt(1-.999**1511)
    def proposed_delta(gradient,moment,coef):
        # CPU proposals only; all in-place operations are on detached copies.
        g=torch.from_numpy(np.array(gradient,copy=True)).mul_(coef)
        m=moment['exp_avg'].detach().reshape(-1).double().clone()
        v=moment['exp_avg_sq'].detach().reshape(-1).double().clone()
        p.require(torch.isfinite(m).all() and torch.isfinite(v).all() and (v>=0).all(),'Finite positive source variance')
        m.lerp_(g,1-.9);v.mul_(.999).addcmul_(g,g,value=1-.999)
        denom=v.sqrt().div_(bias2sqrt).add_(1e-8)
        delta=torch.zeros_like(m).addcdiv_(m,denom,value=-.0002/bias1)
        p.require(torch.isfinite(delta).all(),'Finite signed proposed Adam displacement')
        return delta.numpy().copy()
    summary_terms={label:[] for label in ('auxiliary_Adam','parameter_projected_Adam')}
    norms={label:[] for label in summary_terms};rows=[]
    with (OUT/'auxiliary_Adam_displacement.bin').open('xb') as first,(OUT/'parameter_projected_Adam_displacement.bin').open('xb') as second:
        for row in native_layout:
            check();s,e=row['offset'],row['offset']+row['count'];moment=state['state'][row['saved_id']]
            a=maps['energy'][s:e]
            data={}
            for label,gradient,coef,output in (
                ('auxiliary_Adam',maps['projected'][s:e],coefficients['auxiliary'],first),
                ('parameter_projected_Adam',hmap[s:e],coefficients['parameter_projected'],second)):
                delta=proposed_delta(gradient,moment,coef)
                output.write(memoryview(delta).cast('B'))
                pairing=float(np.sum(a*delta));square=float(np.sum(delta*delta))
                summary_terms[label].append(pairing);norms[label].append(square)
                data[label]=dict(activity_pairing=pairing,displacement_squared_norm=square)
            rows.append(dict(name=row['name'],shape=row['shape'],coordinates=row['count'],proposals=data))
        for output in (first,second):output.flush();os.fsync(output.fileno())
    pairings={key:math.fsum(value) for key,value in summary_terms.items()}
    squares={key:math.fsum(value) for key,value in norms.items()}
    eta=min(pairings['parameter_projected_Adam'],0.)/norm2
    umap=np.memmap(OUT/'parameter_projected_Adam_displacement.bin',dtype=np.float64,mode='r',shape=(N,))
    final_terms=[];final_squares=[];change_squares=[]
    with (OUT/'final_projected_displacement.bin').open('xb') as output:
        for row in native_layout:
            check();s,e=row['offset'],row['offset']+row['count'];a=maps['energy'][s:e];u=umap[s:e]
            final=np.asarray(u-eta*a,dtype=np.float64)
            p.require(np.isfinite(final).all(),'Finite final constraint proposal')
            output.write(memoryview(final).cast('B'))
            final_terms.append(float(np.sum(a*final)));final_squares.append(float(np.sum(final*final)))
            change_squares.append(float(np.sum((final-u)**2)))
        output.flush();os.fsync(output.fileno())
    final_pairing=math.fsum(final_terms)
    p.require(final_pairing>=-1e-10,'Final proposed displacement satisfies one halfspace')
    after=hasher.nested_tensor_hash(state,torch,check=check)
    p.require(after==before and all(int(x['step'])==1510 for x in state['state'].values()),'Full source moments/counters unchanged')
    for value in list(maps.values())+[hmap,umap]:value._mmap.close()
    del maps,hmap,umap,source,state;gc.collect()
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No model or CUDA')
    for b in sources+protected+materials:p.require(p.snapshot(b['path'])['binding']==b,'Original files/production/theses unchanged')
    check()
    proposals=[p.snapshot(NS+'/'+name)['binding'] for name in ('parameter_projected_gradient.bin',
        'auxiliary_Adam_displacement.bin','parameter_projected_Adam_displacement.bin','final_projected_displacement.bin')]
    result=dict(status='CPU_PARAMETER_AND_SOURCE_ADAM_PROPOSALS_COMPLETE_NO_UPDATES',
        plan_binding=plan_binding,proposal_bindings=proposals,named_layout=native_layout,
        per_parameter_proposal_rows=rows,parameter_projection_multiplier=mu,
        parameter_gradient_pairing_before=pairing,parameter_gradient_pairing_after=hpair,
        gradient_norms=dict(auxiliary=cnorm,parameter_projected=hnorm),clip_coefficients=coefficients,
        source_Adam_activity_pairings=pairings,proposed_displacement_squared_norms=squares,
        final_displacement_projection_multiplier=eta,
        final_displacement_projection_active=eta<0,final_displacement_activity_pairing=final_pairing,
        final_displacement_squared_norm=math.fsum(final_squares),
        final_correction_squared_norm=math.fsum(change_squares),
        source_Adam_hash_before=before,source_Adam_hash_after=after,source_step=1510,
        proposed_step=1511,proposed_only_not_committed=True,
        wall_seconds=time.monotonic()-started,observed_RSS_bytes=peak,
        CPU_cooperative_budget_NOT_native_stop_proof=True,parameter_coordinates=N,
        new_actual_updates=0,cumulative_prior_actual_updates=6,original_CFM_included=False,
        GPU=False,model_loaded=False,optimizer_step_called=False,training_admitted=False,
        quality='NOT_EVALUATED',independent_reviewer=False,
        scope='Full real parameter and source moment proposal arithmetic for one seen '
              'constraint and an auxiliary-only input gradient. No joint CFM direction, '
              'model displacement, finite-step activity guarantee or other-group quality.')
    print(json.dumps(dict(status=result['status'],parameter_pairing_before=pairing,
        parameter_pairing_after=hpair,Adam_pairings=pairings,final_pairing=final_pairing,
        final_projection_active=eta<0,seconds=result['wall_seconds'],
        binding=save('proposal_review_v1.json',result))))


if __name__=='__main__':main()
