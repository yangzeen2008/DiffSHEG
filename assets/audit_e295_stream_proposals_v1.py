"""Stream-review completed CPU proposals and finish only the final displacement.

The prior run's incomplete final file stays failed/untouched. No Adam proposal
is recomputed using Torch; full native proposal maps get an independent NumPy
formula review. The new final map is generated with bounded stream buffers.
"""
from pathlib import Path
import gc,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as p
OLD='logs/e295_parameter_adam_projection_20261014'
NS='logs/e295_stream_proposal_review_20261014';OUT=ROOT/NS
SOURCE='assets/audit_e295_stream_proposals_v1.py'


def load(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return p.snapshot(NS+'/'+name)['binding']


def main():
    started=time.monotonic();old=load(OLD+'/offline_plan_v1.json')
    real=load('logs/e294_real_activity_pullback_20261014_r2/worker_result_v1.json')
    p.require(not (ROOT/OLD/'proposal_review_v1.json').exists(),'Prior CPU run remained incomplete')
    N=real['parameter_coordinates'];layout=real['named_layout']
    paths=dict(a=next(x['binding']['path'] for x in real['gradient_maps'] if x['label']=='energy'),
        c=next(x['binding']['path'] for x in real['gradient_maps'] if x['label']=='projected'),
        h=OLD+'/parameter_projected_gradient.bin',uA=OLD+'/auxiliary_Adam_displacement.bin',
        uB=OLD+'/parameter_projected_Adam_displacement.bin')
    inputs=[p.snapshot(path)['binding'] for path in paths.values()]
    p.require(all(x['bytes']==N*8 for x in inputs),'Only complete native proposals admitted')
    partial=p.snapshot(OLD+'/final_projected_displacement.bin')['binding']
    p.require(partial['bytes']<N*8,'Incomplete final is not a complete result')
    p.require(not (ROOT/OLD/'failure_fact_v1.json').exists(),'Record the original failed CPU terminal')
    fact=dict(status='FAIL_CPU_PROPOSAL_FINAL_PHASE_BUDGET',error='Cooperative CPU budget',
        source='assets/probe_e295_parameter_and_adam_projection_v1.py',
        completed_bindings=inputs[2:],incomplete_final_binding=partial,
        observed_RSS_peak_NOT_exported=True,reported_budget_RSS_bytes=6<<30,
        proposal_review_NOT_written=True,new_updates=0,GPU=False,
        scope='Original main stopped at final projection budget check. Complete '
              'proposal maps need independent review; partial final stays invalid. '
              'Separate stream review does not rerun source Adam proposal arithmetic.')
    with (ROOT/OLD/'failure_fact_v1.json').open('x',encoding='utf8') as f:
        json.dump(fact,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    protected=old['protected_bindings']+old['source_bindings']+old['material_bindings']
    protected += [p.snapshot(OLD+'/'+x)['binding'] for x in ('offline_plan_v1.json','failure_fact_v1.json')]+[partial]
    for b in protected:p.require(p.snapshot(b['path'])['binding']==b,'Preserve old inputs/source/failure')
    OUT.mkdir();source=p.snapshot(SOURCE)['binding']
    plan=dict(status='FROZEN_STREAM_NATIVE_PROPOSAL_REVIEW_AND_FINAL_HALFSPACE',
        source_binding=source,input_bindings=inputs,protected_bindings=protected,
        old_plan_binding=p.snapshot(OLD+'/offline_plan_v1.json')['binding'],
        selected_constraint='E294 E9 cold/full right_fingers only',block_coordinates=65536,
        parameter_coordinates=N,independent_formula='m1=.9m0+(1-.9)g; '
            'v1=.999v0+(1-.999)g^2; u=-(lr/bias1)*m1/(sqrt(v1)/sqrt(bias2)+eps)',
        norm_formula='Streaming squared norm and math.fsum; compare native CPU proposals '
                     'within original coordinate tolerances, no bit-exact GPU claim',
        final_formula='uB-min(a.dot(uB),0)/(a.dot(a))*a',
        CPU_cooperative_seconds=180,CPU_cooperative_RSS_bytes=6<<30,
        new_export_cap_bytes=2<<30,paired_scalar_abs=1e-10,paired_scalar_rel=1e-8,
        coordinate_abs=1e-12,coordinate_rel=1e-10,original_CFM_included=False,
        optimizer_step_called=False,new_updates=0,GPU=False,training_admitted=False)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        p.require(time.monotonic()-started<180 and peak<=6<<30,'Stream CPU budget')
    def open_inputs():return {key:(ROOT/path).open('rb') for key,path in paths.items()}
    def read_block(handles,count):
        arrays={k:np.fromfile(f,dtype=np.float64,count=count) for k,f in handles.items()}
        p.require(all(x.size==count and np.isfinite(x).all() for x in arrays.values()),'Complete finite stream block')
        return arrays
    def close_inputs(handles):
        for f in handles.values():f.close()
    terms={key:[] for key in ('aa','ac','ah','cc','hh','a_uA','a_uB','uA2','uB2')}
    handles=open_inputs();projection_error=0.
    try:
        for start in range(0,N,65536):
            budget();b=read_block(handles,min(65536,N-start));a,c,h,uA,uB=[b[k] for k in ('a','c','h','uA','uB')]
            expected=c-old['parameter_projection_multiplier']*a
            projection_error=max(projection_error,float(np.max(np.abs(h-expected))))
            p.require(projection_error<1e-12,'Full native parameter projection coordinates')
            for key,x,y in [('aa',a,a),('ac',a,c),('ah',a,h),('cc',c,c),('hh',h,h),
                            ('a_uA',a,uA),('a_uB',a,uB),('uA2',uA,uA),('uB2',uB,uB)]:
                terms[key].append(float(np.sum(x*y,dtype=np.float64)))
        p.require(all(f.read(1)==b'' for f in handles.values()),'Exact file ends')
    finally:close_inputs(handles)
    sums={key:math.fsum(value) for key,value in terms.items()}
    p.require(abs(sums['ah'])<1e-10,'Native parameter projection satisfies one halfspace')
    p.require(math.isclose(sums['aa'],old['energy_squared_norm'],rel_tol=1e-8,abs_tol=1e-10)
              and math.isclose(sums['ac'],old['gradient_pairing'],rel_tol=1e-8,abs_tol=1e-10),'Exact real input scalar provenance')
    coefs=dict(uA=min(1.,.5/(math.sqrt(sums['cc'])+1e-6)),
               uB=min(1.,.5/(math.sqrt(sums['hh'])+1e-6)))
    save('stream_parameter_review_v1.json',dict(status='PASS_ALL_NATIVE_GRADIENT_AND_ADAM_MAPS_FINITE',
        sums=sums,clip_coefficients=coefs,parameter_projection_max_error=projection_error))
    import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU only')
    from assets import probe_development_sampling_source_cost_v7 as hasher
    checkpoint=next(b for b in old['material_bindings'] if b['path'].endswith('ckpt_e009.tar'))
    ckpt=torch.load(str(ROOT/checkpoint['path']),map_location='cpu',mmap=True,weights_only=True)
    state=ckpt['opt_encoder'];group=state['param_groups'][0];ids=group['params']
    source_hash=hasher.nested_tensor_hash(state,torch,check=budget)
    p.require(source_hash==old['native_source_Adam_hash'],'Complete real source Adam state1510')
    p.require(len(ids)==len(state['state'])==len(layout)==552 and all(group[k]==v for k,v in
        dict(lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False).items()),'Original actual source settings')
    handles=open_inputs();rows=[];error_max=dict(uA=0.,uB=0.);bad=dict(uA=0,uB=0)
    bias1=1-.9**1511;bias2=math.sqrt(1-.999**1511)
    correspondence=load('logs/e289_reconstruction_local_trial_20261014/worker_result_v1.json')['source_receipts'][0]['parameters']
    try:
        for row,reference,pid in zip(layout,correspondence,ids):
            budget();moment=state['state'][pid]
            p.require(row['name']==reference['name'] and row['shape']==reference['shape'] and pid==reference['saved_id'],'Full saved moment correspondence')
            p.require(int(moment['step'])==1510 and set(moment)=={'step','exp_avg','exp_avg_sq'} and
                all(x.dtype==torch.float32 and list(x.shape)==row['shape'] and torch.isfinite(x).all()
                    for x in (moment['exp_avg'],moment['exp_avg_sq'])),'Real source shapes/dtypes/counters')
            m0=moment['exp_avg'].numpy().reshape(-1);v0=moment['exp_avg_sq'].numpy().reshape(-1)
            local=dict(uA=0.,uB=0.)
            for start in range(0,row['count'],65536):
                count=min(65536,row['count']-start);b=read_block(handles,count)
                m=m0[start:start+count].astype(np.float64);v=v0[start:start+count].astype(np.float64)
                p.require((v>=0).all(),'Nonnegative source second moments')
                for label,key in (('uA','c'),('uB','h')):
                    g=b[key]*coefs[label]
                    new_m=.9*m+(1-.9)*g;new_v=.999*v+(1-.999)*g*g
                    expected=(-.0002/bias1)*new_m/(np.sqrt(new_v)/bias2+1e-8)
                    diff=np.abs(expected-b[label]);maximum=float(diff.max())
                    local[label]=max(local[label],maximum);error_max[label]=max(error_max[label],maximum)
                    bad[label]+=int(np.count_nonzero(diff>1e-12+1e-10*np.abs(expected)))
            rows.append(dict(name=row['name'],shape=row['shape'],coordinates=row['count'],
                independent_Adam_max_abs_error=local,source_step=1510))
        p.require(all(f.read(1)==b'' for f in handles.values()),'Full independent formula coverage')
    finally:close_inputs(handles)
    p.require(not any(bad.values()),'All312084448 native Adam proposal coordinates match other implementation')
    after=hasher.nested_tensor_hash(state,torch,check=budget)
    p.require(after==source_hash and all(int(x['step'])==1510 for x in state['state'].values()),'Source moments/counters unchanged')
    del ckpt,state,m0,v0,moment,m,v,b,new_m,new_v,g,expected;gc.collect()
    eta=min(sums['a_uB'],0.)/sums['aa'];final_terms=[];final_norm=[];correction_norm=[]
    with (ROOT/paths['a']).open('rb') as af,(ROOT/paths['uB']).open('rb') as uf,(OUT/'final_projected_displacement.bin').open('xb') as output:
        for start in range(0,N,65536):
            budget();count=min(65536,N-start)
            a=np.fromfile(af,dtype=np.float64,count=count);u=np.fromfile(uf,dtype=np.float64,count=count)
            final=u-eta*a;p.require(final.size==count and np.isfinite(final).all(),'Complete finite new final proposal')
            output.write(memoryview(final).cast('B'));final_terms.append(float(np.sum(a*final)))
            final_norm.append(float(np.sum(final*final)));correction_norm.append(float(np.sum((final-u)**2)))
        output.flush();os.fsync(output.fileno())
        p.require(af.read(1)==uf.read(1)==b'' and output.tell()==N*8,'Complete final map')
    final_pairing=math.fsum(final_terms)
    p.require(final_pairing>=-1e-10 and (eta==0 or abs(final_pairing)<1e-10),'Final displacement one-constraint feasibility')
    for b in protected+inputs:p.require(p.snapshot(b['path'])['binding']==b,'All prior complete/partial files unchanged')
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No GPU/model')
    budget()
    result=dict(status='PASS_FULL_NATIVE_ADAM_PROPOSALS_AND_FINAL_DISPLACEMENT_CONSTRAINT_CPU_ONLY',
        plan_binding=plan_binding,source_binding=source,input_bindings=inputs,
        native_source_Adam_hash_before=source_hash,native_source_Adam_hash_after=after,
        source_step=1510,proposed_step_NOT_committed=1511,
        parameter_projection_pairing_before=sums['ac'],parameter_projection_pairing_after=sums['ah'],
        parameter_projection_multiplier=old['parameter_projection_multiplier'],
        clip_coefficients=coefs,Adam_displacement_pairings=dict(auxiliary=sums['a_uA'],parameter_projected=sums['a_uB']),
        projected_gradient_Adam_still_contracts=sums['a_uB']<-1e-10,
        final_projection_multiplier=eta,final_projection_active=eta<0,
        final_displacement_pairing=final_pairing,final_displacement_squared_norm=math.fsum(final_norm),
        final_correction_squared_norm=math.fsum(correction_norm),
        final_map_binding=p.snapshot(NS+'/final_projected_displacement.bin')['binding'],
        parameter_coordinates=N,gradient_parameter_rows=552,independent_Adam_coordinates=2*N,
        independent_Adam_max_abs_errors=error_max,independent_Adam_over_tolerance_counts=bad,
        native_parameter_projection_max_abs_error=projection_error,per_parameter_rows=rows,
        old_failure_binding=p.snapshot(OLD+'/failure_fact_v1.json')['binding'],
        incomplete_old_final_binding=partial,old_complete_proposals_NOT_recomputed=True,
        wall_seconds=time.monotonic()-started,observed_RSS_bytes=peak,cooperative_budget_NOT_native_stop_proof=True,
        new_actual_updates=0,cumulative_prior_actual_updates=6,GPU=False,model_loaded=False,
        original_CFM_included=False,optimizer_step_called=False,source_optimizer_state_committed=False,
        training_admitted=False,quality='NOT_EVALUATED',independent_reviewer=False,
        scope='One real-gradient constraint, source-moment auxiliary-only proposed displacement. '
              'Final projection changes the update rule; first-order local feasibility only, '
              'no model movement/finite-step guarantee, complete CFM or multi-group protection.')
    print(json.dumps(dict(status=result['status'],parameter_pairing=sums['ah'],
        Adam_pairings=result['Adam_displacement_pairings'],final_pairing=final_pairing,
        final_active=eta<0,Adam_max_errors=error_max,
        binding=save('proposal_review_v1.json',result))))


if __name__=='__main__':main()
