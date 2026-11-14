"""Full archived parameter directions for prospective local quality derivatives.

Unit directions span source-Adam joint displacement, actual B1 activity normal,
and actual B1 centered auxiliary gradient. Normalization defines numerical probe
coordinates, never a new training coefficient or accepted proposal.
"""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.audit_e297_activity_interval_v1 import binding,load
NS='logs/e299_quality_direction_basis_20261014';OUT=ROOT/NS
SOURCE='assets/prepare_e299_quality_basis_v1.py'
def require(x,m):
    if not x:raise ValueError(m)
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n')
    return binding(NS+'/'+name)
def main():
    started=time.monotonic();require(not OUT.exists(),'Fresh numerical derivative basis');OUT.mkdir()
    src=load('logs/e298_single_activity_strip_20261014/offline_plan_v1.json')
    before=load('logs/e296_joint_B1_proposal_20261014/proposal_review_v1.json')
    inputs=[src[k] for k in ('source_displacement','B1_energy_gradient','B1_centered_gradient','CFM_gradient')]
    protected=src['protected_bindings']+[binding('article/single_activity_strip_discussion_2026-10-14.md')]
    paths=['assets/prepare_e299_quality_basis_v1.py','assets/experimental_rollout_pair_quality_v1.py',
        'logs/e296_original_cfm_B1_20261014/author_review_v1.json',
        'logs/e296_finite_points_20261014/author_review_v1.json',
        'logs/e298_single_strip_finite_20261014/author_review_v1.json']
    bound=inputs+protected+[binding(p) for p in paths]
    for b in bound:require(binding(b['path'])==b,'Frozen scientific source content')
    plan=dict(status='FROZEN_THREE_DIRECTION_LOCAL_QUALITY_DERIVATIVE_BASIS',bindings=bound,
        direction_order=['joint_Adam','B1_activity','B1_centered'],basis_is_unit_Euclidean=True,
        source_step1510_NOT_committed=True,fixed_auxiliary_coefficient=.125,
        fixed_probe_epsilons=[1e-4,5e-5],central_difference=True,
        point_order=['baseline_B1']+[f'{name}_{tag}_{sign}' for name in ('joint_Adam','B1_activity','B1_centered')
            for tag in ('h','half_h') for sign in ('plus','minus')],
        exact_actual_field_calls=10400,maximum_GPU_owner_seconds=1200,
        derivative_abs_agreement=1e-7,derivative_rel_agreement=1e-3,
        energy_derivative_abs_agreement=1e-7,energy_derivative_rel_agreement=1e-4,
        direction_constraints='All original173 physical-quality directional changes <=0, '
            'and both source-CFM/joint directional losses strictly negative in this three-dimensional span',
        finite_quality_or_curvature_guarantee=False,derivative_check_NOT_candidate_scale_search=True,
        numerical_differentiation_NOT_autograd_JVP=True,
        CPU_cooperative_seconds=240,CPU_cooperative_RSS_bytes=1<<30,export_cap_bytes=4<<30,
        parameter_coordinates=156042224,parameter_tensors=552,GPU=False,optimizer_updates=0,
        candidate_displacements_created=False,training_admitted=False)
    plan_binding=save('offline_plan_v1.json',plan)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import psutil
    N=156042224;CHUNK=65536;peak=0;process=psutil.Process()
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic()-started<240 and peak<=1<<30,'CPU cooperative basis budget')
        require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())<=4<<30,'Three numerical direction map cap')
    def files():return [(ROOT/b['path']).open('rb') for b in inputs]
    norms=[[] for _ in range(3)];squares=[];handles=files()
    try:
        for start in range(0,N,CHUNK):
            budget();count=min(CHUNK,N-start);u,a,g,f=[np.fromfile(h,dtype=np.float64,count=count) for h in handles]
            require(all(v.size==count and np.isfinite(v).all() for v in (u,a,g,f)),'Full actual parameter maps')
            for terms,v in zip(norms,(u,a,g)):terms.append(float(np.sum(v*v)))
        require(all(h.read(1)==b'' for h in handles),'Exact source EOF')
    finally:
        for h in handles:h.close()
    norms=[math.sqrt(math.fsum(terms)) for terms in norms];require(all(n>0 for n in norms),'Three nonzero real directions')
    gram=[[[] for _ in range(3)] for _ in range(3)];dots={label:[[] for _ in range(3)] for label in ('CFM','joint','B1_activity')}
    names=plan['direction_order'];outputs=[(OUT/(name+'_unit_direction.bin')).open('xb') for name in names];handles=files();coordinates=0
    try:
        for start in range(0,N,CHUNK):
            budget();count=min(CHUNK,N-start);u,a,g,f=[np.fromfile(h,dtype=np.float64,count=count) for h in handles]
            directions=[v/n for v,n in zip((u,a,g),norms)]
            for direction,out in zip(directions,outputs):out.write(memoryview(direction).cast('B'))
            for i in range(3):
                for j in range(3):gram[i][j].append(float(np.sum(directions[i]*directions[j])))
                for label,q in [('CFM',f),('joint',f+.125*g),('B1_activity',a)]:dots[label][i].append(float(np.sum(q*directions[i])))
            coordinates+=count
    finally:
        for h in handles+outputs:h.close()
    G=np.array([[math.fsum(terms) for terms in row] for row in gram]);D={label:[math.fsum(t) for t in parts] for label,parts in dots.items()}
    require(coordinates==N and np.allclose(np.diag(G),1,rtol=1e-10,atol=1e-12)
        and np.linalg.eigvalsh(G).min()>0,'Complete normalized linearly independent actual basis')
    for b in bound:require(binding(b['path'])==b,'Scientific inputs remain unchanged')
    result=dict(status='PASS_COMPLETE_THREE_REAL_UNIT_DIRECTIONS',plan_binding=plan_binding,
        source_binding=binding(SOURCE),directions=[dict(name=name,norm_original=norm,binding=binding(NS+'/'+name+'_unit_direction.bin')) for name,norm in zip(names,norms)],
        Gram_matrix=G.tolist(),Gram_eigenvalues=np.linalg.eigvalsh(G).tolist(),exact_full_parameter_directional_losses=D,
        parameter_coordinates=coordinates,parameter_tensors=552,candidate_displacements=False,model_loaded=False,
        GPU=False,optimizer_updates=0,training_admitted=False,quality='NOT_EVALUATED',
        prospective_epsilons=[1e-4,5e-5],wall_seconds=time.monotonic()-started,peak_RSS_bytes=peak)
    print(json.dumps(dict(status=result['status'],norms=norms,Gram_eigenvalues=result['Gram_eigenvalues'],
        directional_losses=D,binding=save('basis_review_v1.json',result))))
if __name__=='__main__':main()
