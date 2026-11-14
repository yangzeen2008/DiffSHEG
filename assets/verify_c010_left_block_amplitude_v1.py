"""New scalar/support/endpoint-FD checks only, using old completed TRAIN arrays."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils import c010_left_block_amplitude_v1 as B
from utils.c010_range_finite_readback_v1 import read,layout

FINITE=ROOT/'logs/c010_range_finite_v2_real_20261025T220637Z'
OUT=ROOT/'logs/c010_left_block_amplitude_CPU_20261026'


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(2);checks=[]
    p=read(FINITE/'enabled_protocol_v2.json');b=p['target_archive_binding']
    require(file_binding(b['path'])==b,'Saved completed TRAIN target')
    with np.load(b['path'],allow_pickle=False) as z:target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy()
    legacy=read(FINITE/'native_arm_amplitude_sideband_v1.json')
    row=next(x for x in legacy['rows'] if x['group']=='left_arm' and x['start']==40 and x['stop']==50)
    tt=torch.tensor(target,dtype=torch.float64);tm=torch.tensor(mean,dtype=torch.float64);ts=torch.tensor(std,dtype=torch.float64)
    motions={};bindings=[];values={}
    for point in ('baseline','plus','minus'):
        m=read(FINITE/'actual_run'/point/'capture_manifest_v1.json');binding=m['arrays_binding'];require(file_binding(binding['path'])==binding,'Old finite capture intact')
        with np.load(binding['path'],allow_pickle=False) as z:motions[point]=z['candidate_committed'].copy()
        scalar,aux=B.cost(torch.tensor(motions[point],dtype=torch.float64),tt,tm,ts);independent=B.numpy_cost(motions[point],target,mean,std)
        expected=row['absolute_GT_errors_radians'][point]
        require(abs(float(scalar)-expected)<1e-12 and abs(independent['error']-expected)<1e-12,'Same original legacy scalar: '+point)
        checks.append('Torch_and_independent_legacy_scalar_'+point);values[point]=float(scalar);bindings.append(binding)
    x=torch.tensor(motions['baseline'],dtype=torch.float64,requires_grad=True)
    scalar,aux=B.cost(x,tt,tm,ts)
    require(float(aux['predicted_amplitude'])>float(aux['target_amplitude']) and float(aux['absolute_gap'])>1e-4 and float(aux['pi_margin'])>1e-4,'Fixed nonzero sqrt/abs/pi margins')
    checks.append('over_amplitude_and_numerical_branch_margins')
    g=torch.autograd.grad(scalar,x)[0]
    require(torch.isfinite(g).all() and float(g.norm())>0 and x.grad is None,'Finite new endpoint derivative without buffers')
    checks.append('finite_nonzero_endpoint_derivative')
    names,_=layout();ids=[names.index(n) for n in ('LShoulder','LArm','LArm1','LHand')];coords=[3*i+j for i in ids for j in range(3)]
    support=torch.zeros_like(g,dtype=torch.bool);support[:,40:50,coords]=True
    require(torch.count_nonzero(g[~support])==0 and torch.count_nonzero(g[support])>0,'Exact local left-arm40:50 derivative support')
    checks.append('exact_left_arm40_50_support')
    require(all(not q.requires_grad and q.grad is None for q in (tt,tm,ts)),'Targets and statistics are constants')
    checks.append('no_target_or_statistic_gradient')
    direction=g/g.norm();step=1e-5
    with torch.no_grad():
        plus=B.cost(x+step*direction,tt,tm,ts)[0];minus=B.cost(x-step*direction,tt,tm,ts)[0]
    fd=float((plus-minus)/(2*step));ad=float((g*direction).sum())
    require(abs(fd-ad)<=1e-6+1e-4*abs(ad),'One fixed endpoint central difference, no radius search')
    checks.append('fixed_endpoint_central_difference')
    xx=torch.tensor(motions['baseline'],dtype=torch.float32,requires_grad=True)
    scalar32,aux32=B.cost(xx,tt.float(),tm.float(),ts.float())
    require(scalar32.requires_grad and scalar32.grad_fn is not None and abs(float(scalar32.detach())-values['baseline'])<=2e-6,'FP32 connected same scalar')
    checks.append('FP32_connected_scalar_parity')
    from utils.c010_joint_arm_constraints_v1 import project
    normals=np.array([[1.,0.,0.],[.5,np.sqrt(.75),0.]])
    for label,expected in [('neither',()),('right',(0,)),('left',(1,)),('both',(0,1))]:
        expected_p=np.array([0.,0.,1.]) if expected else np.array([-1.,-1.,1.])
        if expected==(0,):expected_p=np.array([0.,-1.,1.])
        if expected==(1,):expected_p=np.array([-np.sqrt(.75),.5,1.])
        multipliers=np.zeros(2);multipliers[list(expected)]=[.7,1.1][:len(expected)]
        u=expected_p+normals.T@multipliers
        projected,proof=project(u,normals)
        require(np.allclose(projected,expected_p,atol=1e-12,rtol=0) and proof['active_constraints']==list(expected),'Unique two-normal KKT fixture '+label)
        checks.append('joint_KKT_'+label)
    require(len(checks)==13 and not torch.cuda.is_initialized(),'Nine new scalar checks and four joint KKT cases; no GPU')
    path=OUT/'endpoint_derivative_v1.npz'
    with path.open('xb') as f:np.savez_compressed(f,derivative=g.numpy())
    bounded_json(OUT/'CPU_result_v1.json',dict(status='LEFT_ARM40_50_AMPLITUDE_AND_JOINT_KKT_CPU13_PASS_NOT_PARAMETER_VJP',check_count=13,checks=checks,values=values,
        original_FP32_value=float(scalar32.detach()),endpoint_gradient_L2=float(g.norm()),FD_slope=fd,AD_slope=ad,FD_absolute_error=abs(fd-ad),
        abs_gap=float(aux['absolute_gap']),pi_margin=float(aux['pi_margin']),endpoint_AD_calls=1,endpoint_numeric_perturbations=2,
        model_fields=0,model_parameter_VJPs=0,optimizer_instances=0,committed_updates=0,cached_TRAIN_target_archive_parses=1,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        endpoint_derivative_binding=file_binding(path),source_bindings=[file_binding(Path(__file__)),file_binding(Path(B.__file__)),file_binding(ROOT/'utils/c010_joint_arm_constraints_v1.py'),file_binding(FINITE/'native_amplitude_legacy_readback_v1.json')]+bindings))
    print(dict(status='NEW_BLOCK_COST_CPU9_PASS',FP32_value=float(scalar32.detach()),endpoint_FD_error=abs(fd-ad),new_model_fields=0))


if __name__=='__main__':main()
