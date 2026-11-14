"""Bounded CPU-only synthetic tensor and autodiff validation, no model execution."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.suffix == '.json' and out.is_relative_to((ROOT / 'logs').resolve())
            and not out.exists(), 'Fresh logs JSON required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and sys.flags.isolated == sys.flags.no_site == 1, 'Isolated CPU child required')
    began = time.monotonic()
    def audit(event, values):
        require(event not in ('subprocess.Popen', 'socket.__new__'), 'No child/network in math worker')
        if event == 'import':
            require(values[0].split('.')[0] not in ('models', 'trainers'), 'No model/trainer import')
        if event == 'open' and isinstance(values[0], (str, bytes, os.PathLike)):
            suffix = Path(os.fsdecode(values[0])).suffix.lower()
            require(suffix not in ('.pt', '.pth', '.bin', '.tar', '.npz', '.npy', '.lmdb'),
                    'No weights or real arrays in math worker')
    sys.addaudithook(audit)
    sys.path.insert(0, str(ROOT))
    platform_path = ROOT / 'logs/e433_saved_output_proxy_preparation_20261019/platform_metadata_v1.json'
    platform_payload = platform_path.read_bytes()
    from assets.worker_platform_cache_e390_v1 import install
    install(json.loads(platform_payload)['actual_metadata'], require)
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np
    import torch
    import psutil
    from assets.c010_endpoint_bridge_tensor_v1 import bridge, recover_clean, ALPHA
    from assets.c010_endpoint_preserving_bridge_v1 import bridge as scalar_bridge, recover_clean as scalar_recover
    torch.set_num_threads(1)
    torch.manual_seed(1701)  # Synthetic directional checks only; never chosen from quality outcomes.
    process = psutil.Process()
    peak = 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        require(time.monotonic() - began < 50 and peak < 2 << 30, '50s/2GiB CPU bounds')
        require(not torch.cuda.is_initialized(), 'CUDA must remain uninitialized')
        require(not (out.parent / 'STOP.json').exists(), 'Synthetic check stopped')
    checks = []
    def passed(name):
        budget()
        checks.append(name)
    b, n, d = 4, 34, 192
    mask = torch.zeros((b, n, d), dtype=torch.bool)
    mask[1, :20] = True
    mask[2] = (torch.arange(n) % 7 < 2)[:, None]
    mask[2, :, 1] = torch.arange(n) % 5 < 2
    mask[2, :, 140] = False
    mask[3] = True
    max_forward = max_recovery = 0.
    selected = [0, 1, 140, 141, 191]
    for dtype, tolerance in ((torch.float64, 2e-12), (torch.float32, 2e-5)):
        grid = torch.arange(b * n * d, dtype=dtype).reshape(b, n, d)
        clean, noise = torch.sin(grid / 51), torch.cos(grid / 19) + torch.sin(grid / 7) / 3
        frozen = [v.clone() for v in (clean, noise, mask)]
        for t in (0., .02, .1, .25, .5, .9, 1.):
            times = torch.full((b,), t, dtype=dtype)
            state, field = bridge(clean, noise, times, mask)
            restored = recover_clean(state, field, times, mask)
            error = (restored - clean).abs().max().item()
            max_recovery = max(max_recovery, error)
            require(error < tolerance, 'Exact target tensor reconstruction')
            base = (1 - times[:, None, None]) * clean + times[:, None, None] * noise
            require(torch.equal(state[..., 141:], base[..., 141:])
                    and torch.equal(field[..., 141:], (noise-clean)[..., 141:]), 'Expression path bitwise preserved')
            require(torch.equal(restored[..., 141:], (state-times[:,None,None]*field)[..., 141:]),
                    'Expression recovery bitwise legacy')
            require(torch.equal(state[mask], base[mask]) and torch.equal(field[mask], (noise-clean)[mask]),
                    'Known-coordinate path bitwise preserved')
            if t in (0., 1.):
                require(torch.equal(state, clean if t == 0 else noise), 'Per-condition endpoint exactness')
            if dtype == torch.float64:
                for row in range(b):
                    for col in selected:
                        free = (~mask[row,:,col]).tolist() if col < 141 else [False] * n
                        expected, velocity = scalar_bridge(clean[row,:,col].tolist(), noise[row,:,col].tolist(), t, free)
                        scalar_x = scalar_recover(expected, velocity, t, free)
                        err = max(max(abs(a-c) for a,c in zip(expected,state[row,:,col].tolist())),
                                  max(abs(a-c) for a,c in zip(velocity,field[row,:,col].tolist())))
                        max_forward = max(max_forward, err)
                        require(err < 2e-12 and max(abs(a-c) for a,c in zip(scalar_x,restored[row,:,col].tolist())) < 2e-12,
                                'Scalar/tensor parity for body and expression')
        require(all(torch.equal(a,c) for a,c in zip(frozen,(clean,noise,mask))), 'Input mutation')
        passed('28 mixed-mask/time cases and expression/endpoints ' + str(dtype))
    # Noncontiguous storage and the one-frame graph must also work.
    wide = torch.arange(b*n*d*2,dtype=torch.float64).reshape(b,n,d*2)
    noncontiguous = torch.sin(wide/77)[...,::2]
    require(not noncontiguous.is_contiguous(), 'Noncontiguous fixture')
    times = torch.tensor([0., .02, .5, 1.],dtype=torch.float64)
    ns,nv = bridge(noncontiguous,noncontiguous.flip(1),times,mask)
    require(torch.max(torch.abs(recover_clean(ns,nv,times,mask)-noncontiguous)).item()<2e-12,'Strided input')
    one = noncontiguous[:,:1].clone(); om = mask[:,:1].clone()
    os_,ov = bridge(one,-one,times,om)
    require(torch.max(torch.abs(recover_clean(os_,ov,times,om)-one)).item()<2e-12,'Single frame')
    passed('strided storage, single-frame graph, mixed per-row times')
    # Exact bridge followed by recovery must be the identity, including its graph.
    clean = torch.sin(torch.arange(b*n*d,dtype=torch.float64).reshape(b,n,d)/51).requires_grad_()
    noise = torch.cos(torch.arange(b*n*d,dtype=torch.float64).reshape(b,n,d)/19).requires_grad_()
    times = torch.tensor([.2,.3,.55,.8],dtype=torch.float64,requires_grad=True)
    probe = torch.cos(torch.arange(b*n*d,dtype=torch.float64).reshape(b,n,d)/31)
    state,field = bridge(clean,noise,times,mask)
    recovered = recover_clean(state,field,times,mask)
    gc,gz,gt = torch.autograd.grad((recovered*probe).sum(),(clean,noise,times))
    require((gc-probe).abs().max().item()<2e-12 and gz.abs().max().item()<2e-12 and gt.abs().max().item()<2e-9,
            'End-to-end identity gradient')
    _,jvp = torch.autograd.functional.jvp(lambda tt:bridge(clean.detach(),noise.detach(),tt,mask)[0],
                                         times.detach(),torch.ones_like(times))
    require((jvp-field.detach()).abs().max().item()<2e-12,'Path derivative JVP equals exact field')
    passed('end-to-end identity gradients and exact path-time JVP')
    # Independent dense-matrix VJP for arbitrary predicted fields, not an oracle field.
    s = clean.detach().clone().requires_grad_();v = noise.detach().clone().requires_grad_()
    tt = times.detach().clone().requires_grad_();w = torch.zeros_like(s)
    for col in selected:w[:,:,col] = torch.cos(torch.arange(n,dtype=torch.float64)[None,:]/(col+2))
    result = recover_clean(s,v,tt,mask)
    actual = torch.autograd.grad((result*w).sum(),(s,v,tt),create_graph=True)
    es,ev,et = np.zeros(s.shape),np.zeros(v.shape),np.zeros(b)
    for row in range(b):
        t = tt[row].item()
        for col in selected:
            free = (~mask[row,:,col]).numpy() if col<141 else np.zeros(n,dtype=bool)
            edges = [i for i in range(n-1) if free[i] and free[i+1]]
            D = np.zeros((len(edges),n))
            for ri,i in enumerate(edges):D[ri,i]=-1;D[ri,i+1]=1
            L=D.T@D/4;I=np.eye(n)
            M=I-ALPHA*(1-t)**2*L;C=I-ALPHA*(1-2*t)*L;B=t*(I-ALPHA*(1-t)*L)
            P=np.linalg.solve(M,C);Q=-np.linalg.solve(M,B)
            ww=w[row,:,col].numpy();xx=s[row,:,col].detach().numpy();vv=v[row,:,col].detach().numpy()
            oracle=P@xx+Q@vv
            es[row,:,col]=P.T@ww;ev[row,:,col]=Q.T@ww
            derivative=np.linalg.solve(M,2*ALPHA*L@xx-C@vv-2*ALPHA*(1-t)*L@oracle)
            et[row]+=ww@derivative
    dense_errors=[float(np.max(np.abs(g.detach().numpy()-e))) for g,e in zip(actual,(es,ev,et))]
    require(max(dense_errors)<2e-10,'Dense state/field/time VJP mismatch')
    passed('independent incidence-matrix VJP for arbitrary prediction, including time derivative of solve')
    # Fast-mode directional gradcheck/gradgradcheck, not a claim of full Jacobian enumeration.
    sm=mask[:2,:4].clone()
    ss=s[:2,:4].detach().clone().requires_grad_();vv=v[:2,:4].detach().clone().requires_grad_()
    tsmall=torch.tensor([.3,.7],dtype=torch.float64,requires_grad=True)
    fn=lambda a,c,t:recover_clean(a,c,t,sm)[...,selected]
    require(torch.autograd.gradcheck(fn,(ss,vv,tsmall),eps=1e-6,atol=2e-5,rtol=2e-4,fast_mode=True),'Directional gradcheck')
    passed('fast-mode directional first derivative gradcheck')
    require(torch.autograd.gradgradcheck(fn,(ss,vv,tsmall),eps=1e-6,atol=3e-5,rtol=3e-4,fast_mode=True),'Directional second derivatives')
    passed('fast-mode directional second derivative gradgradcheck')
    # Explicit negative controls and invalid API input checks.
    state,field=bridge(clean.detach(),noise.detach(),times.detach(),mask)
    require((state-times.detach()[:,None,None]*field-clean.detach()).abs().max().item()>.001,'Legacy-formula negative control')
    invalid=[(s,v,tt,mask.float()),(s,v,tt[:1],mask),(s[...,:191],v[...,:191],tt,mask[...,:191]),
             (s,v,torch.full_like(tt,1.1),mask),(s,v,torch.full_like(tt,float('nan')),mask),
             (s,v.float(),tt,mask)]
    for args_ in invalid:
        for method in (bridge,recover_clean):
            try:method(*args_)
            except ValueError:pass
            else:raise AssertionError('Invalid tensor contract accepted')
    passed('legacy formula rejected as reconstruction; 12 invalid API calls rejected')
    budget()
    paths=['assets/c010_endpoint_bridge_tensor_v1.py','assets/check_c010_endpoint_bridge_tensor_v1.py',
           'assets/c010_endpoint_preserving_bridge_v1.py','assets/worker_platform_cache_e390_v1.py']
    bindings=[]
    for relative in paths:
        data=(ROOT/relative).read_bytes()
        bindings.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    receipt=dict(status='PASS_CPU_SYNTHETIC_TENSOR_AND_AUTODIFF_ONLY',checks=checks,
                 full_shape=[b,n,d],float32_float64_mask_time_cases=56,scalar_parity_columns=selected,
                 max_scalar_forward_difference=max_forward,max_reconstruction_error_all_dtypes=max_recovery,
                 dense_VJP_max_errors=dict(zip(('state','field','time'),dense_errors)),
                 gradcheck='fast_mode directional',gradgradcheck='fast_mode directional',
                 runtime_seconds=time.monotonic()-began,peak_sampled_RSS_bytes=peak,
                 CUDA_initialized=torch.cuda.is_initialized(),torch_version=torch.__version__,
                 model_or_trainer_modules=[k for k in sys.modules if k.split('.')[0] in ('models','trainers')],
                 model_calls=0,optimizer_updates=0,real_data_reads=0,new_quality_scores=0,
                 quality='NOT_EVALUATED',production_integration=False,checkpoint_compatible=False,
                 gradient_risk='Gain attenuation relative to the original t remains; this is not a training or quality admission.',
                 evidence_bindings=bindings,
                 platform_binding=dict(path=platform_path.relative_to(ROOT).as_posix(),bytes=len(platform_payload),
                                       sha256=hashlib.sha256(platform_payload).hexdigest()))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as stream:json.dump(receipt,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps({k:receipt[k] for k in ('status','runtime_seconds','peak_sampled_RSS_bytes','dense_VJP_max_errors','quality')}))


if __name__=='__main__':
    main()
