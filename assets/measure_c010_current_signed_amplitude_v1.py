"""CPU-only signed amplitudes for all 30 current, already-open I/AT cases.

Calls only the original amplitude/physical functions, never a model or scorer.
"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_current_signed_amplitude_real_LAN_20261108_once_v1'
CONTEXT = ROOT/'logs/c010_current_signed_amplitude_CPU_20261108_v1/plan.json'
START = time.monotonic()
sys.path.insert(0, str(ROOT))


def save(name, data):
    with (RUN/name).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    import psutil
    p = psutil.Process()
    plan = json.loads(CONTEXT.read_text(encoding='utf-8'))
    assert plan['role']=='current_signed_amplitude_cpu_only'
    assert plan['wall_seconds']==120 and plan['rss_bytes']==2*1024**3
    assert plan['model_calls_authorized']==plan['updates_authorized']==0
    RUN.mkdir(exist_ok=False)
    identity=dict(pid=p.pid, create_time=p.create_time())
    save('claim.json', dict(identity=identity,nonce=plan['nonce'],started=time.time()))
    paths={str(Path(x['path']).resolve()):x for x in plan['input_bindings']}
    output_names={'claim.json','progress.json','result.json','STOP.json'}

    def audit(event,args):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn'):
            raise PermissionError('No child process in signed-amplitude role')
        if event=='import' and str(args[0]).split('.')[0] in ('models','trainers'):
            raise PermissionError('No model/trainer import')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        q=Path(os.fsdecode(args[0])).resolve()
        mode=args[1] or ''
        flags=args[2]
        writing=any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            if q.parent!=RUN or q.name not in output_names:
                raise PermissionError('Only current scalar outputs writable: '+str(q))
        elif q.is_relative_to(ROOT):
            source=q.suffix.lower() in ('.py','.pyc','.pyd','.dll') and not q.is_relative_to(ROOT/'checkpoints')
            library=q.is_relative_to(ROOT/'.venv')
            if str(q) not in paths and q!=CONTEXT and not source and not library:
                raise PermissionError('Not a bound current input/source: '+str(q))
    sys.addaudithook(audit)
    rows=[];max_rss=0
    def check():
        nonlocal max_rss
        max_rss=max(max_rss,p.memory_info().rss)
        assert time.monotonic()-START<120,'Diagnostic deadline'
        assert max_rss<=plan['rss_bytes'],'Diagnostic RSS cap'
        assert psutil.virtual_memory().available>=4*1024**3,'Original CPU free RAM gate'
        assert psutil.disk_usage(str(ROOT)).free>=16*1024**3,'Original evaluation free disk gate'
        assert sum(x.stat().st_size for x in RUN.iterdir() if x.is_file())<=4*1024**2
        assert not p.children(recursive=True),'No children allowed'
    try:
        check()
        for binding in plan['input_bindings']:
            q=Path(binding['path'])
            assert q.resolve()==q and q.stat().st_size==binding['bytes']
            assert sha(q.read_bytes())==binding['sha256']
        # Original implementations; importing these helpers does not call produce.
        from utils.c010_arm_screen_metrics import _dependencies, _load_bundle, _array, _array_sha, STATS
        deps=_dependencies()
        import torch
        import numpy as np
        from utils.rollout_objectives import _amplitude
        assert not torch.cuda.is_initialized()
        def forbidden(*args,**kwargs):raise RuntimeError('Forbidden model/load/backward/update operation')
        torch.load=forbidden;torch.save=forbidden
        torch.autograd.grad=forbidden;torch.Tensor.backward=forbidden
        torch.optim.Optimizer.__init__=forbidden
        def state():
            return sha(pickle.dumps((random.getstate(),np.random.get_state(),bytes(torch.get_rng_state())),protocol=4))
        before=state();grad_before=torch.is_grad_enabled()
        paired_targets={}
        with torch.no_grad():
            for case in plan['cases']:
                check()
                metric=json.loads(Path(case['metric']).read_text(encoding='utf-8'))
                assert metric['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'
                assert metric['input_bundle_sha256']==paths[str(Path(case['bundle']).resolve())]['sha256']
                arrays=_load_bundle(Path(case['bundle']),np)
                pred=_array(arrays['prediction'],(60,192),'prediction',np)
                target=_array(arrays['target'],(60,192),'target',np)
                stats={k:_array(arrays[k],(141 if k.startswith('aa_') else 51,),k,np) for k in STATS}
                assert _array_sha(pred)==metric['metrics']['capture_sha256']
                target_id=sha(''.join(_array_sha(x) for x in [target]+[stats[k] for k in STATS]).encode('ascii'))
                pair=(case['clip'],case['seed'])
                if pair in paired_targets:assert paired_targets[pair]==target_id
                else:paired_targets[pair]=target_id
                normalized=dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],
                                face_mean=stats['face_mean'],face_std=stats['face_std'])
                rp,fp=deps['physical'](torch.from_numpy(pred[None]),**normalized)
                rt,ft=deps['physical'](torch.from_numpy(target[None]),**normalized)
                groups,faces=deps['groups'](deps['names'])
                for span,frames in [('full',60),('block',10)]:
                    a=_amplitude(rp,fp,groups,faces,frames,1/15)
                    b=_amplitude(rt,ft,groups,faces,frames,1/15)
                    for ap,at in zip(a,b):
                        assert (ap['start'],ap['stop'])==(at['start'],at['stop'])
                        for kind in ('gesture_pairwise_rms_radians','face_temporal_std_coefficients'):
                            for group,pred_amp in ap[kind].items():
                                target_amp=at[kind][group]
                                key=f"amplitude_absolute_error/{span}/{ap['start']}:{ap['stop']}/{kind}/{group}"
                                absolute=abs(pred_amp-target_amp)
                                expected=metric['metrics']['native173'][key]
                                # Exact same scalar, dtype and original implementation.
                                assert absolute==expected,(case['name'],key,absolute,expected)
                                rows.append(dict(clip=case['clip'],seed=case['seed'],track=case['track'],
                                    span=span,start=ap['start'],stop=ap['stop'],kind=kind,group=group,
                                    prediction=pred_amp,target=target_amp,signed_error=pred_amp-target_amp,
                                    absolute_error=absolute,original_absolute_error=expected))
                with (RUN/'progress.json').open('w',encoding='utf-8') as f:
                    json.dump(dict(identity=identity,last_case=case['name'],rows=len(rows),
                                   elapsed_seconds=time.monotonic()-START,rss_bytes=p.memory_info().rss),f)
        assert len(rows)==1680 and len(paired_targets)==10
        assert before==state() and grad_before==torch.is_grad_enabled()
        assert not torch.cuda.is_initialized()
        assert not any(n.split('.')[0] in ('models','trainers') for n in sys.modules)
        check()
        save('result.json',dict(status='COMPLETE_CURRENT_SIGNED_AMPLITUDE_NOT_QUALITY_ADMISSION',
            identity=identity,nonce=plan['nonce'],rows=rows,exact_original_absolute_matches=1680,
            model_calls=0,optimizer_updates=0,VJP=0,full_metric_producers=0,
            current_bundle_reads=30,weights_read=0,paired_targets_equal=True,
            phase_rng_unchanged=True,grad_flag_unchanged=True,cuda_initialized=False,
            historical_neural_final_host_rng_flags='UNKNOWN_PRESERVED',
            max_observed_rss_bytes=max_rss,elapsed_seconds=time.monotonic()-START))
        print(json.dumps(dict(status='COMPLETE',identity=identity,rows=len(rows))),flush=True)
    except BaseException as exc:
        save('STOP.json',dict(error=repr(exc),identity=identity,rows_completed=len(rows),
             elapsed_seconds=time.monotonic()-START,model_calls=0,updates=0))
        raise


if __name__=='__main__':main()
