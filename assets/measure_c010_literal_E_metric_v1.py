"""One bound remote CPU-only read of face_std and literal E loss spectra."""
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time
import zipfile

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'logs/c010_literal_E_metric_real_LAN_20261108_once_v1'
WORK = ROOT/'.lan-runtime/literal_E_metric_v1'
CONTEXT = ROOT/'logs/c010_literal_E_metric_CPU_20261108_v1/plan.json'
START = time.monotonic()


def require(value,message):
    if not value:
        raise RuntimeError(message)


def save(name,value):
    raw = json.dumps(value,indent=2,allow_nan=False)
    require(len(raw.encode()) <= 1<<20,'Single JSON1MiB')
    with (RUN/name).open('x',encoding='utf-8') as f:
        f.write(raw)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):
            h.update(block)
    return h.hexdigest()


def main():
    import psutil
    me=psutil.Process();plan=json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(plan['role']=='literal_E_quadratic_metric_CPU_once','Current CPU role')
    require(sys.version_info[:3]==(3,9,13) and Path(sys.base_prefix).resolve()==Path(plan['runtime_base_prefix']).resolve(),'Original private Python identity')
    RUN.mkdir(exist_ok=False)
    identity=dict(pid=me.pid,create_time=me.create_time())
    save('claim.json',dict(identity=identity,nonce=plan['nonce']))
    allowed={str(Path(b['path']).resolve()) for b in plan['input_bindings']}
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn'):
            raise PermissionError('No subprocess role')
        if event=='import' and str(args[0]).split('.')[0] in ('torch','trainers','models'):
            raise PermissionError('No neural imports')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2]
        writing=any(c in str(mode) for c in 'wax+') or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            require(p.is_relative_to(RUN) and p.suffix=='.json','Only current JSON writable')
        elif p.is_relative_to(ROOT):
            base=Path(sys.base_prefix).resolve()
            library=p.is_relative_to(ROOT/'.venv') or p.is_relative_to(base/'Lib') or p.is_relative_to(base/'DLLs') or p==base/'python39.zip'
            require(str(p) in allowed or p==CONTEXT or p==WORK/'monitor_ready.json' or library,'Unbound read: '+str(p))
    sys.addaudithook(audit)
    np=None;host=None;old_flags=None;restoration=None;error=None;spectra=[];decoded=[];peak=0
    def check():
        nonlocal peak
        peak=max(peak,me.memory_info().rss)
        require(time.monotonic()-START<60,'CPU worker60 deadline')
        require(peak<=2<<30,'CPU2GiB RSS')
        require(not me.children(recursive=True),'No descendants')
        require(sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=4<<20,'Current4MiB subtree')
    try:
        require(plan['remaining_wall_seconds']==60 and plan['owner_wall_seconds']==90,'Fresh60/90 allowance')
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START<10,'Current owner attach');time.sleep(.02)
        attach=json.loads((WORK/'monitor_ready.json').read_text())
        require(attach['pid']==me.pid and attach['nonce']==plan['nonce'],'Current monitor identity')
        check()
        resources=dict(available_RAM_bytes=psutil.virtual_memory().available,available_disk_bytes=psutil.disk_usage(str(ROOT)).free)
        save('preflight_cpu.json',resources)
        require(resources['available_RAM_bytes']>=16<<30 and resources['available_disk_bytes']>=48<<30,'Original RAM/disk admission')
        for b in plan['input_bindings']:
            check();p=Path(b['path'])
            require(p.resolve()==p and p.stat().st_size==b['bytes'] and sha(p)==b['sha256'],'Bound file SHA: '+str(p))
        cfg=json.loads(Path(plan['original_config']).read_text(encoding='utf-8'))
        protocol=json.loads(Path(plan['original_protocol']).read_text(encoding='utf-8'))
        require(cfg['n_poses']==34 and cfg['split_pos']==141 and cfg['net_dim_pose']==192 and cfg['expr_weight']==1,'Original dimensions')
        require(cfg['fm_prefix_frames']==20 and cfg['fm_prefix_loss_free_only'] and cfg['fm_joint_expression_temporal'],'Original masks')
        require([cfg['expression_'+x+'_loss_weight'] for x in ('vel','acc','jerk')]==[1000,500,100],'Original E weights')
        with zipfile.ZipFile(plan['source_archive']) as z:
            for member,expected in plan['original_member_SHAs'].items():
                raw=z.read(member)
                require(hashlib.sha256(raw).hexdigest()==expected==protocol['source_hashes'][member],'Original source member')
                ast.parse(raw.decode('utf-8'))
        ns={'__name__':'bound_literal_E_operator'}
        exec(compile(Path(plan['helper_source']).read_text(encoding='utf-8'),'bound_literal_E_operator','exec'),ns)
        import numpy as numpy
        np=numpy
        host=(random.getstate(),np.random.get_state());old_flags=np.geterr()
        def rng_hash():
            return hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state()),protocol=4)).hexdigest()
        initial_rng=rng_hash()
        def member(z,name):
            require(name=='face_std' and not decoded,'Exactly one face_std member read')
            decoded.append(name);return z[name].copy()
        with np.load(plan['bank']['path'],allow_pickle=False) as z:
            std=member(z,'face_std')
        require(std.shape==(51,) and std.dtype==np.float32 and np.isfinite(std).all() and (std>0).all(),'Exact51 positive FP32 scales')
        require(hashlib.sha256(std.tobytes()).hexdigest()==plan['member_expected_content_sha256'],'Exact used face_std content')
        for prefix in (0,20):
            check();definition=ns['operator'](prefix)
            T=np.asarray([[float(x) for x in row] for row in definition['T']],dtype=np.float64)
            alpha=float(definition['alpha']);eigenvalues,vectors=np.linalg.eigh(T)
            norm=float(np.linalg.norm(T,ord=2))
            residual=float(np.max(np.abs(T@vectors-vectors*eigenvalues)))
            orthogonal=float(np.max(np.abs(vectors.T@vectors-np.eye(len(T)))))
            require(residual<=1e-10*max(1,norm) and orthogonal<=1e-10,'Spectral numerical accuracy')
            channels=[]
            for j,s in enumerate(std.astype(np.float64)):
                q=alpha+s*s*eigenvalues
                require(np.isfinite(q).all() and q[0]>=alpha-1e-10*max(1,float(q[-1])),'Positive main-controlled operator')
                ratio=float(s*s*eigenvalues[-1]/alpha)
                verdict='ABOVE_MAIN' if ratio>1+1e-8 else ('BELOW_MAIN' if ratio<1-1e-8 else 'NUMERICAL_BOUNDARY')
                channels.append(dict(channel=j,stored_std=float(s),Q_eigenvalues=q.tolist(),condition_number=float(q[-1]/q[0]),temporal_max_over_primary=ratio,comparison=verdict))
            spectra.append(dict(prefix=prefix,free_count=definition['free_count'],derivative_counts=definition['derivative_counts'],alpha=alpha,
                temporal_operator=T.tolist(),temporal_operator_bytes_sha256=hashlib.sha256(T.tobytes()).hexdigest(),temporal_eigenvalues=eigenvalues.tolist(),
                eigen_residual=residual,orthogonality_error=orthogonal,channels=channels))
        require(rng_hash()==initial_rng and np.geterr()==old_flags,'Actual CPU RNG/NumPy error flags unchanged')
        check()
        save('spectrum.json',dict(status='LITERAL_E_QUADRATIC_METRIC_NOT_QUALITY',spectra=spectra,
            arithmetic='FP64 spectrum of real formula with stored FP32 coefficients; not FP32 autograd replay',
            time_formula='Q_j(t)=1000/(192*Nfree*t^2)*I+std_j^2*T; no t grid',
            conditional_support='UNKNOWN_NOT_INFERRED_FROM_SCALES',parameter_Hessian_or_Adam='NOT_MEASURED'))
        require(sha(plan['bank']['path'])==plan['bank']['sha256'],'Bank final full SHA unchanged')
        save('bank_final_SHA.json',dict(match=True,sha256=plan['bank']['sha256'],bytes=plan['bank']['bytes']))
    except BaseException as exc:
        error=repr(exc)
    finally:
        if np is not None and host is not None:
            try:
                random.setstate(host[0]);np.random.set_state(host[1]);np.seterr(**old_flags)
                restoration=dict(RNG=(random.getstate()==host[0] and hashlib.sha256(pickle.dumps(np.random.get_state(),protocol=4)).hexdigest()==hashlib.sha256(pickle.dumps(host[1],protocol=4)).hexdigest()),numpy_error_flags=np.geterr()==old_flags)
                require(all(restoration.values()),'Current CPU restoration')
            except BaseException as exc:
                if error is None:error='Restoration: '+repr(exc)
        gc.collect()
        report=dict(status='COMPLETE_LITERAL_E_QUADRATIC_METRIC_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY',error=error,
            identity=identity,nonce=plan['nonce'],decoded_array_members=decoded,model_calls=0,GPU_calls=0,random_samples=0,VJP=0,updates=0,quality_scores=0,
            completed_masks=len(spectra),channels_per_mask=[len(x['channels']) for x in spectra],state_restoration=restoration,
            max_RSS_bytes=peak,elapsed_seconds=time.monotonic()-START,historical_neural_RNG_flags='UNKNOWN_PRESERVED')
        if report['elapsed_seconds']>=60 and error is None:
            error='Worker60 deadline at completion';report.update(error=error,status='STOP_NO_AUTOMATIC_RETRY')
        save('result.json' if error is None else 'STOP.json',report)
    if error:raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'],identity=identity,decoded_members=decoded)),flush=True)


if __name__=='__main__':main()
