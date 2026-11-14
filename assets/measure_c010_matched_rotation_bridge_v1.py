"""One CPU-only same-endpoint rotation bridge analysis; no neural model."""
import gc,hashlib,json,os,pickle,random,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_matched_rotation_bridge_real_LAN_20261108_once_v1'
WORK=ROOT/'.lan-runtime/matched_rotation_bridge_v1'
CONTEXT=ROOT/'logs/c010_matched_rotation_bridge_CPU_20261108_v1/plan.json'
START=time.monotonic()

def require(value,message):
    if not value:raise RuntimeError(message)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def save(name,value):
    raw=json.dumps(value,allow_nan=False,separators=(',',':')).encode('utf-8')
    size=sum(p.stat().st_size for p in RUN.iterdir() if p.is_file())
    require(size+len(raw)<=4*1024**2,'Current total scalar output4MiB')
    with (RUN/name).open('xb') as f:f.write(raw)

def geometry(np,Rotation,clean,noise,times):
    a=clean.reshape(-1,3);b=noise.reshape(-1,3)
    ra=Rotation.from_rotvec(a);rb=Rotation.from_rotvec(b)
    omega=(ra.inv()*rb).as_rotvec()
    old_previous=geo_previous=None
    old_length=np.zeros(len(a));geo_length=np.zeros(len(a));gaps=[]
    for t in times:
        old=Rotation.from_rotvec((1-t)*a+t*b)
        geo=ra*Rotation.from_rotvec(t*omega)
        gaps.append((old.inv()*geo).magnitude())
        if old_previous is not None:
            old_length+=(old_previous.inv()*old).magnitude()
            geo_length+=(geo_previous.inv()*geo).magnitude()
        old_previous,geo_previous=old,geo
    gaps=np.stack(gaps,axis=1);distance=np.linalg.norm(omega,axis=1)
    require(np.isfinite(gaps).all() and np.isfinite(old_length).all(),'Finite geometry')
    require(float(np.max(gaps[:,[0,-1]]))<1e-8,'Exactly same physical endpoints')
    require(float(np.max(np.abs(geo_length-distance)))<1e-8,'Discrete geodesic arc consistency')
    require(float(np.min(old_length-distance))>=-1e-8,'Discrete old path triangle inequality')
    return dict(gaps=gaps,distance=distance,old_length=old_length,geo_length=geo_length,
                clean_norm=np.linalg.norm(a,axis=1),noise_norm=np.linalg.norm(b,axis=1),
                clean_cut_margin=np.pi-ra.magnitude(),noise_cut_margin=np.pi-rb.magnitude())

def main():
    import psutil
    me=psutil.Process();plan=json.loads(CONTEXT.read_text(encoding='utf-8'))
    require(plan['role']=='matched_rotation_bridge_cpu_only','Issued CPU role')
    require(plan['limits']['worker_seconds']==60 and plan['limits']['tree_RSS_bytes']==2*1024**3,'Frozen limits')
    require(sys.version_info[:3]==(3,9,13) and Path(sys.base_prefix).resolve()==Path(plan['runtime_base_prefix']).resolve(),'Private Python binding')
    RUN.mkdir(exist_ok=False)
    identity=dict(pid=me.pid,create_time=me.create_time())
    save('claim.json',dict(identity=identity,nonce=plan['nonce'],role=plan['role']))
    inputs={str(Path(b['path']).resolve()):b for b in plan['input_bindings']+[plan['source_binding']]}
    names={'claim.json','result.json','STOP.json','measurements.json'}
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn'):
            raise PermissionError('No CPU role descendants')
        if event=='import' and str(args[0]).split('.')[0] in ('models','trainers','trainer','runner'):
            raise PermissionError('No model/trainer imports')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2]
        writing=any(c in str(mode) for c in 'wax+') or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing:
            require(p.parent==RUN and p.name in names,'Only current scalar output names writable')
        elif p.is_relative_to(ROOT):
            base=Path(sys.base_prefix).resolve()
            library=p.is_relative_to(ROOT/'.venv') or p.is_relative_to(base/'Lib') or p.is_relative_to(base/'DLLs') or p==base/'python39.zip'
            require(str(p) in inputs or p==CONTEXT or p==WORK/'monitor_ready.json' or library,'Unbound CPU input rejected: '+str(p))
    sys.addaudithook(audit)
    error=None;active_stage='owner_attach';torch=np=host=flags_before=None;restored=None
    rows=[];summaries=[];noise_hashes={};stats_hashes={};checks={};max_rss=0;cleanup=[]
    def check():
        nonlocal max_rss
        require(time.monotonic()-START<60,'60-second worker deadline')
        max_rss=max(max_rss,me.memory_info().rss)
        require(max_rss<=2*1024**3,'2GiB CPU RSS')
        require(psutil.virtual_memory().available>=4*1024**3,'CPU available RAM4GiB')
        require(psutil.disk_usage(str(ROOT)).free>=16*1024**3,'Original CPU disk reserve16GiB')
        require(not me.children(recursive=True),'No descendants')
        if torch is not None:require(not torch.cuda.is_initialized(),'No CUDA initialization')
    try:
        while not (WORK/'monitor_ready.json').exists():
            require(time.monotonic()-START<10,'Owner attach10-second bound');time.sleep(.02)
        attached=json.loads((WORK/'monitor_ready.json').read_text())
        require(attached['nonce']==plan['nonce'] and attached['pid']==identity['pid'],'Exact owner attach')
        check();active_stage='input_binding'
        for binding in plan['input_bindings']+[plan['source_binding']]:
            p=Path(binding['path']);require(p.resolve()==p and p.stat().st_size==binding['bytes'],'Exact input path/size')
            h=hashlib.sha256()
            with p.open('rb') as f:
                while True:
                    block=f.read(1024**2)
                    if not block:break
                    h.update(block)
            require(h.hexdigest()==binding['sha256'],'Exact CPU input SHA '+str(p));check()
        active_stage='cpu_import'
        import torch
        import numpy as np
        from scipy.spatial.transform import Rotation
        require(torch.__version__=='2.7.1+cu128' and not torch.cuda.is_initialized(),'Exact CPU Torch without CUDA')
        def forbidden(*args,**kwargs):raise RuntimeError('No model/checkpoint/backward/optimizer/sampling')
        torch.load=torch.save=torch.autograd.grad=torch.Tensor.backward=forbidden
        torch.nn.Module.__init__=forbidden;torch.optim.Optimizer.__init__=forbidden
        host=(random.getstate(),np.random.get_state(),torch.get_rng_state())
        def rng_hash():return sha(pickle.dumps((random.getstate(),np.random.get_state(),bytes(torch.get_rng_state())),protocol=4))
        def flags():return dict(grad=torch.is_grad_enabled(),threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),warn_only=torch.is_deterministic_algorithms_warn_only_enabled())
        before_hash=rng_hash();flags_before=flags();torch.set_num_threads(4);torch.set_grad_enabled(False)
        active_stage='affected_geometry_controls'
        toy=geometry(np,Rotation,np.radians([[0.,0.,170.]]),np.radians([[0.,0.,-170.]]),plan['scope']['grid_times'])
        require(abs(float(np.degrees(toy['gaps'][0,8]))-180)<1e-8,'Near-cut analytical control')
        toy=geometry(np,Rotation,np.radians([[0.,0.,-10.]]),np.radians([[0.,0.,20.]]),plan['scope']['grid_times'])
        require(float(np.max(toy['gaps']))<1e-10,'Same-axis small-angle zero-defect control')
        checks.update(near_cut_control=True,small_angle_control=True)
        # Actual audit refusals before payload IO, not fixture model calls.
        for path,mode in [(ROOT/'checkpoints/unissued_geometry_probe.tar','rb'),(ROOT/'logs/unissued_geometry_probe.npz','rb'),(RUN/'unissued_geometry_probe.json','xb')]:
            try:
                with path.open(mode):raise AssertionError('Unexpected access')
            except RuntimeError as exc:
                require('Unbound CPU input' in str(exc) or 'Only current scalar' in str(exc),'Actual IO refusal')
        checks['unissued_reads_and_writes_rejected']=True
        active_stage='bank_decode'
        bank_path=next(b['path'] for b in plan['input_bindings'] if b['path'].endswith('training_bank_v1.npz'))
        with np.load(bank_path,allow_pickle=False) as bank:
            indices=bank['indices'].tolist();require(len(indices)==len(set(indices)),'Unique bank indices')
            take=[indices.index(case['cache_index']) for case in plan['scope']['cases']]
            motion=bank['motion'][take].copy();ids=bank['id'][take].copy()
            stats={k:bank[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
        require(motion.shape==(2,34,192) and motion.dtype==np.float32 and np.isfinite(motion).all(),'Exact finite windows')
        require([int(v) for v in ids.reshape(-1)]==[case['speaker_bank_value'] for case in plan['scope']['cases']],'Exact speaker cases')
        stats_hashes={k:sha(v.tobytes()) for k,v in stats.items()}
        require(stats_hashes==plan['stats_content_hashes'],'Original normalization contents')
        mean=stats['aa_mean'].astype(np.float64).reshape(1,47,3)
        scale=np.maximum(stats['aa_std'].astype(np.float64),.01).reshape(1,47,3)
        require(np.isfinite(mean).all() and np.isfinite(scale).all(),'Finite original scale')
        def summary(values):
            values=np.asarray(values,dtype=np.float64)
            return dict(count=len(values),minimum=float(np.min(values)),q25=float(np.quantile(values,.25)),median=float(np.median(values)),q75=float(np.quantile(values,.75)),q95=float(np.quantile(values,.95)),maximum=float(np.max(values)),mean=float(np.mean(values)))
        active_stage='matched_endpoint_geometry'
        for ci,case in enumerate(plan['scope']['cases']):
            check();generator=torch.Generator(device='cpu').manual_seed(case['noise_seed'])
            noise=torch.randn(1,34,192,generator=generator).numpy()
            noise_hashes[case['clip']]=sha(noise.tobytes())
            require(noise_hashes[case['clip']]==plan['noise_identity'][case['clip']],'Exact original fixed noise')
            clean=mean+scale*motion[ci,:,:141].astype(np.float64).reshape(34,47,3)
            noisy=mean+scale*noise[0,:,:141].astype(np.float64).reshape(34,47,3)
            g=geometry(np,Rotation,clean,noisy,plan['scope']['grid_times']);check()
            gaps=np.degrees(g['gaps']);distance=np.degrees(g['distance']);old_length=np.degrees(g['old_length']);geo_length=np.degrees(g['geo_length'])
            for frame in range(34):
                for joint in range(47):
                    i=frame*47+joint
                    rows.append(dict(source=case['clip'],frame=frame,joint=joint,
                        clean_lift_norm_deg=float(np.degrees(g['clean_norm'][i])),noise_lift_norm_deg=float(np.degrees(g['noise_norm'][i])),
                        clean_principal_cut_margin_deg=float(np.degrees(g['clean_cut_margin'][i])),noise_principal_cut_margin_deg=float(np.degrees(g['noise_cut_margin'][i])),
                        endpoint_rotation_distance_deg=float(distance[i]),old_discrete_length_deg=float(old_length[i]),geodesic_discrete_length_deg=float(geo_length[i]),
                        discrete_length_ratio=float(old_length[i]/distance[i]) if distance[i]>1e-10 else None,
                        path_gap_deg_17=gaps[i].tolist(),maximum_path_gap_deg=float(np.max(gaps[i]))))
            case_rows=rows[ci*34*47:(ci+1)*34*47]
            for group,coords in plan['scope']['groups'].items():
                if max(coords)>=141:continue
                joints=sorted({v//3 for v in coords});require(len(coords)==3*len(joints),'Complete rotation triples')
                for start,end in plan['scope']['supports']:
                    selected=[r for r in case_rows if start<=r['frame']<end and r['joint'] in joints]
                    summaries.append(dict(source=case['clip'],group=group,frame_support=[start,end],endpoint_pairs=len(selected),
                        maximum_path_gap_deg=summary([r['maximum_path_gap_deg'] for r in selected]),
                        discrete_excess_length_deg=summary([r['old_discrete_length_deg']-r['endpoint_rotation_distance_deg'] for r in selected]),
                        quarter_gap_deg=summary([r['path_gap_deg_17'][4] for r in selected]),three_quarter_gap_deg=summary([r['path_gap_deg_17'][12] for r in selected]),
                        clean_lift_above_pi=sum(r['clean_lift_norm_deg']>180 for r in selected),noise_lift_above_pi=sum(r['noise_lift_norm_deg']>180 for r in selected)))
        require(len(rows)==3196,'Complete all fixed endpoint pairs')
        require(rng_hash()==before_hash,'Only original explicit local noise draws; host RNG unchanged')
        checks['host_RNG_unchanged_during_geometry']=True
        save('measurements.json',dict(status='MATCHED_INPUT_GEOMETRY_NOT_MODEL_OR_QUALITY',units='degrees; physical local rotations; not generated motion metrics',grid_times=plan['scope']['grid_times'],rows=rows,summaries=summaries,groups_overlap=True,frames_include_lookahead=4))
        check()
    except BaseException as exc:error=repr(exc)
    finally:
        if torch is not None and host is not None:
            try:
                random.setstate(host[0]);np.random.set_state(host[1]);torch.set_rng_state(host[2]);torch.set_grad_enabled(flags_before['grad']);torch.set_num_threads(flags_before['threads'])
                restored=dict(RNG=rng_hash()==before_hash,flags=flags()==flags_before,CUDA_initialized=torch.cuda.is_initialized())
                require(restored['RNG'] and restored['flags'] and not restored['CUDA_initialized'],'CPU state restored without CUDA')
            except BaseException as exc:cleanup.append(repr(exc));error=error or repr(exc)
        rows_count=len(rows);rows.clear()
        motion=ids=stats=mean=scale=noise=clean=noisy=g=gaps=distance=old_length=geo_length=toy=bank=generator=case_rows=selected=None
        gc.collect()
        report=dict(status='COMPLETE_MATCHED_ROTATION_BRIDGE_CPU_NOT_QUALITY' if error is None else 'STOP_NO_AUTOMATIC_RETRY',identity=identity,nonce=plan['nonce'],error=error,error_stage=active_stage if error else None,cleanup_errors=cleanup,
                    endpoint_pairs=rows_count,source_count=len(noise_hashes),noise_hashes=noise_hashes,stats_content_hashes=stats_hashes,affected_controls=checks,
                    state_restoration=restored,model_calls=0,checkpoint_payload_reads=0,VJP=0,optimizer_updates=0,generation_calls=0,quality_scores=0,
                    input_arrays_released=True,max_observed_rss_bytes=max_rss,elapsed_seconds=time.monotonic()-START,historical_neural_final_host_rng_flags='UNKNOWN_PRESERVED')
        save('result.json' if error is None else 'STOP.json',report)
    if error:raise RuntimeError(error)
    print(json.dumps(dict(status=report['status'],identity=identity,endpoint_pairs=rows_count)),flush=True)

if __name__=='__main__':main()
