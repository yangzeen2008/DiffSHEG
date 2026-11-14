"""Exclusive CPU-only predictor role. Never execute numerical work locally."""
import ast, csv, gzip, hashlib, io, json, os, pickle, sys, time
from pathlib import Path

R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_recording_memory_increment_CPU_20261109_v6'
RUN=R/'logs/c010_recording_memory_increment_real_LAN_20261109_once_v6'
WORK=R/'.lan-runtime/recording_memory_increment_v6'

def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=digest(b))
def save(n,o):
    b=json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False).encode()
    assert len(b)<=1<<20
    target=RUN/n;temp=RUN/(n+'.partial');assert not target.exists()
    with temp.open('xb') as f:f.write(b)
    os.rename(temp,target)

def main():
    import ctypes,socket
    user=ctypes.create_unicode_buffer(256);size=ctypes.c_ulong(256)
    assert ctypes.windll.advapi32.GetUserNameW(user,ctypes.byref(size))
    assert socket.gethostname()=='WIN-V3J7UIJ7742' and user.value=='Administrator'
    plan=read(P/'plan.json');auth=read(P/'start_AUTHORIZED.json')
    assert auth['plan_sha256']==bind(P/'plan.json')['sha256'] and auth['fresh_research_seconds']==200
    assert auth['standing_autonomy_authorized'] and not auth['old_unused_budget_reused']
    assert not RUN.exists();RUN.mkdir()
    os.environ['TEMP']=os.environ['TMP']=str(WORK)
    import psutil
    me=psutil.Process();identity=dict(pid=me.pid,create_time=me.create_time())
    save('claim.json',dict(identity=identity,nonce=plan['nonce']))
    began=time.monotonic();counts=dict(records_read=0,hubert_files_read=0,logical_payload_bytes=0,anchors=0,fits_started=0,fits_completed=0)
    phase='IMPORT';env=None;denials=[]
    def check():
        assert time.monotonic()-began<140,'Worker220s leaves shared280s for observer/exit'
        assert me.memory_info().rss<=4<<30 and counts['logical_payload_bytes']<=1<<30
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind'):
            denials.append(dict(event=event,args=repr(args)[:300]));raise RuntimeError('Forbidden process/network')
        if event=='import' and args[0].split('.')[0] in ('models','trainers'):
            raise RuntimeError('Model/trainer import forbidden')
        if event=='open':
            value=args[0]
            if not isinstance(value,(str,bytes,os.PathLike)):return
            try:q=Path(os.fsdecode(value)).resolve()
            except (ValueError,OSError):return
            if q==(R/'.lan-runtime/python3913/python39.zip') and not q.exists():return # Normal absent stdlib search;no file contents authorized.
            flags=args[2] if isinstance(args[2],int) else 0
            writing=bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if writing and not any(q.is_relative_to(x) for x in (RUN,WORK)):
                denials.append(dict(event='write',path=str(q)));raise RuntimeError('Write outside current roots')
            runtime_code=any(q.is_relative_to(Path(x)) for x in plan['runtime_read_roots']) and q.suffix.lower() in ('.py','.pyc','.pyd','.dll')
            if q.is_relative_to(R) and not q.is_relative_to(R/'.venv') and not runtime_code:
                allowed=set(plan['allowed_read_files'])
                if not writing and str(q) not in allowed and not any(q.is_relative_to(x) for x in (RUN,WORK)):
                    denials.append(dict(event='read',path=str(q)));raise RuntimeError('Undeclared project read')
    assert Path(sys.base_prefix).resolve()==(R/'.lan-runtime/python3913').resolve()
    sys.addaudithook(audit)
    def raw(p):
        b=p.read_bytes();counts['logical_payload_bytes']+=len(b);check();return b
    try:
        for name,h in plan['source_bindings'].items():assert digest((R/name).read_bytes())==h,name
        for b in plan['metadata_bindings']:assert bind(Path(b['path']))==b
        import numpy as np
        import lmdb
        import platform
        guard_source=R/'assets/development_sampling_platform_shell_probe_guard_v1.py'
        guard_ns={'__name__':'fixed_memory_platform_guard'}
        exec(compile(guard_source.read_text('utf-8'),str(guard_source),'exec'),guard_ns)
        guard=guard_ns['PlatformShellProbeGuard'](platform,phase='recording_memory_predictor_import')
        with guard:
            import torch
            import torch.nn.functional as F
        receipt=guard.receipt();assert receipt['restoration_complete'] and receipt['subprocess_calls_by_guard']==0
        save('platform_probe_guard_receipt.json',receipt)
        assert not torch.cuda.is_initialized()
        torch.set_num_threads(2);torch.set_grad_enabled(False)
        def forbidden(*a,**kw):raise RuntimeError('Neural/model/gradient/serialization forbidden')
        torch.load=torch.save=torch.serialization.load=torch.serialization.save=forbidden
        torch.nn.Module._call_impl=torch.Tensor.backward=torch.autograd.grad=forbidden
        torch.optim.Optimizer.__init__=torch.cuda._lazy_init=forbidden
        assert not denials,('Bootstrap IO rejected',denials)
        selected=read(P/'selection.json');anchors=selected['anchors'];assert len(anchors)==384
        def literal(path,name):
            tree=ast.parse(path.read_text('utf-8'))
            return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
        names=literal(R/'datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS')
        face_names=literal(R/'utils/deployment_contract.py','FACIAL_CHANNELS')
        tree=ast.parse((R/'utils/rollout_objectives.py').read_text('utf-8'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_groups')
        ns={'FACIAL_CHANNELS':face_names};exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_groups','exec'),ns)
        gg,fg=ns['_groups'](names)
        groups={**{'gesture/'+k:[3*i+j for i in v for j in range(3)] for k,v in gg.items()},
                **{'face/'+k:[141+i for i in v] for k,v in fg.items()}}
        assert len(groups)==8 and set().union(*map(set,groups.values()))==set(range(192))
        phase='DECODE';dbpath=Path(plan['lmdb_path'])
        env=lmdb.open(str(dbpath),readonly=True,lock=False,readahead=False,max_readers=32)
        assert env.stat()['entries']==38468
        class OnlyArrays(pickle.Unpickler):
            def find_class(self,module,name):
                if module in ('numpy','numpy.core.multiarray','numpy._core.multiarray') and name in ('ndarray','dtype','_reconstruct','scalar'):
                    return super().find_class(module,name)
                if module in ('numpy.core.numeric','numpy._core.numeric') and name=='_frombuffer':return super().find_class(module,name)
                raise RuntimeError('Non-array pickle class '+module+'.'+name)
        record_bindings=[];hubert_bindings=[];features=[];targets=[];identities=[];overlaps=[];leakage_checks=0
        with env.begin(write=False) as txn:
            for a in anchors:
                check();decoded=[]
                for index in (a['old_record_index'],a['current_record_index']):
                    key=f'{index:05d}'.encode();blob=txn.get(key);assert blob is not None and len(blob)<1<<20
                    counts['logical_payload_bytes']+=len(blob);counts['records_read']+=1;check()
                    record_bindings.append(dict(index=index,bytes=len(blob),sha256=digest(blob)))
                    item=OnlyArrays(io.BytesIO(blob)).load();assert len(item)==9
                    aa,fac,mel,vid=[np.asarray(item[i]) for i in (1,4,3,8)]
                    assert aa.shape[0]==fac.shape[0]==mel.shape[0]==34
                    aa=aa.astype(np.float32).reshape(34,-1);fac=fac.astype(np.float32).reshape(34,-1)
                    assert aa.shape==(34,141) and fac.shape==(34,51) and mel.ndim==2
                    assert vid.size==1 and int(vid.ravel()[0])==int(a['speaker'])-1
                    motion=np.concatenate([aa,fac],axis=1)
                    assert np.isfinite(motion).all() and np.isfinite(mel).all()
                    decoded.append((motion,mel.astype(np.float32)))
                old,cur=decoded
                assert np.array_equal(old[0][20:34],cur[0][:14]),'Selected temporal identity mismatch'
                overlaps.append(dict(clip=a['clip'],anchor=a['anchor'],sha256=digest(old[0][20:34].tobytes())))
                hp=Path(plan['hubert_dir'])/f"{a['current_record_index']:05d}.npy";hb=raw(hp)
                h=np.load(io.BytesIO(hb),allow_pickle=False);assert h.ndim==2 and h.shape[1]==1024 and np.isfinite(h).all()
                counts['hubert_files_read']+=1;hubert_bindings.append(dict(path=str(hp),bytes=len(hb),sha256=digest(hb)))
                interp=F.interpolate(torch.from_numpy(h.copy()).float().swapaxes(-1,-2).unsqueeze(0),size=34,mode='linear',align_corners=True).swapaxes(-1,-2).squeeze().numpy()
                C=np.concatenate([cur[1].ravel(),interp.ravel()]).astype(np.float64)
                H=cur[0][:20].ravel().astype(np.float64);O=old[0][:20].ravel().astype(np.float64)
                poisoned=cur[0].copy();poisoned[20:]=12345
                assert np.array_equal(poisoned[:20].ravel().astype(np.float64),H)
                leakage_checks+=1
                seed=int(digest(('1234:'+a['clip']+':'+str(a['anchor'])).encode())[:16],16)
                N=np.random.default_rng(seed).standard_normal(H.shape)
                features.append((C,H,O,N));targets.append(cur[0][20:30].astype(np.float64));identities.append(a)
                counts['anchors']+=1
        env.close();env=None
        assert counts['records_read']==768 and counts['hubert_files_read']==384 and counts['anchors']==384
        assert 2*counts['logical_payload_bytes']<=1<<30,'Reserve exact selected payload observer reread'
        # Metadata grouping is mandatory; no feature/target outcome selected the split.
        fit=np.array([x['split']=='fit' for x in identities]);assert fit.sum()==256 and (~fit).sum()==128
        assert not ({x['key'] for x in identities if x['split']=='fit'} & {x['key'] for x in identities if x['split']=='test'})
        Y=np.stack(targets);assert Y.shape==(384,10,192)
        stats=[];blocks=[]
        def arrsha(a):return digest(np.ascontiguousarray(a,dtype='<f8').tobytes())
        for k in range(4):
            b=np.stack([x[k] for x in features]);mu=b[fit].mean(0);sd=np.maximum(b[fit].std(0),1e-6)
            z=(b-mu)/sd;assert np.isfinite(z).all();blocks.append(z)
            stats.append(dict(shape=list(b.shape),input_sha256=arrsha(b),fit_mu_sha256=arrsha(mu),fit_std_sha256=arrsha(sd)))
        del features,targets
        # Invariance check uses actual arrays but no extra fit: labels are not kernel inputs.
        assert blocks[1].shape==blocks[2].shape==blocks[3].shape==(384,3840)
        def distances(z):
            v=np.einsum('ij,ij->i',z,z);d=(v[:,None]+v[None,:]-2*z@z.T)/z.shape[1]
            assert d.min()>-1e-7;return np.maximum(d,0)
        ds=[distances(z) for z in blocks]
        sid=np.array([x['speaker'] for x in identities]);d_id=(sid[:,None]!=sid[None,:]).astype(float)
        common=ds[0]+ds[1]+d_id
        kernels={'old':np.exp(-common-ds[2]),'duplicate':np.exp(-common-ds[1]),'noise':np.exp(-common-ds[3])}
        save('data_identity_and_inputs.json',dict(records=record_bindings,hubert=hubert_bindings,overlap_witnesses=overlaps,
            feature_blocks=stats,target_sha256=arrsha(Y),future_label_poison_checks=leakage_checks,source_clip_identity_scope='Frozen builder/log cache-order contract,matching speaker IDs,and all384 exact14frame overlaps;not independent raw BVH reconstruction.',
            logical_payload_bytes=counts['logical_payload_bytes'],groups=groups))
        phase='FIT';Yfit=Y[fit].reshape(256,1920);mu=Yfit.mean(0);center=Yfit-mu
        predictions={};solves=[]
        for name,K in kernels.items():
            check();assert np.isfinite(K).all() and np.allclose(K,K.T,atol=1e-12) and np.allclose(np.diag(K),1,atol=1e-12)
            A=K[np.ix_(fit,fit)]+2.56*np.eye(256)
            counts['fits_started']+=1
            coeff=np.linalg.solve(A,center);rel=float(np.linalg.norm(A@coeff-center)/(1+np.linalg.norm(center)))
            assert rel<1e-10 and np.isfinite(coeff).all()
            pred=(K[:,fit]@coeff+mu).reshape(384,10,192)
            assert np.isfinite(pred).all();predictions[name]=pred;counts['fits_completed']+=1
            solves.append(dict(name=name,residual=rel,coeff_sha256=arrsha(coeff),prediction_sha256=arrsha(pred)))
            save('fit_'+name+'.json',solves[-1])
        assert counts['fits_completed']==3
        save('fits_complete_before_test_scoring.json',dict(solves=solves,fit_count=3,test_targets_used_for_fit=False,
            kernel_inputs_exclude_all_future_motion=True,fit_function_inputs='Kfit,Yfit only; all statistics fit-side only'))
        phase='SCORE';rows=[];clip_rows=[];all_errors={}
        for name,pred in predictions.items():
            error=pred-Y;all_errors[name]=error
            path=RUN/('signed_errors_'+name+'.npz');np.savez_compressed(path,error=error)
            assert path.stat().st_size<=16<<20
            for i,a in enumerate(identities):
                for group,indices in groups.items():
                    value=float(np.mean(error[i,:,indices]**2))
                    rows.append(dict(kernel=name,**{k:a[k] for k in ('clip','key','split','speaker','anchor')},group=group,mse=value))
        assert len(rows)==9216
        def table(name,rows):
            with gzip.open(RUN/name,'wt',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        table('all_9216_anchor_group_errors.csv.gz',rows)
        channel_rows=[]
        for name,error in all_errors.items():
            m=np.mean(error**2,axis=1)
            for i,a in enumerate(identities):
                for j in range(192):channel_rows.append(dict(kernel=name,clip=a['clip'],anchor=a['anchor'],split=a['split'],channel=j,mse=float(m[i,j])))
        table('all_221184_anchor_channel_errors.csv.gz',channel_rows);del channel_rows
        aggregates=[]
        for field in ('clip','key','speaker'):
            for value in sorted({x[field] for x in rows}):
                for split in ('fit','test'):
                    chosen=[x for x in rows if x[field]==value and x['split']==split]
                    if not chosen:continue
                    for group in groups:
                        vals={name:float(np.mean([x['mse'] for x in chosen if x['kernel']==name and x['group']==group])) for name in kernels}
                        aggregates.append(dict(level=field,value=value,split=split,group=group,**vals,old_minus_duplicate=vals['old']-vals['duplicate'],old_minus_noise=vals['old']-vals['noise']))
        primary=[x for x in aggregates if x['level']=='key' and x['split']=='test' and x['group']=='gesture/left_arm'];assert len(primary)==4
        H=all(x['old_minus_duplicate']<0 and x['old_minus_noise']<0 for x in primary)
        table('all_clip_key_speaker_group_aggregates.csv.gz',aggregates)
        phase='COMPLETE';assert not torch.cuda.is_initialized() and not denials
        check();save('result.json',dict(status='COMPLETE_FINITE_RECORDING_MEMORY_PREDICTOR_NOT_MOTION_QUALITY',H_older_predictive_increment=H,
            primary_all4_test_keys=primary,counts=counts,solves=solves,elapsed_seconds=time.monotonic()-began,
            source_identity_scope='Frozen cache/order contract and exact selected overlap witnesses;not raw-recording reconstruction certificate.',
            interpretation='Fixed kernel forecast only;not Bayes CI,Markov order,FM cause or joint improvement.',
            original_all6_REGRESSION_STOP_17340costs_30cores_and_UNKNOWNs='PRESERVED',denied_io_events=denials,
            CUDA_initialized=False,neural_model_calls=0,gradient_or_optimizer_updates=0,physical_or_Q_calls=0))
        save('output_manifest.json',dict(files=[bind(p) for p in sorted(RUN.iterdir()) if p.is_file()]))
        assert sum(p.stat().st_size for p in RUN.iterdir() if p.is_file())<32<<20
        print(json.dumps(dict(status='COMPLETE',H=H,counts=counts)),flush=True)
    except BaseException as e:
        if env is not None:env.close()
        save('STOP.json',dict(status='STOP_RECORDING_MEMORY_PREDICTOR',phase=phase,error=repr(e),counts=counts,denied_io_events=denials,elapsed_seconds=time.monotonic()-began))
        raise

if __name__=='__main__':main()
