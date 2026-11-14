"""One future owned CPU proof search; no parameter-coordinate solve or GPU."""
from pathlib import Path
import ctypes,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e580_matched_pilot_bank_and_driver_20261020';OUT=ROOT/NS
PREP='logs/e580_selected_bank_preflight_20261020'
SOURCE='assets/execute_e580_selected_bank_v1.py'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']


def check(b):c.require(bind(b['path'])==b,'Frozen CPU proof input '+b['path'])


def save(folder,name,value):
    with (folder/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind((folder/name).relative_to(ROOT).as_posix())


def deadline(token,stop):
    now=time.monotonic_ns()
    c.require(token['owner_deadline_ns']-token['owner_start_ns']==120*10**9,'Original120-second CPU owner')
    c.require(token['owner_start_ns']<=now<token['owner_deadline_ns'],'CPU_PROOF_OWNER_DEADLINE')
    c.require(not stop.exists(),'CPU_PROOF_STOP')


def owned(folder,prefix,args,token,env,guard=False):
    qpc,unused,closer,support=c.helpers();jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding'])
    job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();triggered=False
    def budget():
        nonlocal peak,triggered
        c.require(time.monotonic()-began<(5 if guard else 100),'CPU owner phase watchdog')
        if not guard:deadline(token,folder/'STOP.json')
        if job is not None:
            members=job.members();peak=max(peak,sum(r['rss_bytes'] for r in members.values()))
            c.require(len(members)<=1 and peak<(256<<20 if guard else 2<<30),'One CPU child and RSS cap')
        if guard and prefix=='STOP' and not triggered and (folder/'STOP_guard_ready_v1.json').exists():
            save(folder,'STOP_guard_STOP.json',dict(reason='Actual production CPU STOP preflight'));triggered=True
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (folder/(prefix+'_stdout.txt')).open('xb') as stdout,(folder/(prefix+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE)]+args,cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E580_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.01 if guard else .1)
        c.require(proc.returncode==0,'Actual original CPU worker returned0')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    result=dict(errors=errors,owned_cleanup=cleanup,resources_closed=bool(cleanup and closed(cleanup)),
        peak_RSS_bytes=peak,phase_seconds=time.monotonic()-began)
    save(folder,prefix+'_owned_outcome_v1.json',result);return result


def guard_worker(mode):
    c.framework_free();folder=ROOT/PREP;token=read(PREP+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E580_NONCE')==token['nonce'],'Original CPU guard identity')
    check(token['executor_binding']);stop=folder/(mode+'_guard_STOP.json');deadline(token,stop)
    save(folder,mode+'_guard_ready_v1.json',dict(original_descriptor=token,framework_imported=False))
    try:
        while True:deadline(token,stop);time.sleep(.005)
    except RuntimeError as exc:
        expected='CPU_PROOF_STOP' if mode=='STOP' else 'CPU_PROOF_OWNER_DEADLINE'
        c.require(str(exc)==expected,'Exact production guard condition')
        save(folder,mode+'_guard_result_v1.json',dict(status='PASS_ACTUAL_CPU_PRODUCTION_GUARD',condition=str(exc),solver_calls=0,new_GPU_calls=0))


def test_guard(mode,environment):
    start=time.monotonic_ns()-(119*10**9 if mode=='DEADLINE' else 0)
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9,executor_binding=bind(SOURCE))
    save(ROOT/PREP,mode+'_guard_token_v1.json',token)
    out=owned(ROOT/PREP,mode,['--guard-worker',mode],token,environment,True)
    c.require(not out['errors'] and out['resources_closed'],'Actual CPU production STOP/deadline resources closed')


"""Executor body, evaluated only after the original owned-lifecycle definitions."""


"""Selected train-cache export only; actual dataset methods, never a model."""


def worker():
    c.framework_free();token=read(NS+'/run_consumed_v1.json');check(token['plan_binding']);plan=read(token['plan_binding']['path'])
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E580_NONCE')==token['nonce'] and sys.flags.isolated==sys.flags.no_site==1
        and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Original isolated CPU bank worker')
    for b in plan['input_bindings']:check(b)
    allowed={str((ROOT/b['path']).resolve()).casefold() for b in plan['raw_npy_bindings']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No exporter children/network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));suffix=path.suffix.lower()
            c.require(suffix not in ('.pt','.pth','.tar','.bin'),'No model/checkpoint/map')
            if suffix=='.npy':c.require(str(path.resolve()).casefold() in allowed,'Only selected HuBERT records and four statistics')
            if suffix=='.npz':c.require(path.resolve().parent==OUT,'Only fresh own exported banks, no archived outputs')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import ast,hashlib,pickle,types,lmdb,numpy as np,torch,psutil
    from utils.audio_conditioning import resize_hubert_tokens
    torch.set_num_threads(1);torch.set_grad_enabled(False);process=psutil.Process();began=time.monotonic();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);deadline(token,OUT/'STOP.json')
        c.require(time.monotonic()-began<90 and peak<2<<30 and not torch.cuda.is_initialized()
            and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU90s/2GiB/no models or CUDA')
    # Compile the exact original two methods. No stand-in cache callback or fabricated data.
    source=(ROOT/'datasets/beat.py').read_text('utf8');tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BeatDataset')
    selected=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('_get_lmdb_env','__getitem__')]
    c.require(len(selected)==2,'Two exact original dataset methods')
    unit=ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='SelectedOriginalDatasetMethods',bases=[],keywords=[],body=selected,decorator_list=[])],type_ignores=[]))
    namespace=dict(os=os,lmdb=lmdb,pickle=pickle,np=np,torch=torch,resize_hubert_tokens=resize_hubert_tokens)
    exec(compile(unit,str(ROOT/'datasets/beat.py'),'exec'),namespace)
    obj=namespace['SelectedOriginalDatasetMethods']();cfg=read(plan['pilot_definition_binding']['path'])['configuration']
    obj.opt=types.SimpleNamespace(**cfg);obj.loader_type='train';obj.aud_feat_path=str(ROOT/plan['hubert_directory'])
    obj._lmdb_path=str(ROOT/plan['lmdb_directory']);obj._lmdb_owner_pid=os.getpid()
    original_identity=c.identity(c.plain(ROOT/plan['lmdb_directory']/'data.mdb'))
    stat_values={}
    for item in plan['statistic_files']:
        b=item['binding'];check(b);value=np.load(ROOT/b['path'],allow_pickle=False)
        c.require(value.shape==(141 if item['key'].startswith('aa_') else 51,) and np.isfinite(value).all(),'Original finite statistics')
        stat_values[item['key']]=value.copy()
    c.require((stat_values['aa_std']>=0).all() and (stat_values['face_std']>0).all(),'Original statistics standard deviations')
    descriptors=read(plan['selection_binding']['path'])['source_selection'];original_rows=[];records={};reads=[]
    hubert_expected={int(Path(b['path']).stem):b for b in plan['raw_npy_bindings'] if '/hubert_large_ls960_ft/' in b['path']}
    obj.lmdb_env=lmdb.open(obj._lmdb_path,readonly=True,lock=False,readahead=False,max_readers=32)
    try:
        for descriptor in descriptors:
            for index in descriptor['window_indices']:
                budget();c.require(index not in records,'Each allowed raw record exactly one descriptor')
                with obj.lmdb_env.begin(write=False) as txn:payload=txn.get(('{:005}'.format(index)).encode('ascii'))
                c.require(payload is not None,'Exact selected record exists');values=pickle.loads(payload)
                c.require(isinstance(values,(list,tuple)) and len(values)==9,'Original9-field BEAT cache schema')
                direct_aa=np.asarray(values[1]).reshape(34,141).astype(np.float32)
                direct_face=np.asarray(values[4]).reshape(34,51).astype(np.float32)
                check(hubert_expected[index]);raw_hubert=np.load(ROOT/hubert_expected[index]['path'],allow_pickle=False)
                direct_hubert=resize_hubert_tokens(torch.from_numpy(raw_hubert.copy()).float(),pose_frames=34).numpy()
                actual=obj[index]
                chosen={key:actual[key].numpy().copy() for key in ('pose_axis_angle','facial','aud_feat','pretrain_aud_feat','id','sem')}
                c.require(np.array_equal(chosen['pose_axis_angle'],direct_aa) and np.array_equal(chosen['facial'],direct_face)
                    and np.array_equal(chosen['aud_feat'],np.asarray(values[3]).astype(np.float32))
                    and np.array_equal(chosen['pretrain_aud_feat'],direct_hubert),'All selected motion/Mel/HuBERT equal actual production __getitem__')
                c.require(chosen['aud_feat'].shape==(34,128) and chosen['pretrain_aud_feat'].shape==(34,1024)
                    and chosen['id'].shape==(1,) and int(chosen['id'][0])==descriptor['speaker_bank_value']
                    and all(np.isfinite(x).all() for x in chosen.values()),'Actual shape/finite/speaker mapping')
                chosen['motion']=np.concatenate((chosen.pop('pose_axis_angle'),chosen.pop('facial')),axis=-1)
                records[index]=chosen
                original_rows.append(dict(index=index,clip=descriptor['clip'],role=descriptor['role'],speaker_bank_value=int(chosen['id'][0]),
                    original_pickle_sha256=hashlib.sha256(payload).hexdigest(),original_pickle_bytes=len(payload),hubert_binding=hubert_expected[index]))
            indices=descriptor['window_indices']
            for left,right in zip(indices,indices[1:]):
                c.require(right==left+1 and records[left]['motion'][10:].tobytes()==records[right]['motion'][:24].tobytes(),'Exact physical-time GT overlap for each original source chain')
    finally:
        obj.lmdb_env.close();obj.lmdb_env=None
    c.require(len(records)==416 and original_identity==c.identity(c.plain(ROOT/plan['lmdb_directory']/'data.mdb')),'All and only416 records; original LMDB identity unchanged, environment closed')
    training=[d for d in descriptors if d['role']=='pilot_training'];monitor=[d for d in descriptors if d['role']=='development_monitor']
    train_ids=sorted(i for d in training for i in d['window_indices'])
    def pack(indices):
        result=dict(indices=np.asarray(indices,dtype=np.int64))
        for key in ('motion','aud_feat','pretrain_aud_feat','id','sem'):result[key]=np.stack([records[i][key] for i in indices])
        result.update(stat_values);return result
    train=pack(train_ids);generation=dict(indices=np.asarray([d['window_indices'] for d in monitor],dtype=np.int64))
    for key in ('aud_feat','pretrain_aud_feat','id'):
        generation[key]=np.stack([np.stack([records[i][key] for i in d['window_indices']]) for d in monitor])
    generation.update(stat_values)
    gt=[]
    for d in monitor:
        pieces=[records[i]['motion'] for i in d['window_indices']]
        joined=np.concatenate([p[:10] for p in pieces[:3]]+[pieces[3]],axis=0)
        c.require(joined.shape==(64,192) and all(joined[k*10:k*10+34].tobytes()==p.tobytes() for k,p in enumerate(pieces)),'Exact64-frame own monitor GT, score only first60')
        gt.append(joined)
    scoring=dict(gt_normalized=np.stack(gt),**stat_values)
    c.require(set(generation)=={'indices','aud_feat','pretrain_aud_feat','id','aa_mean','aa_std','face_mean','face_std'}
        and set(scoring)=={'gt_normalized','aa_mean','aa_std','face_mean','face_std'},'Motion/GT absent from generation bank, audio absent from score bank')
    bindings={};shapes={}
    for name,bank in (('training',train),('monitor_generation',generation),('monitor_scoring',scoring)):
        budget();filename=name+'_bank_v1.npz'
        with (OUT/filename).open('xb') as stream:np.savez(stream,**bank);stream.flush();os.fsync(stream.fileno())
        bindings[name]=bind(NS+'/'+filename)
        with np.load(OUT/filename,allow_pickle=False) as again:
            c.require(set(again.files)==set(bank) and all(again[k].dtype==v.dtype and again[k].shape==v.shape and again[k].tobytes()==v.tobytes() for k,v in bank.items()),'Every exported field independently read back unchanged')
        shapes[name]={k:dict(shape=list(v.shape),dtype=v.dtype.str) for k,v in bank.items()}
    c.require(sum(b['bytes'] for b in bindings.values())<160<<20,'Three small selected banks below160MiB')
    for item in plan['statistic_files']:check(item['binding'])
    for b in plan['input_bindings']:check(b)
    budget();save(OUT,'selected_bank_export_manifest_v1.json',dict(status='PASS_E580_REAL_SELECTED_CACHE_EXPORT',bank_bindings=bindings,bank_shapes=shapes,
        source_records=original_rows,training_records=384,monitor_records=32,source_records_total=416,
        all_real_dataset_method_parity=True,all_time_overlap_exact=True,monitor_label_and_generation_separation=True,
        original_LMDB_identity=original_identity,original_LMDB_unchanged=True,LMDB_environment_closed=True,
        raw_cache_global_SHA_not_claimed=True,restricted_splits_read=False,models_loaded=False,CUDA_initialized=False,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,optimizer_updates=0))


def run():
    c.framework_free();c.require(not OUT.exists(),'One named selected-bank export attempt')
    ready=read(PREP+'/ready_selected_bank_export_scope_v1.json')
    for b in ready['input_bindings']:check(b)
    plan=read(ready['plan_binding']['path']);environment=read(plan['environment_binding']['path'])
    OUT.mkdir();save(OUT,'bank_export_plan_v1.json',plan);start=time.monotonic_ns()
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9,plan_binding=bind(NS+'/bank_export_plan_v1.json'))
    save(OUT,'run_consumed_v1.json',token);out=owned(OUT,'CPU',['--worker'],token,environment);errors=list(out['errors']);result=None
    if not errors and out['resources_closed']:
        try:
            result=read(NS+'/selected_bank_export_manifest_v1.json')
            for b in result['bank_bindings'].values():check(b)
            deadline(token,OUT/'STOP.json')
        except BaseException as exc:errors.append(dict(stage='parent_readback',message=str(exc)))
    save(OUT,'actual_bank_export_outcome_v1.json',dict(status='PASS_E580_SELECTED_BANK_EXPORT' if result and not errors else 'STOP_SELECTED_BANK_EXPORT_NO_RETRY',errors=errors,
        resources_closed=out['resources_closed'],owner_seconds=(time.monotonic_ns()-start)/1e9,new_GPU_calls=0,new_model_calls=0,optimizer_updates=0))
    print(json.dumps(read(NS+'/actual_bank_export_outcome_v1.json')));return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:raise SystemExit('Explicit owned CPU selected-bank entry only')
