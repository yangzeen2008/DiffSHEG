"""One bounded current-all40 CPU time-lag diagnostic; zero neural calls."""
import hashlib,json,math,os,pickle,random,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'logs/c010_current_time_lag_profile_CPU_20261109_v1'
RUN=ROOT/'logs/c010_current_time_lag_profile_real_LAN_20261109_once_v1'
START=time.monotonic()
if str(ROOT)not in sys.path:sys.path.insert(0,str(ROOT))
from assets.measure_c010_current_four_corner_signed_support_v1 import ScopedIO

def digest(b):return hashlib.sha256(b).hexdigest()

class DiagnosticIO(ScopedIO):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.details=[]
    def audit(self,event,args):
        try:super().audit(event,args)
        except PermissionError as exc:
            if len(self.details)<64:
                self.details.append(dict(event=event,path=str(args[0])[:512]if args else None,reason=str(exc)[:512]))
            raise

def profile_matrix(matrix,start,stop):
    sub=matrix[start:stop,start:stop]
    return [float(sub.diagonal(offset=lag).mean())for lag in range(1,stop-start)]

def main():
    import psutil
    me=psutil.Process();plan_path=PREP/'plan.json';plan=json.loads(plan_path.read_text('utf-8'))
    auth=json.loads((PREP/'start_AUTHORIZED.json').read_text('utf-8'))
    assert plan['role']=='current_all40_time_lag_profile_cpu_only'and plan['budget']['total_seconds']==180
    assert auth['plan_sha256']==digest(plan_path.read_bytes())and auth['standing_autonomy_authorized']is True
    assert auth['fresh_research_cap_seconds']==180 and auth['old_unused_budget_reused']is False
    RUN.mkdir(exist_ok=False);(RUN/'cases').mkdir(exist_ok=False)
    identity=dict(pid=me.pid,create_time=me.create_time())
    inputs={str(Path(b['path']).resolve()):b for b in plan['input_bindings']}
    names=[x['case_id']+'_'+x['track']+'.json'for x in plan['cases']]
    io=DiagnosticIO(RUN,list(inputs)+[plan_path,PREP/'start_AUTHORIZED.json'],[ROOT/n for n in plan['source_bindings']],names,
        [ROOT/'.venv',sys.base_prefix,Path(os.environ['SystemRoot'])/'System32'])
    sys.dont_write_bytecode=True;sys.addaudithook(io.audit)
    def save(path,value,progress=False):
        raw=json.dumps(value,indent=2,allow_nan=False).encode('utf-8');assert len(raw)<=1<<20
        with path.open('wb'if progress else'xb')as f:f.write(raw)
        return dict(path=str(path),bytes=len(raw),sha256=digest(raw))
    save(RUN/'claim.json',dict(identity=identity,nonce=plan['nonce'],started=time.time()))
    counts=dict(bundle_arrays_read=0,physical_started=0,physical_completed=0,gesture_pairs_started=0,gesture_pairs_completed=0,
        face_pairs_started=0,face_pairs_completed=0,profile_group_rows=0,full_group_matches=0)
    phase='SETUP';phase_start=START;max_rss=0;packets=[];torch=None;np=None;before=None;restored=False
    stdlib_entry=random.getstate()
    def check():
        nonlocal max_rss
        max_rss=max(max_rss,me.memory_info().rss)
        assert time.monotonic()-START<140 and time.monotonic()-phase_start<dict(SETUP=10,CPU_PHYSICAL=120,FINAL=10)[phase]
        assert max_rss<=2<<30 and psutil.virtual_memory().available>=4<<30 and psutil.disk_usage(str(ROOT)).free>=16<<30
        assert sum(q.stat().st_size for q in RUN.rglob('*')if q.is_file())<=4<<20
        assert not me.children(recursive=True)
    def checked(path):
        check();q=Path(path).resolve();b=inputs[str(q)];raw=q.read_bytes()
        assert len(raw)==b['bytes']<=1<<20 and digest(raw)==b['sha256'];return q
    def forbid(*a,**kw):raise RuntimeError('Forbidden model/optimizer/VJP/CUDA/checkpoint/subprocess operation')
    def flags():
        return dict(grad=torch.is_grad_enabled(),threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
            dtype=str(torch.get_default_dtype()),np_errors=np.geterr(),deterministic=torch.are_deterministic_algorithms_enabled(),
            cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,matmul_tf32=torch.backends.cuda.matmul.allow_tf32)
    try:
        check();assert len(plan['cases'])==40 and len(set(names))==40
        for name,expected in plan['source_bindings'].items():assert digest((ROOT/name).read_bytes())==expected,name
        assert sum(b['bytes']for b in inputs.values())<=40<<20
        for p in inputs:checked(p)
        generation=json.loads(checked(plan['generation_complete']['path']).read_text('utf-8'))
        keys={(x['case_id'],x['track'])for x in plan['cases']}
        assert len(generation['receipts'])==40 and {(x['case_id'],x['track'])for x in generation['receipts']}==keys
        assert all(x['status']=='GENERATION_COMPLETE'and x['frames']==60 for x in generation['receipts'])
        metrics_done=json.loads(checked(plan['metric_complete']['path']).read_text('utf-8'))
        assert len(metrics_done['cases'])==40 and {(x['case_id'],x['track'])for x in metrics_done['cases']}==keys
        quality=json.loads(checked(plan['quality_index']['path']).read_text('utf-8'))
        assert len(quality['comparisons'])==6 and all(x['numerical_gate']=='REGRESSION_STOP'for x in quality['comparisons'].values())
        reference=json.loads(checked(plan['reference']['path']).read_text('utf-8'))
        import numpy as np
        import torch
        assert not torch.cuda.is_initialized()
        def rng():return digest(pickle.dumps((random.getstate(),np.random.get_state(),bytes(torch.get_rng_state())),protocol=4))
        before=rng();original_flags=flags()
        from utils.c010_arm_screen_metrics import _dependencies,_load_bundle,_array,_array_sha,STATS
        deps=_dependencies()
        assert deps['np']is np and deps['torch']is torch
        torch.load=torch.save=torch.serialization.load=torch.serialization.save=forbid
        torch.autograd.grad=torch.Tensor.backward=torch.optim.Optimizer.__init__=forbid
        torch.nn.Module._call_impl=forbid;torch.cuda._lazy_init=forbid
        groups,faces=deps['groups'](deps['names'])
        assert len(groups)==5 and len(faces)==3
        setup_seconds=time.monotonic()-START;assert setup_seconds<10
        phase='CPU_PHYSICAL';phase_start=time.monotonic();residual_max=0.0
        with torch.no_grad():
            for case in plan['cases']:
                check();key=case['case_id']+'_'+case['track']
                metric=json.loads(checked(case['metric']['path']).read_text('utf-8'))
                metadata=json.loads(checked(case['metadata']['path']).read_text('utf-8'))
                assert metric['input_bundle_sha256']==case['bundle']['sha256']and metric['metadata_sha256']==case['metadata']['sha256']
                assert digest(json.dumps(metadata['source'],sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8'))==case['source_metadata_sha256']
                assert metadata['conditions_sha256']==case['conditions_sha256']and metadata['noise_sha256']==case['noise_sha256']
                arrays=_load_bundle(checked(case['bundle']['path']),np);counts['bundle_arrays_read']+=1
                pred=_array(arrays['prediction'],(60,192),'prediction',np);target=_array(arrays['target'],(60,192),'target',np)
                stats={k:_array(arrays[k],(141 if k.startswith('aa_')else 51,),k,np)for k in STATS}
                assert _array_sha(pred)==metric['metrics']['capture_sha256']
                stats_sha=digest(''.join(_array_sha(stats[k])for k in STATS).encode('ascii'))
                assert stats_sha==case['statistics_sha256']
                assert digest((_array_sha(target)+stats_sha+case['source_metadata_sha256']).encode('ascii'))==case['target_sha256']==metric['metrics']['target_sha256']
                norm=dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],face_mean=stats['face_mean'],face_std=stats['face_std'])
                packet=dict(case_id=case['case_id'],source=case['source'],seed=case['seed'],track=case['track'],alias=case['alias'],profiles={},reconstruction={})
                for label,value in [('prediction',pred),('target',target)]:
                    check();counts['physical_started']+=1
                    rotations,face=deps['physical'](torch.from_numpy(value[None]),**norm);counts['physical_completed']+=1
                    counts['gesture_pairs_started']+=1
                    gp=deps['rotation_log'](rotations[:,:,None].transpose(-1,-2)@rotations[:,None,:]).square().sum(-1)
                    counts['gesture_pairs_completed']+=1
                    counts['face_pairs_started']+=1
                    fp=(face[:,:,None,:]-face[:,None,:,:]).square();counts['face_pairs_completed']+=1
                    for kind,pairs,groupmap,factor in [('gesture',gp,groups,1.0),('face',fp,faces,.5)]:
                        for group,ids in groupmap.items():
                            check();matrix=pairs[...,ids].mean(dim=-1)[0]
                            item=packet['profiles'].setdefault(kind+'/'+group,{})
                            curve={support:profile_matrix(matrix,a,b)for support,a,b in [('full60',0,60),('first30',0,30),('later30',30,60)]}
                            assert [len(v)for v in curve.values()]==[59,29,29]
                            counts['profile_group_rows']+=117;item[label]=curve
                            F=factor*2*math.fsum((60-l)*v for l,v in enumerate(curve['full60'],1))/3600
                            W=factor*math.fsum(float(matrix[a:a+10,a:a+10].mean())for a in range(0,60,10))/6
                            X=(6*F-W)/5 if kind=='gesture'else F-W
                            ref=reference[key][kind+'/'+group]
                            checks=[(F,ref[label+'_full_squared']),(W,ref[label+'_within_block_mean_squared']),
                                (X,ref[label+'_cross_or_between_squared'])]
                            assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)for a,b in checks)
                            residual=max(abs(a-b)for a,b in checks);residual_max=max(residual_max,residual)
                            packet['reconstruction'].setdefault(kind+'/'+group,{})[label]=dict(full_squared=F,within_squared=W,cross_or_between_squared=X,max_residual=residual)
                            counts['full_group_matches']+=1
                    del gp,fp,rotations,face
                for name,control in packet['reconstruction'].items():
                    kind,group=name.split('/');rawkind='gesture_pairwise_rms_radians'if kind=='gesture'else'face_temporal_std_coefficients'
                    actual=abs(math.sqrt(control['prediction']['full_squared'])-math.sqrt(control['target']['full_squared']))
                    expected=metric['metrics']['native173']['amplitude_absolute_error/full/0:60/'+rawkind+'/'+group]
                    assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12)
                packets.append(save(RUN/'cases'/(key+'.json'),packet))
                save(RUN/'progress.json',dict(identity=identity,phase=phase,last_case=key,counts=counts,elapsed_seconds=time.monotonic()-START),progress=True)
                del arrays,pred,target,stats,packet
        physical_seconds=time.monotonic()-phase_start
        assert counts==dict(bundle_arrays_read=40,physical_started=80,physical_completed=80,gesture_pairs_started=80,gesture_pairs_completed=80,
            face_pairs_started=80,face_pairs_completed=80,profile_group_rows=74880,full_group_matches=640)
        assert before==rng()
        torch.set_num_threads(original_flags['threads'])
        assert flags()==original_flags and not torch.cuda.is_initialized()
        random.setstate(stdlib_entry);assert random.getstate()==stdlib_entry;restored=True
        assert not any(n.split('.')[0]in('models','trainers')for n in sys.modules)
        phase='FINAL';phase_start=time.monotonic();check()
        result=dict(status='COMPLETE_CURRENT_ALL40_TIME_LAG_PROFILE_NOT_QUALITY_ADMISSION',identity=identity,nonce=plan['nonce'],packets=packets,
            counts=counts,case_profile_rows=37440,max_reconstruction_absolute_residual=residual_max,
            model_calls=0,VJP=0,updates=0,optimizer_constructions=0,weights_read=0,checkpoint_writes=0,new_full_producers=0,new_Q_calls=0,
            capture_array_decodes=0,current_bundle_array_reads=40,old_candidate_array_reads=0,
            phase_rng_unchanged=True,observed_flags_restored=True,stdlib_entry_random_restored=restored,cuda_initialized=False,
            IO_rejections=io.rejections,IO_rejection_details=io.details,IO_details_complete=io.rejections==len(io.details),
            max_observed_rss_bytes=max_rss,setup_seconds=setup_seconds,physical_seconds=physical_seconds,elapsed_seconds=time.monotonic()-START,
            historical_neural_UNKNOWN_IO11_observer_UNKNOWN_and_32MiB='PRESERVED')
        save(RUN/'result.json',result);print(json.dumps(dict(status=result['status'],identity=identity,counts=counts)),flush=True)
    except BaseException as exc:
        save(RUN/'STOP.json',dict(status='STOP',error=repr(exc),identity=identity,nonce=plan['nonce'],phase=phase,counts=counts,
            published_packets=packets,elapsed_seconds=time.monotonic()-START,model_calls_authorized=0,
            phase_rng_unchanged=None,observed_flags_restored=None,stdlib_random_restored=restored,
            IO_rejections=io.rejections,IO_rejection_details=io.details))
        raise
if __name__=='__main__':main()
