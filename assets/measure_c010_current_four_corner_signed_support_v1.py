"""One bounded CPU physical readback; no model, old array or full scorer."""
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v1'
RUN=ROOT/'logs/c010_current_four_corner_signed_support_real_LAN_20261109_once_v1'
START=time.monotonic()
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def digest(raw):return hashlib.sha256(raw).hexdigest()
def pair_block_mask():return [[i//10==j//10 for j in range(60)]for i in range(60)]

class ScopedIO:
    def __init__(self,run,inputs,sources,case_names,libraries):
        self.run=Path(run).resolve();self.inputs={Path(p).resolve()for p in inputs}
        self.sources={Path(p).resolve()for p in sources};self.case_names=set(case_names)
        self.libraries=[Path(p).resolve()for p in libraries];self.rejections=0
    def permit(self,name,writing=False):
        q=Path(name).resolve()
        if writing:
            ok=q.parent==self.run and q.name in ('claim.json','progress.json','result.json','STOP.json')
            ok=ok or q.parent==self.run/'cases' and q.name in self.case_names
            if not ok:raise PermissionError('Only exclusive current scalar outputs writable')
        elif q not in self.inputs and q not in self.sources and not q.is_relative_to(self.run) and not any(q.is_relative_to(x)for x in self.libraries):
            raise PermissionError('Not a bound current input or software dependency: '+str(q))
        return q
    def audit(self,event,args):
        try:
            if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn','os.exec','os.spawn'):
                raise PermissionError('No subprocess in physical role')
            if event=='import' and str(args[0]).split('.')[0] in ('models','trainers'):
                raise PermissionError('No model/trainer imports')
            if event in ('os.remove','os.rmdir','os.rename','os.replace','os.mkdir','os.link','os.symlink','os.truncate'):
                raise PermissionError('No post-install filesystem mutation outside scalar opens')
            if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
                name=os.fsdecode(args[0]);mode=str(args[1]or'');flags=args[2]or 0
                if name.lower() in ('nul',os.devnull.lower(),r'\\.\nul'):return
                self.permit(name,any(x in mode for x in 'wax+')or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
        except PermissionError:
            self.rejections+=1;raise

def main():
    import psutil
    me=psutil.Process();plan_path=PREP/'plan.json';plan=json.loads(plan_path.read_text('utf-8'))
    auth=json.loads((PREP/'start_AUTHORIZED.json').read_text('utf-8'))
    assert auth['plan_sha256']==digest(plan_path.read_bytes()) and auth['standing_autonomy_authorized'] is True
    assert plan['role']=='current_four_corner_signed_support_cpu_only' and plan['budget']['total_seconds']==180
    RUN.mkdir(exist_ok=False);(RUN/'cases').mkdir(exist_ok=False)
    identity=dict(pid=me.pid,create_time=me.create_time());counts=dict(physical_started=0,physical_completed=0,
        amplitude_started=0,amplitude_completed=0,pair_tensors_started=0,pair_tensors_completed=0,new_rows=0,carried_rows=0)
    inputs={str(Path(x['path']).resolve()):x for x in plan['input_bindings']}
    output_names=[x['case_id']+'_'+x['track']+'.json'for x in plan['cases']]
    io=ScopedIO(RUN,list(inputs)+[plan_path,PREP/'start_AUTHORIZED.json'],
        [ROOT/x for x in plan['source_bindings']],output_names,[ROOT/'.venv',sys.base_prefix,Path(os.environ['SystemRoot'])/'System32'])
    sys.dont_write_bytecode=True
    sys.addaudithook(io.audit)
    def save(path,value,progress=False):
        raw=json.dumps(value,indent=2,allow_nan=False).encode('utf-8');assert len(raw)<=1<<20
        with path.open('wb' if progress else 'xb')as f:f.write(raw)
        return dict(path=str(path),bytes=len(raw),sha256=digest(raw))
    save(RUN/'claim.json',dict(identity=identity,nonce=plan['nonce'],started=time.time()))
    max_rss=0;phase='SETUP';phase_start=START;packets=[];torch=None;before=None;grad_before=None
    def check():
        nonlocal max_rss
        max_rss=max(max_rss,me.memory_info().rss)
        assert time.monotonic()-START<140 and time.monotonic()-phase_start<dict(SETUP=10,CPU_PHYSICAL=120,FINAL=10)[phase]
        assert max_rss<=2<<30 and psutil.virtual_memory().available>=4<<30 and psutil.disk_usage(str(ROOT)).free>=16<<30
        assert sum(x.stat().st_size for x in RUN.rglob('*')if x.is_file())<=4<<20
        assert not me.children(recursive=True)
    def checked(path):
        check();q=Path(path).resolve();b=inputs[str(q)];raw=q.read_bytes()
        assert len(raw)==b['bytes']<=1<<20 and digest(raw)==b['sha256'];return q
    def forbid(*args,**kwargs):raise RuntimeError('Forbidden neural, optimizer, CUDA, VJP or checkpoint operation')
    try:
        check()
        for path,sha in plan['source_bindings'].items():
            assert digest((ROOT/path).read_bytes())==sha,path
        for path in inputs:checked(path)
        from utils.c010_arm_screen_metrics import _dependencies,_load_bundle,_array,_array_sha,STATS
        deps=_dependencies();torch=deps['torch'];np=deps['np']
        from utils.rollout_objectives import _amplitude,_rotation_log
        assert not torch.cuda.is_initialized()
        torch.load=torch.save=torch.serialization.load=torch.serialization.save=forbid
        torch.autograd.grad=torch.Tensor.backward=torch.optim.Optimizer.__init__=forbid
        torch.nn.Module._call_impl=forbid;torch.cuda._lazy_init=forbid
        def rng():return digest(pickle.dumps((random.getstate(),np.random.get_state(),bytes(torch.get_rng_state())),protocol=4))
        before=rng();grad_before=torch.is_grad_enabled()
        carry=json.loads(checked(plan['carry_path']).read_text('utf-8'))
        assert len(carry['rows'])==560
        metrics={}
        for case in plan['cases']:
            m=json.loads(checked(case['metric']['path']).read_text('utf-8'))
            assert m['input_bundle_sha256']==case['bundle']['sha256']
            assert m['metrics']['target_sha256']==case['target_sha256']
            metrics[case['case_id'],case['track']]=m
        setup_seconds=time.monotonic()-START;assert setup_seconds<10
        phase='CPU_PHYSICAL';phase_start=time.monotonic();mask=torch.tensor(pair_block_mask(),dtype=torch.bool)
        assert mask.sum().item()==600 and (~mask).sum().item()==3000
        groups,faces=deps['groups'](deps['names'])
        with torch.no_grad():
            for case in plan['cases']:
                check();key=case['case_id'],case['track'];metric=metrics[key];rows=[];controls=[]
                if case['track']=='EE':
                    old=[x for x in carry['rows']if x['current_case_id']==case['case_id']];assert len(old)==56
                    for x in old:
                        field='amplitude_absolute_error/'+x['span']+'/'+str(x['start'])+':'+str(x['stop'])+'/'+x['kind']+'/'+x['group']
                        assert x['absolute_error']==metric['metrics']['native173'][field]
                    rows=old;counts['carried_rows']+=len(rows)
                else:
                    arrays=_load_bundle(checked(case['bundle']['path']),np)
                    pred=_array(arrays['prediction'],(60,192),'prediction',np);target=_array(arrays['target'],(60,192),'target',np)
                    stats={k:_array(arrays[k],(141 if k.startswith('aa_')else 51,),k,np)for k in STATS}
                    assert _array_sha(pred)==metric['metrics']['capture_sha256']
                    stats_hash=digest(''.join(_array_sha(stats[k])for k in STATS).encode('ascii'))
                    assert stats_hash==case['statistics_sha256']
                    assert digest((_array_sha(target)+stats_hash+case['source_metadata_sha256']).encode('ascii'))==case['target_sha256']
                    normalized=dict(mean_axis_angle=stats['aa_mean'],std_axis_angle=stats['aa_std'],face_mean=stats['face_mean'],face_std=stats['face_std'])
                    physical=[]
                    for value in (pred,target):
                        counts['physical_started']+=1;physical.append(deps['physical'](torch.from_numpy(value[None]),**normalized));counts['physical_completed']+=1
                    amps=[]
                    for rotations,face in physical:
                        by_span={}
                        for span,length in [('full',60),('block',10)]:
                            check();counts['amplitude_started']+=1
                            by_span[span]=_amplitude(rotations,face,groups,faces,length,1/15);counts['amplitude_completed']+=1
                        amps.append(by_span)
                    for span in ('full','block'):
                        for ap,at in zip(amps[0][span],amps[1][span]):
                            assert (ap['start'],ap['stop'])==(at['start'],at['stop'])
                            for kind in ('gesture_pairwise_rms_radians','face_temporal_std_coefficients'):
                                for group,pred_amp in ap[kind].items():
                                    target_amp=at[kind][group];signed=pred_amp-target_amp
                                    field='amplitude_absolute_error/'+span+'/'+str(ap['start'])+':'+str(ap['stop'])+'/'+kind+'/'+group
                                    expected=metric['metrics']['native173'][field];assert abs(signed)==expected
                                    rows.append(dict(clip=case['source'],seed=case['seed'],track=case['track'],current_case_id=case['case_id'],
                                        current_track=case['track'],current_alias=case['alias'],span=span,start=ap['start'],stop=ap['stop'],kind=kind,group=group,
                                        prediction=pred_amp,target=target_amp,signed_error=signed,absolute_error=abs(signed),original_absolute_error=expected,new_measurement=True))
                                    counts['new_rows']+=1
                    for label,(rotations,_),amp in zip(('prediction','target'),physical,amps):
                        check();counts['pair_tensors_started']+=1
                        pairs=_rotation_log(rotations[:,:,None].transpose(-1,-2)@rotations[:,None,:]).square().sum(-1)
                        counts['pair_tensors_completed']+=1
                        for group,ids in groups.items():
                            full=float(pairs[...,ids].mean());within=float(pairs[:,mask][...,ids].mean());cross=float(pairs[:,~mask][...,ids].mean())
                            af=amp['full'][0]['gesture_pairwise_rms_radians'][group]
                            wb=math.fsum(x['gesture_pairwise_rms_radians'][group]**2 for x in amp['block'])/6
                            derived=(6*af**2-wb)/5
                            comparisons=[(full,af**2),(within,wb),(cross,derived),(full,within/6+cross*5/6)]
                            assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)for a,b in comparisons)
                            controls.append(dict(kind=label,group=group,full_pair_mean_squared=full,within_pair_mean_squared=within,
                                cross_pair_mean_squared=cross,from_scalar_cross_squared=derived,max_absolute_identity_residual=max(abs(a-b)for a,b in comparisons)))
                        del pairs
                    del arrays,pred,target,stats,physical,amps
                assert len(rows)==56
                packet=dict(case_id=case['case_id'],track=case['track'],alias=case['alias'],rows=rows,
                    direct_pair_identity_controls=controls,new_physical_case=case['track']!='EE',source_metric=case['metric'],source_bundle=case['bundle'])
                packets.append(save(RUN/'cases'/(case['case_id']+'_'+case['track']+'.json'),packet))
                save(RUN/'progress.json',dict(identity=identity,phase=phase,last_case=case['case_id']+'_'+case['track'],counts=counts,elapsed_seconds=time.monotonic()-START),progress=True)
        physical_seconds=time.monotonic()-phase_start
        assert counts==dict(physical_started=60,physical_completed=60,amplitude_started=120,amplitude_completed=120,
            pair_tensors_started=60,pair_tensors_completed=60,new_rows=1680,carried_rows=560)
        assert before==rng() and grad_before==torch.is_grad_enabled() and not torch.cuda.is_initialized()
        assert not any(n.split('.')[0]in('models','trainers')for n in sys.modules)
        phase='FINAL';phase_start=time.monotonic();check()
        result=dict(status='COMPLETE_CURRENT_FOUR_CORNER_SIGNED_SUPPORT_NOT_QUALITY_ADMISSION',identity=identity,nonce=plan['nonce'],
            packets=packets,counts=counts,rows=2240,exact_original_absolute_matches_new=1680,exact_original_absolute_matches_carried=560,
            direct_new_pair_group_controls=300,model_calls=0,VJP=0,updates=0,optimizer_constructions=0,weights_read=0,
            checkpoint_writes=0,new_full_producers=0,new_Q_calls=0,new_bundle_array_reads=30,old_or_D00_array_reads=0,
            phase_rng_unchanged=True,grad_flag_unchanged=True,cuda_initialized=False,IO_rejections=io.rejections,
            max_observed_rss_bytes=max_rss,setup_seconds=setup_seconds,physical_seconds=physical_seconds,elapsed_seconds=time.monotonic()-START,
            historical_neural_host_UNKNOWN_and_current32MiB_NOT_CERTIFIED='PRESERVED')
        save(RUN/'result.json',result);print(json.dumps(dict(status=result['status'],identity=identity,counts=counts)),flush=True)
    except BaseException as exc:
        save(RUN/'STOP.json',dict(status='STOP',error=repr(exc),identity=identity,nonce=plan['nonce'],phase=phase,
            counts=counts,published_packets=packets,elapsed_seconds=time.monotonic()-START,model_calls_authorized=0,
            CPU_phase_RNG_unchanged=None,grad_flag_unchanged=None,cuda_initialized=None if torch is None else torch.cuda.is_initialized()))
        raise

if __name__=='__main__':main()
