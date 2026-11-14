# coding: utf-8
"""Read-only exact/native-binary callback audit at one existing selected point."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal as D
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/audit_e465_parameter_readiness_v1.py';HELPER='assets/parameter_stream_e464_v1.py'
NS='logs/e465_parameter_readiness_open_fix_20261019';OUT=ROOT/NS
SCOPE='logs/e464_parameter_readiness_20261019/next_corrected_CPU_readonly_map_execution_scope_v1.json'
def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');c.require(len(raw)<24<<20,'Bounded arithmetic artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def pack(v):return dict(numerator=str(v.numerator),denominator=str(v.denominator),float_diagnostic=float(v))



def worker():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');scope=read(SCOPE);catalog=read(scope['direction_catalog_binding']['path']);token=load('CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E465_NONCE')==token['nonce'],'Original owned map-readiness worker')
    allowed={(ROOT/v['raw_gradient']['binding']['path']).resolve() for v in catalog['directions']};allowed.add((ROOT/catalog['common_materials']['anchor_delta']['binding']['path']).resolve());opened=[]
    from assets.readonly_open_e465_v1 import read_event_is_readonly
    def audit(event,args):
        if event=='subprocess.Popen':raise RuntimeError('One CPU map worker forbids subprocesses')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));suffix=path.suffix.lower()
            if suffix in ('.tar','.pt','.pth'):raise RuntimeError('Checkpoint tensor contents forbidden in CPU readiness')
            if suffix=='.bin':
                c.require(read_event_is_readonly(path,args[1],args[2],allowed),'Only original24 read-only parameter maps')
                opened.append(str(path))
    sys.addaudithook(audit);physical=read(scope['physical_CPU_plan_binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(read(physical['platform_binding']['path'])['actual_metadata'],c.require)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-began<900,'MAP_READINESS_WORKER_WALL_LIMIT');c.require(peak<2<<30,'MAP_READINESS_WORKER_RSS_LIMIT');c.require(not (OUT/'STOP.json').exists(),'MAP_READINESS_STOP')
        c.require(not any(k.split('.')[0] in ('torch','models','trainers','scipy') for k in sys.modules),'No ML/solver imports in map readiness')
        c.require(sum(v.stat().st_size for v in OUT.iterdir() if v.is_file())<32<<20,'Readiness output32MiB')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    layout=catalog['named_layout'];c.require(len(layout)==552 and catalog['parameter_coordinates']==156042224 and len(catalog['directions'])==23,'Original23 maps/552 names/156M coordinates')
    from assets.parameter_stream_e464_v1 import stream_check
    receipts=[]
    for j,item in enumerate(catalog['directions']):
        budget();c.require(j==item['index'] and item['direction_sign']==(1 if j<20 else -1),'Fixed original column order/sign')
        proto=read(item['protocol_binding']['path']);c.require(c.snapshot(item['protocol_binding']['path'],budget)['binding']==item['protocol_binding'],'Original direction protocol SHA')
        rows={v['role']:v for v in proto['materials']};c.require(rows['direction']==item['raw_gradient'] and proto['direction_raw_norm']==item['raw_normalizer'] and proto['direction_named_digest']==item['direction_raw_named_digest'],'Actual raw map/normalizer/named binding')
        result=stream_check(np,item['raw_gradient'],layout,ROOT,c,budget,normalizer=item['raw_normalizer'],sign=item['direction_sign'],expected_named=item['direction_raw_named_digest'])
        result.update(index=j,metric=item['metric'],protocol_binding=item['protocol_binding'],original_raw_squared_norm=proto['direction_raw_squared_norm'],norm_numeric_rel=1e-10,norm_numeric_abs=1e-12,original_unit_squared_norm_abs=1e-10)
        result['raw_norm_passed']=math.isclose(result['raw_squared_norm'],proto['direction_raw_squared_norm'],rel_tol=1e-10,abs_tol=1e-12)
        result['unit_norm_passed']=abs(result['normalized_squared_norm']-1)<=1e-10
        result['passed']=result['raw_SHA_passed'] and result['raw_named_digest_passed'] and result['raw_norm_passed'] and result['unit_norm_passed'] and result['file_handle_closed']
        b=save('map_'+str(j).zfill(2)+'_full_content_review_v1.json',result);receipts.append(b);c.require(result['passed'],'Original map/named/normalization failure: '+item['raw_gradient']['binding']['path'])
        print(json.dumps(dict(completed_direction_maps=j+1,total=23,seconds=time.monotonic()-began)),flush=True)
    anchor=stream_check(np,catalog['common_materials']['anchor_delta'],layout,ROOT,c,budget)
    anchor_binding=save('original_anchor_displacement_full_content_review_v1.json',anchor);c.require(anchor['raw_SHA_passed'] and anchor['file_handle_closed'],'Original anchor displacement SHA/handle')
    for key in ['checkpoint','config','manifest']:
        row=catalog['common_materials'][key];c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Original runtime material identity: '+key)
        if key!='checkpoint':c.verify({k:row[k] for k in ['binding','identity']},budget)
    for item in catalog['directions']:c.require(c.identity(c.plain(ROOT/item['raw_gradient']['binding']['path']))==item['raw_gradient']['identity'],'All input map identities unchanged after full stream')
    for snap in plan['inputs']+plan['sources']+plan['protected']:c.verify(snap,budget)
    budget();save('CPU_review_v1.json',dict(status='PASS_E465_ALL23_ORIGINAL_DIRECTION_MAPS_AND_ANCHOR_FULL_CONTENT_VERIFIED',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,map_review_bindings=receipts,anchor_review_binding=anchor_binding,direction_map_count=23,anchor_displacement_count=1,raw_direction_map_bytes=sum(v['raw_gradient']['binding']['bytes'] for v in catalog['directions']),total_raw_bytes_read=24*156042224*8,named_tensors_per_map=552,coordinates_per_map=156042224,normalization_sign_pattern=[v['direction_sign'] for v in catalog['directions']],all_full_SHA_and_raw_named_passed=True,all_original_normalizer_gates_passed=True,all_handles_closed=True,checkpoint_tensor_contents_opened=False,parameter_map_read_open_count=len(opened),new_coefficients=0,new_solver_calls=0,new_parameter_map_exports=0,new_parameter_points=0,new_proxy_points=0,new_GPU_calls=0,new_AD_calls=0,new_updates=0,real_quality='147/173_NOT_REEVALUATED'))

def run():
    c.framework_free();c.require(not OUT.exists(),'Fresh read-only arithmetic audit');scope=read(SCOPE);old=read(scope['physical_CPU_plan_binding']['path'])
    from assets.finalize_e431_screen23_v1 import closed
    stopped=read(scope['stopped_CPU_outcome_binding']['path']);c.require(stopped['status']=='STOP_E464_NO_AUTOMATIC_RETRY' and closed(stopped['owned_cleanup']),'Original E464 stop and native cleanup preserved')
    outcome=read(scope['physical_CPU_outcome_binding']['path']);c.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original SLSQP worker/resources closed')
    for key,b in scope.items():
        if key.endswith('_binding'):c.require(c.snapshot(b['path'])['binding']==b,'Original arithmetic-audit scope')
    for snap in list(old['inputs'].values())+old['sources']+old['protected']:c.verify(snap)
    for source in [SOURCE,HELPER,'assets/readonly_open_e465_v1.py']:compile((ROOT/source).read_bytes(),source,'exec')
    tree=ast.parse((ROOT/SOURCE).read_bytes());c.require(not any(isinstance(n,ast.Call) and ((isinstance(n.func,ast.Name) and n.func.id in ('minimize','fixed_proxy','linprog')) or (isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','make_dual','dual_level','solve','lstsq'))) for n in ast.walk(tree)),'No solver, point constructor or AD path')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_CPU_ONLY_ALL23_MAPS_AND_ANCHOR_READINESS_AUDIT',inputs=list(old['inputs'].values())+[c.snapshot(SCOPE)]+[c.snapshot(b['path']) for key,b in scope.items() if key.endswith('_binding')],sources=old['sources']+[c.snapshot(SOURCE),c.snapshot(HELPER),c.snapshot('assets/readonly_open_e465_v1.py')],protected=old['protected'],worker_seconds=900,parent_seconds=960,CPU_RSS_bytes=2<<30,output_bytes=32<<20,automatic_retries=0,new_coefficients=0,new_solver_calls=0,new_GPU_calls=0))
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce));unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic();observations=dict(peak_member_count=0,peak_RSS_bytes=0,last_members={},violated_predicate=None)
    def budget():
        c.require(time.monotonic()-began<960 and not (OUT/'STOP.json').exists(),'Arithmetic parent960sec/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());observations.update(peak_member_count=max(observations['peak_member_count'],len(members)),peak_RSS_bytes=max(observations['peak_RSS_bytes'],rss),last_members=members)
            if len(members)>1:observations['violated_predicate']='MEMBER_COUNT';raise RuntimeError('ARITHMETIC_PARENT_MEMBER_COUNT_LIMIT')
            if rss>=2<<30:observations['violated_predicate']='RSS_BYTES';raise RuntimeError('ARITHMETIC_PARENT_RSS_LIMIT')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E465_NONCE=nonce),stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Read-only boundary arithmetic audit completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    c.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Arithmetic native resources closed')
    result=dict(status='PASS_E465_CPU_AND_RESOURCES_CLOSED' if not errors else 'STOP_E465_NO_AUTOMATIC_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,parent_resource_observations=observations);save('CPU_outcome_v1.json',result);print(json.dumps(dict(status=result['status'],errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    else:raise SystemExit('Use --run or --worker')
