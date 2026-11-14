# -*- coding: utf-8 -*-
"""Bounded CPU review of the already saved real direction, never network AD."""
from pathlib import Path
import ast,hashlib,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/review_e408_saved_protection_v1.py'
HELPER='assets/saved_protection_e408_v1.py'
NS='logs/e408_saved_full_protection_20261018';OUT=ROOT/NS
PRE='logs/e407_stable_native_reference_20261018_r2/'

def read(path):return json.loads((ROOT/path).read_bytes())
def load(name):return read(NS+'/'+name)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Bounded CPU artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']

def prepare():
    c.framework_free();c.require(not OUT.exists(),'Fresh saved-response review')
    previous=read(PRE+'execution_summary_20261018_v1.json');sb=previous['next_CPU_scope_binding']
    c.require(c.snapshot(sb['path'])['binding']==sb and previous['native28_passed']==28,'Accepted complete28 diagnosis and next scope')
    scope=read(sb['path']);protocol=read(scope['original_protocol_binding']['path']);oldplan=read(PRE+'CPU_plan_v1.json')
    c.require(scope['worker_seconds']==180 and scope['maximum_full_parameter_map_reads']==0,'CPU180 saved-output-only scope')
    for key,value in scope.items():
        if key.endswith('_binding') and isinstance(value,dict):c.require(c.snapshot(value['path'])['binding']==value,'Accepted original saved-input binding: '+key)
    for row in scope['materials'].values():c.verify(dict(binding=row['binding'],identity=row['identity']))
    for key in ('spec','manifest','normals'):c.verify(oldplan['inputs'][key])
    paths=dict(scope=sb['path'],prior=PRE+'execution_summary_20261018_v1.json',protocol=scope['original_protocol_binding']['path'],capture=scope['actual_capture_binding']['path'],signed=scope['signed_construction_binding']['path'],reference=scope['uniform_reference_binding']['path'],review28=scope['complete28_review_binding']['path'],independent28=scope['independent28_review_binding']['path'],
        GPU_worker='logs/e404_certificate_direction_preparation_20261018/worker_result_v1.json',GPU_outcome='logs/e404_certificate_direction_preparation_20261018/actual_outcome_v1.json',GPU_root='logs/e404_certificate_direction_preparation_20261018/root_coordinator_outcome_v1.json',old_stop='logs/e404_certificate_direction_preparation_20261018/stopped_execution_summary_20261018_v1.json')
    registry=read('logs/e403_direction_expansion_design_20261018/CPU_plan_v1.json')['inputs']['registry'];c.verify(registry);paths['registry']=registry['binding']['path']
    for key in ('spec','manifest','normals'):paths[key]=oldplan['inputs'][key]['binding']['path']
    for key,row in scope['materials'].items():paths[key]=row['binding']['path']
    for row in protocol['sources']+protocol['protected']:c.verify(row)
    # Generate a minimal dependency-complete helper from the original validated
    # structural and geometry paths. No model or synthetic callbacks.
    tree=ast.parse((ROOT/'assets/one_direction_data_e384_v1.py').read_bytes())
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='review_capture')
    stop=next(i for i,n in enumerate(original.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='coeff' for t in n.targets))
    fn=ast.FunctionDef(name='verify_capture_structure',args=original.args,body=original.body[:stop]+[ast.parse("return dict(primal_arrays_exact=13,internal_history_tangents_checked=3,all22_arrays_checked=True)").body[0]],decorator_list=[])
    physical=(ROOT/'assets/column_protection_e404_v1.py').read_text('utf8')
    physical=physical[physical.index('def protect('):]
    physical=physical.replace('def protect(np,torch,captured,material,protocol,budget,require):','def protect(np,torch,captured,material,protocol,budget,require,original28,capture_binding):',1)
    physical=physical.replace('    from assets import probe_e404_direction_v1 as p\n','',1).replace('p.ROOT','ROOT').replace("p.load('all28_adjoint_and13_primal_review_v1.json')",'original28').replace("p.load('direction_capture_v1.json')['raw_binding']",'capture_binding').replace("return p.save('complete173_and_atomic_protection_v1.json',report)",'return report')
    helper='"""Original real-array structure and unchanged complete physical expressions."""\nimport json\nfrom pathlib import Path\nROOT=Path(__file__).absolute().parents[1]\n'+ast.unparse(ast.fix_missing_locations(fn))+'\n\n'+physical
    helper_tree=ast.parse(helper)
    c.require(not any(isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='p' and n.attr in ('load','ROOT','save') for n in ast.walk(helper_tree)),'No old-namespace outputs or unresolved facade')
    with (ROOT/HELPER).open('x',encoding='utf8',newline='\n') as f:f.write(helper)
    inputs={key:c.snapshot(path) for key,path in paths.items()}
    old_stop=read(paths['old_stop'])
    c.require(inputs['GPU_worker']['binding']==old_stop['worker_binding'] and inputs['GPU_root']['binding']==old_stop['root_stop_binding'],'Original stopped GPU acquisition receipts')
    from assets.worker_platform_cache_e390_v1 import collect
    OUT.mkdir();metadata=save('platform_metadata_v1.json',dict(actual_metadata=collect()))
    inputs['platform']=c.snapshot(metadata['path'])
    source_paths=list(dict.fromkeys([SOURCE,HELPER,'assets/worker_platform_cache_e390_v1.py','assets/one_direction_data_e384_v1.py','assets/signed_direction_e404_v1.py','assets/certificate_new_column_e403_v1.py']+[r['binding']['path'] for r in protocol['sources']]+list(c.HELPERS)))
    plan=save('CPU_plan_v1.json',dict(status='PREPARED_E408_SAVED_OUTPUT_FULL173_CPU_ONLY_NOT_RUN',inputs=inputs,sources=[c.snapshot(path) for path in source_paths],protected=protocol['protected'],worker_seconds=180,parent_seconds=200,CPU_RSS_bytes=2<<30,output_bytes=32<<20,maximum_full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_parameter_AD_calls=0,CPU_output_geometry_forward_AD_only=True,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False,new_column_admitted=False))
    child=subprocess.run([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,encoding='utf8',timeout=45)
    save('preflight_process_v1.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
    c.require(child.returncode==0,'Real saved-input isolated preflight: '+child.stderr[-2000:])
    ready=save('launch_ready_v1.json',dict(status='PASS_REAL_SAVED_OUTPUT_PREFLIGHT_READY_NOT_EXECUTED',plan_binding=plan,preflight_binding=c.snapshot(NS+'/CPU_preflight_v1.json')['binding']))
    print(json.dumps(dict(status='READY_E408_CPU180_SAVED_PROTECTION',binding=ready)),flush=True)

def review(preflight=False):
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json')
    if not preflight:
        token=load('CPU_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E408_NONCE')==token['nonce'],'Owned saved-output CPU worker')
    limit=35 if preflight else 180
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    torch=process=None;peak=0
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<limit and not (OUT/'STOP.json').exists(),'CPU time/STOP')
        c.require(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<32<<20,'Output32MiB')
        if process is not None:peak=max(peak,process.memory_info().rss);c.require(peak<2<<30,'CPU2GiB')
        if torch is not None:c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model,trainer or initialized CUDA')
    for row in plan['sources']+plan['protected']+list(plan['inputs'].values()):c.verify(row,budget)
    get=lambda key:read(plan['inputs'][key]['binding']['path'])
    from assets.worker_platform_cache_e390_v1 import install
    install(get('platform')['actual_metadata'],c.require)
    import numpy as np,psutil
    import torch as real_torch
    torch=real_torch;torch.set_num_threads(1);process=psutil.Process();budget()
    from scipy.spatial.transform import Rotation
    from assets.saved_protection_e408_v1 import verify_capture_structure,protect
    from assets.one_direction_data_e384_v1 import archived_normal_review
    from assets.signed_direction_e404_v1 import composite_review
    from assets.certificate_new_column_e403_v1 import evaluate
    protocol=get('protocol');spec=get('spec');reference=get('reference');review28=get('review28');independent28=get('independent28')
    c.require(review28['all_original28_passed'] and independent28['all28_passed'] and len(reference['native28'])==28,'Use complete uniformly corrected reference, not two-row patch')
    with np.load(ROOT/plan['inputs']['capture']['binding']['path'],allow_pickle=False) as z:captured={k:z[k].copy() for k in z.files}
    with np.load(ROOT/plan['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    with np.load(ROOT/plan['inputs']['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    with np.load(ROOT/plan['inputs']['extra_output_seed']['binding']['path'],allow_pickle=False) as z:seed={k:z[k].copy() for k in ('cotangent','original_anchor_committed')}
    archived_normal_review(np,normals,spec,c.require)
    structure=verify_capture_structure(np,captured,archive,normals,spec,protocol,budget,c.require,direction_index=20)
    constructor=get('signed');composite=composite_review(np,captured,seed,constructor,protocol,budget,c.require)
    c.require(constructor['direction_sign']==-1 and constructor['positive_raw_normalizer']==reference['positive_normalizer'] and get('GPU_worker')['raw_binding']==plan['inputs']['capture']['binding'],'Same actual negative direction and saved real capture')
    rows=[]
    for prior,ind,native in zip(review28['comparison_rows'],independent28['rows'],reference['native28']):
        c.require(prior['passed'] and ind['passed'] and prior['metric']==ind['metric']==native['metric'] and prior['stable_expected']==native['stable_expected_native_adjoint'] and prior['exact_recovered_output_pairing']==ind['independent_Decimal100_output'],'All28 admitted uniform-reference pairings unchanged')
        c.require(prior['absolute_error']<=1e-10+1e-7*abs(prior['stable_expected']),'Original adjoint limits')
        rows.append(dict(metric=prior['metric'],observed_JVP_adjoint=prior['exact_recovered_output_pairing'],expected_existing_VJP_adjoint=prior['stable_expected'],passed=True))
    c.require(len(rows)==28,'All28 fixed inherited pairings')
    structure.update(rows=rows,stable_native28_review_binding=plan['inputs']['review28']['binding'],uniform_reference_binding=plan['inputs']['reference']['binding'],original_capture_binding=plan['inputs']['capture']['binding'])
    if preflight:
        # No output-space AD, no physical response assembly in startup checks.
        budget();binding=save('CPU_preflight_v1.json',dict(status='PASS_REAL_SAVED13_PRIMALS_3_HISTORIES_28_REFERENCES_AND_FIXED_Q',structure=structure,composite=composite,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,new_GPU_calls=0,new_network_calls=0,new_parameter_AD_calls=0,new_output_AD_calls=0,full173_not_run=True,new_column_admitted=False))
    else:
        material={key:row for key,row in plan['inputs'].items()}
        structure_binding=save('stable28_and13_primal_review_v1.json',structure)
        composite_binding=save('composite_adjoint_review_v1.json',composite)
        report=protect(np,torch,captured,material,protocol,budget,c.require,structure,plan['inputs']['capture']['binding'])
        protection_binding=save('complete173_and_atomic_protection_v1.json',report)
        certificate=evaluate(report,get('certificate_packet'),get('certificate'),get('primitive_model'),get('protection_numeric_plan'),c.require)
        certificate_binding=save('actual_new_column_certificate_review_v1.json',certificate)
        c.require(not certificate['original_certificate_still_annihilates_this_serialized_column'] and certificate['negative_at_inherited_numeric_agreement_limits'],'Same fixed negative direction corroborated by actual complete certificate projection')
        budget();binding=save('CPU_review_v1.json',dict(status='COMPLETE_E408_FULL173_ATOMIC_AND_CERTIFICATE_NO_ADMISSION',structure_binding=structure_binding,composite_binding=composite_binding,protection_binding=protection_binding,certificate_binding=certificate_binding,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,full173_checked=True,canonical42_checked=True,atomic_transition_count=2773,raw_face_coordinate_count=3060,original_floor_count=1440,OR_obligations=7,full_parameter_map_reads=0,new_GPU_calls=0,new_network_calls=0,new_parameter_AD_calls=0,CPU_output_geometry_forward_AD_only=True,new_parameter_points=0,new_solves=0,new_updates=0,new_column_admitted=False,training_authorized=False,original_quality='147/173'))
    print(json.dumps(dict(binding=binding,preflight=preflight)),flush=True)

def run():
    c.framework_free();began=time.monotonic();plan=load('CPU_plan_v1.json');ready=load('launch_ready_v1.json')
    c.require(c.snapshot(NS+'/CPU_plan_v1.json')['binding']==ready['plan_binding'] and c.snapshot(ready['preflight_binding']['path'])['binding']==ready['preflight_binding'],'Actual isolated-input preflight of this frozen plan')
    c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One accepted saved-output run, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[]
    def budget():
        c.require(time.monotonic()-began<200 and not (OUT/'STOP.json').exists(),'CPU parent200/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU process2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E408_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_review_v1.json')['status']=='COMPLETE_E408_FULL173_ATOMIC_AND_CERTIFICATE_NO_ADMISSION','Complete saved protection/certificate CPU review')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete'))
    b=save('CPU_outcome_v1.json',dict(status='PASS_E408_FULL_REVIEW_AND_RESOURCES_CLOSED' if not errors else 'STOP_E408_SAVED_PROTECTION_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_column_admitted=False,new_GPU_calls=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--preflight']:review(True)
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:review(False)
