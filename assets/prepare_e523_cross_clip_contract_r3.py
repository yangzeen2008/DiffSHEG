"""Owned CPU adapter and real saved-reference/native-contract replay."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,os,subprocess,sys,time,types,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e523_cross_clip_adapter_and_contract_20261020_r3';OUT=ROOT/NS
SOURCE='assets/prepare_e523_cross_clip_contract_r3.py';HELPER='assets/cross_clip_contract_e523_v1.py'
PREV='logs/e522_passed_case_and_open_validation_20261020'
SCOPE=PREV+'/next_CPU_first_cross_clip_case_preparation_scope_v1.json'


def read(path):return json.loads((ROOT/path).read_bytes())
def verify(b):c.require(c.snapshot(b['path'])['binding']==b,'Frozen first-case CPU input '+b['path'])
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<8<<20,'Bounded CPU contract artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']


def worker():
    c.framework_free();started=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E523_NONCE')==token['nonce']
        and c.snapshot(NS+'/CPU_plan_v1.json')['binding']==token['plan_binding'],'Original CPU preparation worker')
    blocked={str((ROOT/x).resolve()).casefold() for x in plan['blocked_parameter_paths']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'CPU preparation has no children/network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,'No checkpoint or parameter-map read in CPU preparation')
    sys.addaudithook(audit)
    for b in plan['input_bindings']:verify(b)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-started<90 and peak<2<<30 and not (OUT/'STOP.json').exists(),'CPU adapter90/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers','mmcv') for n in sys.modules),
            'Actual CPU evaluator only, no network or training module')
    def arrays(path):
        with np.load(ROOT/path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read('logs/e376_saved_anchor_fixed_point_20261018/protocol_v1.json'),budget)
    from assets.cross_clip_contract_e523_v1 import adapt,profile_output,compile_contract,review_output
    from assets.run_v5_rollout_stage0 import case_features
    design=read(plan['design_binding']['path']);bank=arrays(design['bank_binding']['path']);config=read(plan['config_binding']['path'])
    adapted=[];first=None
    for case in design['cases']:
        gen,score,routed=adapt(np,bank,case,c.require)
        features=case_features(gen,routed,types.SimpleNamespace(speaker_dim=config['speaker_dim'],PE=config['PE']),torch.device('cpu'))
        for w,feature in enumerate(features):
            i=case['source_index'];audio=feature['audio_emb'];hubert=feature['add_cond']['pretrain_aud_feat'];person=feature['person_id']
            c.require(len(features)==4 and audio.numpy().tobytes()==bank['mel'][i,w][None].tobytes()
                and hubert.numpy().tobytes()==bank['hubert'][i,w][None].tobytes()
                and person.shape==(1,config['speaker_dim']) and float(person.sum())==1
                and int(person.argmax())==int(bank['speaker'][i,w,0]) and feature['length'].tolist()==[34],
                'Original case_features sees exact new-case Mel/HuBERT/person without GT')
        c.require(score['gt_normalized'].tobytes()==bank['target_joined'][case['source_index']:case['source_index']+1,:64].tobytes(),
            'Exact separate scoring support, no output generated')
        adapted.append(dict(case_id=case['case_id'],source_index=case['source_index'],routed_source_index=0,
            speaker_value=int(bank['speaker'][case['source_index'],0,0]),features=4,generation_keys=sorted(gen),
            scoring_visible_frames=64,scoring_committed_frames=60,GT_in_generation=False,original_case_features_verified=True))
        if first is None:first=(gen,score,routed)
        budget()
    input_bindings=[]
    for name,data in (('first_case_generation_inputs_v1.npz',first[0]),('first_case_scoring_only_GT_v1.npz',first[1])):
        with (OUT/name).open('xb') as f:np.savez_compressed(f,**data);f.flush();os.fsync(f.fileno())
        back=arrays(NS+'/'+name)
        c.require(set(back)==set(data) and all(back[k].dtype==v.dtype and back[k].shape==v.shape and back[k].tobytes()==v.tobytes() for k,v in data.items()),
            'Persisted separated input view roundtrips byte-exact')
        input_bindings.append(c.snapshot(NS+'/'+name)['binding'])
    adapter=save('all8_case_adapter_and_first_separated_inputs_v1.json',dict(status='PASS_REAL_CASE_FEATURES_ALL8_AND_SEPARATE_FIRST_INPUTS',
        cases=adapted,first_case_routed=first[2],generation_binding=input_bindings[0],scoring_only_binding=input_bindings[1],
        GT_only_for_scoring=True,new_model_outputs=0))
    original_bank=arrays(plan['tuning_bank_binding']['path']);score={k:original_bank[k] for k in ('aa_mean','aa_std','face_mean','face_std','gt_normalized')}
    score['gt_normalized']=original_bank['gt_normalized'][0:1,:64].copy()
    old=arrays(plan['saved_reference_outputs_binding']['path']);candidate=arrays(plan['saved_E521_outputs_binding']['path'])['fixed_candidate_committed']
    B1metrics,B1profile=profile_output(np,torch,old['baseline_B1'],score,budget,c.require)
    CFMmetrics,CFMprofile=profile_output(np,torch,old['CFM_proposed_point'],score,budget,c.require)
    reference=read(plan['saved_reference_metrics_binding']['path'])['metrics']
    c.require(B1metrics==reference['baseline_B1'] and CFMmetrics==reference['CFM_proposed_point'],
        'Original real B1 and CFM saved outputs reproduce all original metrics exactly')
    template=read(plan['template_binding']['path']);contract=compile_contract(template,B1metrics,CFMmetrics,c.require)
    original_caps={r['metric']:r['original_native_cap'] for r in template['native173_original_direct_guards']}
    c.require({r['metric']:r['original_native_cap'] for r in contract['native173_original_direct_guards']}==original_caps,
        'All173 new compiler caps on old real references reproduce original dual-reference cap exactly')
    changed=[]
    for oldrow,newrow in zip(template['primitive_rows'],contract['primitive_rows']):
        c.require(oldrow['index']==newrow['index'] and oldrow['key']==newrow['key'],'Unchanged primitive topology')
        if any(F(Decimal(oldrow[k]))!=F(Decimal(newrow[k])) for k in ('lower_exact','upper_exact')):
            changed.append(dict(index=oldrow['index'],key=oldrow['key'],family=oldrow['family'],old_lower=oldrow['lower_exact'],new_lower=newrow['lower_exact'],
                old_upper=oldrow['upper_exact'],new_upper=newrow['upper_exact']))
    contract_binding=save('compiled_from_saved_real_B1_CFM_reference_contract_v1.json',contract)
    result=review_output(np,torch,candidate,score,contract,budget,c.require)
    previous=read(plan['saved_E521_details_binding']['path'])
    c.require(result['native_profile']==previous['native']['profiles']['fixed_candidate']
        and result['primitive_values']==[r['value'] for r in previous['all5985_actual_values']]
        and result['passed_native173']==173 and result['passed_canonical42']==42 and result['passed_floor1440']==1440
        and result['all_guards_passed'] and result['physical']['all_OR_passed'],
        'Actual saved E521 reproduces all native values, all5985 physical values and full finite pass')
    review_binding=save('real_saved_reference_and_E521_full_replay_v1.json',dict(status='PASS_REAL_B1_CFM_AND_E521_REPLAY',
        direct_cap_count=173,all173_original_caps_exact=True,all5985_original_E521_values_exact=True,
        passed_native173=173,passed_canonical42=42,passed_floor1440=1440,
        physical_failed_sides=result['physical']['failed_physical_sides'],OR_groups=result['physical']['OR_groups'],
        OR_alternatives=13680,all_guards_passed=True,physical_bound_changes_from_old_Scott_template=changed,
        old_two_Scott_local_prediction_caps_not_transferred=True,compiled_contract_binding=contract_binding,
        scientific_tolerance=0,new_model_calls=0,new_output_points=0))
    for b in plan['input_bindings']:verify(b)
    budget();save('CPU_result_v1.json',dict(status='COMPLETE_REAL_INPUT_ADAPTER_AND_CASE_LOCAL_GUARDS_REPLAY_INDEPENDENT_REVIEW_PENDING',
        adapter_binding=adapter,replay_binding=review_binding,contract_binding=contract_binding,
        all8_adapters_verified=True,first_new_case_reference_outputs_exist=False,first_new_case_contract_compiled=False,
        GPU_execution_ready=False,future_actual_triplet_executor_implemented=False,
        current_actual_quality='173/173_SINGLE_TUNED_CASE_UNCHANGED',CPU_seconds=time.monotonic()-started,peak_RSS_bytes=peak,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_output_points=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0))


def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh CPU input/contract stage, no automatic retry');scope=read(SCOPE)
    for b in scope['input_bindings']:verify(b)
    actual=read('logs/e521_fixed_reserve_candidate_20261020/execution_plan_v1.json')
    original=read(actual['original_runtime_protocol_binding']['path']);material={r['role']:r['binding'] for r in original['materials']}
    catalogue=read(actual['direction_catalog_binding']['path'])
    paths=[SOURCE,HELPER,'assets/audit_e376_saved_anchor_fixed_point_v1.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py','assets/saved_output_proxy_e433_v1.py','assets/run_v5_rollout_stage0.py','utils/rollout_objectives.py',
        'assets/experimental_rollout_pair_quality_v1.py','logs/e296_finite_points_20261014/finite_point_outputs_v1.npz',
        'logs/e296_finite_points_20261014/metrics_native_v1.json']
    inputs={b['path']:b for b in scope['input_bindings']}
    for path in paths:inputs[path]=c.snapshot(path)['binding']
    inputs[material['config']['path']]=material['config']
    previous=read(PREV+'/CPU_plan_v1.json');design=read(scope['validation_design_binding']['path'])
    for b in inputs.values():verify(b)
    blocked=[material['checkpoint']['path'],scope['CFM_delta_metadata_binding']['binding']['path'],
        catalogue['common_materials']['anchor_delta']['binding']['path']]+[r['raw_gradient']['binding']['path'] for r in catalogue['directions']]
    OUT.mkdir();pb=save('CPU_plan_v1.json',dict(input_bindings=list(inputs.values()),blocked_parameter_paths=blocked,
        design_binding=scope['validation_design_binding'],platform_binding=actual['platform_binding'],config_binding=material['config'],
        tuning_bank_binding=material['bank'],template_binding=previous['model_binding'],
        saved_reference_outputs_binding=inputs['logs/e296_finite_points_20261014/finite_point_outputs_v1.npz'],
        saved_reference_metrics_binding=inputs['logs/e296_finite_points_20261014/metrics_native_v1.json'],
        saved_E521_outputs_binding=next(b for b in scope['input_bindings'] if b['path']=='logs/e521_fixed_reserve_candidate_20261020/finite_point_outputs_v1.npz'),
        saved_E521_details_binding=next(b for b in scope['input_bindings'] if b['path']=='logs/e521_fixed_reserve_candidate_20261020/actual_native_and_physical_all_original_gates_v1.json'),
        worker_seconds=90,owner_seconds=110,RSS_cap_bytes=2<<30,automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=construction=cleanup=None;errors=[];peak=0;began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=pb))
    def budget():
        nonlocal peak
        c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU contract parent110/STOP')
        if job is not None:
            members=job.members();rss=sum(v['rss_bytes'] for v in members.values());peak=max(peak,rss)
            c.require(len(members)<=1 and rss<2<<30,'One CPU evaluator process/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,
                env=dict(os.environ,E523_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0,'Real CPU adapter and case-local contract replay completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='CPU adapter native cleanup incomplete'))
    save('CPU_owned_outcome_v1.json',dict(status='COMPLETE_CPU_ADAPTER_AND_CONTRACT_REPLAY' if not errors else 'STOP_CPU_ADAPTER_NO_RETRY',
        errors=errors,owned_cleanup=cleanup,resources_closed=resources,owner_seconds=time.monotonic()-began,peak_RSS_bytes=peak))
    c.require(not errors,'CPU adapter and owned resources completed');print(json.dumps(read(NS+'/CPU_result_v1.json')))


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:worker()
    elif sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Explicit CPU-only --run; no model inference or parameter construction')
