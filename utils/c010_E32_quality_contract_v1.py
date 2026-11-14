"""Separate E32 fixed16 zero-update quality identity. Template has no endpoint."""
from pathlib import Path
import copy

from utils import c010_e32_runtime_v2 as T
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity

ROOT=T.ROOT;read=T.read;digest=T.digest
DEFAULT=ROOT/'logs/c010_E32_quality_runtime_CPU_20261026/disabled_template_v1.json'
CE=ROOT/'logs/c010_ce2_fixed_single_attempt_20261024T212119Z/enabled_protocol_v1.json'
C32=ROOT/'logs/c010_C32_quality_real_20261025T044640Z/actual_run'
WQ=ROOT/'logs/c010_W544_quality_runtime_20261026/disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
FILES=('utils/c010_E32_quality_contract_v1.py','utils/c010_E32_quality_pipeline_v1.py','assets/run_c010_E32_quality_v1.py')
LIMITS=dict(owner_seconds=1800,worker_seconds=1680,watchdog_seconds=1740,CPU_scoring_seconds=120,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=128<<20,log_bytes=16<<20)


def schedule(development):
    return [dict(index=i,source_index=s,identity={**{k:r[k] for k in ('clip','source_speaker_id','window_indices')},'seed':seed})
        for i,(s,r,seed) in enumerate((s,r,seed) for s,r in enumerate(development) for seed in r['noise_seeds'])]


def build(path=DEFAULT,endpoint=None):
    ce=read(CE);old=read(C32/'capture_index_v1.json');wq=read(WQ)
    control_path=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z/actual_run/calibration_decision_v1.json'
    control=read(control_path);require(control['control_optimized'] and len(control['checks'])==4 and all(x['passed'] for x in control['checks']),'Existing C32 original-objective manipulation passes4/4')
    require(ce['parent']==wq['parent'] and ce['data']['development']==wq['data']['development'],'Same existing E9/development normalization provenance')
    cases=schedule(ce['data']['development']);require(len(cases)==len(old['cases'])==16,'Fixed16 support')
    for t,m in zip(cases,old['cases']):require(t['identity']==m['identity'] and m['endpoint_update']==32,'Exact C32 cached case support')
    paths=[CE,C32/'capture_index_v1.json',C32/'paired_metrics_v1.json',C32/'quality_decision_v1.json',control_path,WQ,T.DEFAULT]
    paths += [ROOT/f for f in FILES]
    paths += [ROOT/f for f in ('utils/c010_es_control_evaluation.py','utils/c010_arm_screen_metrics.py',
        'utils/c010_arm_zero_update_pipeline.py','utils/c010_es_bound_inputs.py','utils/c010_W544_quality_capture_v1.py',
        'assets/analyze_c010_C32_residual_transfer_v1.py','utils/c010_es_owned_process.py','utils/c010_pinned_output_scan_v2.py')]
    return dict(schema='c010_E32_fixed16_quality_protocol_v1',protocol_file=str(Path(path).resolve()),
        status='E32_QUALITY_TEMPLATE_NO_COMPLETED_ENDPOINT' if endpoint is None else 'BOUND_E32_QUALITY_DISABLED_NOT_EXECUTED',
        execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,
        endpoint=endpoint,cases=cases,data=dict(development=ce['data']['development']),parent=ce['parent'],
        parent_loader_source_bindings=ce['source_bindings'],source_bindings=ce['source_bindings'],local_bindings=[file_binding(p) for p in paths],
        C32_metrics_binding=file_binding(C32/'paired_metrics_v1.json'),C32_index_binding=file_binding(C32/'capture_index_v1.json'),
        C32_cases=old['cases'],stats=wq['stats'],arm_coordinates=wq['historical_arm_coordinates'],
        limits=LIMITS,field_cap=25600,candidate_cases=16,AD=0,updates=0,optimizer_instances=0,
        quality_rule=ce['quality'],quality_training_scope_reused=False,quality_auto_start=False,
        default_promotion=False,independent_confirmation=False,naturalness='NOT_MEASURED',automatic_retry=False,automatic_extension=False,queued_actions=[])


def endpoint_metadata(bundle,*,origin):
    """Pure validation; fixture metadata cannot produce real endpoint admission."""
    require(origin in ('synthetic_fixture','prospective_learning'),'Explicit endpoint provenance')
    c,w,r,e,life=(bundle[k] for k in ('completion','worker','readback','replay','lifecycle'))
    require(c['schema']=='c010_E32_learning_completion_v1' and c['status']=='E32_LEARNING_COMPLETE_NOT_QUALITY_OR_SUFFICIENCY','Completed E32 learning,not C32/E8/W544')
    require((c['fields'],c['AD'],c['updates'])==(166432,32,32) and all(type(c[k]) is int for k in ('fields','AD','updates')),'Exact E32 actual counts')
    require(w['origin']==origin and w['schema']=='c010_E32_worker_v1' and w['status']=='E32_LEARNING_COMPLETE_NOT_QUALITY' and w['failure'] is None,'Actual E32 worker provenance')
    require((w['fields'],w['AD_attempts'],w['AD_completed'],w['updates'],w['ES_label_payload_reads'])==(166432,32,32,32,36)
        and w['pending_AD'] is w['pending_update'] is None and w['completed_tasks']==[t['index'] for t in T.tasks()],'Complete fixed E32 task chain')
    require([x['step'] for x in w['snapshots']]==list(range(33)) and [x['step'] for x in w['gradient_traces']]==list(range(1,33)),'Complete E32 parameter/gradient archive')
    require(r['readback_version']==2 and r['status']==('SYNTHETIC_ROUNDOFF_READBACK_TEST_ONLY' if origin=='synthetic_fixture' else 'E32_ROUNDOFF_AWARE_ADAM_READBACK_PASS_NOT_QUALITY')
        and r['origin']==origin and r['snapshots']==33 and r['gradient_traces']==32 and r['independent_block_steps']==128,'New complete v2 CPU readback')
    require(e['status']=='EXACT_E8_HEAD_REPLAY_PASS' and e['new_snapshot']==w['snapshots'][8] and e['tolerance']==0 and e['Adam_reset_at8'] is False,'Exact E8 prefix reproduction')
    require(life['failure'] is None and life['resources_closed'] is c['resources_closed'] is True and life['remaining_job_PIDs']==[],'Closed complete learning owner')
    require(all(x['protocol_sha256']==c['protocol_sha256'] and x['attempt_nonce']==c['attempt_nonce'] for x in (w,r,life)),'Single learning attempt identity')
    require(not c['quality_evaluated'] and not w['quality_evaluated'] and not r['quality_evaluated'],'Learning receipt is never quality')
    return dict(status='SYNTHETIC_ENDPOINT_METADATA_TEST_ONLY' if origin=='synthetic_fixture' else 'E32_COMPLETION_METADATA_VALID_NOT_WEIGHT_CONTENT_VERIFICATION',snapshot=w['snapshots'][32])


def bind_endpoint(folder):
    folder=Path(folder).resolve(strict=True)
    names=dict(completion='completion_v1.json',worker='worker_result_v1.json',readback='CPU_readback_v1.json',replay='E8_replay_v1.json',lifecycle='lifecycle_v1.json')
    completion=read(folder/'completion_v1.json')
    require(completion['schema']=='c010_E32_learning_completion_v1' and completion['status']=='E32_LEARNING_COMPLETE_NOT_QUALITY_OR_SUFFICIENCY','Completed E32 identity before any other learning archive reads')
    bundle={k:(completion if k=='completion' else read(folder/f)) for k,f in names.items()}
    result=endpoint_metadata(bundle,origin='prospective_learning');token=read(folder/'owner_token_v1.json')
    train=T.load(token['protocol_file']);T.admit(train,token['launch_scope'])
    require(token['protocol_sha256']==T.digest(train)==bundle['completion']['protocol_sha256'] and token['nonce']==bundle['completion']['attempt_nonce'],'Exact E32 v2 source protocol')
    for b in bundle['completion']['bindings']:
        require(Path(b['path']).resolve().parent==folder and file_binding(b['path'])==b,'Completed E32 metadata bytes')
    for key,f in names.items():
        if key=='completion':continue
        require(file_binding(folder/f) in bundle['completion']['bindings'],'Every E32 completion component bound')
    require(bundle['readback']['worker_binding']==file_binding(folder/'worker_result_v1.json'),'CPU readback bound to this worker')
    for stage in ('worker','scorer'):
        exit=read(folder/(stage+'_owner_receipt_v1.json'));release=read(folder/(stage+'_release_v1.json'))
        require(exit['return_code']==0 and exit['failure'] is None and not exit['kernel_job_remaining'] and not Identity(**exit['child']).alive(),'Exact E32 learning stage normally exited')
        require(release==dict(nonce=token['nonce'],stage=stage,child=exit['child'],owner=token['owner']),'Exact E32 learning process release')
    snap=result['snapshot'];require(Path(snap['binding']['path']).resolve()==folder/'head_Adam_step_32.pt','Own E32 fixed snapshot path')
    require(bundle['worker']['snapshots'][0]['head_sha256']==train['initial_head_sha256'] and bundle['replay']['old_binding']==train['E8_binding'],'Original initialization and E8 reference')
    # No checkpoint tensor is loaded here. Actual weight bytes checked at restore.
    return dict(learning_root=str(folder),completion_binding=file_binding(folder/'completion_v1.json'),snapshot=snap,
        protocol_binding=file_binding(token['protocol_file']),metadata_bindings=[file_binding(folder/f) for f in names.values()])


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path)
    endpoint=None if p['endpoint'] is None else bind_endpoint(p['endpoint']['learning_root'])
    expected=build(path,endpoint)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit quality flags may differ from template/bound endpoint')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed E32 quality flags')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact E32 quality protocol')
    for b in p['local_bindings']+p['source_bindings']+list(p['stats'].values()):require(file_binding(b['path'])==b,'E32 quality source changed')
    if p['endpoint'] is not None:require(file_binding(p['endpoint']['snapshot']['binding']['path'])==p['endpoint']['snapshot']['binding'],'Bound E32 head bytes')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'E32 quality disabled before scope,output,model or labels')
    require(p['endpoint'] is not None and p==load(p['protocol_file']),'Completed bound E32 endpoint required')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate quality-only start scope')
    a=read(scope['path'])
    require(a['schema']=='c010_E32_fixed16_quality_start_v1' and a['source']=='direct_user_message' and a['intent']=='one_E32_fixed16_quality'
        and bool(a['user_instruction']) and a['protocol_sha256']==digest(p) and a['field_cap']==25600 and a['AD']==a['updates']==0
        and a['limits']==LIMITS and a['allow_retry'] is a['allow_extension'] is False,'Independent fixed16 zero-update scope;never learning scope')


def case_check(p,m):
    require(m['schema']=='c010_E32_fixed32_quality_case_v1' and type(m['index']) is int and 0<=m['index']<16,'New E32 capture identity')
    require(m['identity']==p['cases'][m['index']]['identity'] and m['endpoint_update']==32 and type(m['endpoint_update']) is int
        and m['head_sha256']==p['endpoint']['snapshot']['head_sha256'] and m['learning_completion_binding']==p['endpoint']['completion_binding'],'Exact E32 case endpoint lineage')
    require(all(type(m[k]) is int for k in ('actual_fields','AD','updates','label_payload_reads')) and m['actual_fields']==1600 and m['AD']==m['updates']==m['label_payload_reads']==0,'Complete label-free zero-update case')


def generation_metadata(p,index,generation,nonce):
    require(index['schema']=='c010_E32_quality_index_v1' and index['origin']=='prospective_quality'
        and [x['index'] for x in index['cases']]==list(range(16)),'All16 E32 captures,exact order')
    require(all(x['protocol_sha256']==digest(p) and x['attempt_nonce']==nonce for x in (index,generation)),'Exact quality attempt identity')
    require(generation['schema']=='c010_E32_quality_generation_v1' and generation['failure'] is None and generation['actual_fields']==25600
        and generation['completed_cases']==16 and generation['AD']==generation['updates']==generation['label_payload_reads']==0 and generation['states_unchanged'] is True,'Complete generation before any development labels')
    require(all(type(generation[k]) is int for k in ('actual_fields','completed_cases','AD','updates','label_payload_reads')),'Typed quality generation counters')
    require(all(type(generation['peak_'+k]) is int and 0<=generation['peak_'+k]<=p['limits'][k] for k in ('GPU_allocated_bytes','GPU_reserved_bytes')),'Observed final generation GPU peaks within bounds')
    for m in index['cases']:case_check(p,m)


def label_barrier(p,token,root):
    root=Path(root).resolve();require(root==Path(token['output_dir']).resolve(),'Exact quality output root')
    index=read(root/'capture_index_v1.json');generation=read(root/'generation_result_v1.json')
    generation_metadata(p,index,generation,token['nonce'])
    exit=read(root/'worker_owner_receipt_v1.json');release=read(root/'worker_release_v1.json')
    require(exit['return_code']==0 and exit['failure'] is None and not exit['kernel_job_remaining'] and not Identity(**exit['child']).alive(),'Generator normally exited before labels')
    require(release==dict(nonce=token['nonce'],stage='worker',child=exit['child'],owner=token['owner']),'Exact quality generator release identity')
    bindings=[file_binding(root/f) for f in ('capture_index_v1.json','generation_result_v1.json','worker_owner_receipt_v1.json','worker_release_v1.json')]
    for m in index['cases']:
        for key,name in (('component_manifest_binding','capture_manifest_v1.json'),('arrays_binding','capture_arrays_v1.npz')):
            b=m[key];require(Path(b['path']).resolve()==root/'captures'/str(m['index'])/name and file_binding(b['path'])==b,'Unique owned raw capture bytes');bindings.append(b)
    return index,bindings


def journal_accounting(path):
    """Failure summary for the reused owner; absent results remain unknown."""
    root=Path(path).parent;result=root/'generation_result_v1.json'
    if not result.exists():return dict(status='GENERATION_RECEIPT_ABSENT_COUNTS_NOT_ESTABLISHED',partial_captures_scoreable=False)
    g=read(result);token=read(root/'owner_token_v1.json')
    require(g['protocol_sha256']==token['protocol_sha256'] and g['attempt_nonce']==token['nonce'],'Failure generation belongs to own token')
    require(type(g['actual_fields']) is int and 0<=g['actual_fields']<=25600 and type(g['completed_cases']) is int and 0<=g['completed_cases']<=16,'Bounded partial quality counters')
    return dict(status='PUBLISHED_GENERATION_FAILURE_ACCOUNTING_NOT_COMPLETION',field_entry_events=g['actual_fields'],completed_cases=g['completed_cases'],
        AD=g['AD'],updates=g['updates'],label_payload_reads=g['label_payload_reads'],partial_captures_scoreable=False)
