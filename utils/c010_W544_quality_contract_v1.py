"""Independent W544 quality provenance. JSON only; disabled, without endpoints."""
import copy
from pathlib import Path
from utils import c010_W32_owned_contract_v3 as T
from utils import c010_x2_quality_contract_v1 as OLD
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity

ROOT=T.ROOT;W=T.W;FLAGS=OLD.FLAGS
DEFAULT=ROOT/'logs/c010_W544_quality_runtime_20261026/disabled_protocol_v1.json'
TRANSFER=ROOT/'logs/c010_UW_saved_transfer_v2_20261025/frozen_plan_v1.json'
SAVED=ROOT/'logs/c010_cache_completion_v4_real_20261025T135818Z'
read=T.read;digest=T.digest;sources=T.sources


def build(path):
    train=T.load();old=read(SAVED/'enabled_protocol_v4.json');plan=read(TRANSFER);d=train['design']['quality_design']
    p={k:copy.deepcopy(old[k]) for k in ('data','parent','parent_loader_source_bindings','factory_handoff_binding','cached_C32_metrics_binding')}
    p.update(schema='c010_W544_quality_protocol_v1',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,
        training_authorized=False,parameter_updates_permitted=False,AD=0,updates=0,optimizer_instances=0,field_cap=25600,
        automatic_retry=False,automatic_extension=False,default_promotion=False,automatic_training_extension=False,
        training_template_binding=file_binding(T.DEFAULT),transfer_binding=file_binding(TRANSFER),saved_W32_metrics_binding=file_binding(SAVED/'actual_run/paired_metrics_v1.json'),
        saved_W32_audit_binding=file_binding(SAVED/'CPU_result_audit_v5.json'),historical_cases=plan['cases'],historical_arm_coordinates=plan['arm_coordinates'],stats=plan['stats'],
        cases=[dict(index=i,case_index=i,scheme=W,identity=x) for i,x in enumerate(d['case_identities'])],
        limits=d['limits'],case_worker_seconds=330,per_case_graph_caps=dict(captures=34,warmups=102,replays=27200),overall_graph_caps=d['graph_caps'],
        learning_completion_binding=None,learning_proof_bindings=[],endpoint=None,queued_actions=[])
    paths=('utils/c010_W544_quality_contract_v1.py','utils/c010_W544_quality_capture_v1.py','utils/c010_W544_quality_score_v1.py',
        'assets/run_c010_W544_quality_v1.py','utils/c010_W544_quality_identity_v1.py','assets/run_c010_isolated_quality_v1.py','utils/c010_isolated_quality_contract_v1.py')
    bindings=old['source_bindings']+train['source_bindings']+plan['inputs']+[file_binding(ROOT/x) for x in paths]
    bindings += [p[k] for k in ('training_template_binding','transfer_binding','saved_W32_metrics_binding','saved_W32_audit_binding')]
    p['source_bindings']=list({b['path']:b for b in bindings}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    ignored=set(FLAGS)|{'learning_completion_binding','learning_proof_bindings','endpoint'}
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in ignored),'Exact independent W544 design, immutable cases and rules')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed quality flags');sources(p)
    if p['learning_completion_binding'] is None:
        require(p['endpoint'] is None and p['learning_proof_bindings']==[] and not any(p[k] for k in FLAGS),'Unbound template must remain disabled')
    else:validate_bound_learning(p)
    return p


def learning_evidence(binding):
    require(type(binding) is dict and file_binding(binding['path'])==binding,'Exact continuation completion')
    root=Path(binding['path']).resolve().parent;c=read(binding['path'])
    require(Path(binding['path']).name=='completion_v2.json' and not (root/'operation_stop_v2.json').exists(),'No stopped or partial endpoint')
    require(c['schema']=='c010_W32_owned_training_terminal_v2' and c['status']=='W32_PLUS512_OPERATION_COMPLETE_NOT_QUALITY'
        and c['operation_passed'] is True and c['resources_closed'] is True,'Actual complete continuation only')
    require(c['bindings']==[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v2.json','lifecycle_v1.json','restore_receipt_v1.json')],'Exact full learning chain')
    token=read(root/'owner_token_v1.json');p=T.load(token['protocol_file']);T.admit(p,token['launch_scope']);T.sources(p)
    w=read(root/'worker_result_v1.json');r=read(root/'CPU_readback_v2.json');life=read(root/'lifecycle_v1.json')
    require(w['progress_journal_version']==3 and w['actual_optimizer_absolute_step']==544,'Latest journaled training worker')
    name,expected=T.publication(p,w,r)
    require(name=='completion_v2.json' and all(c[k]==v for k,v in expected.items()),'Recomputed original operation gate')
    require(all(x['protocol_sha256']==T.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,r,life,c))
        and r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Common owned provenance')
    require(life['failure'] is None and life['resources_closed'] is True and not life['remaining_job_PIDs'],'Closed training resources')
    used=Path(token['launch_scope']['path']);used=used.with_name(used.name+'.used.json')
    require(read(used)==dict(protocol_sha256=T.digest(p),scope=token['launch_scope'],automatic_retry=False),'Consumed separate training scope')
    for stage in ('worker','scorer'):
        receipt=read(root/(stage+'_owner_receipt_v1.json'));release=read(root/(stage+'_release_v1.json'))
        require(receipt['stage']==stage and receipt['failure'] is None and receipt['return_code']==0 and not receipt['kernel_job_remaining']
            and not Identity(**receipt['child']).alive() and release==dict(nonce=token['nonce'],stage=stage,child=receipt['child'],owner=token['owner']),'Released, normally exited training children')
    row=w['snapshots'][-1];T.CORE.snapshot_identity(row,544,'prospective_learning')
    require(Path(row['binding']['path']).resolve()==root/W/'absolute_000544.pt' and file_binding(row['binding']['path'])==row['binding'],'Unique final544 snapshot')
    proof=c['bindings']+[file_binding(root/n) for n in ('owner_token_v1.json','worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json','worker_release_v1.json','scorer_release_v1.json')]
    proof += [file_binding(p['protocol_file']),token['launch_scope'],file_binding(used),row['binding']]
    return dict(snapshot=row,lineage=p['source_lineage'],training_protocol_binding=file_binding(p['protocol_file'])),proof


def bind_learning(p,binding,output):
    require(p['learning_completion_binding'] is None and not any(p[k] for k in FLAGS),'Bind only disabled empty template')
    endpoint,proof=learning_evidence(binding);q=copy.deepcopy(p)
    q.update(protocol_file=str(Path(output).resolve()),learning_completion_binding=binding,endpoint=endpoint,learning_proof_bindings=proof)
    bounded_json(output,q);return q


def validate_bound_learning(p):
    require(p['learning_completion_binding'] is not None,'No real trained544 endpoint in template')
    endpoint,proof=learning_evidence(p['learning_completion_binding'])
    require(p['endpoint']==endpoint and p['learning_proof_bindings']==proof,'Bound final544 provenance cannot change')


def admit(p,b):
    require(all(p[k] is True for k in FLAGS),'W544 evaluation disabled before process/model/labels')
    require(p==load(p['protocol_file']),'Exact saved quality protocol');validate_bound_learning(p)
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Separate quality scope')
    a=read(b['path']);require(a['schema']=='c010_W544_quality_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_W544_fixed16_zero_update_quality' and a['protocol_sha256']==digest(p) and a['fields']==25600
        and a['AD']==a['updates']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Single quality scope, never training permission')


def case_check(p,m):
    require(m['schema']=='c010_W544_quality_capture_v1' and m['origin']=='prospective_quality'
        and type(m['index']) is int and 0<=m['index']<16,'New544 capture identity')
    task=p['cases'][m['index']]
    require(m['identity']==task['identity'] and m['scheme']==W and m['endpoint_snapshot']==p['endpoint']['snapshot']
        and m['endpoint_absolute_step']==544 and m['restored_absolute_step']==32 and m['updates_since_resume']==512 and 'endpoint_update' not in m,'Never old32 alias')
    require(all(type(m[k]) is int and m[k]==v for k,v in (('fields',1600),('updates',0),('AD',0),('label_payload_reads',0)))
        and m['counts']==dict(reference=800,candidate=800,stage_protected_values=4569600,committed_protected_values=10080,history_protected_values=10080)
        and m['protection']['protected_values_equal'] is True and m['build_graph'] is False and m['temporary_hooks_removed'] is True,'Complete graph-free protected capture')
    old=p['historical_cases'][m['index']]['W']
    require(all(m[k]==old[k] for k in ('conditions_sha256','noise_sha256','base_sha256')),'Exact shared conditions/noise/base versus savedW32')


def index_check(p,index,generation,root,nonce):
    require(index['schema']=='c010_W544_quality_index_v1' and index['origin']=='prospective_quality' and len(index['cases'])==16
        and [m['index'] for m in index['cases']]==list(range(16)),'All16 new captures before labels')
    require(all(x['protocol_sha256']==digest(p) and x['attempt_nonce']==nonce for x in (index,generation)),'Exact global identities')
    require(generation['failure'] is None and generation['completed_cases']==16 and generation['fields']==25600
        and generation['updates']==generation['AD']==generation['label_payload_reads']==0 and generation['all_states_unchanged'] is True
        and (generation['graph_captures'],generation['warmup_block_forwards'],generation['graph_replay_requests'])==(544,1632,435200),'Complete zero-update generation')
    for m in index['cases']:
        case_check(p,m)
        for key,name in (('arrays_binding','capture_arrays_v1.npz'),('manifest_binding','capture_manifest_v1.json')):
            b=m[key];require(Path(b['path']).resolve()==Path(root).resolve()/f'case_{m["index"]:02d}'/name and file_binding(b['path'])==b,'Unique raw bytes')
        require(read(m['manifest_binding']['path'])==m['manifest']=={k:v for k,v in m.items() if k not in ('manifest','manifest_binding')},'Manifest and index agree')


def case_token(p,parent,index,nonce,now):
    require(type(index) is int and 0<=index<16 and type(nonce) is str and len(nonce)==48 and nonce!=parent['nonce'],'Unique indexed case token')
    child=copy.deepcopy(parent);control=Path(parent['output_dir'])/f'control_{index:02d}'
    child.update(output_dir=str(control),nonce=nonce,worker_deadline=min(parent['worker_deadline'],now+p['case_worker_seconds']),case_started_monotonic=now,case_index=index,
        global_attempt_nonce=parent['nonce'],parent_token_binding=file_binding(Path(parent['output_dir'])/'owner_token_v1.json'))
    return child


def check_case_token(p,child,parent):
    i=child['case_index'];require(type(i) is int and 0<=i<16,'Exact typed case index')
    require(child['schema']==parent['schema'] and child['protocol_sha256']==parent['protocol_sha256']==digest(p)
        and child['protocol_file']==p['protocol_file'] and child['limits']==p['limits']==parent['limits'],'Exact case protocol and limits')
    require(child['parent_token_binding']==file_binding(Path(parent['output_dir'])/'owner_token_v1.json') and child['global_attempt_nonce']==parent['nonce']
        and child['nonce']!=parent['nonce'] and len(child['nonce'])==48,'Exact global owner and distinct case nonce')
    require(child['owner']==parent['owner'] and child['job_name']==parent['job_name'] and child['launch_scope']==parent['launch_scope']
        and child['start']==parent['start'] and child['owner_deadline']==parent['owner_deadline'] and child['watchdog_deadline']==parent['watchdog_deadline'],'No new owner, Job or extended time origin')
    require(parent['start']<=child['case_started_monotonic']<parent['worker_deadline']
        and child['worker_deadline']==min(parent['worker_deadline'],child['case_started_monotonic']+p['case_worker_seconds'])
        and Path(child['output_dir']).resolve()==Path(parent['output_dir']).resolve()/f'control_{i:02d}','Bound control path and shared absolute deadline')


def check_case_exit(p,parent,index):
    root=Path(parent['output_dir']);control=root/f'control_{index:02d}'
    t=read(control/'owner_token_v1.json');check_case_token(p,t,parent);require(t['case_index']==index,'Case token cannot be exchanged')
    exit=read(control/'worker_owner_receipt_v1.json');release=read(control/'worker_release_v1.json')
    require(exit['stage']=='worker' and exit['failure'] is None and exit['return_code']==0 and not exit['kernel_job_remaining']
        and not Identity(**exit['child']).alive(),'Exact GPU case exited normally and Job empty')
    require(release==dict(nonce=t['nonce'],stage='worker',child=exit['child'],owner=parent['owner']),'Exact released case process identity')
    w=read(control/'worker_result_v1.json');ready=read(control/'worker_exit_ready_v2.json');g=read(control/'decoder_graph_receipt_v1.json')
    require(w['schema']=='c010_W544_quality_case_worker_v1' and w['origin']=='prospective_quality' and w['failure'] is None
        and w['case_index']==index and w['protocol_sha256']==digest(p) and w['attempt_nonce']==t['nonce'] and w['global_attempt_nonce']==parent['nonce'],'Actual exact case result')
    require(w['fields']==1600 and all(type(w[k]) is int and w[k]==0 for k in ('AD','updates','optimizer_instances','label_payload_reads'))
        and w['all_states_unchanged'] is True and not any(w['forbidden_attempts'].values()),'Complete immutable label-free case')
    require(ready['status']=='OWNED_GRAPH_WORKER_READY_TO_EXIT_NO_DESTRUCTOR_RELEASE' and ready['protocol_sha256']==digest(p) and ready['attempt_nonce']==t['nonce']
        and ready['worker_binding']==file_binding(control/'worker_result_v1.json') and ready['graph_receipt_binding']==file_binding(control/'decoder_graph_receipt_v1.json')
        and ready['parent_hashes_verified'] and ready['all_work_synchronized'],'Durable synchronized pre-exit case receipts')
    m=g['manager'];require(g['failure'] is None and not m['active'] and m['all_forward_methods_restored'] and m['graphs_retained_until_process_exit']
        and not m['explicit_graph_reset_attempted'] and not m['eager_fallback'] and not m['precision_changed'],'Actual same validated graph lifecycle')
    require(m['captures']==34 and m['warmup_block_forwards']==102 and m['graph_replay_requests']==27200 and len(m['block_rows'])==34
        and all(x['replays']==800 for x in m['block_rows']),'Exact extra graph work per case')
    capture=w['capture'];case_check(p,capture);require(capture['index']==index,'Exact raw case')
    for key,name in (('arrays_binding','capture_arrays_v1.npz'),('manifest_binding','capture_manifest_v1.json')):
        b=capture[key];require(Path(b['path']).resolve()==root/f'case_{index:02d}'/name and file_binding(b['path'])==b,'Owned raw case bytes')
    require(read(capture['manifest_binding']['path'])==capture['manifest']=={k:v for k,v in capture.items() if k not in ('manifest','manifest_binding')},'Raw manifest equals case result')
    proof=dict(index=index,case_nonce=t['nonce'],child=exit['child'],bindings=[file_binding(control/f) for f in
        ('owner_token_v1.json','worker_owner_receipt_v1.json','worker_release_v1.json','worker_result_v1.json','worker_exit_ready_v2.json','decoder_graph_receipt_v1.json')])
    return capture,proof,w


def label_barrier(p,parent,root):
    root=Path(root);require(root.resolve()==Path(parent['output_dir']).resolve(),'Exact global scoring root')
    index=read(root/'capture_index_v1.json');generation=read(root/'worker_result_v1.json');exits=read(root/'case_exit_index_v1.json')
    index_check(p,index,generation,root,parent['nonce'])
    require(exits['schema']=='c010_W544_quality_exit_index_v1' and exits['protocol_sha256']==digest(p) and exits['attempt_nonce']==parent['nonce']
        and [x['index'] for x in exits['cases']]==list(range(16)),'All16 normal-exit receipts before labels')
    require(len({x['case_nonce'] for x in exits['cases']})==16 and len({(x['child']['pid'],x['child']['created']) for x in exits['cases']})==16,'No reused case nonce/process identity')
    for i in range(16):
        capture,proof,w=check_case_exit(p,parent,i)
        require(capture==index['cases'][i] and proof==exits['cases'][i],'Bound exited case matches scoring index')
    require(generation['graph_captures']==544 and generation['warmup_block_forwards']==1632 and generation['graph_replay_requests']==435200,'Global extra computation counts')
    return index,generation
