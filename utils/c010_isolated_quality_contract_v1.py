"""Case-process U/W quality routing and all-case exit barrier; JSON only."""
import copy
from pathlib import Path
from utils import c010_x2_quality_contract_v1 as OLD
from utils.c010_es_owned_process import file_binding,require,Identity

ROOT=OLD.ROOT
DESIGN=ROOT/'logs/c010_decoder_quality_isolation_design_20261025/disabled_design_v1.json'
RUNTIME=ROOT/'logs/c010_decoder_graph_exit_v2_real_20261025T110733Z/final_handoff_v2.json'
DEFAULT=ROOT/'logs/c010_isolated_quality_runtime_20261025/disabled_protocol_v1.json'
read=OLD.read;digest=OLD.digest;sources=OLD.sources


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);d=read(DESIGN)
    require(p['schema']=='c010_isolated_quality_protocol_v1' and p['protocol_file']==str(path),'Explicit new isolated quality protocol')
    require(p['isolation_design_binding']==file_binding(DESIGN) and p['validated_runtime_binding']==file_binding(RUNTIME),'Exact disabled design and actual runtime proof')
    base=OLD.load(d['original_quality_protocol_binding']['path']);require(file_binding(base['protocol_file'])==d['original_quality_protocol_binding'],'Original quality source')
    excluded={'schema','protocol_file','execution_enabled','execution_ready','source_bindings'}
    require(all(p[k]==v for k,v in base.items() if k not in excluded),'No case, endpoint, scoring or resource change')
    require(p['case_worker_seconds']==330 and p['per_case_graph_caps']==dict(captures=34,warmups=102,replays=27200)
        and p['overall_graph_caps']==dict(captures=1088,warmups=3264,replays=870400),'Bounded added graph work')
    require(p['coordinator_imports_torch'] is False and p['processes']=='serial_case_workers_then_CPU_scorer'
        and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'Serial isolated phases only')
    require(all(type(p[k]) is bool for k in OLD.FLAGS),'Typed execution flags')
    proof=read(RUNTIME);require(proof['status']=='ACTUAL_OWNED_EXIT_V2_SINGLE_CASE_COMPLETE_RAW_PARITY_NOT_QUALITY' and proof['resources_closed'],'Genuine prior graph exit proof')
    for b in proof['bindings']:require(file_binding(b['path'])==b,'Validated runtime evidence changed')
    sources(p);OLD.validate_bound_learning(p);return p


def admit(p,b):
    require(all(p[k] is True for k in OLD.FLAGS),'Isolated quality disabled before scope/process/model/labels')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'One new isolated quality scope')
    a=read(b['path'])
    require(a['schema']=='c010_isolated_quality_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_fixed_U16_W16_isolated_zero_update_quality' and a['protocol_sha256']==digest(p)
        and a['fields']==51200 and a['updates']==a['AD']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Exact original quality budget, fresh execution scope')


def case_token(p,parent,index,nonce,now):
    require(type(index) is int and 0<=index<32 and type(nonce) is str and len(nonce)==48 and nonce!=parent['nonce'],'Unique indexed case token')
    child=copy.deepcopy(parent);control=Path(parent['output_dir'])/f'control_{index:02d}'
    child.update(output_dir=str(control),nonce=nonce,worker_deadline=min(parent['worker_deadline'],now+p['case_worker_seconds']),case_started_monotonic=now,case_index=index,
        global_attempt_nonce=parent['nonce'],parent_token_binding=file_binding(Path(parent['output_dir'])/'owner_token_v1.json'))
    return child


def check_case_token(p,child,parent):
    i=child['case_index'];require(type(i) is int and 0<=i<32,'Exact typed case index')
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
    require(w['schema']=='c010_isolated_quality_case_worker_v1' and w['origin']=='prospective_quality' and w['failure'] is None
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
    capture=w['capture'];OLD.case_check(p,capture);require(capture['index']==index,'Exact raw case')
    for key,name in (('arrays_binding','capture_arrays_v1.npz'),('manifest_binding','capture_manifest_v1.json')):
        b=capture[key];require(Path(b['path']).resolve()==root/f'case_{index:02d}'/name and file_binding(b['path'])==b,'Owned raw case bytes')
    require(read(capture['manifest_binding']['path'])==capture['manifest']=={k:v for k,v in capture.items() if k not in ('manifest','manifest_binding')},'Raw manifest equals case result')
    proof=dict(index=index,case_nonce=t['nonce'],child=exit['child'],bindings=[file_binding(control/f) for f in
        ('owner_token_v1.json','worker_owner_receipt_v1.json','worker_release_v1.json','worker_result_v1.json','worker_exit_ready_v2.json','decoder_graph_receipt_v1.json')])
    return capture,proof,w


def label_barrier(p,parent,root):
    root=Path(root);require(root.resolve()==Path(parent['output_dir']).resolve(),'Exact global scoring root')
    index=read(root/'capture_index_v1.json');generation=read(root/'worker_result_v1.json');exits=read(root/'case_exit_index_v1.json')
    OLD.index_check(p,index,generation,root,parent['nonce'])
    require(exits['schema']=='c010_isolated_quality_exit_index_v1' and exits['protocol_sha256']==digest(p) and exits['attempt_nonce']==parent['nonce']
        and [x['index'] for x in exits['cases']]==list(range(32)),'All32 normal-exit receipts before labels')
    require(len({x['case_nonce'] for x in exits['cases']})==32 and len({(x['child']['pid'],x['child']['created']) for x in exits['cases']})==32,'No reused case nonce/process identity')
    for i in range(32):
        capture,proof,w=check_case_exit(p,parent,i)
        require(capture==index['cases'][i] and proof==exits['cases'][i],'Bound exited case matches scoring index')
    require(generation['graph_captures']==1088 and generation['warmup_block_forwards']==3264 and generation['graph_replay_requests']==870400,'Global extra computation counts')
    return index,generation
