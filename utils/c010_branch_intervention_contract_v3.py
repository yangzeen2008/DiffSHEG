"""Dedicated fixed32 component intervention provenance; no trained-step aliases."""
import copy
from pathlib import Path
from utils import c010_W544_quality_contract_v1 as OLD
from utils.c010_es_owned_process import file_binding,bounded_json,require,Identity
ROOT=OLD.ROOT;read=OLD.read;digest=OLD.digest;sources=OLD.sources
PREP=ROOT/'logs/c010_W32_W544_branch_intervention_20261026'
SAVED=ROOT/'logs/c010_W544_quality_real_20261025T181929Z'
DEFAULT=ROOT/'logs/c010_branch_intervention_runtime_v3_20261026/disabled_protocol_v3.json'
FLAGS=('execution_enabled','execution_ready')
ORIGIN='prospective_component_intervention'
VARIANTS=('DC544_AC32','DC32_AC544')
FORBIDDEN_STEP_FIELDS={'endpoint_update','endpoint_absolute_step','restored_absolute_step','updates_since_resume','absolute_step','endpoint_snapshot'}


def build(path):
    design=read(PREP/'disabled_plan_v1.json');handoff=read(PREP/'final_handoff_v1.json');old=OLD.load(SAVED/'enabled_protocol_v1.json')
    require(handoff['status']=='NEW_PARAMETER_BLOCK_INTERVENTION_PREPARED_NOT_RUN' and handoff['block_source_readback_checks']==4,'Exact two prepared diagnostic components')
    for b in design['source_bindings']+handoff['bindings']:require(file_binding(b['path'])==b,'Prepared source bytes unchanged')
    p={k:copy.deepcopy(old[k]) for k in ('data','parent','parent_loader_source_bindings','factory_handoff_binding','historical_cases','historical_arm_coordinates','stats','saved_W32_metrics_binding')}
    variants={}
    for name in VARIANTS:
        pathm=PREP/(name+'_manifest_v1.json');m=read(pathm)
        require(m['variant']==name and m['trained_endpoint'] is False and m['contains_optimizer'] is m['contains_global_training_step'] is False,'Explicit mixed source only')
        variants[name]=dict(variant=name,manifest_binding=file_binding(pathm),arrays_binding=m['arrays_binding'],parameter_sha256=m['parameter_sha256'],components=m['components'],source_lineage=m['source_lineage'])
    p.update(schema='c010_branch_intervention_protocol_v1',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,
        AD=0,updates=0,optimizer_instances=0,field_cap=51200,variants=variants,
        cases=[dict(index=s*16+i,case_index=i,variant=name,identity=copy.deepcopy(x['identity'])) for s,name in enumerate(VARIANTS) for i,x in enumerate(design['cases'])],
        case_worker_seconds=330,limits=design['limits'],per_case_graph_caps=dict(captures=34,warmups=102,replays=27200),overall_graph_caps=design['graph_caps'],
        preparation_binding=file_binding(PREP/'final_handoff_v1.json'),design_binding=file_binding(PREP/'disabled_plan_v1.json'),
        original_W544_quality_protocol_binding=file_binding(SAVED/'enabled_protocol_v1.json'),saved_W544_metrics_binding=file_binding(SAVED/'actual_run/paired_metrics_v1.json'),
        saved_W544_decision_binding=file_binding(SAVED/'actual_run/quality_decision_v1.json'),
        automatic_retry=False,automatic_extension=False,automatic_training_extension=False,default_promotion=False,queued_actions=[])
    paths=('utils/c010_branch_intervention_contract_v3.py','utils/c010_branch_intervention_capture_v3.py','utils/c010_branch_intervention_score_v3.py','assets/run_c010_branch_intervention_v3.py','utils/c010_pinned_output_scan_v2.py')
    bindings=old['source_bindings']+design['source_bindings']+handoff['bindings']+[file_binding(ROOT/x) for x in paths]
    bindings += [p[k] for k in ('preparation_binding','design_binding','original_W544_quality_protocol_binding','saved_W544_metrics_binding','saved_W544_decision_binding')]
    p['source_bindings']=list({b['path']:b for b in bindings}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Exact dedicated fixed32 intervention protocol')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed execution flags');sources(p);return p


def admit(p,b):
    require(all(p[k] is True for k in FLAGS),'Component intervention disabled before resources/model/child/labels')
    require(p==load(p['protocol_file']),'Exact saved component intervention')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Separate exact diagnostic scope')
    a=read(b['path']);require(a['schema']=='c010_branch_intervention_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_fixed32_parameter_block_zero_update_intervention' and a['protocol_sha256']==digest(p)
        and a['fields']==51200 and a['AD']==a['updates']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Only one new fixed32 zero-update intervention')


def component_identity(p,variant):
    require(variant in VARIANTS,'Declared exact component variant');v=p['variants'][variant]
    return dict(variant=variant,manifest_binding=v['manifest_binding'],parameter_sha256=v['parameter_sha256'],components=v['components'])


def case_check(p,m):
    require(m['schema']=='c010_branch_intervention_capture_v2' and m['origin']==ORIGIN and type(m['index']) is int and 0<=m['index']<32,'Dedicated raw component capture')
    task=p['cases'][m['index']]
    require(not FORBIDDEN_STEP_FIELDS.intersection(m) and m['case_index']==task['case_index'] and m['variant']==task['variant']
        and m['component_identity']==component_identity(p,task['variant']) and m['identity']==task['identity'],'Mixed components cannot be trained endpoint aliases')
    require(all(type(m[k]) is int and m[k]==v for k,v in (('fields',1600),('updates',0),('AD',0),('label_payload_reads',0)))
        and m['counts']==dict(reference=800,candidate=800,stage_protected_values=4569600,committed_protected_values=10080,history_protected_values=10080)
        and m['protection']['protected_values_equal'] is True and m['build_graph'] is False and m['temporary_hooks_removed'] is True,'Complete protected graph-free component capture')
    old=p['historical_cases'][task['case_index']]['W']
    require(all(m[k]==old[k] for k in ('conditions_sha256','noise_sha256','base_sha256')),'Original fixed conditioning/noise/base')


def index_check(p,index,generation,root,nonce):
    require(index['schema']=='c010_branch_intervention_index_v1' and index['origin']==ORIGIN and len(index['cases'])==32
        and [m['index'] for m in index['cases']]==list(range(32)),'All32 new captures before labels')
    require(all(x['protocol_sha256']==digest(p) and x['attempt_nonce']==nonce for x in (index,generation)),'Exact global identities')
    require(generation['schema']=='c010_branch_intervention_generation_v1' and generation['failure'] is None and generation['completed_cases']==32 and generation['fields']==51200
        and generation['updates']==generation['AD']==generation['label_payload_reads']==0 and generation['all_states_unchanged'] is True
        and (generation['graph_captures'],generation['warmup_block_forwards'],generation['graph_replay_requests'])==(1088,3264,870400),'Complete zero-update generation')
    for m in index['cases']:
        case_check(p,m)
        for key,name in (('arrays_binding','capture_arrays_v1.npz'),('manifest_binding','capture_manifest_v1.json')):
            b=m[key];require(Path(b['path']).resolve()==Path(root).resolve()/f'case_{m["index"]:02d}'/name and file_binding(b['path'])==b,'Unique raw bytes')
        require(read(m['manifest_binding']['path'])==m['manifest']=={k:v for k,v in m.items() if k not in ('manifest','manifest_binding')},'Manifest and index agree')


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
    require(w['schema']=='c010_branch_intervention_case_worker_v1' and w['origin']==ORIGIN and w['failure'] is None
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
    capture=w['capture'];case_check(p,capture);require(w['variant']==p['cases'][index]['variant'],'Case worker component identity');require(capture['index']==index,'Exact raw case')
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
    require(exits['schema']=='c010_branch_intervention_exit_index_v1' and exits['protocol_sha256']==digest(p) and exits['attempt_nonce']==parent['nonce']
        and [x['index'] for x in exits['cases']]==list(range(32)),'All32 normal-exit receipts before labels')
    require(len({x['case_nonce'] for x in exits['cases']})==32 and len({(x['child']['pid'],x['child']['created']) for x in exits['cases']})==32,'No reused case nonce/process identity')
    for i in range(32):
        capture,proof,w=check_case_exit(p,parent,i)
        require(capture==index['cases'][i] and proof==exits['cases'][i],'Bound exited case matches scoring index')
    require((generation['graph_captures'],generation['warmup_block_forwards'],generation['graph_replay_requests'])==(1088,3264,870400),'Global32-case extra computation counts')
    return index,generation
