"""JSON-only U/W step32 quality identity, learning gate and comparison rules.

No model, optimizer or label payload is loaded by this module. A disabled
template has no learned endpoints. Synthetic fixtures never earn quality PASS.
"""
import copy
import hashlib
import math
from pathlib import Path
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils import c010_x2_learning_contract_v1 as L

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'logs/c010_x2_quality_runtime_20261025/disabled_template_v1.json'
SCHEMES=L.SCHEMES
OLD=ROOT/'logs/c010_C32_quality_real_20261025T044640Z'
FLAGS=('execution_enabled','execution_ready')


def read(path):return L.read(path)
def digest(p):return L.digest(p)
def sources(p):
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Bound quality input/source changed: '+b['path'])


def load(path=None):
    path=DEFAULT if path is None else Path(path).resolve();p=read(path)
    require(p['schema']=='c010_x2_quality_protocol_v1' and p['protocol_file']==str(path),'Explicit new quality protocol')
    old=read(p['old_quality_protocol_binding']['path']);require(file_binding(p['old_quality_protocol_binding']['path'])==p['old_quality_protocol_binding'],'Original scoring scope')
    expected=[dict(index=len(old['cases'])*i+c['index'],scheme=s,case_index=c['index'],identity=c['identity']) for i,s in enumerate(SCHEMES) for c in old['cases']]
    require(p['cases']==expected and len(expected)==32 and p['data']==old['data'] and p['parent']==old['parent'],'Exact two-by16 opened cases and parent')
    require(p['field_cap']==51200 and p['updates']==p['AD']==p['optimizer_instances']==0 and p['training_authorized'] is False,'Strict zero-update quality scope')
    require(all(type(p[k]) is bool for k in FLAGS) and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'Typed flags; no extension/promotion')
    design=read(p['design_binding']['path']);require(file_binding(p['design_binding']['path'])==p['design_binding'],'Fixed quality design')
    require(file_binding(p['learning_protocol_binding']['path'])==p['learning_protocol_binding'],'Bound learning protocol')
    learning=L.load(p['learning_protocol_binding']['path'])
    require(p['parent_loader_source_bindings']==old['parent_loader_source_bindings']
        and p['factory_handoff_binding']==learning['factory_handoff_binding']
        and p['cached_C32_metrics_binding']==file_binding(OLD/'actual_run/paired_metrics_v1.json'),'Exact parent factory and original cached comparison')
    planned=design['physical_assessment'];require(all(p['limits'][k]==planned[k] for k in ('owner_seconds','worker_seconds','watchdog_seconds','CPU_scoring_seconds')),'Fixed quality time limits')
    limits=copy.deepcopy(old['limits']);limits.update({k:planned[k] for k in ('owner_seconds','worker_seconds','watchdog_seconds','CPU_scoring_seconds')});limits['output_bytes']=128<<20
    require(p['limits']==limits,'Fixed quality resource limits')
    return p


def learning_gate(worker):
    require(worker['terminal_kind']=='PAIR_OPTIMIZATION_PASS' and worker['controlled_stop'] is None,'Partial or failed operation has no quality endpoint')
    require(worker['origin']=='prospective_learning' and worker['failure'] is None and worker['fields']==736
        and worker['updates']==worker['VJPs']==64 and worker['pending_update'] is None,'Complete real learning worker, never synthetic artifacts')
    require(worker['scheme_updates']=={s:32 for s in SCHEMES} and not worker['optimizer_step_outcome_unknown'],'Exact known endpoint steps')
    for scheme in SCHEMES:
        require([r['step'] for r in worker['snapshots'] if r['scheme']==scheme]==list(range(33)),'Complete own33 snapshot sequence')
        for source in range(4):
            initial=[r for r in worker['monitors'] if r['scheme']=='shared_zero' and r['step']==0 and r['source_index']==source]
            final=[r for r in worker['monitors'] if r['scheme']==scheme and r['step']==32 and r['source_index']==source]
            require(len(initial)==len(final)==1,'Unique complete optimization monitors')
            a,b=initial[0]['values']['final_loss'],final[0]['values']['final_loss']
            require(type(a) in (float,int) and type(b) in (float,int) and math.isfinite(a) and math.isfinite(b)
                and a-b>1e-5+1e-4*a,'Both schemes must pass every original optimization operation')
    require(worker['operation_decision']=='BOTH_OPTIMIZATION_OPERATIONS_PASS_NOT_QUALITY','Optimization gate agrees')


def _learning_evidence(template,completion_binding):
    """Recheck the whole completed owner chain, without constructing a model."""
    require(file_binding(completion_binding['path'])==completion_binding,'Exact learning completion')
    complete=read(completion_binding['path']);root=Path(completion_binding['path']).resolve().parent
    require(complete['schema']=='c010_x2_learning_completion_v1' and complete['status']=='X2_FIXED_PAIR_COMPLETE_OPTIMIZATION_PASS_NOT_QUALITY' and complete['quality_eligible'] is True
        and complete['terminal_kind']=='PAIR_OPTIMIZATION_PASS' and complete['controlled_stop'] is None
        and complete['resources_closed'] and complete['fields']==736 and complete['VJPs']==complete['updates']==64,'Completed fixed learning scope')
    require(complete['bindings']==[file_binding(root/f) for f in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')],'Exact complete learning artifact set')
    require(not (root/'operation_stop_v1.json').exists(),'An operation stop cannot bind quality')
    worker=read(root/'worker_result_v1.json');learning_gate(worker)
    audit=read(root/'CPU_readback_v1.json');life=read(root/'lifecycle_v1.json');token=read(root/'owner_token_v1.json')
    require(audit['status']=='NEW_V_ADAM_AND_PAIR_ARTIFACT_READBACK_PASS_NOT_QUALITY' and audit['snapshots']==66
        and life['failure'] is None and life['resources_closed'] and not life['remaining_job_PIDs'],'Successful independent learning readback and cleanup')
    actual=L.load(token['protocol_file']);expected=L.load(template['learning_protocol_binding']['path'])
    ignored={'protocol_file','execution_enabled','execution_ready','training_authorized','parameter_updates_permitted'}
    require(set(actual)==set(expected) and all(actual[k]==v for k,v in expected.items() if k not in ignored),'Same implemented fixed learning design, no replacement worker')
    L.admit(actual,token['launch_scope']);L.sources(actual)
    require(L.classify(actual,worker)['quality_eligible'] and audit['terminal_kind']=='PAIR_OPTIMIZATION_PASS','Only exact full x2 pair and reader can bind quality')
    require(all(obj['protocol_sha256']==L.digest(actual) and obj['attempt_nonce']==token['nonce'] for obj in (worker,audit,life,complete)),'Exact common training lineage')
    used=Path(token['launch_scope']['path']).with_name(Path(token['launch_scope']['path']).name+'.used.json')
    require(read(used)==dict(protocol_sha256=L.digest(actual),scope=token['launch_scope'],automatic_retry=False),'Exact consumed learning start')
    from utils.c010_es_owned_process import Identity
    for name in ('worker','scorer'):
        child=read(root/(name+'_owner_receipt_v1.json'))
        require(child['failure'] is None and child['return_code']==0 and not Identity(**child['child']).alive(),'Learning child fully exited')
    endpoints={}
    for scheme in SCHEMES:
        row=next(r for r in worker['snapshots'] if r['scheme']==scheme and r['step']==32)
        require(Path(row['binding']['path']).resolve()==root/scheme/'step_032.pt' and file_binding(row['binding']['path'])==row['binding'],'Exact in-learning terminal snapshot')
        endpoints[scheme]=dict(snapshot=copy.deepcopy(row),lineage=worker['lineages'][scheme])
    proof=[file_binding(root/f) for f in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json','owner_token_v1.json','worker_owner_receipt_v1.json','scorer_owner_receipt_v1.json')]
    proof += [file_binding(token['protocol_file']),token['launch_scope'],file_binding(used)]
    return endpoints,proof


def bind_learning(template,completion_binding,output):
    """Metadata binding only; leaves execution disabled. No auto phase start."""
    endpoints,proof=_learning_evidence(template,completion_binding)
    p=copy.deepcopy(template);p.update(protocol_file=str(Path(output).resolve()),learning_completion_binding=completion_binding,
        learning_proof_bindings=proof,endpoints=endpoints,
        execution_enabled=False,execution_ready=False)
    bounded_json(output,p);return p


def validate_bound_learning(p):
    require(p['learning_completion_binding'] is not None and set(p['endpoints'])==set(SCHEMES),'No learned endpoints in the template')
    endpoints,proof=_learning_evidence(p,p['learning_completion_binding'])
    require(p['endpoints']==endpoints and p['learning_proof_bindings']==proof,'Exact complete learning provenance, no intermediate selection')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'X2 quality disabled before scope/token/model')
    validate_bound_learning(p)
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate one quality start')
    a=read(scope['path'])
    require(a['schema']=='c010_x2_quality_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_x2_U_W32_zero_update_quality_pair' and a['protocol_sha256']==digest(p) and a['fields']==51200
        and a['updates']==a['AD']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'One zero-update quality scope, never a learning permit')


def case_check(p,m):
    require(m['schema']=='c010_split_quality_capture_v1' and type(m['index']) is int and 0<=m['index']<32,'Typed new case identity')
    task=p['cases'][m['index']]
    require(m['scheme']==task['scheme'] and m['identity']==task['identity'] and type(m['endpoint_update']) is int and m['endpoint_update']==32,'Exact scheme/step/support')
    for key,value in (('fields',1600),('updates',0),('AD',0),('label_payload_reads',0)):
        require(type(m[key]) is int and m[key]==value,'Exact capture counter '+key)
    require(m['endpoint_snapshot']==p['endpoints'][m['scheme']]['snapshot'],'Snapshot cannot be swapped')
    require(all(type(v) is int for v in m['counts'].values()) and m['counts']==dict(reference=800,candidate=800,stage_protected_values=4569600,committed_protected_values=10080,history_protected_values=10080)
        and m['protection']['protected_values_equal'] is True and m['build_graph'] is False,'Complete independent zero-update trajectory protection')


def index_check(p,index,generation,root,nonce):
    require(index['schema']=='c010_split_quality_index_v1' and index['origin']=='prospective_quality'
        and index['protocol_sha256']==digest(p) and index['attempt_nonce']==nonce and len(index['cases'])==32,'All32 captures before label access')
    require(generation['failure'] is None and generation['completed_cases']==32 and generation['fields']==51200
        and generation['updates']==generation['AD']==generation['label_payload_reads']==0 and generation['all_states_unchanged'],'Complete label-free generation before scoring')
    require(generation['protocol_sha256']==digest(p) and generation['attempt_nonce']==nonce,'Exact generation identity')
    require([m['index'] for m in index['cases']]==list(range(32)),'Exact case order, no duplicates/partial support')
    for m in index['cases']:
        case_check(p,m)
        for key in ('manifest_binding','arrays_binding'):
            b=m[key];filename='capture_manifest_v1.json' if key=='manifest_binding' else 'capture_arrays_v1.npz'
            require(Path(b['path']).resolve()==Path(root).resolve()/f'case_{m["index"]:02d}'/filename and file_binding(b['path'])==b,'Unique owned complete raw capture bytes')
        require(read(m['manifest_binding']['path'])==m['manifest']=={k:v for k,v in m.items() if k not in ('manifest','manifest_binding')},'New manifest agrees with complete case index')


def evaluate(rows,development,cached_C32,*,origin):
    from utils.c010_es_control_evaluation import _metric,_core,_costs
    require(origin in ('synthetic_fixture','prospective_quality'),'Explicit quality origin')
    clips=[r['clip'] for r in development];seeds={r['clip']:r['noise_seeds'] for r in development}
    expected={(c,s) for c in clips for s in seeds[c]};indexed={};individual={}
    for scheme in SCHEMES:
        own=[r for r in rows if r['scheme']==scheme]
        require(len(own)==16 and {(r['clip'],r['seed']) for r in own}==expected,'Complete two-by16 metric rows')
        indexed[scheme]={(r['clip'],r['seed']):r for r in own}
        for r in own:
            for name in ('baseline','candidate'):_metric(r[name],name)
            for key in ('target_sha256','conditions_sha256','noise_sha256'):
                require(r['baseline'][key]==r['candidate'][key],'Paired target/condition/noise identity')
            require(all(r['baseline']['self_motion'][k]['target_energy']==r['candidate']['self_motion'][k]['target_energy'] for k in r['baseline']['self_motion']),'Same paired target energies')
            require(r['endpoint_update']==32 and r['protected_values_equal'] is True,'Complete protected step32 metrics')
        costs,differences=_costs(indexed[scheme],'baseline','candidate');core=_core(indexed[scheme],clips,seeds)
        numerical='REGRESSION_STOP' if costs else 'DEVELOPMENT_SCREEN_PASS_ONLY' if all(c['passed'] for c in core) else 'NO_MEANINGFUL_JOINT_GAIN_STOP'
        individual[scheme]=dict(numerical_gate=numerical,regressions=costs,benefit_checks=core,all_cost_differences=differences)
    paired={};versus_C32={}
    for key in expected:
        a,b=indexed[SCHEMES[0]][key],indexed[SCHEMES[1]][key]
        require(a['baseline']==b['baseline'],'Same E9 reference across independent schemes')
        for name in ('target_sha256','conditions_sha256','noise_sha256'):
            require(a['candidate'][name]==b['candidate'][name]==cached_C32[key][name],'No mismatched C32/U/W comparisons')
        _metric(cached_C32[key],'cached_C32')
        require(all(a['candidate']['self_motion'][k]['target_energy']==b['candidate']['self_motion'][k]['target_energy']==cached_C32[key]['self_motion'][k]['target_energy']
            for k in a['candidate']['self_motion']),'Same target energies across C32/U/W')
        paired[key]=dict(baseline=a['candidate'],candidate=b['candidate'],protected_values_equal=True)
        versus_C32[key]=dict(baseline=cached_C32[key],candidate=b['candidate'],protected_values_equal=True)
    reg,diff=_costs(paired,'baseline','candidate');core=_core(paired,clips,seeds)
    incremental=not reg and all(c['no_worse'] for c in core) and any(c['candidate']<c['baseline'] for c in core)
    Wpass=individual[SCHEMES[1]]['numerical_gate']=='DEVELOPMENT_SCREEN_PASS_ONLY'
    c32reg,c32diff=_costs(versus_C32,'baseline','candidate');c32core=_core(versus_C32,clips,seeds)
    return dict(schema='c010_split_quality_decision_v1',origin=origin,
        status='SYNTHETIC_RULE_FIXTURE_ONLY' if origin=='synthetic_fixture' else 'COMPLETE_OPENED_DEVELOPMENT_COMPARISON',
        decision='SYNTHETIC_NO_QUALITY_ADMISSION' if origin=='synthetic_fixture' else 'W_DEVELOPMENT_SUPPORT_ONLY' if Wpass and incremental else 'NO_MATCHED_JOINT_SUPPORT_STOP',
        individual=individual,W_vs_U=dict(dominates=incremental,regressions=reg,core=core,all_cost_differences=diff),
        W_vs_cached_C32_descriptive_only=dict(regressions=c32reg,core=c32core,all_cost_differences=c32diff),
        independent_confirmation=False,naturalness='NOT_MEASURED',producer_authenticated=False,default_promotion=False,
        optimizer_updates_during_evaluation=0,automatic_training_extension=False,queued_actions=[])
