"""Publish the failed oversized decision from saved32 metrics only.

Preserves original owner/scorer failures. No model, label loader, child process,
sampling, training, or restart. Every output uses the original 8MiB JSON bound.
"""
import ctypes
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_branch_intervention_contract_v3 as C
from utils import c010_branch_intervention_score_v3 as S
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity,WindowsJob,output_sizes


def main(attempt):
    import psutil
    start=time.monotonic();attempt=Path(attempt).resolve();root=attempt/'actual_run'
    p=C.load(attempt/'enabled_protocol_v3.json');token=C.read(root/'owner_token_v1.json')
    life=C.read(root/'lifecycle_v1.json');status=C.read(root/'scorer_status_v1.json')
    metrics=C.read(root/'paired_metrics_v1.json');strength=C.read(root/'strength_v1.json')
    require(life['failure']==dict(type='ValueError',message='Owned scorer exited with 1')
        and status['failure']==dict(type='ValueError',message='Bounded JSON output'),'Exact publication failure only')
    require(life['resources_closed'] and not life['remaining_job_PIDs'] and life['completed_cases']==32
        and life['completed_fields']==life['attempted_fields_exact']==51200,'All32 generated, original failure retained')
    require(status['completed_metric_cases']==32 and status['development_label_read_attempts']==status['completed_label_payload_reads']==status['development_label_payload_reads']==16
        and metrics['unique_opened_label_reads']==16 and metrics['AD']==metrics['updates']==metrics['actual_model_calls']==0,'All32 original metrics saved after shared16 labels')
    for x in (life,status,metrics,strength):require(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'],'Exact original attempt')
    require(all(x['origin']==C.ORIGIN for x in (status,metrics,strength)),'Actual provenance only')
    index,generation=C.label_barrier(p,token,root)
    require(len(index['cases'])==len(metrics['cases'])==32,'No partial-case recovery')
    for i,task in enumerate(p['cases'][:16],1):
        require(C.read(root/f'label_read_{i:02d}.json')==dict(origin=C.ORIGIN,protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],ordinal=i,identity=task['identity']),'Unique original label receipts, no label payload read')
    scorer_exit=C.read(root/'scorer_owner_receipt_v1.json');release=C.read(root/'scorer_release_v1.json')
    require(scorer_exit['return_code']==1 and not scorer_exit['kernel_job_remaining']
        and release==dict(nonce=token['nonce'],stage='scorer',child=scorer_exit['child'],owner=token['owner']),'Original failed scorer native identity retained')
    identities={'owner':token['owner'],'scorer':scorer_exit['child']}
    for i in range(32):identities[f'case_{i:02d}']=C.read(root/f'control_{i:02d}/worker_owner_receipt_v1.json')['child']
    alive={k:Identity(**v).alive() for k,v in identities.items()};require(not any(alive.values()),'All original process identities gone')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError:
        error=ctypes.get_last_error();require(error==2,'Original kernel Job destroyed')
    else:
        try:raise AssertionError('Original kernel Job remains: '+str(job.members()))
        finally:job.close()
    inputs=[file_binding(root/n) for n in ('worker_result_v1.json','capture_index_v1.json','case_exit_index_v1.json','paired_metrics_v1.json','strength_v1.json','scorer_status_v1.json','lifecycle_v1.json','scorer_owner_receipt_v1.json','scorer_release_v1.json')]
    decision=S.decide(p,metrics['cases'],strength['variants'],origin=C.ORIGIN)
    decision.update(protocol_sha256=C.digest(p),attempt_nonce=token['nonce'])
    raw=lambda x:json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')
    unsharded_bytes=len(raw(decision));require(unsharded_bytes>8<<20,'Reproduce oversized original decision')
    out=attempt/'CPU_decision_recovery_v1';out.mkdir(exist_ok=False);parts=[]
    def publish(x):
        if len(raw(x))<=8<<20:
            f=out/f'part_{len(parts):03d}.json';bounded_json(f,x);b=file_binding(f);parts.append(b)
            return dict(kind='file',binding=b)
        if isinstance(x,dict):return dict(kind='dict',items=[dict(key=k,node=publish(v)) for k,v in x.items()])
        require(isinstance(x,list),'Only structured values may exceed one bounded JSON file')
        return dict(kind='list_chunks',length=len(x),chunks=[publish(x[i:i+512]) for i in range(0,len(x),512)])
    tree=publish(decision)
    def restore(node):
        if node['kind']=='file':
            require(file_binding(node['binding']['path'])==node['binding'],'Exact bounded decision part');return C.read(node['binding']['path'])
        if node['kind']=='dict':return {item['key']:restore(item['node']) for item in node['items']}
        rows=[x for child in node['chunks'] for x in restore(child)];require(len(rows)==node['length'],'No dropped local interaction records');return rows
    manifest=dict(schema='c010_branch_intervention_split_decision_v1',status='SAVED32_METRICS_DECISION_RECOVERED_ORIGINAL_OWNER_FAILURE_PRESERVED',
        protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],unsharded_bytes=unsharded_bytes,per_file_cap_bytes=8<<20,
        tree=tree,original_owner_success=False,original_scorer_success=False,formal_original_completion_published=False,
        raw_metric_recomputed=False,new_model_calls=0,new_label_payload_reads=0,new_sampling_fields=0,AD=0,updates=0)
    bounded_json(out/'decision_manifest_v1.json',manifest)
    require(restore(C.read(out/'decision_manifest_v1.json')['tree'])==decision,'Exact full decision reconstruction, no omissions')
    def costs(rows):
        return dict(entries=len(rows),distinct_cases=len({(r['clip'],r['seed']) for r in rows}),
            amplitude_cases=len({(r['clip'],r['seed']) for r in rows if 'amplitude' in r['metric']}),
            gesture_pose_cases=len({(r['clip'],r['seed']) for r in rows if 'gesture_pose' in r['metric']}))
    variants={}
    for name,x in decision['variants'].items():
        variants[name]=dict(decision=x['decision'],numerical_gate=x['numerical_gate'],core=x['core'],regressions=costs(x['regressions']),strength=x['strength'],
            versus_W32=dict(dominates=x['versus_W32']['dominates'],core=x['versus_W32']['core'],regressions=costs(x['versus_W32']['regressions'])))
    for b in inputs:require(file_binding(b['path'])==b,'Original failure and metric files unchanged')
    require(not (root/'completion_v1.json').exists() and not (root/'quality_decision_v1.json').exists(),'Do not backfill failed original runtime')
    total,logs=output_sizes(root);recovery_size,_=output_sizes(out)
    require(total+recovery_size+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Original total output and log caps retained')
    process=psutil.Process();peak=process.memory_info().peak_wset
    require(peak<p['limits']['worker_RSS_bytes'] and time.monotonic()-start<p['limits']['CPU_scoring_seconds'],'CPU-only decision publication within original cap values')
    require('torch' not in sys.modules,'CPU-only saved-metric recovery')
    report=dict(schema='c010_branch_intervention_recovered_actual_report_v1',status=manifest['status'],decision=decision['decision'],
        actual_generated_cases=32,original_metric_cases=32,actual_fields=51200,AD=0,updates=0,optimizer_instances=0,generation_label_payload_reads=0,
        original_shared_label_payload_reads=16,new_label_payload_reads=0,new_model_calls=0,new_sampling_fields=0,
        variants=variants,core_interactions=decision['core_interactions'],local_interaction_records=len(decision['local_interactions']),interaction_threshold=None,
        owner_seconds=life['owner_seconds'],peak_job_RSS_bytes=life['peak_job_RSS_bytes'],peak_GPU_allocated_bytes=generation['peak_GPU_allocated_bytes'],peak_GPU_reserved_bytes=generation['peak_GPU_reserved_bytes'],
        graph_captures=generation['graph_captures'],warmup_block_forwards=generation['warmup_block_forwards'],graph_replay_requests=generation['graph_replay_requests'],
        resources_closed=True,original_process_identities_alive=alive,kernel_job_open_error=error,CPU_recovery_seconds=time.monotonic()-start,CPU_recovery_peak_RSS_bytes=peak,
        unsharded_decision_bytes=unsharded_bytes,split_parts=len(parts),largest_part_bytes=max(b['bytes'] for b in parts),exact_split_readback=True,
        naturalness='NOT_MEASURED',independent_confirmation=False,original_owner_success=False,original_scorer_success=False,formal_original_completion_published=False,
        default_promotion=False,automatic_retry=False,automatic_training_extension=False,queued_actions=[])
    bounded_json(attempt/'report_metrics_v1.json',report)
    bounded_json(attempt/'final_handoff_v1.json',dict(schema='c010_branch_intervention_recovered_handoff_v1',status=manifest['status'],decision=decision['decision'],
        variant_decisions={k:v['decision'] for k,v in variants.items()},actual_generated_cases=32,actual_fields=51200,original_metric_cases=32,
        AD=0,updates=0,original_shared_label_payload_reads=16,new_label_payload_reads=0,new_model_calls=0,resources_closed=True,
        original_owner_success=False,original_scorer_success=False,formal_original_completion_published=False,
        source_binding=file_binding(__file__),report_binding=file_binding(attempt/'report_metrics_v1.json'),decision_manifest_binding=file_binding(out/'decision_manifest_v1.json'),
        original_evidence_bindings=inputs,decision_part_bindings=parts,default_promotion=False,automatic_retry=False,automatic_training_extension=False,queued_actions=[]))
    print(dict(status=report['status'],variants={k:v['decision'] for k,v in variants.items()},unsharded_bytes=unsharded_bytes,split_parts=len(parts),largest_part_bytes=report['largest_part_bytes'],CPU_seconds=report['CPU_recovery_seconds']))


if __name__=='__main__':
    require(len(sys.argv)==2,'One stopped fixed32 attempt required');main(sys.argv[1])
