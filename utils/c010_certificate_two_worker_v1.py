"""Two sequential independent2400-field graphs under one original native job."""
import gc
from pathlib import Path
from utils.c010_es_owned_process import require,bounded_json,file_binding


def run(p,token,check):
    import torch
    from utils.c010_range_finite_readback_v1 import read
    from utils.c010_certificate_single_parameter_worker_v1 import run as single
    root=Path(token['output_dir']);records=[];index=None
    try:
        require(p['field_cap']==4800 and p['model_parameter_VJPs']==2 and len(p['cohort'])==2,'Only frozen two normals')
        for row in p['cohort']:
            index=row['index'];check();folder=root/f'cost_{index:02d}';folder.mkdir(exist_ok=False)
            # The single worker restores an independent original model and
            # releases it on return. Empty only unused CUDA allocator cache
            # between cases so the unchanged9GiB startup floor stays meaningful.
            gc.collect();torch.cuda.empty_cache()
            local=dict(p,**row,noise_seed=row['identity']['seed']);child=dict(token,output_dir=str(folder))
            single(local,child,check)
            w=read(folder/'worker_result_v1.json')
            require(w['fields']==2400 and w['model_parameter_VJPs']==1 and w['target_archive_parses']==1 and w['all_states_unchanged'],'Exactly one complete immutable case')
            records.append(dict(index=index,identity=row['identity'],cost_key=row['cost_key'],worker_binding=file_binding(folder/'worker_result_v1.json'),
                gradient_binding=w['gradient_binding'],generation_binding=w['generation_binding'],fields=2400,parameter_VJPs=1))
            bounded_json(root/f'case_{index:02d}_complete_v1.json',dict(**records[-1],global_fields=2400*(index+1),cached_targets_parsed=index+1))
        require(len(records)==2,'Both frozen cases complete');check()
        workers=[read(r['worker_binding']['path']) for r in records]
        bounded_json(root/'worker_result_v1.json',dict(schema='c010_certificate_two_worker_v1',protocol_sha256=token['protocol_sha256'],attempt_nonce=token['nonce'],failure=None,
            fields=4800,field_cap=4800,model_parameter_VJPs=2,all_states_unchanged=True,parameter_perturbations=0,committed_updates=0,optimizer_instances=0,
            target_archive_parses=2,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
            records=records,independent_model_restores=2,
            peak_GPU_allocated_bytes=max(w['peak_GPU_allocated_bytes'] for w in workers),peak_GPU_reserved_bytes=max(w['peak_GPU_reserved_bytes'] for w in workers),queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_failure_v1.json',dict(failure=dict(type=type(exc).__name__,message=str(exc)),current_index=index,
            completed_records=records,committed_updates=0,automatic_retry=False,queued_actions=[]));raise
