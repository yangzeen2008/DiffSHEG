"""Four complete new candidates versus four frozen baselines, cached GT last."""
from pathlib import Path
import numpy as np
from utils.c010_es_owned_process import require,file_binding,bounded_json,Identity
from utils.c010_range_finite_readback_v1 import read,values
from utils.c010_transfer_pair_score_v1 import amplitude_pair,decide
from utils.c010_cached_baseline_pair_v1 import verify_pair_arrays,verify_baseline_manifest,score_barrier


def run(p,root):
    import torch
    torch.set_num_threads(2);root=Path(root);w=read(root/'worker_result_v1.json');token=read(root/'owner_token_v1.json')
    score_barrier(w);exit=read(root/'worker_owner_receipt_v1.json')
    require(w['protocol_sha256']==token['protocol_sha256'] and w['attempt_nonce']==token['nonce']
        and exit['failure'] is None and exit['return_code']==0 and not exit['kernel_job_remaining'] and not Identity(**exit['child']).alive(),'Owned worker exited before target caches')
    captures={};proof=[]
    for i,(row,record) in enumerate(zip(p['cohort'],w['cases'])):
        case=f'source_{i:02d}_plus';b=record['manifest_binding']
        require(Path(b['path']).resolve()==(root/case/'capture_manifest_v1.json').resolve() and file_binding(b['path'])==b,'Exact new capture manifest')
        m=read(b['path']);mb=row['baseline_manifest_binding'];ab=row['baseline_arrays_binding']
        require(file_binding(mb['path'])==mb and file_binding(ab['path'])==ab,'Original baseline hashes preserved')
        baseline_manifest=read(mb['path']);verify_baseline_manifest(baseline_manifest,row,p['expected_original_parameter_hash'])
        a=m['arrays_binding'];require(Path(a['path']).resolve()==(root/case/'capture_arrays_v1.npz').resolve() and file_binding(a['path'])==a,'Exact owned new arrays')
        require(m['case']==case and m['point']=='plus' and m['cohort_index']==i and m['identity']==row['identity']
            and m['fields']==1600 and m['global_fields']==1600*(i+1) and m['counts']==dict(reference=800,candidate=800)
            and m['parameters_hash']==p['candidate_parameter_hash'] and m['source_parameters_hash']==p['expected_original_parameter_hash']
            and m['copy_unchanged'] and m['source_unchanged'] and m['own_history_verified'] and not m['build_graph']
            and m['AD']==m['optimizer_instances']==m['committed_updates']==m['target_archive_parses']==0
            and m['conditions_sha256']==row['baseline_conditions_sha256'] and m['noise_sha256']==row['baseline_noise_sha256']
            and m['baseline_manifest_binding']==mb and m['baseline_arrays_binding']==ab,'Exact new candidate and cached-source provenance')
        with np.load(ab['path'],allow_pickle=False) as z:baseline={k:z[k].copy() for k in z.files}
        with np.load(a['path'],allow_pickle=False) as z:plus={k:z[k].copy() for k in z.files}
        pair=verify_pair_arrays(baseline,plus)
        require(pair==m['pair_protection'] and pair['candidate']==m['protection'],'Independently read whole own-history and cache protection')
        captures[i]=dict(baseline=baseline['candidate_committed'],plus=plus['candidate_committed'])
        proof.append(dict(index=i,identity=row['identity'],new_manifest_binding=b,new_arrays_binding=a,baseline_manifest_binding=mb,baseline_arrays_binding=ab))
    require(len(captures)==4 and not torch.cuda.is_initialized(),'All four pair checks before any target access')
    bounded_json(root/'cache_target_barrier_v1.json',dict(status='ALL4_CANDIDATES_AND_CACHED_BASELINES_VERIFIED_NATIVE_WORKER_EXITED_BEFORE_TARGETS',
        new_fields=6400,new_captures=4,saved_baselines=4,cached_TRAIN_target_archive_parses=0,
        worker_binding=file_binding(root/'worker_result_v1.json'),native_exit_binding=file_binding(root/'worker_owner_receipt_v1.json'),pair_proof=proof))
    results=[];rule=read(p['rule_binding']['path'])
    for row in p['cohort']:
        i=row['index'];b=row['cached_TRAIN_target_binding'];require(file_binding(b['path'])==b,'Bound exposed target cache')
        with np.load(b['path'],allow_pickle=False) as z:
            target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy()
            if 'candidate' in z.files:require(np.array_equal(z['candidate'],captures[i]['baseline']),'Original Wayne cached target belongs to baseline')
        bounded_json(root/f'cache_target_read_{i:02d}.json',dict(index=i,identity=row['identity'],ordinal=i+1,new_fields_before_read=6400,target_cache_binding=b))
        metrics={point:values(x,target,mean,std) for point,x in captures[i].items()}
        require(all(abs(metrics['baseline'][k]-v)<=1e-12+1e-12*abs(v) for k,v in row['baseline_metrics'].items()),'Reused target and baseline retain original five scalar definitions')
        native=amplitude_pair(captures[i],target,mean,std);decision=decide(metrics,native,rule['numeric_gate'])
        result=dict(cohort_index=i,identity=row['identity'],metrics=metrics,native_rows=native,decision=decision)
        bounded_json(root/f'source_{i:02d}_readback_v1.json',result);results.append(result)
    require(not torch.cuda.is_initialized(),'Readback remains CPU-only')
    passed=sum(row['decision']['status']=='FIXED_DIRECTION_PAIR_SUPPORTED' for row in results)
    result=dict(status='COMMON_DIRECTION_FINITE_ALL4_SUPPORTED' if passed==4 else 'COMMON_DIRECTION_FINITE_NOT_ALL4_SUPPORTED',
        source_count=4,passed_source_count=passed,all_sources_required=True,source_results=results,new_model_calls=0,new_AD=0,
        cached_TRAIN_target_archive_parses=4,new_direct_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_dataset_payload_reads=0,committed_updates=0,unseen_generalization_established=False,full_quality_evaluated=False,training_admitted=False,default_promotion=False,
        source_bindings=[file_binding(__file__),file_binding(root/'cache_target_barrier_v1.json')]+[file_binding(root/f'source_{i:02d}_readback_v1.json') for i in range(4)])
    bounded_json(root/'CPU_readback_v1.json',result);return result
