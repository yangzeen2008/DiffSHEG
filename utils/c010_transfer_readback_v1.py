"""Score only after all six captures and the native worker exit barrier."""
from pathlib import Path
import numpy as np
from utils.c010_es_owned_process import require,file_binding,bounded_json,Identity
from utils.c010_range_finite_readback_v1 import read,layout,values
from utils.c010_transfer_pair_score_v1 import amplitude_pair,decide


def run(p,root):
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_forearm_range_label_contract_v1 import checked_training_binding
    import torch
    torch.set_num_threads(2);root=Path(root)
    token=read(root/'owner_token_v1.json');w=read(root/'worker_result_v1.json');exit=read(root/'worker_owner_receipt_v1.json')
    require(w['failure'] is None and w['protocol_sha256']==token['protocol_sha256'] and w['attempt_nonce']==token['nonce']
        and w['actual_fields']==9600 and w['AD']==w['committed_updates']==w['optimizer_instances']==w['label_payload_reads']==0
        and w['all_original_states_unchanged'] and w['all_point_copies_unchanged'],'All six complete immutable captures before labels')
    require(exit['failure'] is None and exit['return_code']==0 and not exit['kernel_job_remaining'] and not Identity(**exit['child']).alive(),'Native GPU worker exit before training label reads')
    expected=[f"source_{row['index']:02d}_{point}" for row in p['cohort'] for point in p['points']]
    require([r['case'] for r in w['cases']]==expected,'Exact fixed six-case sequence')
    names,ids=layout();arm=[3*i+j for i in ids for j in range(3)];protected=[i for i in range(192) if i not in arm]
    captures={};proof=[]
    for i,record in enumerate(w['cases']):
        case=expected[i];cohort=p['cohort'][i//2];point=p['points'][i%2];b=record['manifest_binding']
        require(Path(b['path']).resolve()==(root/case/'capture_manifest_v1.json').resolve() and file_binding(b['path'])==b,'Exact case manifest')
        m=read(b['path']);a=m['arrays_binding']
        require(m['case']==case and m['cohort_index']==cohort['index'] and m['point']==point and m['identity']==cohort['identity']
            and m['fields']==1600 and m['global_fields']==1600*(i+1) and m['counts']==dict(reference=800,candidate=800)
            and m['parameters_hash']==p['point_parameter_hashes'][point] and m['source_parameters_hash']==p['expected_original_parameter_hash']
            and m['copy_unchanged'] and m['source_unchanged'] and m['own_history_verified'] and not m['build_graph']
            and m['AD']==m['committed_updates']==m['optimizer_instances']==m['label_payload_reads']==0,'Actual immutable case identity and field counts')
        require(Path(a['path']).resolve()==(root/case/'capture_arrays_v1.npz').resolve() and file_binding(a['path'])==a,'Exact raw capture')
        with np.load(a['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        require(_verify_arrays(arrays,np)==m['protection'],'Original own-history/commit protection')
        for j in range(4):
            for kind in ('window','prefix'):
                require(np.array_equal(arrays[f'candidate_{kind}_{j}'][...,protected],arrays[f'reference_{kind}_{j}'][...,protected]),'All168 protected history and window coordinates')
        if point=='baseline':captures[cohort['index']]={'baseline_arrays':arrays,'baseline_manifest':m}
        else:
            entry=captures[cohort['index']];base=entry['baseline_arrays'];bm=entry['baseline_manifest']
            require(m['conditions_sha256']==bm['conditions_sha256'] and m['noise_sha256']==bm['noise_sha256']
                and all(np.array_equal(arrays[k],base[k]) for k in arrays if k.startswith(('reference_','noise_'))),'Same conditions/reference/raw noise within real pair')
            entry['motions']=dict(baseline=base['candidate_committed'],plus=arrays['candidate_committed'])
        proof.append(dict(case=case,manifest_binding=b,arrays_binding=a))
    require(len(captures)==3 and all('motions' in v for v in captures.values()) and not torch.cuda.is_initialized(),'Whole-cohort label barrier complete, CPU only')
    bounded_json(root/'label_barrier_v1.json',dict(status='ALL6_COMPLETE_AND_WORKER_EXITED_BEFORE_ANY_COHORT_LABEL',fields=9600,case_count=6,opened_TRAIN_label_payload_reads=0,
        worker_binding=file_binding(root/'worker_result_v1.json'),native_exit_binding=file_binding(root/'worker_owner_receipt_v1.json'),capture_proof=proof))
    inputs=BoundInputs({},check_budget=lambda:None,read_receipt=lambda r:None);rule=read(p['rule_binding']['path']);results=[]
    for row in p['cohort']:
        checked_training_binding(row['label_binding'],row['source'],actual_identity=row['identity'])
        label=inputs._label(row['source'],row['identity'])
        bounded_json(root/f"label_read_{row['index']:02d}.json",dict(role='opened_TRAIN_fixed_direction_transfer_CPU',identity=row['identity'],actual_fields_before_read=9600,
            label_binding=row['label_binding'],ordinal=inputs.payload_reads))
        target=np.asarray(label['target'],dtype=np.float32)[None];mean=np.asarray(label['statistics']['aa_mean'],dtype=np.float32);std=np.asarray(label['statistics']['aa_std'],dtype=np.float32)
        require(target.shape==(1,60,192) and mean.shape==std.shape==(141,),'Original target and normalization shapes')
        motions=captures[row['index']]['motions'];metrics={point:values(x,target,mean,std) for point,x in motions.items()}
        native=amplitude_pair(motions,target,mean,std);decision=decide(metrics,native,rule['numeric_gate'])
        result=dict(cohort_index=row['index'],identity=row['identity'],metrics=metrics,native_rows=native,decision=decision)
        bounded_json(root/f"source_{row['index']:02d}_readback_v1.json",result);results.append(result)
    require(inputs.payload_reads==3 and not torch.cuda.is_initialized(),'Exactly three already-open TRAIN labels, no model/AD in scoring')
    passed=sum(r['decision']['status']=='FIXED_DIRECTION_PAIR_SUPPORTED' for r in results)
    payload=dict(status='FIXED_DIRECTION_TRANSFER_ALL3_SUPPORTED' if passed==3 else 'FIXED_DIRECTION_TRANSFER_NOT_ALL3_SUPPORTED',
        source_count=3,passed_source_count=passed,all_sources_required=True,source_results=results,opened_TRAIN_label_payload_reads=3,
        development_label_payload_reads=0,sealed_label_payload_reads=0,original_dataset_payload_reads=0,new_model_calls=0,new_AD=0,committed_updates=0,
        unseen_data_generalization_established=False,full_quality_evaluated=False,training_admitted=False,default_promotion=False,
        source_bindings=[file_binding(__file__),file_binding(root/'label_barrier_v1.json')]+[file_binding(root/f"source_{row['index']:02d}_readback_v1.json") for row in p['cohort']])
    bounded_json(root/'CPU_readback_v1.json',payload);return payload
