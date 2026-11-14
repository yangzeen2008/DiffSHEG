"""Read saved C/ES derivatives and actual receipts; no model/AD/re-execution."""
from pathlib import Path
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,Identity
from utils.c010_ce2_contract import load_candidate


def main():
    import numpy as np
    out=ROOT/'logs/c010_original_head_real_zero_20261025'
    read=lambda name:json.loads((out/name).read_text('utf8'))
    p=read('frozen_protocol_v2.json');cpu=read('cpu_audit_v1.json');w=read('worker_result_v1.json')
    owner=read('owner_receipt_v1.json');stage=read('worker_owner_receipt_v1.json');m=read('measurement_v1.json')
    assert file_binding(out/'frozen_protocol_v2.json')==cpu['protocol_binding']
    assert all(file_binding(b['path'])==b for b in p['source_bindings'])
    assert w['failure'] is owner['failure'] is stage['failure'] is None
    assert owner['resources_closed'] and owner['remaining_job_PIDs']==stage['kernel_job_remaining']==[]
    assert stage['return_code']==0 and not Identity(**stage['child']).alive()
    assert w['actual_field_calls']==m['actual_field_calls']==8 and w['head_VJP_attempts']==w['head_VJP_completed']==1
    assert w['optimizer_instances']==w['optimizer_updates']==0
    assert w['head_state_unchanged'] and w['parent_states_unchanged'] and w['head_grad_buffers_None']
    trace=[json.loads(s) for s in (out/'actual_fields_v1.jsonl').read_text('utf8').splitlines()]
    assert [r['call'] for r in trace]==list(range(1,9))
    elapsed=[r['elapsed_from_owner'] for r in trace];assert elapsed==sorted(elapsed) and elapsed[-1]<=owner['owner_seconds']
    assert owner['owner_seconds']<=p['limits']['owner_seconds'] and w['worker_seconds']<=p['limits']['worker_seconds']
    assert w['peak_GPU_allocated_bytes']<=p['limits']['GPU_allocated_bytes'] and owner['peak_tree_RSS_bytes']<=p['limits']['worker_RSS_bytes']
    assert [r['seed'] for r in m['draw_receipts']]==p['control_draw_seeds']
    assert [r['window'] for r in m['draw_receipts']]==[0,0,1,1,2,2,3,3]
    for row in m['draw_receipts']:
        assert row['receipt']['field_calls']==1 and row['receipt']['loss_components']==9
        assert row['receipt']['labels_used_for_original_bridge'] and not row['receipt']['own_history_rollout']
        terms={k:v for k,v in row['losses'].items() if k!='final_loss'}
        assert len(terms)==9 and all(math.isfinite(v) and v>=0 for v in terms.values())
        assert abs(math.fsum(terms.values())-row['losses']['final_loss'])<=1e-3+2e-5*row['losses']['final_loss']
    b=p['old_ES_derivative_binding'];assert file_binding(b['path'])==b
    expected={'layers.0.weight':(64,512),'layers.0.bias':(64,),'layers.2.weight':(24,64),'layers.2.bias':(24,)}
    with np.load(out/'original_C_head_derivative_v1.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
    with np.load(b['path'],allow_pickle=False) as z:e={k:z[k] for k in z.files}
    assert set(a)==set(e)==set(expected)
    for key,shape in expected.items():
        assert a[key].shape==e[key].shape==shape and a[key].dtype==e[key].dtype==np.float32
        assert np.isfinite(a[key]).all() and np.isfinite(e[key]).all()
    av=np.concatenate([a[k].ravel() for k in expected]).astype(np.float64)
    ev=np.concatenate([e[k].ravel() for k in expected]).astype(np.float64)
    cosine=float(av@ev/(np.linalg.norm(av)*np.linalg.norm(ev)))
    assert av.size==ev.size==34392 and np.linalg.norm(av)>0 and np.linalg.norm(ev)>0
    assert math.isclose(cosine,m['descriptive_gradient_cosine'],abs_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(av)),m['original_C_gradient_L2'],rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(ev)),m['archived_ES_gradient_L2'],rel_tol=1e-12)
    assert np.count_nonzero(a['layers.0.weight'])==np.count_nonzero(a['layers.0.bias'])==0
    assert m['matched_random_draws'] is m['gradient_norm_units_comparable'] is False
    current=load_candidate();assert current['execution_enabled'] is current['execution_ready'] is current['training_authorized'] is False
    assert file_binding(current['protocol_file'])==p['CE2_candidate_binding']
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    audit=dict(schema='c010_real_original_control_completion_audit_v1',status='REAL_EIGHT_ORIGINAL_FIELDS_ONE_VJP_ZERO_UPDATE_READBACK_PASS',
        original_protocol_binding=file_binding(out/'frozen_protocol_v2.json'),actual_worker_field_calls=8,
        original_head_VJP_completed=1,optimizer_instances=0,optimizer_updates=0,additional_audit_model_or_AD_calls=0,
        derivative_elements=34392,original_C_gradient_L2=float(np.linalg.norm(av)),archived_ES_gradient_L2=float(np.linalg.norm(ev)),
        descriptive_cosine=cosine,shared_first_layer_zero_gradients_expected_from_zero_last_affine=True,
        gradient_comparison_is_not_matched_randomness_or_quality=True,parent_and_head_unchanged=True,
        actual_worker_reaped=True,owned_job_empty=True,CE2_training_still_disabled=True,
        new_original_derivative_binding=file_binding(out/'original_C_head_derivative_v1.npz'),
        archived_ES_derivative_binding=b,old_suites_rerun=False,queued_actions=[])
    bounded_json(out/'completion_audit_v1.json',audit)
    print(json.dumps({k:audit[k] for k in ('status','actual_worker_field_calls','original_head_VJP_completed','optimizer_updates','descriptive_cosine')}))


if __name__=='__main__':main()
