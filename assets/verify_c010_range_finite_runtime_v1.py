"""New CPU copy/isolation/scorer proof only; no original parent or GPU run."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_capture_v1 import clone_point_adapter
from utils import c010_range_finite_readback_v1 as S
from utils.c010_arm_zero_update_pipeline import _tree_hash

DESIGN=ROOT/'logs/c010_range_finite_response_design_20261026'
OLD=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z'
OUT=ROOT/'logs/c010_range_finite_runtime_CPU_v2_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    OUT.mkdir(exist_ok=False);checks=[]
    def checked(name,ok):require(ok,name);checks.append(name)
    require(not torch.cuda.is_initialized(),'CPU-only new component proof')
    design=read(DESIGN/'disabled_design_v1.json');b=design['point_package_binding']
    require(file_binding(b['path'])==b,'Existing CPU-frozen point package unchanged')
    with np.load(b['path'],allow_pickle=False) as z:points={name:tuple(z[name+'_'+k].copy() for k in ('DC','AC')) for name in ('baseline','plus','minus')}
    source=torch.nn.Module();source.register_parameter('V_DC',torch.nn.Parameter(torch.from_numpy(points['baseline'][0].copy())))
    source.register_parameter('V_AC',torch.nn.Parameter(torch.from_numpy(points['baseline'][1].copy())))
    source.register_buffer('fixture_geometry',torch.eye(2));source.eval()
    original=_tree_hash(source.state_dict());versions=[q._version for q in source.parameters()];gradmode=torch.is_grad_enabled()
    checked('pure_numpy_hash_matches_original_W544_parameters',S.point_hash(points['baseline'])==design['expected_original_parameter_hash']==_tree_hash(dict(source.named_parameters())))
    clones={name:clone_point_adapter(source,values) for name,values in points.items()}
    checked('three_installed_point_copies_match_frozen_FP32_values',all(all(np.array_equal(q.detach().numpy(),a) for q,a in zip(clones[name].parameters(),values)) for name,values in points.items()))
    checked('all_copy_and_source_storages_are_disjoint',len({q.data_ptr() for m in [source]+list(clones.values()) for q in list(m.parameters())+list(m.buffers())})==12)
    checked('source_values_versions_buffers_unchanged',_tree_hash(source.state_dict())==original and [q._version for q in source.parameters()]==versions)
    hashes={name:_tree_hash(m.state_dict()) for name,m in clones.items()}
    with torch.no_grad():clones['plus'].V_DC[0,0].add_(1)
    checked('mutating_disposable_fixture_copy_cannot_change_other_points_or_source',_tree_hash(source.state_dict())==original and all(_tree_hash(clones[name].state_dict())==hashes[name] for name in ('baseline','minus')))
    checked('copy_initialization_restores_grad_context_without_buffers',torch.is_grad_enabled()==gradmode and all(q.grad is None for m in [source]+list(clones.values()) for q in m.parameters()))
    bad=[('wrong_block_count_rejected',points['plus'][:1]),('wrong_shape_rejected',(np.zeros((24,64),np.float32),points['plus'][1])),
        ('wrong_dtype_rejected',(points['plus'][0].astype(np.float64),points['plus'][1]))]
    nan=points['plus'][0].copy();nan[0,0]=np.nan;bad.append(('nonfinite_point_rejected',(nan,points['plus'][1])))
    for name,values in bad:
        try:clone_point_adapter(source,values)
        except ValueError:checked(name,_tree_hash(source.state_dict())==original)
        else:raise ValueError('Bad finite point accepted: '+name)
    # One already-exposed TRAIN target archive, paired with its old generated
    # baseline. This is a scorer component check, never fabricated new captures.
    target_binding=design['baseline_archive_binding'];require(file_binding(target_binding['path'])==target_binding,'Bound cached TRAIN baseline')
    with np.load(target_binding['path'],allow_pickle=False) as z:metrics=S.values(z['candidate'],z['target'],z['mean'],z['std'])
    old=read(OLD/'actual_run/CPU_readback_v1.json');errors={k:abs(metrics[k]-old['observable_parity'][k]['CPU']) for k in metrics}
    checked('new_independent_CPU_scorer_reproduces_all_five_archived_baseline_values',all(errors[k]<=1e-12+1e-12*abs(metrics[k]) for k in metrics))
    fixture=OUT/'incomplete_fixture';fixture.mkdir(exist_ok=False)
    bounded_json(fixture/'owner_token_v1.json',dict(protocol_sha256='fixture',nonce='fixture'))
    bounded_json(fixture/'worker_result_v1.json',dict(failure=None,protocol_sha256='fixture',attempt_nonce='fixture',actual_fields=4800,
        AD=0,optimizer_instances=0,committed_updates=0,target_archive_payload_reads=0,all_original_states_unchanged=True,
        all_point_copies_unchanged=True,temporary_finite_parameter_points=2,points=[]))
    try:
        with patch.object(S,'file_binding',side_effect=AssertionError('Read before complete captures')),patch.object(S.np,'load',side_effect=AssertionError('Archive parsed before complete captures')):
            S.run(dict(points=['baseline','plus','minus']),fixture)
    except ValueError as exc:checked('incomplete_capture_is_rejected_before_any_target_or_array_read','before any target read' in str(exc))
    else:raise ValueError('Incomplete capture admitted for scoring')
    require(len(checks)==12 and not torch.cuda.is_initialized(),'Exactly twelve new CPU component checks')
    paths=[Path(__file__),ROOT/'utils/c010_range_finite_capture_v1.py',Path(S.__file__),ROOT/'assets/run_c010_range_finite_inference_v1.py',
        ROOT/'utils/c010_range_finite_response_v1.py',DESIGN/'disabled_design_v1.json',DESIGN/'CPU_preparation_v1.json',Path(b['path'])]
    for path in paths:
        if path.suffix=='.py':compile(path.read_text(encoding='utf-8'),str(path),'exec')
    bounded_json(OUT/'CPU_result_v1.json',dict(status='FINITE_COPY_AND_READBACK_COMPONENT_CPU_PASS_NOT_REAL_CAPTURE',check_count=len(checks),checks=checks,
        baseline_metric_absolute_errors=errors,cached_train_target_archives_read=1,original_label_file_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        original_parent_checkpoints_loaded=0,model_field_calls=0,AD=0,optimizer_instances=0,committed_model_updates=0,fixture_parameter_mutations=1,CUDA_initialized=False,
        full_three_point_inference_not_executed=True,cached_train_target_binding=target_binding,source_bindings=[file_binding(x) for x in paths]))
    print(json.dumps(dict(status='NEW_COMPONENT_CPU12_PASS_NOT_GPU_INFERENCE',checks=len(checks),maximum_baseline_absolute_error=max(errors.values()),new_model_fields=0),indent=2))


if __name__=='__main__':main()
