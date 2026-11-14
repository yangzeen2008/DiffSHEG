"""New buffer-transaction CPU fixture only; no real C7 replay or VJP."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_readonly_state_CPU_20261107_v1'


def main():
    OUT.mkdir(exist_ok=False)
    import torch
    from assets.c010_c7_readonly_training_state_v1 import ReadonlyTrainingState
    torch.set_num_threads(1)
    def hash_value(value):
        if isinstance(value,dict):
            return hashlib.sha256(json.dumps({k:hash_value(v) for k,v in sorted(value.items())},sort_keys=True).encode()).hexdigest()
        return hashlib.sha256((str(value.dtype)+str(tuple(value.shape))).encode()+
                              value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    class Fixture(torch.nn.Module):
        def __init__(self):
            super().__init__();self.bn=torch.nn.BatchNorm1d(2);self.register_buffer('sentinel',torch.zeros(1))
        def forward(self,value):return self.bn(value)
    model=Fixture();results=[]
    transaction=lambda:ReadonlyTrainingState(model,torch,hash_value,expected_batch_norm_names=('bn',))
    before=hash_value(model.state_dict());guard=transaction()
    with torch.no_grad():model(torch.arange(16,dtype=torch.float32).reshape(2,2,4))
    assert hash_value(model.state_dict())!=before and model.bn.training
    receipt=guard.finish()
    assert receipt['batch_norm_counter_deltas']=={'bn':1}
    assert set(receipt['changed_buffers_before_restore'])=={
        'bn.running_mean','bn.running_var','bn.num_batches_tracked'}
    assert hash_value(model.state_dict())==before and not model.bn._forward_pre_hooks
    results.append(dict(name='original_train_mode_forward_accounted_and_full_state_restored',status='PASS',receipt=receipt))
    guard=transaction()
    with torch.no_grad():model.sentinel.add_(1)
    try:guard.finish()
    except RuntimeError as exc:assert 'Unapproved buffer changes' in str(exc)
    else:raise AssertionError('Unapproved buffer mutation accepted')
    assert hash_value(model.state_dict())==before and not model.bn._forward_pre_hooks
    results.append(dict(name='unknown_buffer_still_rejected_and_cleanup_restores_fixture',status='PASS'))
    parameter=model.bn.weight.detach().clone();guard=transaction()
    with torch.no_grad():model.bn.weight.add_(1)
    try:guard.finish()
    except RuntimeError as exc:assert 'Parameter values changed' in str(exc)
    else:raise AssertionError('Parameter mutation accepted')
    assert not guard.receipt['full_model_state_restored'] and not model.bn._forward_pre_hooks
    # Only this tiny synthetic fixture was mutated, never a research parameter.
    with torch.no_grad():model.bn.weight.copy_(parameter)
    assert hash_value(model.state_dict())==before
    results.append(dict(name='parameter_mutation_remains_STOP_not_hidden_by_buffer_restore',status='PASS'))
    assert not torch.cuda.is_initialized()
    assert not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules)
    result=dict(status='C7_READONLY_TRAINING_STATE_SYNTHETIC_CPU_PASS_NOT_REAL_GRAPH',tests=results,
        synthetic_BatchNorm_forwards=1,actual_C7_model_calls=0,VJPs=0,optimizer_updates=0,
        real_graph_retried=False,CUDA_initialized=False,execution_ready=False,
        source_bindings=[])
    for path in (Path(__file__),ROOT/'assets/c010_c7_readonly_training_state_v1.py'):
        raw=path.read_bytes();result['source_bindings'].append(dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    with (OUT/'result_v1.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('tests','source_bindings')}))


if __name__=='__main__':main()
