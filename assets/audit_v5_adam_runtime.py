"""Read-only one-parameter Adam state deserialization compatibility audit."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_runtime_audit_v1'


def digest_tensor(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


saved = torch.load(str(PARENT), map_location='cpu', mmap=True)['opt_encoder']
key = saved['param_groups'][0]['params'][0]
group = copy.deepcopy(saved['param_groups'][0]); group['params'] = [0]
sample = {'param_groups':[group], 'state':{0:saved['state'][key]}}
parameter = torch.nn.Parameter(torch.empty_like(sample['state'][0]['exp_avg']))
optimizer = torch.optim.Adam([parameter], lr=group['lr'])
optimizer.load_state_dict(sample)
restored = optimizer.state_dict()
old, new = sample['param_groups'][0], restored['param_groups'][0]
result = {'torch':torch.__version__, 'cuda_build':torch.version.cuda, 'python':sys.executable,
    'scope':'One archived parameter shape/state restored on CPU; no model, forward, backward or optimizer.step.',
    'added_group_fields':{key:value for key,value in new.items() if key not in old},
    'removed_group_fields':{key:value for key,value in old.items() if key not in new},
    'changed_group_fields':{key:[old[key],new[key]] for key in old.keys() & new.keys() if old[key]!=new[key]},
    'moment_and_step_tensors_equal':all(torch.equal(value,restored['state'][0][name])
                                      for name,value in sample['state'][0].items()),
    'optimizer_updates':0,'model_calls':0}
OUT.mkdir(parents=True,exist_ok=True)
path = OUT/('torch_'+torch.__version__.replace('+','_')+'.json')
if path.exists(): raise FileExistsError(str(path))
path.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
