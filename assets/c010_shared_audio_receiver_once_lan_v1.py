"""One fresh full shared-audio/recipient study under original owned machinery."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_once_lan_v1 as R
from assets import c010_checkpoint_half_switch_once_lan_v2 as V
from assets import c010_cold_state_crossover_once_lan_v1 as C
from assets import c010_shared_audio_receiver_math_v1 as M

ENTRY_STARTED=time.monotonic()
PREP=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1'
OUT=ROOT/'logs/c010_shared_audio_receiver_real_LAN_20261109_once_v1'
ENTRY=Path(__file__).resolve()
CAPS=dict(SETUP=60,MODEL_PREP=120,GENERATE_NEW20=1680,SCORE_NEW20=600,JSON_FIVE_COMPARISONS=120,FINAL_AUDIT_CLEANUP=120)
binding=R.binding
checked=R.checked
read=R.read
save=R.save


class IO(V.IO):
    def __init__(self,*args,**kwargs):
        M.clone(R.IO.__init__,M=M)(self,*args,**kwargs)
        for case in R.C.cases():
            for suffix in ('','_full_E'):
                self.rules['front_controls/'+case['id']+suffix+'.json']=dict(kind='json',cap=1<<20,writers=['worker'],mode='create_once')
        self.directories.add('front_controls')


manifest=M.clone(R.manifest,OUT=OUT)
def role_init(self,grant):
    M.clone(R.Role.__init__,IO=IO,OUT=OUT,manifest=manifest)(self,grant);self.out=OUT
Role=C.adapt_class(R.Role,'SharedAudioReceiverRole',dict(OUT=OUT,CAPS=CAPS),{'__init__':role_init})

neural=M.rewritten(R.neural,{
    'def _new_trainer(self,track):return self.models[track[0]]':"def _new_trainer(self,track):return self.models['E']",
    "b.started=time.monotonic();b.models={};b.cfg=read(plan['spec']['original_config'])":
        "b.started=time.monotonic();b.models={};b.cfg=read(plan['spec']['original_config']);b.role=role;b.front_cache={};b.segment=None;b.array_hash=B.array_hash;b.checked=lambda row:checked(row,lambda:role.check())",
    'native_calls=dict(E=0,A=0);handles=[]':
        "native_calls=dict(E=0,A=0);handles=[];nested_calls={k:dict(E=0,A=0) for k in ('encoder_aud','encoder_exp','encoder_ges')}",
    'handles.append(trainer.encoder.register_forward_pre_hook(native))':
        "handles.append(trainer.encoder.register_forward_pre_hook(native))\n                for family in nested_calls:\n                    def nested(module,args,key=label,kind=family):nested_calls[kind][key]+=1\n                    handles.append(getattr(trainer.encoder,family).register_forward_pre_hook(nested))",
    "if old['track'] not in ('E9','A_nine'):continue":"if old['track'] not in ('EE','AE'):continue",
    "row=copy.deepcopy(old);track='EE' if old['track']=='E9' else 'AA';row['track']=track":
        "row=copy.deepcopy(old);track='EE' if old['track']=='EE' else 'AA';row['track']=track",
    'b.model_calls=b.generation_model_calls=16000':'b.model_calls=b.generation_model_calls=0',
    'M.facade().check_generation_barrier(receipts);role.io.unlock_generation_inputs(receipts)':
        'M.full_controls(b,captures);M.facade().check_generation_barrier(receipts);role.io.unlock_generation_inputs(receipts)',
    "role.counts['new_generation_root_calls']==16000":"role.counts['new_generation_root_calls']==21000",
    'native_calls==dict(E=8000,A=8000)':
        'native_calls==dict(E=19000,A=2000) and all(v==native_calls for v in nested_calls.values())',
    "track='EE' if old['track']=='E9' else 'AA';stem=old['case_id']+'_'+track":
        "track='EE' if old['track']=='EE' else 'AA';stem=old['case_id']+'_'+track",
    "if hasattr(b,'models'):b.models.clear()":"if hasattr(b,'models'):b.models.clear()\n            if hasattr(b,'front_cache'):b.front_cache.clear()",
    'flags_restored=(flags(torch)==original_flags) if original_flags is not None else None':
        "if b is not None:\n            b.__dict__.clear()\n            trainer=None;state=None\n            gc.collect();torch.cuda.empty_cache()\n        flags_restored=(flags(torch)==original_flags) if original_flags is not None else None",
    'native_root_module_hooks=native_calls,carried_generation_root_calls=16000':
        'native_root_module_hooks=native_calls,native_nested_module_hooks=nested_calls,carried_generation_root_calls=None,carried_graph_provenance=plan["carry_graph_provenance"]',
    "CUDA_allocated_after_cleanup=torch.cuda.memory_allocated(),historical_host_RNG_flags='UNKNOWN_PRESERVED'":
        "CUDA_allocated_after_cleanup=torch.cuda.memory_allocated(),CUDA_reserved_after_cleanup=torch.cuda.memory_reserved(),scope_allocator_zero_certified=(torch.cuda.memory_allocated()==0),historical_host_RNG_flags='UNKNOWN_PRESERVED'",
},M=M,R=R,OUT=OUT)
decision=M.decision
child=M.rewritten(R.child,{'FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE':'FROZEN_SHARED_AUDIO_RECEIVER_EXECUTABLE_CLOSURE'},
    Role=Role,neural=neural,decision=decision,OUT=OUT,M=M)
Owner=C.adapt_class(R.Owner,'SharedAudioReceiverOwner',dict(OUT=OUT,ENTRY=ENTRY,ENTRY_STARTED=ENTRY_STARTED,CAPS=CAPS,M=M))
owner=M.rewritten(R.owner,{
    'AUTHORIZED_ONCE_FROZEN_HALF_SWITCH':'AUTHORIZED_ONCE_FROZEN_SHARED_AUDIO_RECEIVER',
    "plan['schema']=='c010_checkpoint_half_switch_once_v1'":"plan['schema']=='c010_shared_audio_receiver_once_v1'",
    'FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE':'FROZEN_SHARED_AUDIO_RECEIVER_EXECUTABLE_CLOSURE',
    "track='EE' if old['track']=='E9' else 'AA';stem=old['case_id']+'_'+track":
        "track='EE' if old['track']=='EE' else 'AA';stem=old['case_id']+'_'+track",
    'COMPLETE_HALF_SWITCH_FULL_PANEL_NOT_DEFAULT_ADMISSION':'COMPLETE_SHARED_AUDIO_RECEIVER_FULL_PANEL_NOT_RECIPE_ADMISSION',
    'new_generation_root_calls=16000 if error is None else None':'new_generation_root_calls=21000 if error is None else None',
    'carried_generation_root_calls=16000,carried_risk_root_calls=512':
        'carried_generation_root_calls=None,carried_graph_provenance=plan["carry_graph_provenance"],endpoint_background_risk_root_calls=512',
},PREP=PREP,OUT=OUT,ENTRY=ENTRY,CAPS=CAPS,Owner=Owner,M=M)

if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child']),'Exact single owner/child role')
    M.require('torch' not in sys.modules and 'numpy' not in sys.modules,'Fresh before numerical imports')
    if sys.argv[1]=='--owner':owner()
    else:child()
