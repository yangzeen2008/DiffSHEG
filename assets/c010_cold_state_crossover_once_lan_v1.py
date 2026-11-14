"""One fresh bounded state-carrier study, reusing original owned role machinery."""
import ast
import copy
import inspect
import json
from pathlib import Path
import sys
import time
import types

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_checkpoint_half_switch_once_lan_v1 as R
from assets import c010_checkpoint_half_switch_once_lan_v2 as V
from assets import c010_cold_state_crossover_math_v1 as M

PREP=ROOT/'logs/c010_cold_state_crossover_CPU_20261109_v1'
OUT=ROOT/'logs/c010_cold_state_crossover_real_LAN_20261109_once_v1'
ENTRY=Path(__file__).resolve()
ENTRY_STARTED=time.monotonic()
# Legacy phase identifiers are retained by the unchanged supervisor, not counts.
CAPS=dict(SETUP=60,MODEL_PREP=120,GENERATE_NEW20=1680,SCORE_NEW20=600,
          JSON_FIVE_COMPARISONS=120,FINAL_AUDIT_CLEANUP=120)
binding=R.binding
checked=R.checked
read=R.read
save=R.save


class IO(V.IO):
    def __init__(self,*args,**kwargs):
        M.clone(R.IO.__init__,M=M)(self,*args,**kwargs)
        for case in R.C.cases():
            self.rules['cross_controls/'+case['id']+'.json']=dict(kind='json',cap=1<<20,
                writers=['worker'],mode='create_once')
        self.directories.add('cross_controls')


manifest=M.clone(R.manifest,OUT=OUT)


def adapt_class(base,name,ns,extra=None):
    methods={k:M.clone(v,**ns) for k,v in vars(base).items() if callable(v) and hasattr(v,'__code__')}
    methods.update(extra or {})
    return type(name,(base,),methods)


def role_init(self,grant):
    M.clone(R.Role.__init__,IO=IO,OUT=OUT,manifest=manifest)(self,grant)
    self.out=OUT


Role=adapt_class(R.Role,'ColdStateRole',dict(OUT=OUT,CAPS=CAPS),{'__init__':role_init})


def neural_function():
    replacements={
        'def _new_trainer(self,track):return self.models[track[0]]':
            "def _new_trainer(self,track):return self.models['E']",
        'b.started=time.monotonic();b.models={};b.cfg=read(plan[\'spec\'][\'original_config\'])':
            "b.started=time.monotonic();b.models={};b.cfg=read(plan['spec']['original_config']);b.role=role;b.cross_cache={};b.segment=None;b.array_hash=B.array_hash;b.checked=lambda row:checked(row,lambda:role.check())",
        "if old['track'] not in ('E9','A_nine'):continue":"if old['track'] != 'E9':continue",
        "M.require(len(b.carry_receipts)==20,'Exact twenty baseline captures')":
            "M.require(len(b.carry_receipts)==10,'Exact ten EE captures');b.reference_captures={case['id']:{} for case in R.C.cases()};reference=read(plan['reference_generation']);[(b.reference_captures[x['case_id']].update(AE=x['file'])) for x in reference['receipts'] if x['track']=='AE'];[(b.reference_captures[x['case_id']].update(EE=x['file'])) for x in b.carry_receipts]",
        'b.model_calls=b.generation_model_calls=16000':'b.model_calls=b.generation_model_calls=8000',
        'M.facade().check_generation_barrier(receipts);role.io.unlock_generation_inputs(receipts)':
            'M.full_controls(b,captures);M.facade().check_generation_barrier(receipts);role.io.unlock_generation_inputs(receipts)',
        "role.counts['new_generation_root_calls']==16000":"role.counts['new_generation_root_calls']==24000",
        'native_calls==dict(E=8000,A=8000)':'native_calls==dict(E=23000,A=1000)',
        "if hasattr(b,'models'):b.models.clear()":"if hasattr(b,'models'):b.models.clear()\n            if hasattr(b,'cross_cache'):b.cross_cache.clear()",
        'carried_generation_root_calls=16000':'carried_generation_root_calls=8000',
        'Exactly16000 real new complete-field calls':'Exactly24000 shared graph root calls',
        'Twenty carried and twenty new complete score bundles':'Ten carried and thirty new complete score bundles',
        'All forty exact endpoint-pair/selector policy identities':'All forty exact cold-state algorithm identities',
    }
    return M.rewritten(R.neural,replacements,M=M,R=R,OUT=OUT)


neural=neural_function()
decision=M.decision
child=M.rewritten(R.child,{"FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE":"FROZEN_COLD_STATE_CROSSOVER_EXECUTABLE_CLOSURE"},
    Role=Role,neural=neural,decision=decision,OUT=OUT,M=M)
Owner=adapt_class(R.Owner,'ColdStateOwner',dict(OUT=OUT,ENTRY=ENTRY,ENTRY_STARTED=ENTRY_STARTED,CAPS=CAPS,M=M))
owner=M.rewritten(R.owner,{
    'AUTHORIZED_ONCE_FROZEN_HALF_SWITCH':'AUTHORIZED_ONCE_FROZEN_COLD_STATE_CROSSOVER',
    "plan['schema']=='c010_checkpoint_half_switch_once_v1'":"plan['schema']=='c010_cold_state_crossover_once_v1'",
    'FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE':'FROZEN_COLD_STATE_CROSSOVER_EXECUTABLE_CLOSURE',
    'Exactly20 new naturally exited physical producers plus20 carried':'Exactly30 new naturally exited physical producers plus10 carried',
    'COMPLETE_HALF_SWITCH_FULL_PANEL_NOT_DEFAULT_ADMISSION':'COMPLETE_COLD_STATE_CROSSOVER_FULL_PANEL_NOT_RECIPE_ADMISSION',
    'new_generation_root_calls=16000 if error is None else None':'new_generation_root_calls=24000 if error is None else None',
    'carried_generation_root_calls=16000,carried_risk_root_calls=512,new_physical_metrics=20 if error is None else None':
        'carried_generation_root_calls=8000,endpoint_background_risk_root_calls=512,new_physical_metrics=30 if error is None else None',
    'new_cost_coordinates=14450 if error is None else None':'new_cost_coordinates=17340 if error is None else None',
},PREP=PREP,OUT=OUT,ENTRY=ENTRY,CAPS=CAPS,Owner=Owner,M=M)


if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child']),'One explicit current owner/child')
    M.require('torch' not in sys.modules and 'numpy' not in sys.modules,'Fresh current role')
    if sys.argv[1]=='--owner':owner()
    else:child()
