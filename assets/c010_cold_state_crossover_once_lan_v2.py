"""Cumulative single continuation: only decorated-sampler factory repair."""
import json
from pathlib import Path
import sys
import time
ENTRY_STARTED=time.monotonic()
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_cold_state_crossover_once_lan_v1 as N
from assets import c010_cold_state_crossover_sampler_fix_v2 as M

PREP=ROOT/'logs/c010_cold_state_crossover_CPU_20261109_v2'
OUT=ROOT/'logs/c010_cold_state_crossover_real_LAN_20261109_once_v2'
ENTRY=Path(__file__).resolve()
CAPS={}
binding=N.binding
checked=N.checked
read=N.read
IO=N.IO
manifest=M.clone(N.manifest,OUT=OUT)


def role_init(self,grant):
    CAPS.update(grant['plan']['cumulative_limits']['effective_phase_caps_remaining'])
    M.clone(N.R.Role.__init__,IO=IO,OUT=OUT,manifest=manifest)(self,grant)
    self.out=OUT


Role=N.adapt_class(N.R.Role,'CumulativeColdRole',dict(OUT=OUT,CAPS=CAPS),{'__init__':role_init})
neural=M.clone(N.neural,M=M,OUT=OUT)
decision=M.decision
child=M.clone(N.child,Role=Role,neural=neural,decision=decision,OUT=OUT,M=M)


def save(path,value,io=None):
    if Path(path)==OUT/'owner_result.json':
        ledger=json.loads((PREP/'plan.json').read_text('utf-8'))['cumulative_limits']
        value.update(original_total_cap_seconds=2700,
            current_attempt_cap_seconds=ledger['research_remaining_seconds'],
            prior_conservative_debit_seconds=ledger['cumulative_conservative_debit_seconds'],
            cumulative_research_elapsed_upper_seconds=ledger['cumulative_conservative_debit_seconds']+value['elapsed_seconds'],
            historical_v1_raw_nulls_and_STOP_preserved=True,decorated_sampler_factory_fix_only=True)
    return N.save(path,value,io)


def owner_init(self,plan):
    self.plan=plan;self.me=identity();self.started=ENTRY_STARTED
    self.deadline=self.started+plan['cumulative_limits']['research_remaining_seconds']
    self.phase='SETUP';self.phase_deadline=self.started+CAPS['SETUP']
    self.known={};self.exits=[];self.last=-1.;self.max_RSS=0;self.max_named=0
    self.phase_started={'SETUP':self.started}


identity=N.R.identity
Owner=N.adapt_class(N.R.Owner,'CumulativeColdOwner',
    dict(OUT=OUT,ENTRY=ENTRY,ENTRY_STARTED=ENTRY_STARTED,CAPS=CAPS,M=M,save=save),{'__init__':owner_init})
owner_body=M.clone(N.owner,PREP=PREP,OUT=OUT,ENTRY=ENTRY,CAPS=CAPS,Owner=Owner,M=M,save=save)


def validate_continuation(plan,ledger,previous,worker,exits,fix,extra):
    M.require(previous['status']=='STOP' and previous['actual_updates_certified'] is None
        and previous['possible_partial_step'] is None and previous['new_generation_root_calls'] is None,'Original owner STOP/null preserved')
    M.require(worker['status']=='STOP' and worker['native_root_module_hooks']==dict(E=0,A=0)
        and worker['counts']['new_generation_root_calls']==0 and worker['counts']['updates']==0,'Old direct pre-field failure only')
    M.require(exits['status']=='CURRENT_RESEARCH_AND_PROBE_IDENTITIES_EXITED'
        and all(x['matching_identity_alive'] is False for x in exits['rows'])
        and exits['local_controller']['matching_identity_alive'] is False,'Previous current creation identities exited')
    M.require(fix['status']=='PASS_DECORATED_FACTORY_FIX_ONLY_NOT_RUNTIME_OR_QUALITY'
        and extra['status']=='PASS_ADDITIONAL_FIXED_FACTORY_BINDING_ONLY','Direct decorated factory and binding fix controls')
    M.require(plan['cumulative_limits']==ledger and ledger['original_total_seconds']==2700
        and ledger['research_remaining_seconds']==2700-ledger['cumulative_conservative_debit_seconds']
        and ledger['cumulative_conservative_debit_seconds']==ledger['owner_actual_seconds']+ledger['post_stop_observation_wall_seconds']+1,
        'Same original budget/actual float, no new grant')
    M.require(ledger['owner_actual_seconds']==previous['elapsed_seconds']
        and ledger['research_remaining_seconds']==2675.031000000021
        and ledger['preparation_transfer_remaining_seconds']==179.56300000000192,'Exact consumed v1 budget binding')
    expected=dict(SETUP=60-previous['elapsed_seconds'],MODEL_PREP=120-previous['elapsed_seconds'],
        GENERATE_NEW20=1680-previous['elapsed_seconds'],SCORE_NEW20=600,JSON_FIVE_COMPARISONS=120,
        FINAL_AUDIT_CLEANUP=120-ledger['post_stop_observation_wall_seconds']-1)
    M.require(ledger['effective_phase_caps_remaining']==expected,'No phase cap renewed')
    M.require(neural.__code__ is N.neural.__code__ and neural.__globals__['M'] is M
        and M.generation_method().__globals__['sample'] is M.sample
        and M.sample.__globals__['segmented_sampler'] is M.segmented_sampler,'Only fixed factory reaches actual unchanged neural body')


def owner():
    plan=json.loads((PREP/'plan.json').read_text('utf-8'))
    values=[read(plan[key]) for key in ('previous_budget_binding','previous_owner_binding','previous_worker_binding',
        'previous_exit_binding','factory_fix_control_binding','factory_binding_control_binding')]
    validate_continuation(plan,*values)
    CAPS.update(values[0]['effective_phase_caps_remaining'])
    owner_body()


if __name__=='__main__':
    M.require(sys.argv[1:] in (['--owner'],['--child']),'Only independent cumulative owner/child')
    M.require('torch' not in sys.modules and 'numpy' not in sys.modules,'Fresh numerical namespace')
    if sys.argv[1]=='--owner':owner()
    else:child()
