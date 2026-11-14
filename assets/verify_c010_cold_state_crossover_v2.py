"""Only changed factory wiring/cumulative path-clock-source controls."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_cold_state_crossover_once_lan_v2 as E
from assets import c010_cold_state_crossover_once_lan_v1 as N
from assets import c010_cold_state_crossover_sampler_fix_v2 as M


def main():
    plan=json.loads((E.PREP/'plan.json').read_text('utf-8'))
    ledger=plan['cumulative_limits'];impl=ROOT/'logs/c010_cold_state_crossover_implementation_20261109_v1'
    previous=json.loads((N.PREP/'remote_owner_result.json').read_text('utf-8'))
    worker=json.loads((N.PREP/'stop_neural_completion.json').read_text('utf-8'))
    exits=json.loads((N.PREP/'post_stop_exit_and_budget.json').read_text('utf-8'))
    fix=json.loads((impl/'decorated_factory_fix_control.json').read_text('utf-8'))
    extra=json.loads((impl/'decorated_factory_generation_binding.json').read_text('utf-8'))
    checks=[]
    def check(name,condition):M.require(condition,name);checks.append(name)
    def validate(p=plan,l=ledger,o=previous,w=worker,x=exits):E.validate_continuation(p,l,o,w,x,fix,extra)
    try:
        validate();check('prior-direct-STOP-exits-factory-and-remaining-floats-bound',True)
        for mode in ('fresh_budget','phase','raw_null','old_forward','alive'):
            p=copy.deepcopy(plan);l=p['cumulative_limits'];o=copy.deepcopy(previous);w=copy.deepcopy(worker);x=copy.deepcopy(exits)
            if mode=='fresh_budget':l['research_remaining_seconds']=2700
            if mode=='phase':l['effective_phase_caps_remaining']['GENERATE_NEW20']+=1
            if mode=='raw_null':o['actual_updates_certified']=0
            if mode=='old_forward':w['native_root_module_hooks']['E']=1
            if mode=='alive':x['rows'][0]['matching_identity_alive']=True
            refused=False
            try:validate(p,l,o,w,x)
            except ValueError:refused=True
            check('reject-'+mode,refused)
        fake=SimpleNamespace()
        init=M.clone(E.owner_init,ENTRY_STARTED=100.,CAPS=ledger['effective_phase_caps_remaining'],identity=lambda:dict(synthetic=True))
        init(fake,plan)
        check('actual-owner-init-uses-remaining-total-and-setup-not-new2700',fake.deadline==100.+ledger['research_remaining_seconds']
            and fake.phase_deadline==100.+ledger['effective_phase_caps_remaining']['SETUP'])
        check('unchanged-neural-and-quality-code-objects',E.neural.__code__ is N.neural.__code__ and E.decision.__code__ is N.decision.__code__)
        check('new-factory-path-and-old-root-not-reused',E.neural.__globals__['M'] is M and E.OUT!=N.OUT and E.PREP!=N.PREP
            and M.generation_method().__globals__['sample'] is M.sample and M.sample.__globals__['segmented_sampler'] is M.segmented_sampler)
        check('combined-quota-includes-consumed-v1-family',str(N.OUT) in plan['shared_family_roots']
            and plan['limits']['all_old_new_family_bytes']==32<<30)
        ps="$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(E.PREP/'launch.ps1')+"',[ref]$null,[ref]$e)|Out-Null;if($e){throw ($e|Out-String)}"
        parsed=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],capture_output=True,text=True,timeout=15)
        check('new-actual-PS-path-parse-only',parsed.returncode==0)
        check('stdlib-no-model-or-array-import',not any(x in sys.modules for x in ('torch','numpy','scipy')))
        result=dict(status='PASS_AFFECTED_CONTROLS_ONLY_NOT_RESEARCH',checks=checks,
            plan_binding=E.binding(E.PREP/'plan.json'),source_bindings=plan['source_bindings'],
            carried_old_controls='13 v1 controls plus direct decorated factory controls; not rerun or new runtime evidence',
            no_actual_model_or_array=True,quality_evidence=False,old_STOP_and_nulls_preserved=True)
        E.save(E.PREP/'control_result.json',result)
        E.save(E.PREP/'start_AUTHORIZED.json',dict(status='AUTHORIZED_ONCE_FROZEN_COLD_STATE_CROSSOVER',
            standing_autonomy_authorized=True,plan_binding=E.binding(E.PREP/'plan.json'),control_binding=E.binding(E.PREP/'control_result.json'),
            continuation_only=True,original_budget_binding=plan['previous_budget_binding']))
        print(json.dumps(dict(status=result['status'],checks=len(checks),remaining=ledger['research_remaining_seconds'])))
    except BaseException as exc:
        E.save(E.PREP/'control_STOP.json',dict(status='STOP_CUMULATIVE_CONTROLS_NOT_RESEARCH',error=repr(exc),checks_completed=checks));raise

if __name__=='__main__':main()
