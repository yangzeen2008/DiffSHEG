"""One exact metadata continuation; no new dataset/model/diagnostic preparation."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import secrets
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_cold_state_crossover_once_lan_v2 as E
from assets import c010_cold_state_crossover_once_lan_v1 as N
from assets import c010_cold_state_crossover_sampler_fix_v2 as M


def main():
    M.require(not E.PREP.exists() and not E.OUT.exists(),'One independent cumulative continuation')
    old=json.loads((N.PREP/'plan.json').read_text('utf-8'))
    ledger=json.loads((N.PREP/'failure_budget_ledger.json').read_text('utf-8'))
    new=['assets/c010_cold_state_crossover_sampler_fix_v2.py','assets/verify_c010_decorated_sampler_factory_fix_v2.py',
         'assets/c010_cold_state_crossover_once_lan_v2.py','assets/prepare_c010_cold_state_crossover_v2.py',
         'assets/verify_c010_cold_state_crossover_v2.py','tools/lan-training-setup/Run-Cold-State-Crossover-v2.py']
    for name,sha in old['source_bindings'].items():M.require(E.binding(ROOT/name)['sha256']==sha,'Original v1 source retained')
    plan=copy.deepcopy(old);plan['nonce']=secrets.token_hex(24)
    for name in new:
        ast.parse((ROOT/name).read_text('utf-8'));plan['source_bindings'][name]=E.binding(ROOT/name)['sha256']
    files=[]
    def add(local,remote=None):
        row=E.binding(local)
        if remote:row['path']=str(remote)
        files.append(row);return row
    plan['previous_budget_binding']=add(N.PREP/'failure_budget_ledger.json')
    plan['previous_owner_binding']=add(N.PREP/'remote_owner_result.json',N.OUT/'owner_result.json')
    plan['previous_worker_binding']=add(N.PREP/'stop_neural_completion.json',N.OUT/'neural_completion.json')
    plan['previous_exit_binding']=add(N.PREP/'post_stop_exit_and_budget.json')
    impl=ROOT/'logs/c010_cold_state_crossover_implementation_20261109_v1'
    plan['factory_fix_control_binding']=add(impl/'decorated_factory_fix_control.json')
    plan['factory_binding_control_binding']=add(impl/'decorated_factory_generation_binding.json')
    add(N.PREP/'plan.json');add(N.PREP/'final_state.json')
    for name in new:add(ROOT/name)
    plan['allowed_inputs']=list({x['path']:x for x in plan['allowed_inputs']+files}.values())
    plan['cumulative_limits']=ledger
    plan['continuation_scope']='Only unwrap/decorator namespace repair and independent paths/roles/cumulative caps'
    plan['total_research_cap']=ledger['research_remaining_seconds']
    plan['phase_caps']=ledger['effective_phase_caps_remaining']
    plan['remaining_wall_seconds']=ledger['research_remaining_seconds']+30
    plan['separate_preparation_transfer_cap']=ledger['preparation_transfer_remaining_seconds']
    plan['shared_family_roots']+= [str(N.OUT),str(E.PREP),str(ROOT/'.lan-runtime/cold_state_crossover_v2')]
    families=list(dict.fromkeys(plan['shared_family_roots']))
    plan['shared_family_roots']=[x for x in families if not any(Path(x)!=Path(y) and Path(x).is_relative_to(Path(y)) for y in families)]
    delivery=new+[str(x.relative_to(ROOT)).replace('\\','/') for x in
        [N.PREP/'failure_budget_ledger.json',N.PREP/'post_stop_exit_and_budget.json',N.PREP/'final_state.json',
         impl/'decorated_factory_fix_control.json',impl/'decorated_factory_generation_binding.json']]
    plan['new_delivery_sources']=delivery
    plan['spec']['owner_budget']['generation_seconds']=ledger['effective_phase_caps_remaining']['GENERATE_NEW20']
    plan['spec']['owner_budget']['score_seconds']=ledger['effective_phase_caps_remaining']['SCORE_NEW20']
    E.validate_continuation(plan,ledger,
        json.loads((N.PREP/'remote_owner_result.json').read_text('utf-8')),
        json.loads((N.PREP/'stop_neural_completion.json').read_text('utf-8')),
        json.loads((N.PREP/'post_stop_exit_and_budget.json').read_text('utf-8')),
        json.loads((impl/'decorated_factory_fix_control.json').read_text('utf-8')),
        json.loads((impl/'decorated_factory_generation_binding.json').read_text('utf-8')))
    E.PREP.mkdir();E.save(E.PREP/'plan.json',plan)
    spec=importlib.util.spec_from_file_location('cold_state_controller_v2',ROOT/new[-1])
    controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
    with (E.PREP/'launch.ps1').open('xb') as f:f.write(controller.script().encode('utf-8-sig'))
    print(json.dumps(dict(status='COMPLETE_CUMULATIVE_CLOSURE_NOT_LAUNCHED',remaining=plan['total_research_cap'],sources=len(plan['source_bindings']))))

if __name__=='__main__':main()
