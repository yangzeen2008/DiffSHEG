"""Complete current edge-study closure; source and current metadata only."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import secrets
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_clean_E_edge_once_lan_v1 as E
from assets import c010_clean_E_edge_math_v1 as M

def main():
    M.require(not E.PREP.exists() and not E.OUT.exists(),'Fresh complete closure, no overwrite')
    base=ROOT/'logs/c010_cold_state_crossover_CPU_20261109_v2'
    old=json.loads((base/'plan.json').read_text('utf-8'))
    proposal=ROOT/'logs/c010_clean_E_edge_design_JSON_20261109_v1/design.json'
    d=json.loads(proposal.read_text('utf-8'))
    M.require(d['status']=='ADMIT_FINITE_CLEAN_E_EDGE_DESIGN_UNISSUED_EXECUTION'
        and not d['execution_budget_issued'] and d['workload_success_path']['new_native_roots']==22000,'Exact complete admitted unissued design')
    readback=json.loads((base/'readback_manifest.json').read_text('utf-8'))
    by_local={Path(r['local']).resolve():r['remote'] for r in readback}
    def metadata(relative):
        local=base/'evidence'/relative;row=by_local[local.resolve()]
        M.require(E.binding(local)['sha256']==row['sha256'] and local.stat().st_size==row['bytes'],'Authenticated current metadata readback')
        return json.loads(local.read_text('utf-8')),row
    generation,generation_binding=metadata('generation_complete.json')
    jobs,_=metadata('scoring_jobs.json');metrics,_=metadata('metric_only_result.json')
    index,index_binding=metadata('quality_decision/index.json')
    sources=dict(old['source_bindings'])
    new=['assets/c010_clean_E_edge_math_v1.py','assets/c010_clean_E_edge_once_lan_v1.py',
         'assets/prepare_c010_clean_E_edge_v1.py','assets/verify_c010_clean_E_edge_v1.py',
         'tools/lan-training-setup/Run-Clean-E-Edge-v1.py']
    for name in new:ast.parse((ROOT/name).read_text('utf-8'));sources[name]=E.binding(ROOT/name)['sha256']
    inputs=[];gated=[]
    def add(row,gate=False):
        inputs.append({k:row[k] for k in ('path','bytes','sha256')})
        if gate:gated.append(row['path'])
    for name in sources:add(E.binding(ROOT/name))
    for key in ('original_protocol','original_config','source_archive','generation_features','source_registry','metric_producer'):
        add(old['spec'][key])
    add(old['spec']['loss_labels'],True)
    for row in old['allowed_inputs']:
        if row['path'].endswith('.npy'):add(row)
    for row in old['endpoints'].values():add(row)
    add(generation_binding);add(E.binding(proposal))
    for row in generation['receipts']:
        if row['track'] in ('EE','EA'):add(row['file'])
    carry_jobs=[x for x in jobs['jobs'] if x['track'] in ('EE','EA')]
    carry_metrics=[dict(case_id=x['case_id'],track=x['track'],binding={k:x[k] for k in ('path','bytes','sha256')})
                   for x in metrics['cases'] if x['track'] in ('EE','EA')]
    M.require(len(carry_jobs)==len(carry_metrics)==20,'Exact20 current diagonal inputs')
    for row in carry_jobs:
        for key in ('bundle','metadata'):add(row[key],True)
    for row in carry_metrics:add(row['binding'],True)
    add(index_binding,True)
    for field in ('all_cost_differences','regressions'):
        for row in index['comparisons']['EA_vs_EE'][field]['parts']:add(row,True)
    registry=json.loads(Path(old['spec']['source_registry']['path']).read_text('utf-8'))
    for row in registry['sources']:add(row['source_binding'])
    cut_bindings={}
    for case in M.facade().cases():
        _,binding=metadata('cross_controls/'+case['id']+'.json');add(binding);cut_bindings[case['id']]=binding
    families=old['shared_family_roots']+[str(ROOT/'logs/c010_cold_state_crossover_real_LAN_20261109_once_v2'),
        str(E.PREP),str(ROOT/'.lan-runtime/clean_E_edge_v1')]
    families=list(dict.fromkeys(families))
    families=[x for x in families if not any(Path(x)!=Path(y) and Path(x).is_relative_to(Path(y)) for y in families)]
    spec=copy.deepcopy(old['spec']);spec['owner_budget']['generation_seconds']=1680;spec['owner_budget']['score_seconds']=600
    plan=dict(schema='c010_clean_E_edge_once_v1',status='FROZEN_CLEAN_E_EDGE_EXECUTABLE_CLOSURE',nonce=secrets.token_hex(24),
        proposal=E.binding(proposal),source_bindings=sources,spec=spec,endpoints=old['endpoints'],model_SHA=old['model_SHA'],
        helper_bindings=old['helper_bindings'],archived_source_names=old['archived_source_names'],
        carry_generation=generation_binding,carry_jobs=carry_jobs,carry_metrics=carry_metrics,carried_comparison_index=index_binding,
        reference_cut_controls=cut_bindings,cold_metric_fields=old['cold_metric_fields'],
        policy_ids={k:M.facade().digest(dict(design=E.binding(proposal),alias=M.ALIASES[k],endpoints=old['endpoints'])) for k in M.TRACKS},
        allowed_inputs=list({r['path']:r for r in inputs}.values()),gated_inputs=sorted(set(gated)),shared_family_roots=families,
        new_delivery_sources=new+[str(proposal.relative_to(ROOT)).replace('\\','/')],
        limits=d['limits_proposal'],total_research_cap=2700,phase_caps=E.CAPS,separate_preparation_transfer_cap=180,
        remaining_wall_seconds=2700,single_attempt=True,automatic_retry=False,old_budget_reused=False,
        research_host=d['research_host'],host_identity=d['host_identity'],ED25519=d['ED25519'],
        quality_math_changed=False,default_promotion=False,activation=False,extra_training_updates=0,
        workload=d['workload_success_path'],aliases=M.ALIASES,
        carry_graph_provenance=dict(current_diagonal_captures=20,new_worker_calls_for_carry=0,
            C00_underlying_old_graph_roots=8000,C01_parent_shared_old_graph_roots=24000,
            not_exclusive_additive_work=True,prior_runtime_admission='NOT_CERTIFIED_32MiB_SCOPE_LIMIT_PRESERVED'))
    E.PREP.mkdir();E.save(E.PREP/'plan.json',plan)
    loader=importlib.util.spec_from_file_location('edge_controller',ROOT/new[-1]);controller=importlib.util.module_from_spec(loader);loader.loader.exec_module(controller)
    with (E.PREP/'launch.ps1').open('xb') as f:f.write(controller.script().encode('utf-8-sig'))
    print(json.dumps(dict(status=plan['status'],sources=len(sources),new_roots=22000,activation=False)))

if __name__=='__main__':main()
