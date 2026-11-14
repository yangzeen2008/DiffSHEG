"""Single complete source/metadata closure; no model or array preparation."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import secrets
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_shared_audio_receiver_once_lan_v1 as E
from assets import c010_shared_audio_receiver_math_v1 as M

def main():
    M.require(not E.PREP.exists() and not E.OUT.exists(),'Fresh closure, no overwrite or duplicate claim')
    base=ROOT/'logs/c010_clean_E_edge_CPU_20261109_v1'
    old=json.loads((base/'plan.json').read_text('utf-8'))
    proposal=ROOT/'logs/c010_shared_audio_private_G_design_JSON_20261109_v1/proposal.json'
    d=json.loads(proposal.read_text('utf-8'))
    M.require(d['status']=='ADMIT_FINITE_SHARED_AUDIO_RECEIVER_EDGE_DESIGN_UNISSUED_EXECUTION'
        and not d['budget_issued'] and d['workload']['root_calls']==21000,'Exact complete admitted design')
    readback=json.loads((base/'readback_manifest.json').read_text('utf-8'))
    by_local={Path(r['local']).resolve():r['remote'] for r in readback}
    def metadata(relative):
        local=base/'evidence'/relative;row=by_local[local.resolve()]
        actual=E.binding(local)
        M.require(actual['sha256']==row['sha256'] and actual['bytes']==row['bytes'],'Authenticated current metadata')
        return json.loads(local.read_text('utf-8')),row
    generation,gen_binding=metadata('generation_complete.json')
    jobs,_=metadata('scoring_jobs.json');metrics,_=metadata('metric_only_result.json');index,index_binding=metadata('quality_decision/index.json')
    M.require([r for r in generation['receipts'] if r['track'] in ('EE','AE')]==d['carried_capture_receipts'], 'Exact prior B00/B10 captures')
    M.require(index['comparisons']['AE_vs_EE']==d['comparisons']['carried_original_packed_result'],'Exact original carried pair')
    sources=dict(old['source_bindings'])
    new=['assets/c010_shared_audio_receiver_math_v1.py','assets/c010_shared_audio_receiver_once_lan_v1.py',
         'assets/prepare_c010_shared_audio_receiver_v1.py','assets/verify_c010_shared_audio_receiver_v1.py',
         'tools/lan-training-setup/Run-Shared-Audio-Receiver-v1.py']
    for name in new:ast.parse((ROOT/name).read_text('utf-8'));sources[name]=E.binding(ROOT/name)['sha256']
    inputs=[];gated=[]
    def add(row,gate=False):
        inputs.append({k:row[k] for k in ('path','bytes','sha256')})
        if gate:gated.append(row['path'])
    for name in sources:add(E.binding(ROOT/name))
    for key in ('original_protocol','original_config','source_archive','generation_features','source_registry','metric_producer'):add(old['spec'][key])
    add(old['spec']['loss_labels'],True)
    for row in old['allowed_inputs']:
        if row['path'].endswith('.npy'):add(row)
    for row in old['endpoints'].values():add(row)
    add(gen_binding);add(E.binding(proposal))
    for row in d['carried_capture_receipts']:add(row['file'])
    carry_jobs=[x for x in jobs['jobs'] if x['track'] in ('EE','AE')]
    carry_metrics=[dict(case_id=x['case_id'],track=x['track'],binding={k:x[k] for k in ('path','bytes','sha256')})
                   for x in metrics['cases'] if x['track'] in ('EE','AE')]
    M.require(len(carry_jobs)==len(carry_metrics)==20,'Only two diagonal families')
    for row in carry_jobs:
        for key in ('bundle','metadata'):add(row[key],True)
    for row in carry_metrics:add(row['binding'],True)
    add(index_binding,True)
    for field in ('all_cost_differences','regressions'):
        for row in index['comparisons']['AE_vs_EE'][field]['parts']:add(row,True)
    registry=json.loads(Path(old['spec']['source_registry']['path']).read_text('utf-8'))
    for row in registry['sources']:add(row['source_binding'])
    controls={}
    for case in M.facade().cases():
        _,binding=metadata('edge_controls/'+case['id']+'.json');add(binding);controls[case['id']]=binding
    families=old['shared_family_roots']+[str(ROOT/'logs/c010_clean_E_edge_real_LAN_20261109_once_v1'),
        str(E.PREP),str(ROOT/'.lan-runtime/shared_audio_receiver_v1')]
    families=list(dict.fromkeys(families));families=[x for x in families if not any(Path(x)!=Path(y) and Path(x).is_relative_to(Path(y)) for y in families)]
    spec=copy.deepcopy(old['spec']);spec['owner_budget']['generation_seconds']=1680;spec['owner_budget']['score_seconds']=600
    plan=dict(schema='c010_shared_audio_receiver_once_v1',status='FROZEN_SHARED_AUDIO_RECEIVER_EXECUTABLE_CLOSURE',nonce=secrets.token_hex(24),
        proposal=E.binding(proposal),source_bindings=sources,spec=spec,endpoints=old['endpoints'],model_SHA=old['model_SHA'],
        helper_bindings=old['helper_bindings'],archived_source_names=old['archived_source_names'],carry_generation=gen_binding,
        carry_jobs=carry_jobs,carry_metrics=carry_metrics,carried_comparison_index=index_binding,reference_front_controls=controls,
        cold_metric_fields=old['cold_metric_fields'],private_sign_by_source=dict(zip(d['hypothesis']['sources'],d['hypothesis']['signs'])),
        policy_ids={k:M.facade().digest(dict(design=E.binding(proposal),alias=M.ALIASES[k],endpoints=old['endpoints'])) for k in M.TRACKS},
        allowed_inputs=list({r['path']:r for r in inputs}.values()),gated_inputs=sorted(set(gated)),shared_family_roots=families,
        new_delivery_sources=new+[str(proposal.relative_to(ROOT)).replace('\\','/')],
        limits=d['limits_proposal'],total_research_cap=2700,phase_caps=E.CAPS,separate_preparation_transfer_cap=180,
        remaining_wall_seconds=2700,single_attempt=True,automatic_retry=False,old_budget_reused=False,
        research_host=d['research_host'],host_identity=d['host_identity'],ED25519=d['ED25519'],quality_math_changed=False,
        default_promotion=False,activation=False,extra_training_updates=0,workload=d['workload'],aliases=M.ALIASES,
        carry_graph_provenance=dict(current_diagonal_captures=20,new_worker_calls_for_carry=0,
            D00_underlying_old_graph_roots=8000,D11_parent_shared_old_graph_roots=22000,not_exclusive_additive_work=True,
            prior_runtime_admission='NOT_CERTIFIED_32MiB_SCOPE_LIMIT_PRESERVED'))
    E.PREP.mkdir();E.save(E.PREP/'plan.json',plan)
    loader=importlib.util.spec_from_file_location('front_controller',ROOT/new[-1]);controller=importlib.util.module_from_spec(loader);loader.loader.exec_module(controller)
    with (E.PREP/'launch.ps1').open('xb') as f:f.write(controller.script().encode('utf-8-sig'))
    print(json.dumps(dict(status=plan['status'],sources=len(sources),new_roots=21000,activation=False)))

if __name__=='__main__':main()
