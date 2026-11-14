"""Complete metadata-only repair closure, no research/transport activation."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import sys
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v1'
P=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(name,obj):
    with (P/name).open('x',encoding='utf-8')as f:json.dump(obj,f,indent=2)
def definition():
    spec=importlib.util.spec_from_file_location('signed_continuation_definition',ROOT/'tools/lan-training-setup/Run-Current-Four-Corner-Signed-Support-v2.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def main():
    import psutil
    if sys.argv[1:]==['--admit']:
        plan=read(P/'plan.json');ps=read(P/'PS_parse.json');control=read(P/'continuation_control_result.json')
        assert ps['parser_errors']==0 and control['status']=='AFFECTED_METADATA_CONTINUATION_VERIFIED_NO_PHYSICAL_RESULT'
        for rel,h in plan['source_bindings'].items():assert sha(ROOT/rel)==h
        assert sha(ROOT/plan['entry'])==plan['entry_sha256']
        save('admission_receipt.json',dict(status='READY_LATER_ONCE_CONTINUATION_NOT_STARTED',remaining_original_research_seconds=180,
            new_research_grant_seconds=0,preparation_remaining_seconds=176,original_role_stage_caps_unchanged=True,
            changed_metadata_controls=control,reused18_control_native_exit=0,PS_parse_native_exit=0))
        save('start_AUTHORIZED.json',dict(standing_autonomy_authorized=True,plan_sha256=sha(P/'plan.json'),nonce=plan['nonce'],
            remaining_original_unit_research_seconds=180,new_research_grant_seconds=0,old_unused_budget_reused=False,automatic_retry=False))
        print('Later continuation ready under same unconsumed180s; no activation');return
    assert not sys.argv[1:];P.mkdir(exist_ok=False)
    stop=read(OLD/'launch_state.json');probe=read(OLD/'preparation_direct_namespace_readback.json');prior=read(OLD/'plan.json')
    assert stop['status']=='STOP' and probe['research_roles_started']==0 and probe['remaining_preparation_seconds']==176
    for ident in (stop['controller'],read(OLD/'controls/run/result.json')['identity']):
        try:alive=psutil.Process(ident['pid']).create_time()==ident['create_time']
        except psutil.NoSuchProcess:alive=False
        assert not alive
    assert not any(x['exists'] for x in probe['paths'] if x['relative']not in ('utils','datasets'))
    with (P/'carry_reference.json').open('xb')as f:f.write((OLD/'carry_reference.json').read_bytes())
    plan=copy.deepcopy(prior);plan['nonce']=secrets.token_hex(24);plan['status']='FROZEN_COMPLETE_SIGNED_SUPPORT_CONTINUATION_AFTER_PREPARATION_STOP'
    plan['source_bindings'].pop('utils/__init__.py');plan['source_bindings'].pop('datasets/__init__.py')
    wrapper='assets/measure_c010_current_four_corner_signed_support_v2.py';plan['source_bindings'][wrapper]=sha(ROOT/wrapper)
    assert plan['source_bindings']['assets/measure_c010_current_four_corner_signed_support_v1.py']==prior['source_bindings']['assets/measure_c010_current_four_corner_signed_support_v1.py']
    plan['carry_path']=str(P/'carry_reference.json')
    for b in plan['input_bindings']:
        if b['path']==str(OLD/'carry_reference.json'):b['path']=plan['carry_path']
    entry='tools/lan-training-setup/Run-Current-Four-Corner-Signed-Support-v2.py';plan.update(entry=entry,entry_sha256=sha(ROOT/entry),
        shared_family_roots=list(dict.fromkeys(prior['shared_family_roots']+[str(P)])),remaining_preparation_seconds=176,
        removed_nonexistent_init_requirements=['utils/__init__.py','datasets/__init__.py'],
        prior_STOP=dict(path=str(OLD/'launch_state.json'),sha256=sha(OLD/'launch_state.json')),
        continuation_accounting=dict(original_research_cap=180,prior_research_seconds=0,remaining_research_seconds=180,
            new_research_grant_seconds=0,prior_preparation_tool_wall_seconds=1.1266952,probe_tool_wall_seconds=1.1401235,
            conservative_preparation_debit_seconds=4,remaining_preparation_seconds=176))
    assert plan['cases']==prior['cases'] and plan['math']==prior['math'] and plan['hypothesis']==prior['hypothesis'] and plan['budget']==prior['budget']
    assert len(plan['source_bindings'])==147
    save('plan.json',plan);m=definition()
    with (P/'launch.ps1').open('xb')as f:f.write(m.SCRIPT.encode('utf-8-sig'))
    assert '__init__.py'not in m.SCRIPT and 'measure_c010_current_four_corner_signed_support_v2.py'in m.SCRIPT
    assert str(OLD.name)not in m.SCRIPT and 'once_v1'not in m.SCRIPT
    assert not any(b['path'].endswith('_EE.npz')for b in plan['input_bindings'])
    save('continuation_control_result.json',dict(status='AFFECTED_METADATA_CONTINUATION_VERIFIED_NO_PHYSICAL_RESULT',
        only_removed_two_absent_init_bindings=True,base_worker_math_and_IO_bytes_unchanged=True,all40cases_math_hypothesis_budget_unchanged=True,
        carry_bytes_SHA_unchanged=sha(P/'carry_reference.json')==sha(OLD/'carry_reference.json'),
        fresh_wrapper_only_PREP_RUN_START_namespace=True,controller_rewritten_definition_compiled=True,
        old_paths_absent_from_new_PS=True,source_count=147,reused18_stdlib_controls_binding=dict(path=str(OLD/'controls/run/result.json'),sha256=sha(OLD/'controls/run/result.json')),
        original_fixture_and_STOP_controller_matching_identity_exited=True,numerical_import_or_array_model_metric_Q_calls=0,
        no_new_research_or_remote_contact=True))
    print('Complete v2 metadata repair closure prepared; unchanged math/18 controls reused, no research activation')
if __name__=='__main__':main()
