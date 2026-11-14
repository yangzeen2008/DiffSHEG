"""Freeze once, then admit once after affected-only stdlib controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import sys
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v1'
DESIGN=ROOT/'logs/c010_current_four_corner_signed_support_design_JSON_20261109_v1'
CURRENT=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(name,value):
    with (P/name).open('x',encoding='utf-8')as f:json.dump(value,f,indent=2)
def controller():
    spec=importlib.util.spec_from_file_location('prospective_signed_controller',ROOT/'tools/lan-training-setup/Run-Current-Four-Corner-Signed-Support-v1.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    if sys.argv[1:]==['--admit']:
        import psutil
        plan=read(P/'plan.json');v=read(P/'controls/run/result.json');ps=read(P/'PS_parse.json')
        assert v['status']=='AFFECTED_STDLIB_CONTROLS_COMPLETE_NOT_PHYSICAL_Q' and ps['parser_errors']==0
        ident=v['identity']
        try:alive=psutil.Process(ident['pid']).create_time()==ident['create_time']
        except psutil.NoSuchProcess:alive=False
        assert not alive
        for rel,h in plan['source_bindings'].items():assert sha(ROOT/rel)==h
        assert sha(ROOT/plan['entry'])==plan['entry_sha256']
        save('admission_receipt.json',dict(status='ADMITTED_ONCE_COMPLETE_SIGNED_SUPPORT',fixture_identity=ident,fixture_matching_identity_alive=False,
            fixture_native_exit=0,PS_parse_native_exit=0,control_kind='stdlib metadata/mask/IO, no Torch NumPy arrays model or Q',
            fresh_research_budget_seconds=180,physical_stage_seconds=120,prepare_transfer_seconds_separate=180,old_unused_budget_reused=False,
            scientific_quality_admission=False))
        save('start_AUTHORIZED.json',dict(standing_autonomy_authorized=True,plan_sha256=sha(P/'plan.json'),nonce=plan['nonce'],
            fresh_research_budget_seconds=180,old_unused_budget_reused=False,automatic_retry=False))
        print('Admitted one independently bounded180s physical unit; no research activation by admission');return
    assert sys.argv[1:]==[];P.mkdir(exist_ok=False)
    proposal=read(DESIGN/'proposal.json');prior=read(CURRENT/'plan.json')
    assert proposal['status']=='ADMIT_COMPLETE_CURRENT_SIGNED_SUPPORT_DESIGN_UNISSUED_EXECUTION'
    carry_raw=(DESIGN/'current_D00_public_E9_carry.json').read_bytes()
    with (P/'carry_reference.json').open('xb')as f:f.write(carry_raw)
    cases=proposal['all_cases'];bindings={}
    for c in cases:
        bindings[c['metric']['path']]=c['metric']
        if c['track']!='EE':bindings[c['bundle']['path']]=c['bundle']
    carry_path=P/'carry_reference.json';bindings[str(carry_path)]=dict(path=str(carry_path),bytes=len(carry_raw),sha256=sha(carry_path))
    sources=dict(prior['source_bindings'])
    for rel in ('utils/__init__.py','datasets/__init__.py','assets/measure_c010_current_four_corner_signed_support_v1.py'):
        sources[rel]=sha(ROOT/rel)
    families=list(dict.fromkeys(prior['shared_family_roots']+[
        str(ROOT/'logs/c010_shared_audio_receiver_real_LAN_20261109_once_v1'),str(DESIGN),str(P)]))
    entry='tools/lan-training-setup/Run-Current-Four-Corner-Signed-Support-v1.py'
    plan=dict(role='current_four_corner_signed_support_cpu_only',status='FROZEN_COMPLETE_CURRENT_SIGNED_SUPPORT_NO_AUTH_WITHOUT_START',
        nonce=secrets.token_hex(24),proposal_binding=dict(path=str(DESIGN/'proposal.json'),sha256=sha(DESIGN/'proposal.json')),
        cases=cases,input_bindings=list(bindings.values()),carry_path=str(carry_path),source_bindings=sources,
        entry=entry,entry_sha256=sha(ROOT/entry),shared_family_roots=families,math=proposal['math'],
        hypothesis=proposal['question'],quality=proposal['complete_quality'],budget=proposal['execution_proposal'],
        new_cases=30,carried_cases=10,new_rows=1680,carried_rows=560,total_rows=2240,no_D00_array_read=True,
        full_producer_model_optimizer_VJP_updates_checkpoint_Q=0,default_inference_changed=False,old_unused_budget_reused=False)
    save('plan.json',plan)
    with (P/'launch.ps1').open('xb')as f:f.write(controller().SCRIPT.encode('utf-8-sig'))
    save('preparation_receipt.json',dict(status='FROZEN_WITHOUT_RESEARCH_ACTIVATION',cases=40,new_array_cases=30,carry_rows=560,
        bound_input_bytes=sum(x['bytes']for x in bindings.values()),source_count=len(sources),plan_sha256=sha(P/'plan.json'),budget_issued=False))
    print('Complete physical unit frozen; no research activation or numeric import')

if __name__=='__main__':main()
