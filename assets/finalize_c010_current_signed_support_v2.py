"""Complete current scalar delivery and close this180s unit, never replay it."""
import hashlib
import json
from pathlib import Path
import re
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
REPORT=ROOT/'paper-workbench/records/2026-11-09-c010-current-four-corner-signed-support-result.md'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(p,value):
    with p.open('x',encoding='utf-8')as f:json.dump(value,f,indent=2,allow_nan=False)
def main():
    started=time.monotonic();assert not (P/'final_state.json').exists()
    state=read(P/'launch_state.json');r=read(P/'result.json');n=read(P/'native_exit.json');plan=read(P/'plan.json')
    a=read(P/'analysis/analysis_result.json');proof=read(P/'independent_input_output_and_exit_readback.json')
    p1=read(P/'analysis/plot_receipt.json');p2=read(P/'analysis/plot_final_receipt.json')
    assert state['status']=='COMPLETE_CURRENT_FOUR_CORNER_SIGNED_SUPPORT_READBACK_V2' and n['native_exit']==0
    assert r['identity']==n['role_identity'] and r['nonce']==plan['nonce']==state['nonce']
    assert r['rows']==2240 and r['counts']==dict(physical_started=60,physical_completed=60,amplitude_started=120,
        amplitude_completed=120,pair_tensors_started=60,pair_tensors_completed=60,new_rows=1680,carried_rows=560)
    assert r['exact_original_absolute_matches_new']==1680 and r['exact_original_absolute_matches_carried']==560
    assert r['phase_rng_unchanged'] and r['grad_flag_unchanged'] and not r['cuda_initialized']
    assert r['new_bundle_array_reads']==30 and r['old_or_D00_array_reads']==0
    assert all(r[k]==0 for k in ('model_calls','VJP','updates','optimizer_constructions','weights_read','checkpoint_writes','new_full_producers','new_Q_calls'))
    assert a['H_P_DEFICIT_ONLY']is False and a['refuting_sources']==['val_chain_00000','val_chain_01000','val_chain_03000']
    assert a['all_four_corner_GT_amplitudes_exactly_equal'] and a['max_direct_pair_identity_residual']<=1e-12
    assert proof['probe']['input_files']==71 and proof['probe']['output_files']==45
    assert proof['probe']['array_deserializations']==proof['probe']['weight_bytes_read']==0
    assert all(not x['matching_identity_alive']for x in proof['probe']['rows'])
    assert proof['controller']['matching_identity_alive']is False and proof['probe_matching_identity_exit']['matching_identity_alive']is False
    assert proof['prior_failed_observer_creation_identity']is None
    for rel in ('assets/measure_c010_current_four_corner_signed_support_v1.py','assets/measure_c010_current_four_corner_signed_support_v2.py'):
        assert bind(ROOT/rel)['sha256']==plan['source_bindings'][rel]
    next_action=dict(kind='ONE_COMPLETED_JSON_CASEWISE_CROSS_SCALE_SYNTHESIS',
        question='Do local cold excess and full60 deficit coexist in the same case, or arise from source/seed averaging?',
        complete_scope='All40 current cases, both arms and original groups, cold U/O, full60 signed amplitudes and320 support partitions',
        comparison='Original four-corner matched cases; report within/cross SO3 squared-distance changes without causal responsibility fractions',
        inputs='Completed current scalar JSON/CSV only',new_arrays_GT_physical_functions_models_Q_or_actors=False,
        new_budget_issued=False,old_unused_is_grant=False,keep_H_P_DEFICIT_ONLY_false=True,
        forbidden='No consumed entry/observer/analysis/plot replay; no gain/projection/training/component scan')
    save(P/'next_casewise_cross_scale_synthesis.json',next_action)
    components=dict(controller_research_and_readback=state['research_elapsed_seconds'],first_observer_conservative_debit=2.0,
        fixed_observer=proof['observed_wall_seconds'],fixed_observer_rounding_reserve=1.0,
        completed_scalar_analysis=a['analysis_wall_seconds'],first_plot=p1['wall_seconds'],final_layout_plot=p2['wall_seconds'],
        local_review_and_delivery_conservative_reserve=20.0)
    total=sum(components.values());final_upper=total-r['setup_seconds']-r['physical_seconds']
    prep=4+state['preparation_transfer_seconds']
    assert total<180 and final_upper<50 and prep<180
    ledger=dict(status='CLOSED_ORIGINAL180S_PHYSICAL_UNIT_UNUSED_NOT_NEW_GRANT',original_research_cap=180,
        components_seconds=components,conservative_research_seconds=total,unused_seconds_not_new_grant=180-total,
        original_setup_cap=10,original_physical_cap=120,original_final_cap=50,conservative_final_phase_seconds=final_upper,
        actor_setup_seconds=r['setup_seconds'],actor_physical_seconds=r['physical_seconds'],actor_elapsed_seconds_already_in_controller=r['elapsed_seconds'],
        native_supervisor_elapsed_seconds_already_in_controller=n['elapsed_seconds'],prior_v1_research_seconds=0,new_research_grant_seconds=0,
        original_preparation_cap=180,prior_preparation_conservative_debit=4,current_preparation_transfer_seconds=state['preparation_transfer_seconds'],
        preparation_conservative_seconds=prep,preparation_unused_seconds_not_new_grant=180-prep,
        first_observer_tool_wall_seconds=1.3508205,first_observer_internal_seconds=None,
        prior_preparation_raw_tool_seconds=[1.1266952,1.1401235],prior_preparation_exact_internal_seconds=None,
        all_original_float_and_UNKNOWN_values_preserved=True,old_three_hour_or_other2700_balances_reused=False)
    save(P/'final_budget_ledger.json',ledger)
    final=dict(status='COMPLETE_CURRENT_SIGNED_SUPPORT_DEFICIT_ONLY_REFUTED_NO_NEW_RECIPE',session=98205,
        controller=state['controller'],physical_role=r['identity'],native_launcher=n['launcher_identity'],native_exit=0,
        H_P_DEFICIT_ONLY=False,refuting_sources=a['refuting_sources'],all_five_source_UO=a['all_five_source_UO'],
        new_physical_rows=1680,carried_rows=560,complete_rows=2240,case_group_partitions=320,direct_new_pair_group_controls=300,
        max_direct_pair_identity_residual=a['max_direct_pair_identity_residual'],all_four_corner_GT_amplitudes_exactly_equal=True,
        exact_original_absolute_matches=2240,new_original_physical_calls=60,new_original_amplitude_calls=120,new_pair_tensor_calls=60,
        new_motion_generations_models_optimizers_VJP_updates_checkpoints_full_producers_Q=0,new_array_cases=30,old_D00_or_I_AT_array_cases=0,
        input_SHA_files=71,output_SHA_files=45,opaque_post_exit_SHA_bytes=proof['probe']['bytes'],probe_array_deserializations=0,weight_reread_bytes=0,
        identified_role_launcher_controller_fixed_probe_creation_exits_verified=True,fixed_probe=proof['probe']['identity'],
        first_observer_native_exit=1,first_observer_creation_identity=None,first_observer_identity_certification='UNKNOWN_PRESERVED',
        current_physical_phase_rng_unchanged=True,current_physical_grad_flag_unchanged=True,current_CUDA_initialized=False,
        current_IO_rejections=r['IO_rejections'],current_IO_rejection_event_details=None,
        full_runtime_admission='NOT_CERTIFIED_OBSERVER_IDENTITY_AND_IO_EVENT_DETAIL_LIMITS',
        historical_neural_host_UNKNOWN_raw_null_and_32MiB_limits='PRESERVED_NOT_REPAIRED',
        current_full_quality='ALL6_REGRESSION_STOP_17340_COSTS30_CORES_UNCHANGED',
        all_gains_regressions_equalities=plan['quality'],naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',
        independent_population_confirmation=False,unique_original_FM_main_cause_identified=False,default_promotion=False,new_training_queue=False,
        peak_observed_tree_RSS=n['max_tree_rss'],peak_observed_named_family_bytes=n['max_named_bytes'],resource_observation_not_instant_OS_isolation=True,
        budget=ledger,next=next_action)
    save(P/'final_state.json',final)
    current=ROOT/'paper-workbench/C010_CURRENT.md';raw=current.read_bytes();h=hashlib.sha256(raw).hexdigest();text=raw.decode('utf-8')
    backup=ROOT/'paper-workbench/C010_CURRENT_BEFORE_CURRENT_SIGNED_SUPPORT_FINAL_20261109.md'
    with backup.open('xb')as f:f.write(raw)
    body=REPORT.read_text('utf-8');lines=body.splitlines();first=next(x for x in lines[1:]if x.strip())
    first=first.replace('../../logs/','../logs/');first=re.sub(r'\]\((2026[^)]*\.md)\)',r'](records/\1)',first)
    lead='['+lines[0][2:]+'](records/'+REPORT.name+') '+first+' Actual60physical/120amplitude/60pair tensors,30new current arrays and10D00 scalar-only carry; exact1680new+560carry absolute matches,all4GT amplitudes equal,300direct group controls(max residual1.1102230246251565e-16),320partitions archived.00000/03000 cold increments pure excess,01000 both deficit/excess,02000 deficit increase offset by excess decrease,04000 deficit decrease. Full60 left9/10 under in all4corners, with all10 mixed six-block signs; right mixed. This is finite support-specific physical evidence, not a new quality recipe. Original17340costs30cores/all6REGRESSION_STOP unchanged. Actual current CPU phase RNG/grad unchanged,noCUDA;11 rejected IO events unlocalized UNKNOWN.71inputs45outputs SHA verified,role/launcher/controller/fixed observer identities exited; first observer native1 lacked creation identity, UNKNOWN preserved after timestamp-only fix. No blanket runtime admission or past neural repair. Same180s closed at'+repr(total)+'s conservative;unused'+repr(180-total)+'not grant;preparation independent. Unique next only completed-JSON casewise cross-scale synthesis: verify same-case cold excess/full deficit versus source/seed averaging,all40/both arms/original groups and320partitions,no arrays/GT/model/physical/Q/actor or budget.'
    nl='\r\n'if b'\r\n'in raw else'\n';header='## '+''.join(map(chr,[24403,21069,32467,35770]))+nl+nl
    assert text.count(header)==1;text=text.replace(header,header+lead+nl+nl,1)
    label=''.join(map(chr,[24403,21069,21518,32493,29366,24577,65306]))
    marker='**'+label+'** COMPLETE_CURRENT_SIGNED_SUPPORT_DEFICIT_ONLY_REFUTED_READY_CASEWISE_CROSS_SCALE_SYNTHESIS. Read records/'+REPORT.name+' and logs/'+P.name+'/final_state.json, analysis/analysis_result.json, next_casewise_cross_scale_synthesis.json. Session98205/controller19744/role278496/launcher267552 native0 exited; no active research,never poll or run consumed v1/v2 Run/prepare/verify/observer/analysis/plot/oldsuite/smoke. H_P_DEFICIT_ONLY=false,refuted00000/01000/03000;cold00000/03000 increments pure excess,01000 both,02000 opposing U/O,04000 deficit improvement. Actual30new arrays1680rows+10D00carry560=2240,all original absolute values exact;300direct pair group controls,320support partitions,all4GT raw amplitudes exact.60physical120amplitude60pair tensor calls are NOT model roots; all models/generation/optimizer/VJP/update/checkpoint/fullproducer/Q0.71input45output SHA,6512554bytes,identified role/launcher/controller/fixedprobe exits verified; first observer native1 creation identity UNKNOWN and11 IO rejection details UNKNOWN preserved,full runtime NOT_CERTIFIED,no neural historical repair. Same180s original unit closed,unused not new grant; preparation separately debited,no more physical work. Only next ONE_COMPLETED_JSON_CASEWISE_CROSS_SCALE_SYNTHESIS,all40cases/botharms/originalgroups/coldUO/full60signed/320partitions,distinguish same-case coexistence from averaging and geometric within/cross changes; no arrays/GT/physical/model/Q/actor/new budget. Preserve all17340costs30cores/all6REGRESSION_STOP/gains/regressions/equalities and Hfalse;no gain/projection/AT/exposure/layer scan/training/default changes. Naturalness NOT_MEASURED,coordination NOT_ESTABLISHED,population confirmation absent,original FM main cause unresolved.'
    text,count=re.subn(r'^\*\*'+label+r'\*\*[^\r\n]*',lambda m:marker,text,flags=re.M);assert count==1
    assert hashlib.sha256(current.read_bytes()).hexdigest()==h;current.write_bytes(text.encode('utf-8'))
    links=[]
    for link in re.findall(r'\]\(([^)]+)\)',body):
        q=(REPORT.parent/link).resolve();assert q.exists(),str(q);links.append(str(q))
    assert time.monotonic()-started<20
    sources=[ROOT/x for x in ('tools/lan-training-setup/Observe-Current-Signed-Support-v2.py','tools/lan-training-setup/Observe-Current-Signed-Support-Fraction-v2.py','assets/analyze_c010_current_four_corner_signed_support_v2.py','assets/plot_c010_current_signed_support_v2.py','assets/finalize_c010_current_signed_support_v2.py')]
    files=[REPORT,current,backup]+sources+[q for q in P.iterdir()if q.is_file()]+[q for q in(P/'analysis').iterdir()if q.is_file()]
    save(P/'final_delivery_manifest.json',dict(status='COMPLETE_CURRENT_SIGNED_SUPPORT_PHYSICAL_AND_SCALAR_DELIVERY',files=[bind(q)for q in files],
        report_local_links_verified=len(links),old_C010_sha256=h,new_C010_sha256=bind(current)['sha256'],
        finalizer_elapsed_seconds=time.monotonic()-started,new_model_motion_array_GT_physical_or_Q_calls=0))
    print(json.dumps(dict(status=final['status'],H_P_DEFICIT_ONLY=False,total_seconds=total,unused_not_grant=180-total,
        final_phase_upper=final_upper,preparation_seconds=prep,delivered_files=len(files))))
if __name__=='__main__':main()
