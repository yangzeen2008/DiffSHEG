"""One complete source/metadata preparation and fresh bounded authorization."""
import ast,base64,hashlib,importlib.util,json,secrets,subprocess,time
from pathlib import Path

R=Path(__file__).resolve().parents[1];P=R/'logs/c010_recording_memory_increment_CPU_20261109_v6'
D=R/'logs/c010_recording_memory_increment_design_JSON_20261109_v1'
C=R/'paper-workbench/C010_CURRENT.md'
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(p):return json.loads(p.read_text('utf-8'))
def save(n,o):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(o,f,indent=2,allow_nan=False)

def main():
    t=time.monotonic();assert not P.exists()
    original=read(D/'protocol.json');selection=read(D/'selected_48_clips_and_384_anchors.json')
    expected='e87a66c9274944f5bb0f1792d442ef6777e14279f4b10071f12ea0bb390ccd20';before=C.read_bytes();assert hashlib.sha256(before).hexdigest()==expected
    P.mkdir()
    entries=['assets/c010_recording_memory_predictor_lan_v6.py','assets/probe_c010_recording_memory_exit_v6.py','tools/lan-training-setup/Run-Recording-Memory-Increment-v6.py']
    for rel in entries:compile(ast.parse((R/rel).read_text('utf-8')),rel,'exec')
    spec=importlib.util.spec_from_file_location('memory_controller_source_only',R/entries[2]);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    (P/'supervise.ps1').write_bytes(m.SCRIPT.encode('utf-8-sig'))
    check="$e=$null;$t=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(P/'supervise.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){throw ($e|Out-String)};Write-Output 'PARSE_OK'"
    parsed=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',base64.b64encode(check.encode('utf-16le')).decode()],capture_output=True,text=True,timeout=15)
    assert parsed.returncode==0 and 'PARSE_OK' in parsed.stdout,parsed.stderr
    (P/'selection.json').write_bytes((D/'selected_48_clips_and_384_anchors.json').read_bytes())
    (P/'protocol.json').write_bytes((D/'protocol.json').read_bytes())
    grid=R/'logs/c010_window_selection_provenance_JSON_20261109_v1/all_468_clip_grid_counts.csv'
    (P/'grid.csv').write_bytes(grid.read_bytes())
    builder=R/'logs/c010_longer_training_support_source_JSON_20261109_v1/archived_source_text/datasets/beat.py.txt'
    (P/'frozen_builder.txt').write_bytes(builder.read_bytes())
    # Only new sources plus3 unchanged canonical group definitions; no production imports.
    sources=entries[:2]+['assets/development_sampling_platform_shell_probe_guard_v1.py','utils/rollout_objectives.py','datasets/beat_bvh_layout.py','utils/deployment_contract.py']
    sb={n:bind(R/n)['sha256'] for n in sources}
    metadata=original['input_metadata'][:3]+[bind(P/n) for n in ('selection.json','protocol.json','grid.csv','frozen_builder.txt')]
    shared=read(R/'logs/c010_current_time_lag_profile_CPU_20261109_v1/plan.json')['shared_family_roots']
    # 8GiB is the new role-tree RSS cap; the preserved original shared STORAGE family is32GiB.
    base=R/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'
    hubert=base/'aud_feat_cache/hubert_large_ls960_ft';lmdb=base/'bvh_rot_cache_len34_stride10'
    allowed=[str(R/n) for n in sources]+[x['path'] for x in metadata]+[str(P/'plan.json'),str(P/'start_AUTHORIZED.json')]
    allowed += [str(hubert/f"{a['current_record_index']:05d}.npy") for a in selection['anchors']]
    plan=dict(status='FROZEN_ONE_COMPLETE_FINITE_PREDICTOR_EXECUTION',nonce=secrets.token_hex(24),design_binding=bind(D/'protocol.json'),
        original_train_metadata_bindings=original['input_metadata'][:3],metadata_bindings=metadata,source_bindings=sb,
        runtime_read_roots=[str(R/'.lan-runtime/python3913/Lib'),str(R/'.lan-runtime/python3913/DLLs')],allowed_read_files=sorted(set(allowed)),lmdb_path=str(lmdb),hubert_dir=str(hubert),shared_storage_family_roots=shared,
        resource_contract=dict(research_continuous_seconds=200,worker_watchdog_seconds=140,observer_watchdog_seconds=25,preparation_transfer_seconds=300,
            worker_rss=4<<30,tree_rss=8<<30,original_shared_storage_family=32<<30,output_plus_partial=32<<20,single_file=16<<20,logical_payload=1<<30,disk_free=16<<30),
        counts=dict(study_fits=3,neural_updates=0,gradients=0,model_calls=0,physical_Q=0,selected_records=768,hubert_arrays=384),
        source_identity_scope='Frozen builder/log/index contract plus actual speaker IDs and selected14frame overlap,not independent rawBVH reconstruction.',
        same_design_samples_targets_kernels_primary=True,no_old_budget_reuse=True,automatic_retry=False)
    save('plan.json',plan)
    failure=json.loads((R/'logs/c010_recording_memory_increment_CPU_20261109_v1/launch_state.json').read_text(encoding='utf-8'));probe=json.loads((R/'logs/c010_recording_memory_increment_CPU_20261109_v1/host_environment_direct_cause_and_exit_probe.json').read_text(encoding='utf-8'));assert failure['continuous_research_seconds']+probe['research_wall_seconds']+280<300
    save('prior_failure_and_bounded_retry.json',dict(first_failure=failure,identity_probe=probe,prior_research_seconds=failure['continuous_research_seconds']+probe['research_wall_seconds'],new_independent_retry_cap_seconds=280,total_unit_cap_seconds=300,fix='Actual Windows GetUserNameW account plus hostname; exactOSaccount verified,lowercaseenvironment string rejected; original pin/host/account unchanged.'))
    v2=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v2/launch_state.json');exits=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v2/independent_stopped_identities.json');spent=failure['continuous_research_seconds']+probe['research_wall_seconds']+v2['continuous_research_seconds']+exits['research_wall_seconds'];assert spent+260<300
    save('stdlib_read_fix_and_full_unit_budget.json',dict(prior_research_seconds=spent,new_independent_retry_cap_seconds=260,total_unit_cap_seconds=300,prior_v2=bind(R/'logs/c010_recording_memory_increment_CPU_20261109_v2/remote_STOP.json'),identified_exits=exits,fix='Read-only fixed Python base-prefix Lib/DLLs code extensions only;model/data/write restrictions unchanged.'))
    v3=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v3/launch_state.json');exit3=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v3/independent_stopped_identities.json');full_spent=spent+v3['continuous_research_seconds']+exit3['research_wall_seconds'];assert full_spent+240<300
    save('known_platform_guard_reuse_and_full_budget.json',dict(prior_research_seconds=full_spent,new_independent_retry_cap_seconds=240,total_unit_cap_seconds=300,guard_source=bind(R/'assets/development_sampling_platform_shell_probe_guard_v1.py'),fix='Unchanged passed shell-probe fallback preserving original native Windows version fallback;no subprocess permission added.',v3_STOP=bind(R/'logs/c010_recording_memory_increment_CPU_20261109_v3/remote_STOP.json')))
    v4=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v4/launch_state.json');assert v4['continuous_research_seconds'] is None and full_spent+220<300
    save('missing_helper_delivery_fix.json',dict(v4_pre_research_STOP=v4,missing='assets/development_sampling_platform_shell_probe_guard_v1.py',fix='Deliver unchanged declared helper only if absent;existing bytes must match exactSHA,never overwrite.',prior_research_seconds=full_spent,new_independent_retry_cap_seconds=220,total_unit_cap_seconds=300))
    v5=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v5/launch_state.json');exit5=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v5/independent_stopped_identities_and_stdlib_zip.json');assert exit5['stdlib_zip']['exists'] is False;complete_spent=full_spent+v5['continuous_research_seconds']+exit5['research_wall_seconds'];assert complete_spent+200<300
    save('normal_absent_stdlib_zip_fix_and_full_unit_budget.json',dict(prior_research_seconds=complete_spent,new_independent_retry_cap_seconds=200,total_unit_cap_seconds=300,v5STOP=bind(R/'logs/c010_recording_memory_increment_CPU_20261109_v5/remote_STOP.json'),exit5=exit5,fix='Allow normal lookup of exactly missing python39.zip;existing file remains denied,no contents authorized.'))
    controls=dict(status='COMPLETE_AFFECTED_SOURCE_CONTROLS',python_AST_compile=entries,PS_parse_native_exit=parsed.returncode,
        frozen_48_clips_384_anchors=True,fit256_test128=True,whole_key_clip_holdout=True,
        kernel_basis256_targets1920_lambda01=True,heldout_targets_not_in_fit_dataflow=True,
        no_source_model_training_imports=True,restricted_numpy_pickle_reader=True,
        required_runtime_controls=['768 speaker/index/shape and384 exact overlap witnesses','384 future-motion poisoning input checks','Fit-only standardization/target centering','3 symmetric unitdiagonal kernels and independent linear residuals','3fits complete before heldout scoring','Continuous300s with240/30s independent watchdogs','Read-only source/input before-after byte proof and identified exit'],
        numerical_fixture_or_data_run_locally=False,preparation_source_seconds=time.monotonic()-t)
    save('affected_source_controls.json',controls)
    save('start_AUTHORIZED.json',dict(status='AUTHORIZED_ONCE_NEW_BOUNDED_PREDICTOR_DIAGNOSTIC',standing_autonomy_authorized=True,
        plan_sha256=bind(P/'plan.json')['sha256'],fresh_research_seconds=200,fresh_preparation_transfer_seconds=300,
        old_unused_budget_reused=False,neural_training_authorized=False,selected_data_diagnostic_only=True,
        no_user_start_continue_required=True))
    (P/'C010_CURRENT.before.md').write_bytes(before)
    marker=('**当前后续状态：** READY_ONCE_COMPLETE_RECORDING_MEMORY_PREDICTOR_EXECUTION_INDEPENDENT_RETRY200S. '
        'Read records/2026-11-09-c010-recording-memory-increment-design-review.md and logs/c010_recording_memory_increment_CPU_20261109_v6/plan.json,start_AUTHORIZED.json,affected_source_controls.json. '
        'Complete worker/controller/observer implemented;new once200s continuous research grant plus300s separatepreparation,notoldbalance. '
        '48clips384anchors/256fit128test/3fixedkernelridge unchanged;0neuraltraining/model/gradient/physicalQ. '
        'RoleRSS4GiB/treeRSS8GiB distinct from original sharedSTORAGEfamily32GiB;outputpluspartial32MiB/single16MiB/input1GiB/diskfree16GiB preserved. '
        'Selectedcache identity uses frozenbuilder/log/index contract+speaker+exact14frameoverlap;not independent rawBVHreconstruction. '
        'Actual runtime/data/fit/exit controls pending;sourcecontrols not qualityevidence. '
        'Only next run tools/lan-training-setup/Run-Recording-Memory-Increment-v6.py ONCE autonomously;ifclaimed/running resumeonly,never rerunoldentries;actualSTOP kept. '
        'Finitepredictiveincrement only,notBayesCI/Markovorder/FMmaincause orrecipe;all original6REGRESSION_STOP17340costs30cores andIATfullnine755each andUNKNOWN preserved.')
    import re
    text,n=re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*',marker,before.decode('utf-8-sig'),flags=re.M);assert n==1
    after=text.replace('\r\n','\n').replace('\r','\n').replace('\n','\r\n').encode('utf-8')
    assert C.read_bytes()==before;C.write_bytes(after)
    save('preparation_final_state.json',dict(status='COMPLETE_EXECUTABLE_UNIT_READY_AUTHORIZED_ONCE',current_after=bind(C),grant=bind(P/'start_AUTHORIZED.json'),
        no_research_payload_or_fit_or_remote_yet=True,preparation_source_seconds=time.monotonic()-t))
    print(json.dumps(dict(status='READY_AUTHORIZED_ONCE',preparation_source_seconds=time.monotonic()-t,plan_sha256=bind(P/'plan.json')['sha256'])))

if __name__=='__main__':main()
