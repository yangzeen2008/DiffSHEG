"""Seal delivered scalar evidence and current decision; no remote/data/model execution."""
import hashlib,json,re
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'logs/c010_recording_memory_increment_CPU_20261109_v6'
C=R/'paper-workbench/C010_CURRENT.md';D=R/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v26.md'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(n,o):
    with (P/n).open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def main():
    before=C.read_bytes();expected=read(P/'preparation_final_state.json')['current_after']['sha256']
    assert hashlib.sha256(before).hexdigest()==expected and not (P/'final_state.json').exists()
    result=read(P/'result.json');state=read(P/'launch_state.json');proof=read(P/'continuous_deadline_and_final_proof.json')
    assert result['H_older_predictive_increment'] is False and state['status']=='COMPLETE_RECORDING_MEMORY_INCREMENT_READBACK'
    assert result['counts']['fits_completed']==3 and result['counts']['anchors']==384
    primary=result['primary_all4_test_keys'];assert len(primary)==4
    assert all(x['old_minus_duplicate']>0 and x['old_minus_noise']<0 for x in primary)
    assert proof['worker_native']['native_exit']==proof['observer_native']['native_exit']==0
    assert proof['research_seconds']<proof['limit_seconds']==200
    validation=read(P/'local_delivery_validation.json');assert all(not x['matching_identity_alive'] for x in validation['checks'])
    remote=proof['independent_proof'];assert remote['new_array_decodes']==0 and remote['total_worker_plus_observer_payload_bytes']==745448448
    manifest=read(P/'output_manifest.json')
    for b in manifest['files']:
        name=Path(b['path']).name
        q=P/'result.json' if name=='result.json' else P/'readback'/name
        if q.exists():assert bind(q)['sha256']==b['sha256'] and q.stat().st_size==b['bytes']
        else:assert name.endswith('.npz') and b in remote['outputs']
    prose='\n'.join(x for x in D.read_text('utf-8').splitlines() if not x.startswith('    '))
    for link in re.findall(r'\]\(([^)]+)\)',prose):
        if '://' not in link:assert (D.parent/link.split('#')[0]).resolve().exists(),link
    prior=read(P/'normal_absent_stdlib_zip_fix_and_full_unit_budget.json')['prior_research_seconds']
    total=prior+state['continuous_research_seconds'];assert total+1<300
    history=[]
    for v in range(1,7):
        root=R/f'logs/c010_recording_memory_increment_CPU_20261109_v{v}'
        st=read(root/'launch_state.json')
        row=dict(version=v,controller_state=bind(root/'launch_state.json'),claim=bind(root/'launch_claim.json'),
                 research_seconds=st.get('continuous_research_seconds'),actual_fits_certified=st['actual_fits_certified'])
        for name in ('worker.native.json','worker.stderr.txt','remote_STOP.json','STOP.json','independent_stopped_identities.json','independent_stopped_identities_and_stdlib_zip.json','host_environment_direct_cause_and_exit_probe.json'):
            if (root/name).exists():row[name]=bind(root/name)
        history.append(row)
    save('closed_unit_cost_and_failure_ledger.json',dict(status='CLOSED_SAME_PREDICTOR_UNIT_NO_REMAINING_GRANT',
        fresh_original_unit_cap_seconds=300,prior_research_seconds=prior,successful_continuous_research_seconds=state['continuous_research_seconds'],
        actual_research_seconds_sum=total,conservative_research_seconds_plus1=total+1,
        preparation_transfer_accounted_separately=True,source_authoring_not_numerical_research=True,
        original_v1_role_identity_and_actual_fit_certification_remain_null=True,history=history,
        no_old3hour_balance_reused=True,unused_not_new_budget=True))
    save('next_post_memory_causal_hypothesis_selection.json',dict(
        status='READY_ONE_POST_MEMORY_CAUSAL_HYPOTHESIS_SELECTION_NO_NEW_BUDGET',
        task='Integrate the actual old-vs-duplicate-vs-noise negative control result into existing causal evidence;at most3 non-equivalent mechanism candidates,then select ONE genuinely discriminating work unit.',
        requirements=['For each candidate cite direct completed observations,competing explanation,falsifier and minimal new information.','Use existing direct summaries/scalars;read referenced source only as needed.','No old output replay,proxy retuning,window/mask/long-state/teacher/solver/default reopening without new direct counterevidence.','If no discriminating design exists,record the missing observation and release condition;choose valuable independent primary evidence rather than preparation milestones.'],
        closed_current_route='Do not tune/repeat kernel,lambda,bandwidth,sample,seed,features or make a deployment interface.',
        allowed_new_arrays_models_fits_physical_Q_remote_budget=0))
    with (P/'C010_CURRENT.before_final.md').open('xb') as f:f.write(before)
    marker=('**当前后续状态：** COMPLETE_RECORDING_MEMORY_PREDICTOR_NEGATIVE_CONTROL_RESULT_NO_QUALIFIED_CORRECTION. '
        'Read records/2026-11-09-c010-results-discussion-draft-v26.md and logs/c010_recording_memory_increment_CPU_20261109_v6/final_state.json,result.json,closed_unit_cost_and_failure_ledger.json,next_post_memory_causal_hypothesis_selection.json. '
        'H_older_predictive_increment=false:all4testkeys oldhistoryworse than duplicatedrecent(+.0049895163,+.0104657898,+.0081899781,+.0051866894),better than noise;single-noisecontrol not enough. '
        '48clips384anchors/256fit128test/3actual statisticalfits,768LMDBrecords384Hubertarrays,384exactoverlaps andpoisonchecks;all9216group/221184channel rows and3remote fullerrorarrays preserved. '
        'Finite forecastonly,notBayesCI/Markovorder/FMmaincause/quality;cacheidentity limited tofrozenbuilder-log-index+speaker+overlap,notrawBVHreconstruction. '
        'Successv6 native0 worker8.234s/controlcontinuous13.829s<200 including independentbyteobserver+identifiedexits;selectedpayload745448448bytes two passes,0observerdecodes. '
        'Wholeunitresearchsum29.502999999989697s/plus1guard30.502999999989697<originalnew300s;closed,unusednotgrant,preparationseparate. '
        'TreeRSS764084224bytes/sharedSTORAGEfamily22733971142bytes/CPU2/CUDAuninitialized/output32MiBsingle16MiB allbounded. '
        'All sixcontrollerattempts andfourearlyworkerfailures preserved;v4pretransfernoactor;originalv1roleidentity/fitcertificationnull not repaired;v2/v3/v5 fit0 native,onlyv6fit3. '
        'All current worker/launcher/supervisor/observer/controller identities verifiedexited;noactivejob. ALL Run/prepare/probe/data/fits consumed,doNOTpoll/restart/rerun. '
        'Only next ONE_POST_MEMORY_CAUSAL_HYPOTHESIS_SELECTION:existing direct summaries andnewcontrol result,atmost3nonclosed mechanism candidates withfalsifier/competingcause/minimalnewinfo,select1discriminatingunit;no newbudget orproxy/prepchain. '
        'Currentpredictorrouteclosed,no kernel/lambda/seed/sample/feature tuning,longwindow/mask/longstate ordeployment. '
        'Originalall6REGRESSION_STOP17340costs30cores/H_P_DEFICIT_ONLYfalse/fullnineIAT755each unchanged. '
        'NaturalnessNOT_MEASURED/coordinationNOT_ESTABLISHED/originalneuralRNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiBlimits/oldcontinuous180sNOT_CERTIFIED preserved. '
        'Maincause andqualifiedjointrecipe unresolved;STOP/claims/rawfiles/SHA kept,no default/Git/other-serveractions.')
    text,n=re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*',marker,before.decode('utf-8-sig'),flags=re.M);assert n==1
    old='[结果与讨论v25](records/2026-11-09-c010-results-discussion-draft-v25.md)为当前整合稿；'
    new='[结果与讨论v26](records/2026-11-09-c010-results-discussion-draft-v26.md)为当前整合稿；[v25](records/2026-11-09-c010-results-discussion-draft-v25.md)保留；'
    assert text.count(old)==1;text=text.replace(old,new)
    text=text.replace('为当前设计回执，尚未发行执行预算；','为已消费的历史设计回执；')
    after=text.replace('\r\n','\n').replace('\r','\n').replace('\n','\r\n').encode('utf-8')
    assert C.read_bytes()==before;C.write_bytes(after);assert C.read_bytes()==after
    guard=read(P/'readback/platform_probe_guard_receipt.json')
    save('final_state.json',dict(status='COMPLETE_FINITE_RECORDING_MEMORY_NEGATIVE_CONTROL_RESULT',
        H_older_predictive_increment=False,primary=primary,actual_counts=result['counts'],neural_calls_gradients_optimizer_updates_physical_Q=0,
        interpretation='Old beats noise but loses duplicate atall4keys;no memory-necessity or motion-quality claim.',
        costs=bind(P/'closed_unit_cost_and_failure_ledger.json'),runtime_proof=bind(P/'continuous_deadline_and_final_proof.json'),local_exits_and_delivery=bind(P/'local_delivery_validation.json'),
        source_identity_scope=result['source_identity_scope'],platform_function_restore=guard['restoration_complete'],platform_full_state_restored=guard['platform_module_full_state_restored'],
        original_quality_and_UNKNOWNs_preserved=True,all_entries_consumed_no_active_run=True,
        current_before=dict(bytes=len(before),sha256=expected),current_backup=bind(P/'C010_CURRENT.before_final.md'),current_after=bind(C),
        report=bind(D),next=bind(P/'next_post_memory_causal_hypothesis_selection.json'),retained_remote_error_arrays=[b for b in manifest['files'] if b['path'].endswith('.npz')]))
    save('final_delivery_manifest.json',dict(files=[bind(q) for q in sorted(P.rglob('*')) if q.is_file()]+[bind(C),bind(D),bind(Path(__file__))],remote_error_arrays_verified_by=bind(P/'continuous_deadline_and_final_proof.json')))
    for b in read(P/'final_delivery_manifest.json')['files']:assert bind(Path(b['path']))==b
    print(json.dumps(dict(status='COMPLETE_NEGATIVE_CONTROL_RESULT_HANDOFF',H=False,actual_fits=3,research_total_plus_guard=total+1,current_sha256=bind(C)['sha256'])))

if __name__=='__main__':main()
