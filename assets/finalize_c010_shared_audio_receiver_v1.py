"""One completed-run delivery; only current JSON/source/Markdown and scalar files."""
import hashlib
import json
from pathlib import Path
import re
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1'
REPORT=ROOT/'paper-workbench/records/2026-11-09-c010-shared-audio-receiver-full-panel-result.md'
DISCUSSION=ROOT/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v17.md'

def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,value):
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
def binding(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    start=time.monotonic();assert not (P/'final_state.json').exists(),'Completed delivery is once only'
    state=read(P/'launch_state.json');owner=read(P/'remote_owner_result.json');neural=read(P/'evidence/neural_completion.json')
    proof=read(P/'independent_current_exit_proof.json');native=read(P/'native_exit.json');plan=read(P/'plan.json')
    science=read(P/'analysis/scientific_summary.json');archive=read(P/'analysis/archive_result.json');plot=read(P/'analysis/plot_receipt.json')
    assert state['status']=='COMPLETE_SHARED_AUDIO_RECEIVER_FULL_PANEL_READBACK' and native['native_exit']==0 and owner['error'] is None
    assert owner['identity']==native['role_identity'] and owner['identity']==dict(pid=266448,create_time=1794165814.6030433)
    assert state['nonce']==plan['nonce']=='8804dbfa14c797afba061a2ffe2c133cc1481a89a1d3cced'
    assert len(owner['role_exits'])==22 and all(x['native_exit']==0 and x['natural_exit'] for x in owner['role_exits'])
    assert sum(x['kind']=='metric' for x in owner['role_exits'])==20
    assert all(not x['matching_identity_alive'] for x in proof['research_rows']+proof['probe_and_launcher_rows'])
    assert proof['local_controller']['matching_identity_alive'] is False and len(proof['research_rows'])==67
    assert neural['native_root_module_hooks']==dict(E=19000,A=2000)
    assert set(neural['native_nested_module_hooks'])=={'encoder_aud','encoder_exp','encoder_ges'}
    assert all(x==neural['native_root_module_hooks'] for x in neural['native_nested_module_hooks'].values())
    assert neural['counts']==dict(new_generation_root_calls=21000,new_risk_root_calls=0,VJP=0,updates=0)
    assert owner['authorized_optimizer_constructions']==neural['checkpoint_writes']==0
    assert neural['RNG_restored'] is True and neural['flags_restored'] is True
    assert all(x['before']==x['after'] for x in neural['model_states'])
    assert neural['CUDA_allocated_after_cleanup']==neural['CUDA_reserved_after_cleanup']==33554432 and not neural['scope_allocator_zero_certified']
    assert read(P/'evidence/final_SHA.json')['endpoints']==list(plan['endpoints'].values())
    for relative,sha in plan['source_bindings'].items():assert binding(ROOT/relative)['sha256']==sha,relative
    generation=read(P/'evidence/generation_complete.json');metrics=read(P/'evidence/metric_only_result.json')
    assert len(generation['receipts'])==len(metrics['cases'])==40 and generation['label_payload_reads']==0
    assert generation['model_calls']==generation['generation_model_calls']==21000 and generation['training_model_calls']==0
    assert sum(x.get('carried_current_task',False) for x in generation['receipts'])==20
    assert all(x['frames']==60 and x['label_payload_reads']==0 for x in generation['receipts'])
    controls=[read(x) for x in (P/'evidence/front_controls').glob('*.json')]
    prefixes=[x for x in controls if 'trace_numeric_bytes' in x];full=[x for x in controls if 'byte_equal' in x]
    assert len(prefixes)==len(full)==10
    for c in prefixes:
        assert c['trace_numeric_bytes']==5579808 and set(c['recipient_stage_witnesses'])=={'EE','AA','AE','EA'}
        assert all(len(x)==100 for x in c['recipient_stage_witnesses'].values())
        assert set(c['original_first30'])=={'EE','AA'}
        assert set(c['cut_hashes'])=={'EE','AA','AE','EA'}
    assert all(x['byte_equal'] is True and x['frames']==60 and len(set(x['E_hashes'].values()))==1 for x in full)
    assert archive['rows']==17340 and archive['core_checks']==30 and archive['canonical_cost_lists_verified']==12
    assert science['H_private_sign'] is True and science['matching_sign_sources']==5 and science['all_six_regression_stop']
    next_action=dict(kind='ONE_COMPLETE_CURRENT_SIGNED_AMPLITUDE_SUPPORT_IDENTIFIABILITY_AND_DESIGN_REVIEW',
        question='Do current new D10/D01 amplitude errors indicate over- or under-amplitude, and on which original temporal support?',
        first='Check whether existing current original metric fields already contain prediction and GT amplitudes; do not repeat an available measurement',
        if_missing='Accept or reject one complete remote-only model-free physical readback design on all40 current captures, both arms, six blocks and full60, reproducing original absolute-error and SO3 support identity',
        new_execution_budget_issued=False,new_model_or_training_queue=False,old_unused_budget_is_grant=False,
        forbidden=['automatic_layer_BN_scan','gain_projection_std2_recipe','old_run_reentry','new_seed_or_training','sealed_output_reads'])
    save(P/'next_signed_amplitude_support_review.json',next_action)
    components=dict(owner=owner['elapsed_seconds'],post_exit_readback=state['post_exit_readback_seconds'],
        independent_exit_observation=proof['observed_wall_seconds'],independent_exit_rounding_reserve=1.0,
        completed_JSON_archive=archive['coordinate_archive_wall_seconds'],completed_scalar_plot=plot['wall_seconds'],
        conservative_local_review_and_final_delivery_reserve=30.0)
    total=sum(components.values())
    final_phase=owner['final_audit_seconds']+sum(v for k,v in components.items() if k!='owner')
    assert total<2700 and final_phase<120
    ledger=dict(status='CLOSED_FRESH_SHARED_AUDIO_RECEIVER_UNIT_UNUSED_NOT_NEW_GRANT',original_total_cap=2700,
        components_seconds=components,conservative_cumulative_research_seconds=total,unused_seconds_not_new_grant=2700-total,
        neural_role_1040_375_seconds_already_in_owner=True,final_phase_cap=120,conservative_final_phase_seconds=final_phase,
        preparation_transfer_seconds_separately_measured=state['preparation_transfer_seconds'],preparation_cap=180,
        preparation_measurement_is_not_all_engineering_time=True,old_budget_reused=False,raw_float_values_preserved=True,
        local_delivery_reserve_covers_post_exit_scalar_reviews_metadata_reads_archive_overhead_finalization_and_validation=True)
    save(P/'final_budget_ledger.json',ledger)
    final=dict(status='COMPLETE_SHARED_AUDIO_RECEIVER_FULL_PANEL_FINITE_SIGNATURE_SUPPORTED_NO_RECIPE',
        session=82401,controller=state['controller'],owner=owner['identity'],neural_worker=owner['role_exits'][0]['terminal']['identity'],
        native_launch_exit=0,scientific_summary=science,new_root_calls=21000,native_endpoint_calls=neural['native_root_module_hooks'],
        nested_calls_included_not_added=neural['native_nested_module_hooks'],new_predictions=20,carried_current_predictions=20,
        new_physical_metric_producers=20,carried_metrics=20,new_comparisons=5,carried_comparisons=1,
        full_costs=17340,full_core_checks=30,new_risk=0,VJP=0,optimizer_constructions=0,updates=0,checkpoint_writes=0,
        prefix_controls=10,full60_E_identity_controls=10,actual_trace_numeric_bytes_per_case=5579808,
        original_two_diagonal_cut_SHA_and_first30_verified=True,uncommitted_historical4_frames_directly_read=False,
        all40_barrier_before_GT=True,generation_label_reads=0,scoring_GT_legal_after_barrier=True,
        current_final_RNG_restored=True,current_final_flags_restored=True,current_model_parameter_buffer_digest_unchanged=True,
        CUDA_allocated_after_cleanup=33554432,CUDA_reserved_after_cleanup=33554432,scope_allocator_zero_certified=False,
        full_runtime_admission='NOT_CERTIFIED_32MiB_SCOPE_LIMIT',historical_unknowns_raw_null_and_STOP='PRESERVED',
        naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',independent_population_confirmation='NOT_ESTABLISHED',
        unique_original_FM_main_cause_identified=False,default_promotion=False,automatic_training_extension=False,
        source_binding_count=len(plan['source_bindings']),current_JSON_SHA_files=proof['files_verified'],current_JSON_SHA_bytes=proof['raw_bytes_verified'],
        research_identities_independently_exited=67,roles_native0_naturally_exited=22,CPU_roles_native0_naturally_exited=21,
        checkpoint_final_full_SHA_witness=owner['immutable_final_SHA'],independent_probe_checkpoint_bytes_reread=0,
        budget=ledger,next=next_action)
    save(P/'final_state.json',final)
    current=ROOT/'paper-workbench/C010_CURRENT.md';old=current.read_bytes();old_sha=hashlib.sha256(old).hexdigest();text=old.decode('utf-8')
    backup=ROOT/'paper-workbench/C010_CURRENT_BEFORE_SHARED_AUDIO_RECEIVER_FINAL_20261109.md'
    with backup.open('xb') as f:f.write(old)
    lead='[\u5171\u4eab\u97f3\u9891\xd7G\u63a5\u6536\u5206\u652f\u5b8c\u6574\u7ed3\u679c\uff1a\u6765\u6e90\u7b7e\u540d\u83b7\u652f\u6301\uff0c\u516d\u7ec4\u8d28\u91cf\u4ecd\u56de\u5f52](records/2026-11-09-c010-shared-audio-receiver-full-panel-result.md) 2026-11-09\u3002\u4f1a\u8bdd82401\u539f\u751f\u9000\u51fa0\uff0c\u6240\u6709\u5f53\u524d\u8eab\u4efd\u5df2\u72ec\u7acb\u6838\u5bf9\u9000\u51fa\uff0c\u4e0d\u80fd\u518d\u8f6e\u8be2/\u8fd0\u884c\u4efb\u4f55\u672c\u6b21\u6216\u65e7\u5165\u53e3\u3002**H_private_sign=true\uff0c\u6765\u6e90\u5747\u503c(+,+,+,+,\u2212)\u4fdd\u7559\uff1b\u516d\u7ec4REGRESSION_STOP\uff0c\u9000\u5316902/624/1087/686/923/891\uff08\u54042890\uff09\u3002** \u56fa\u5b9ah_R\u4e0em_R\u540e\u5019\u9009\u63a5\u6536\u5206\u652f\u4ecd\u4fdd\u7559\u6709\u9650\u7b7e\u540d\uff0c\u4f4600000/03000/04000\u4e24seed\u5f02\u53f7\uff0c\u4e0d\u80fd\u6269\u5927\u6210\u9010seed\u6216\u72ec\u7acb\u786e\u8ba4\u3002\u5171\u4eab\u524d\u7aef\u4f5c\u7528\u4f9d\u8d56\u53d7\u4f53\uff0c\u4e0d\u80fd\u5b9a\u8d23\u7eafG/BN\u6216\u539fFM\u552f\u4e00\u4e3b\u56e0\u3002\u5b9e\u9645\u65b021000\u6839R19000/A2000\uff0c\u5185\u90e8aud/exp/ges\u5404\u81ea\u540c\u8ba1\u6570\u3001\u5305\u542b\u4e0d\u76f8\u52a0\uff1b20\u65b0+20\u643a\u5165\u5b8c\u6574\u9884\u6d4b/\u6307\u6807\uff0c40\u5305\u540eGT\u300120\u7269\u7406producer\u548c\u4e94\u65b0\u4e00\u643a\u5165\u5b8c\u6574\u6bd4\u8f8317340\u6210\u672c/30\u6838\u5fc3\uff0c\u5168\u90e8\u6536\u76ca\u9000\u5316\u5f52\u6863\u300210\u524d\u7f00+10\u516860E\u63a7\u5236\u901a\u8fc7\u3001trace5579808\u5b57\u8282\uff0c95\u5206\u7247/12\u5217\u8868canonical\u4e00\u81f4\u300222\u89d2\u8272\u81ea\u7136\u9000\u51fa0\uff0c67\u7814\u7a76\u8eab\u4efd\u53calauncher/controller/probe\u9000\u51fa\u3001274JSON SHA\u4e00\u81f4\uff0c\u4e24\u6587\u4ef6\u672b\u5c3e\u5168SHA\u53ca\u6a21\u578b\u6458\u8981\u4e00\u81f4\uff1b\u5f53\u524dRNG/flags\u6062\u590dtrue\uff0c\u4f46allocated/reserved32MiB\uff0c\u5b8c\u6574runtime NOT_CERTIFIED\uff0c\u5386\u53f2UNKNOWN/raw null/STOP\u4e0d\u56de\u586b\u3002\u65b0\u98ce\u9669/VJP/\u4f18\u5316\u5668/\u66f4\u65b0/checkpoint0\u3002\u7814\u7a76\u4fdd\u5b88\u7d2f\u8ba1'+repr(total)+'\u79d2/2700\uff0c\u672a\u7528'+repr(2700-total)+'\u79d2\u4e0d\u662f\u65b0\u9884\u7b97\uff1b\u51c6\u5907\u4f20\u8f93\u539ffloat\u53e6\u8ba1\u3002\u81ea\u7136\u5ea6NOT_MEASURED\u3001\u534f\u8c03NOT_ESTABLISHED\uff0c\u672a\u5f97\u5230\u5408\u683c\u4fee\u6cd5\u3002 [\u8ba8\u8bbav17](records/2026-11-09-c010-results-discussion-draft-v17.md)\u5df2\u6574\u5408\u3002\u552f\u4e00\u4e0b\u4e00\u6b65\u4e00\u6b21\u5b8c\u6574\u7684\u5f53\u524d\u56db\u89d2\u6709\u7b26\u53f7\u5e45\u5ea6/\u65f6\u95f4\u652f\u6301\u53ef\u8bc6\u522b\u6027\u548c\u8bbe\u8ba1\u5ba1\u67e5\uff1a\u5148\u67e5\u5df2\u6709\u5f53\u524d\u539f\u5e45\u5ea6\u5b57\u6bb5\uff0c\u82e5\u7f3a\u5931\u518d\u63a5\u53d7/\u62d2\u7edd\u5408\u6cd5\u5f53\u524d40\u6355\u83b7\u53cc\u81c2\u4e03\u652f\u6301\u7684\u65e0\u6a21\u578b\u7269\u7406\u8bfb\u56de\u8bbe\u8ba1\uff0c\u5fc5\u987b\u590d\u73b0\u539f\u7edd\u5bf9\u8bef\u5dee\uff1b\u4e0d\u53cd\u63a8\u8fc7\u5e45/\u6b20\u5e45\u3001\u4e0d\u7ee7\u7eed\u9010\u5c42\u62c6\u5206/\u589e\u76ca/\u6295\u5f71\u6216\u8bad\u7ec3\uff0c\u4e0d\u4f7f\u7528\u65e7\u4f59\u989d\u3002\u672c\u6b21\u672a\u53d1\u65b0\u9884\u7b97\u3002\u673a\u5668\u89c1[final_state.json](../logs/c010_shared_audio_receiver_CPU_20261109_v1/final_state.json)\u3002'
    newline='\r\n' if b'\r\n' in old else '\n'
    needle='## \u5f53\u524d\u7ed3\u8bba'+newline+newline;assert text.count(needle)==1
    text=text.replace(needle,needle+lead+newline+newline,1)
    marker='**\u5f53\u524d\u540e\u7eed\u72b6\u6001\uff1a** COMPLETE_SHARED_AUDIO_RECEIVER_FINITE_SIGNATURE_NO_QUALIFIED_RECIPE. Read records/2026-11-09-c010-shared-audio-receiver-full-panel-result.md, records/2026-11-09-c010-results-discussion-draft-v17.md and logs/c010_shared_audio_receiver_CPU_20261109_v1/final_state.json. Session82401/controller42024/owner266448 and every matching current identity exited; never poll or run any consumed Run/prepare/verify/observer/consumer/model/metric/suite/smoke entry. H_private_sign=true at fixed source means (+,+,+,+,-), not all seeds; all6 quality REGRESSION_STOP,902/624/1087/686/923/891 regressions.21000 actual new roots R19000/A2000 with aud/exp/ges same embedded counts;20new+20carry full40,20newmetrics,5new+1carry comparison17340costs30cores,all gains/regressions preserved. Actual RNG/flags restored but allocated/reserved32MiB and full runtime NOT_CERTIFIED; no historical repair.67 research identities plus launcher/controller/probe exited,274 current JSON SHA and95shards12lists verified, two full endpoint SHA witnesses; no checkpoint reread by probe. Newrisk/VJP/optimizer/update/checkpoint0. Sole next ONE_COMPLETE_CURRENT_SIGNED_AMPLITUDE_SUPPORT_IDENTIFIABILITY_AND_DESIGN_REVIEW: first check existing current raw physical amplitude fields; if absent accept/reject one remote-only no-model all40/both-arms/seven-support physical readback design reproducing old absolute errors, full provenance/cost/time/resource/STOP/exit. No new budget or run issued, old unused not grant, no automatic component split/gain/projection/training. Unique original FM cause unresolved, naturalness/coordination/population confirmation unknown; all old STOP/claim/source/raw null/UNKNOWN preserved.'
    text,count=re.subn('^\\*\\*\u5f53\u524d\u540e\u7eed\u72b6\u6001\uff1a\\*\\*[^\\r\\n]*',marker,text,flags=re.M);assert count==1
    old_current='[\u7ed3\u679c\u4e0e\u8ba8\u8bbav15](records/2026-11-09-c010-results-discussion-draft-v15.md)\u4e3a\u5f53\u524d\u72ec\u7acb\u6574\u5408\u7a3f\uff1b'
    if old_current in text:
        text=text.replace(old_current,'[\u7ed3\u679c\u4e0e\u8ba8\u8bbav17](records/2026-11-09-c010-results-discussion-draft-v17.md)\u4e3a\u5f53\u524d\u72ec\u7acb\u6574\u5408\u7a3f\uff1b[v16](records/2026-11-09-c010-results-discussion-draft-v16.md)\u4e0e[v15](records/2026-11-09-c010-results-discussion-draft-v15.md)\u4fdd\u7559\uff1b',1)
    assert hashlib.sha256(current.read_bytes()).hexdigest()==old_sha,'Concurrent user edit; preserve current'
    current.write_bytes(text.encode('utf-8'))
    targets=[]
    for doc in (REPORT,DISCUSSION):
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf-8')):
            if not link.startswith(('https://','http://')):
                target=(doc.parent/link).resolve();assert target.exists(),str(target);targets.append(str(target))
    assert time.monotonic()-start<30,'Conservative local finalization reserve exceeded'
    sources=[ROOT/name for name in ['tools/lan-training-setup/Observe-Shared-Audio-Receiver-Final-v1.py','assets/archive_c010_shared_audio_receiver_v1.py','assets/plot_c010_shared_audio_receiver_completed_json_v1.py','assets/finalize_c010_shared_audio_receiver_v1.py']]
    delivered=[REPORT,DISCUSSION,current,backup]+sources+[x for x in P.iterdir() if x.is_file()]+[x for x in (P/'analysis').iterdir() if x.is_file()]
    save(P/'final_delivery_manifest.json',dict(status='CURRENT_COMPLETE_FULL_SCIENTIFIC_DELIVERY',files=[binding(x) for x in delivered],
        report_links_verified=len(targets),C010_original_SHA=old_sha,C010_current_SHA=binding(current)['sha256'],
        new_model_or_motion_array_GT_metric_Q_calls=0,finalizer_elapsed_seconds=time.monotonic()-start))
    print(json.dumps(dict(status=final['status'],H_private_sign=True,all_six_regression_stop=True,
        cumulative_seconds=total,unused_not_grant=2700-total,delivered_files=len(delivered),current_marker=marker.split('. Read')[0])))

if __name__=='__main__':main()
