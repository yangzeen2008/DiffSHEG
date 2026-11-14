"""Freeze a metadata-only design; no training cache value or numerical feature reads."""
import csv
import hashlib
import json
import re
from pathlib import Path

R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_recording_memory_increment_design_JSON_20261109_v1'
PREV=R/'logs/c010_short_window_joint_law_JSON_20261109_v1'
C=R/'paper-workbench/C010_CURRENT.md'
D=R/'paper-workbench/records/2026-11-09-c010-recording-memory-increment-design-review.md'
BASE=R/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'

def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(p):return json.loads(p.read_text('utf-8'))
def save(n,o):
    with (P/n).open('x',encoding='utf-8',newline='\n') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def main():
    before=C.read_bytes();expected=read(PREV/'final_state.json')['current_after']['sha256']
    assert hashlib.sha256(before).hexdigest()==expected and not P.exists()
    prose='\n'.join(x for x in D.read_text('utf-8').splitlines() if not x.startswith('    '))
    for link in re.findall(r'\]\(([^)]+)\)',prose):
        if '://' not in link:assert (D.parent/link.split('#')[0]).resolve().exists(),link
    metapaths=[BASE/'temporal_alignment_manifest.json',BASE/'bvh_rot_cache_len34_stride10/motion_manifest.json',BASE/'aud_feat_cache/hubert_large_ls960_ft/manifest.json']
    old=read(R/'logs/c010_window_selection_provenance_JSON_20261109_v1/source_and_metadata_bindings.json')
    expected_bind={x['path']:x for x in old['inputs']}
    for p in metapaths:assert bind(p)==expected_bind[str(p)]
    alignment,motion,audio=[read(p) for p in metapaths]
    assert alignment['clip_count']==len(alignment['clips'])==416
    assert motion['sample_count']==audio['sample_count']==38468
    assert audio['source_motion_cache_id']==motion['cache_id']
    assert motion['temporal_manifest_id']==alignment['manifest_id']
    gridpath=R/'logs/c010_window_selection_provenance_JSON_20261109_v1/all_468_clip_grid_counts.csv'
    with gridpath.open(encoding='utf-8-sig',newline='') as f:grid={x['clip']:x for x in csv.DictReader(f) if x['split']=='train'}
    assert len(grid)==416
    groups={}
    for clip in alignment['clips']:
        parts=clip['clip'].split('_');groups.setdefault('_'.join(parts[2:]),{})[parts[0]]=clip
    eligible={k:v for k,v in groups.items() if set(v)=={'1','2','3','4'} and all(x['target_frames']>=474 for x in v.values())}
    keys=sorted(eligible,key=lambda k:hashlib.sha256(('c010-memory-v1:'+k).encode()).hexdigest())[:12]
    assert len(groups)==104 and len(eligible)==99 and len(keys)==12
    selected=[];anchors=[]
    for ki,key in enumerate(keys):
        split='fit' if ki<8 else 'test'
        for speaker,clip in sorted(eligible[key].items()):
            row=grid[clip['clip']];n=clip['target_frames'];M=1+(n-54)//60
            starts=[60*(k*(M-1)//7) for k in range(8)]
            assert len(set(starts))==8 and all(b-a>=60 for a,b in zip(starts,starts[1:]))
            selected.append(dict(split=split,key=key,speaker=speaker,metadata=clip,grid=row))
            for ai,s in enumerate(starts):
                first=int(row['first_cache_index']);oldidx=first+s//10;queryidx=first+(s+20)//10
                assert queryidx<int(row['last_cache_index_exclusive']) and s+54<=n
                anchors.append(dict(clip=clip['clip'],key=key,split=split,speaker=speaker,anchor=ai,start=s,
                    old_record_index=oldidx,current_record_index=queryidx,
                    old_history=[s,s+20],recent_history=[s+20,s+40],target=[s+40,s+50],condition_window=[s+20,s+54],
                    index_mapping_status='Frozen builder/log metadata derivation; selected payload identity/overlap still requires verification.'))
    assert len(selected)==48 and len(anchors)==384 and sum(x['split']=='fit' for x in anchors)==256
    P.mkdir()
    save('selected_48_clips_and_384_anchors.json',dict(fit_keys=keys[:8],test_keys=keys[8:],clips=selected,anchors=anchors,
        grouping_scope='Conservative filename-suffix grouping; not all script/session independence certified.'))
    save('protocol.json',dict(status='CONDITIONAL_FINITE_PREDICTOR_DESIGN_ACCEPTED_EXECUTION_UNISSUED',
        design_report=bind(D),input_metadata=[bind(p) for p in metapaths]+[bind(gridpath)],
        sample_counts=dict(clips=48,anchors=384,fit_anchors=256,test_anchors=128,fit_keys=8,test_keys=4),
        input_blocks=dict(C='Complete original current-window Mel plus original interpolated HuBERT; id separate',H='20x192 recent normalized motion',O='20x192 older normalized motion',N='Independent same-shape Gaussian block; seed1234 with clip/anchor-derived RNG'),
        preprocessing='Fit-side only coordinate means/std, floor1e-6, per-block mean squared distances; target centered on fit-side mean only.',
        kernels=dict(old='exp(-dC-dH-dO-id_mismatch)',duplicate='exp(-dC-2*dH-id_mismatch)',noise='exp(-dC-dH-dN-id_mismatch)'),
        ridge=dict(kernel_basis=256,target_coordinates=1920,lambda_value=0.01,formula='A=solve(K+256*lambda*I,Y_centered)',fits=3,hyperparameter_search=False,neural_optimizer_updates=0),
        primary='For every one of4 held-out suffix keys, equal-anchor/clip/speaker mean left-arm normalized-coordinate forecast MSE must be lower for old than BOTH duplicate and noise; zero defines direction only, no p-value/quality score.',
        required_results='All384 cases x3 kernels x8 canonical groups,all192channels and10targetframes; full16 testclips/4keys/4speakers,fit/test separate;3 remote float64 signed-error arrays ofshape384x10x192,each5898240numericalbytes.',
        costs=dict(proposed_research_seconds=300,proposed_preparation_transfer_seconds=300,cpu_threads=2,rss_bytes=4<<30,family_bytes=8<<30,cuda_initialized=False,
                   logical_payload_read_cap_bytes=1<<30,output_plus_partial_cap_bytes=32<<20,single_file_cap_bytes=16<<20,min_disk_free_bytes=16<<30),
        execution_grant_issued=False,old_budget_reused=False,
        remote=dict(host='192.168.50.158',name='WIN-V3J7UIJ7742',user='Administrator',host_fingerprint='SHA256:U3foVZA/I/RNhdkDI5Ki65naleftykBetPMzZb6YjgQ',connector='Original Run-Checkpoint-Half-Switch-v2.py connect; unchanged pin/key'),
        stop='Any identity/mapping/isolation/overlap/data/numerics/resource/deadline/exit failure; no sample substitution, tuning, cache rebuild or blind retry.',
        continuous_deadline='One shared continuous research deadline covers imports,affected numerical checks,reads,3fits,allerrors,SHAreadback,cleanup and observer; independent timeout termination,not stage-sum certification.',
        terminal_proof='nonce,PID+creation times,native exits,actual reads/fits,selected record and feature/target/prediction hashes before/after; unknown native/partial fit count stays null.',
        limitations=['Fixed prediction scheme only; different kernel effective capacities not certified equal.','Positive not Bayes CI/Markov order/FMcause; null not memory sufficiency.','Original FM may have seen these train clips; predictor holdout is not neural unexposed confirmation.','Canonical normalized-coordinate forecast errors are not physical quality.']))
    save('review_result.json',dict(status='ADMIT_NARROW_FINITE_PREDICTIVE_INCREMENT_DESIGN_NOT_MEMORY_CAUSE',
        useful_increment='Actual older-history usefulness for the fixed nonlinear prediction scheme across held-out suffix/clip groups remains unknown; this design can falsify the all4-key direction claim.',
        execution_conditions_unverified=['Selected payload recording identity/overlap and cache mapping','Actual feature dimensions and bounded decode/readback','Independent continuous deadline/runtime controls','Complete3kernel implementation and numerical solve/isolation controls'],
        no_research_payload_models_fits_gradients_physical_Q_remote_budget_this_turn=True))
    save('next_complete_implementation.json',dict(status='READY_ONE_COMPLETE_IMPLEMENTATION_AND_ADMISSION_UNIT_NO_OLD_ENTRY',
        task='Implement full selected mapping witnesses,read-only data role,all3 predictors and results,affected verification,continuousdeadline+independentexit;freeze independent one-time grant only if all conditions pass,then execute autonomously.',
        bound='At most proposed300s research and300s separate preparation; no old budget reuse or expansion.',
        if_insufficient='Reject design and record direct missing evidence; no repeated interface/fixture/proxy chain.',
        do_not=['Ask for start/continue','Run consumed entries','Read sealed/val/test payload','Modify default inference','Commit/push Git','Operate other hosts']))
    with (P/'C010_CURRENT.before.md').open('xb') as f:f.write(before)
    marker=('**当前后续状态：** CONDITIONAL_RECORDING_MEMORY_INCREMENT_PREDICTION_DESIGN_ACCEPTED_EXECUTION_UNISSUED. '
        'Read records/2026-11-09-c010-recording-memory-increment-design-review.md and logs/c010_recording_memory_increment_design_JSON_20261109_v1/final_state.json,protocol.json,review_result.json,next_complete_implementation.json. '
        'Trainmetadata416clips/104suffixkeys/99eligible;outcome-blind12keys48clips384nonoverlapanchors frozen,256fit128test,8fit4testwholekeys,all4speakers. '
        'Metadata-derivedrecordindices not actualpayloadcertification;must verify selectedidentity/14frameoverlap/clipisolation beforefit. '
        '3 fixedkernelridge fits same256basis/1920targets/lambda.01:oldhistory,duplicaterecent,independentnoise;fullcurrentMel+Hubert/recent20 common,no futuremotioninput. '
        'All4testkeysleftforecastMSE oldbetterbothcontrols is frozenfiniteprimary;all384x3x8groups/192channels/10frames retained. '
        'Equalcoeffcount not equal effectivecapacity;positiveonlyrestrictedpredictiveincrement,notBayesCI/Markovorder/FMcause;nullnot20sufficiency. '
        'Proposed300sresearch+300sseparatepreparation,CPU2/RSS4GiB/family8GiB/CUDA0/input1GiB/outputpluspartial32MiB/single16MiB/diskfree16GiB;GRANT_UNISSUED,not oldbalance. '
        'Only next ONE_COMPLETE_IMPLEMENTATION_ADMISSION:whole read-only mapping/isolation/data/predictor/continuousdeadline/exit unit and affectedchecks;allpass then independentlyfreezegrant and autonomouslyonceexecute,else rejectdirectgap,no prep/proxychain. '
        'Currentturn metadata/source only,0payload/models/fits/gradients/physical/Q/remote;oldentriesconsumed doNOTpoll/rerun. '
        'Original neuraltrain exposure oftheseclips preserved,predictorholdoutnotnewFMconfirmation;v25formalbounds/v23heterogeneity/all6REGRESSION_STOP17340costs30cores/fullnineIAT755each unchanged. '
        'NaturalnessNOT_MEASURED/coordinationNOT_ESTABLISHED/originalneuralRNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiB limits/continuous180sNOT_CERTIFIED preserved. '
        'Maincause andqualifiedjointrecipe unresolved;no34vs60/mask/longwindow/default/Git/serveractions;oldSTOP/claims/rawfiles/SHA kept.')
    text,n=re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*',marker,before.decode('utf-8-sig'),flags=re.M);assert n==1
    header='[条件记忆增量完整设计](records/2026-11-09-c010-recording-memory-increment-design-review.md)为当前设计回执，尚未发行执行预算；'
    footer='[结果与讨论v25](records/2026-11-09-c010-results-discussion-draft-v25.md)为当前整合稿；'
    assert text.count(footer)==1;text=text.replace(footer,header+footer)
    after=text.replace('\r\n','\n').replace('\r','\n').replace('\n','\r\n').encode('utf-8')
    assert C.read_bytes()==before;C.write_bytes(after);assert C.read_bytes()==after
    save('final_state.json',dict(status='COMPLETE_CONDITIONAL_RECORDING_MEMORY_INCREMENT_DESIGN_UNISSUED',
        report=bind(D),protocol=bind(P/'protocol.json'),selection=bind(P/'selected_48_clips_and_384_anchors.json'),
        current_before=dict(bytes=len(before),sha256=expected),current_backup=bind(P/'C010_CURRENT.before.md'),current_after=bind(C),
        previous_context=[bind(PREV/'final_state.json'),bind(PREV/'next_recording_memory_increment_design_review.json')],
        actual_research_payload_reads=0,predictor_fits=0,remote_contacts=0,new_execution_grants=0,
        next=bind(P/'next_complete_implementation.json'),old_quality_failures_claims_unknowns_unchanged=True))
    save('delivery_manifest.json',dict(files=[bind(x) for x in sorted(P.iterdir()) if x.is_file()]+[bind(D),bind(C),bind(Path(__file__))]))
    for b in read(P/'delivery_manifest.json')['files']:assert bind(Path(b['path']))==b
    assert sum(x.stat().st_size for x in P.iterdir() if x.is_file())<1024*1024
    print(json.dumps(dict(status='COMPLETE_METADATA_ONLY_DESIGN_HANDOFF',clips=48,anchors=384,grant_issued=False,current_sha256=bind(C)['sha256'])))

if __name__=='__main__':main()
