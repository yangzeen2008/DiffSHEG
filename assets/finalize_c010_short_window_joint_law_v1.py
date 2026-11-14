"""Publish a paper-and-pencil identification result; does not simulate the witness."""
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_short_window_joint_law_JSON_20261109_v1'
PRIOR=ROOT/'logs/c010_flow_map_operator_review_JSON_20261109_v2'
CURRENT=ROOT/'paper-workbench/C010_CURRENT.md'
REPORT=ROOT/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v25.md'

def bind(p):
    data=p.read_bytes()
    return dict(path=str(p),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def read(p):return json.loads(p.read_text('utf-8'))

def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def main():
    before=CURRENT.read_bytes()
    expected=read(PRIOR/'final_state.json')['current_after']['sha256']
    assert hashlib.sha256(before).hexdigest()==expected,'Current changed; no overwrite.'
    assert not OUT.exists(),'Never reuse handoff root.'
    # Markdown links outside indented formula blocks only; no assertion on mathematics.
    prose='\n'.join(line for line in REPORT.read_text('utf-8').splitlines() if not line.startswith('    '))
    for link in re.findall(r'\]\(([^)]+)\)',prose):
        if '://' not in link:assert (REPORT.parent/link.split('#')[0]).resolve().exists(),link
    OUT.mkdir()
    save('scope.json',dict(status='ONE_SYMBOLIC_IDENTIFICATION_VERDICT_COMPLETE',
        mode='Paper-and-pencil derivations; no simulation or numerical research.',
        arrays_models_gradients_physical_Q_remote_new_budget=0,
        no_external_theorem_or_paper_content_needed=True,
        old_entries_not_polled_or_rerun=True))
    save('formal_verdict.json',dict(
        unconditional_34_window_law_determines_60_joint_law=False,
        conditional_sufficiency=dict(
            formula='P_0:60 = P_0:30 K_30 K_40 K_50 = Q_0:60',
            premises=['Exact initial30 committed law','True 10-frame conditional kernels depend only on last20 and available exogenous condition/phase','Sampler implements those kernels with independent new randomness','Support matching holds almost everywhere'],
            proof='Chain-rule factorization/induction; matched initial history plus matched kernels preserves the complete joint law.',
            actual_project_premises_certified=False),
        stationary_counterexample=dict(
            L='Any integer34..59',rho='Any nonzero rho in(-1,1)',alpha='0<alpha<pi/2',
            construction='Interleave L iid two-sided stationary symmetric binary Markov chains with adjacent correlation rho.',
            all_consecutive_34_marginals='iid symmetric signs; identical for all rho and all phases',
            rotation='R_k=Exp(alpha B_k A), A unit rotation axis',
            lag_squared_expectation='D_l=2 alpha^2 (1-rho 1{l=L}) for1<=l<=59',
            full60_squared_expectation_delta='-(60-L) alpha^2 rho /900',
            frozen_long_bin_squared_expectation_delta='-2(60-L) alpha^2 rho /465',
            independent_conditional_rollout='Exact20history->14future window law is iid for every rho; first30+10+10+10 fresh independent conditional sampling yields iid60 and cannot fit every target rho.',
            stationarity_proof='Time shift permutes iid residue chains and shifts one stationary chain.',
            not_actual_motion_or_causal_diagnosis=True,
            square_root_expectation_not_interchanged=True),
        long_bin_support=dict(lags30_to33_ordered_pairs=228,lags34_to59_ordered_pairs=702,total=930,
            interpretation='Geometry support only; no error or causal share.'),
        project_unknowns=['Conditional history sufficiency/Markov order','Exact local generated conditional law','Finite fitting vs information insufficiency as main cause'],
        no_new_long_window_mask_feedback_or_training_admission=True))
    save('next_recording_memory_increment_design_review.json',dict(
        status='READY_ONE_COMPLETE_RECORDING_MEMORY_INCREMENT_DESIGN_ADMISSION_REVIEW_UNISSUED',
        hypothesis='In one frozen finite prediction class, earlier motion history adds cross-clip future predictive information beyond last20 and available speech conditions.',
        required=['Verify existing legal recording metadata for contiguous older history/future/audio alignment and clip provenance before payload access.',
                  'Freeze predictive estimand, same-capacity controls, complete clip holdout and treatment of overlap.',
                  'Keep source/seed or clip grouping and both arms/expression results; no selection on the five existing evaluation sources.',
                  'Freeze all computation/data reading/time/resource and STOP/recovery/exit conditions as one design, then accept or reject.',
                  'Positive result is restricted-class predictive increment, not Bayes conditional independence or true Markov order; null is not memory sufficiency.',
                  'Reject if provenance or discriminating value is inadequate; no interface/runner/preparation chain or replacement proxy.'],
        budget='No new data measurement, predictor fit or training budget issued in this turn.',
        forbidden=['Sealed output reads','Reopening34vs60/mask/long-window route','Default inference edits','Git commit/push','Other server operations']))
    with (OUT/'C010_CURRENT.before.md').open('xb') as f:f.write(before)
    marker=('**当前后续状态：** COMPLETE_SHORT_WINDOW_JOINT_LAW_IDENTIFICATION_READY_ONE_RECORDING_MEMORY_INCREMENT_DESIGN_REVIEW_UNISSUED. '
        'Read records/2026-11-09-c010-results-discussion-draft-v25.md and logs/c010_short_window_joint_law_JSON_20261109_v1/final_state.json,formal_verdict.json,next_recording_memory_increment_design_review.json. '
        'Paper-and-pencil only,no numericalresearch/simulation/arrays/models/gradients/physical/Q/remote/newbudget. '
        'Exact initial30+correct conditional10 kernels with true last20/exogenous-condition sufficiency imply exact60 by chain rule. '
        'Without sufficiency,stationary interleavedbinarychainsL34..59 have identicalall34marginals but differentSO3lag amplitude;not actualdata/maincause evidence. '
        'Original noisedGT prefix is not a certifiedclean-history kernel;local fitting vs information insufficiency remain distinctUNKNOWN. '
        'Longbin30..33 has228pairs and34..59 has702 of930;geometry only,not causalshare;full squared denominator3600,no sqrt-expectation interchange. '
        'Only next ONE_COMPLETE_RECORDING_MEMORY_INCREMENT_DESIGN_ADMISSION:existinglegalmetadata/provenance/audioalignment,finiteclass predictiveincrement beyondlast20,capacitycontrols,fullclipholdout/overlap/allgroups,complete resource/time/data/STOP/exit design then accept/reject. '
        'Restrictedpredictiveincrement cannotcertifyBayesCI/Markovorder orFMcause;nullcannotprove20sufficiency. No data measurement/predictorfit/trainingbudget issued;rejectif insufficient,no runner/preparationchain. '
        'No reopening34vs60/mask/longwindow/feedback or method-namechain. All priorentriesconsumed,doNOTpoll/rerun. '
        'v23H_LT_contexttrue/same3of5heterogeneity/frontendreceiverinteraction and all6REGRESSION_STOP/17340costs30cores/fullnineIAT755each remain. '
        'NaturalnessNOT_MEASURED/coordinationNOT_ESTABLISHED/originalneuralRNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiB limits/continuous180sNOT_CERTIFIED preserved. '
        'Maincause andqualifiedjointrecipe unresolved;STOP/claims/rawfiles/SHA kept,no default/Git/serveractions.')
    text,n=re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*',marker,before.decode('utf-8-sig'),flags=re.M);assert n==1
    old='[结果与讨论v24](records/2026-11-09-c010-results-discussion-draft-v24.md)为当前整合稿；'
    new='[结果与讨论v25](records/2026-11-09-c010-results-discussion-draft-v25.md)为当前整合稿；[v24](records/2026-11-09-c010-results-discussion-draft-v24.md)保留；'
    assert text.count(old)==1;text=text.replace(old,new)
    after=text.replace('\r\n','\n').replace('\r','\n').replace('\n','\r\n').encode('utf-8')
    assert CURRENT.read_bytes()==before,'Current changed before publication.'
    CURRENT.write_bytes(after);assert CURRENT.read_bytes()==after
    context=[PRIOR/'final_state.json',PRIOR/'next_short_window_joint_law_identification.json']
    names=['2026-11-09-c010-results-discussion-draft-v19.md','2026-11-09-c010-results-discussion-draft-v24.md',
           '2026-10-25-c010-selective-repulsion-propriety-boundary.md','2026-11-09-c010-recording-frame-exposure-and-identification.md',
           '2026-11-09-c010-actual-window-selection-provenance.md']
    context += [ROOT/'paper-workbench/records'/name for name in names]
    context += [ROOT/'assets/measure_c010_current_time_lag_profile_v1.py']
    save('final_state.json',dict(status='COMPLETE_SYMBOLIC_SHORT_WINDOW_JOINT_LAW_IDENTIFICATION',
        report=bind(REPORT),current_before=dict(bytes=len(before),sha256=expected),current_backup=bind(OUT/'C010_CURRENT.before.md'),
        current_after=bind(CURRENT),source_context=[bind(p) for p in context],
        verdict=bind(OUT/'formal_verdict.json'),next=bind(OUT/'next_recording_memory_increment_design_review.json'),
        actual_research_calls=0,proof_verification='Explicit algebra and probability factorization reviewed; no simulation/test run or formal proof-assistant certification.',
        original_quality_runtime_unknowns_unchanged=True,new_measurement_fit_training_budget_issued=False))
    save('delivery_manifest.json',dict(files=[bind(p) for p in sorted(OUT.iterdir()) if p.is_file()]+[bind(REPORT),bind(CURRENT),bind(Path(__file__))]))
    for b in read(OUT/'delivery_manifest.json')['files']:assert bind(Path(b['path']))==b
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<1024*1024
    print(json.dumps(dict(status='COMPLETE_SYMBOLIC_IDENTIFICATION_HANDOFF',current_sha256=bind(CURRENT)['sha256'],research_calls=0)))

if __name__=='__main__':main()
