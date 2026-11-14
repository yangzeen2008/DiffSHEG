"""Publish the completed primary-source/formal review, without research execution."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_flow_map_operator_review_JSON_20261109_v2'
CURRENT = ROOT/'paper-workbench/C010_CURRENT.md'
REPORT = ROOT/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v24.md'
PRIOR = ROOT/'logs/c010_time_lag_context_interaction_JSON_20261109_v1'

def bind(p):
    b=p.read_bytes()
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def read(p):
    return json.loads(p.read_text('utf-8'))

def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')

def main():
    before=CURRENT.read_bytes()
    expected=read(PRIOR/'final_state.json')['current_after']['sha256']
    assert hashlib.sha256(before).hexdigest()==expected,'Current changed; no overwrite.'
    assert not OUT.exists(),'New handoff only; no reuse.'
    for link in re.findall(r'\]\(([^)]+)\)', '\n'.join(line for line in REPORT.read_text('utf-8').splitlines() if not line.startswith('    '))):
        if '://' not in link:
            assert (REPORT.parent/link.split('#')[0]).resolve().exists(),link
    OUT.mkdir()
    save('scope.json',dict(unit='ONE_FLOW_MAP_OPERATOR_IDENTIFICATION_REVIEW',
        primary_paper_limit=2,actual_primary_papers=2,
        work='Primary definitions plus formal inference; no numerical research or implementation.',
        arrays_models_gradients_physical_Q_remote_new_experiment_budget=0,
        no_old_run_or_sealed_output_reads=True))
    save('primary_source_evidence.json',dict(access_utc='2026-11-08T22:37:22Z',
        primary_sources=[
            dict(url='https://arxiv.org/html/2406.07507v2',version='v2 2025-06-03',
                 sections=['3.1-3.6'],equations=['3.3','3.7','3.11','3.17','3.18-3.21'],
                 finding='Distillation and data-anchored direct mapping are distinct; naive Eulerian path-derivative substitution has model-dependent variance.'),
            dict(url='https://arxiv.org/html/2505.18825v2',version='v2 2025-10-05',
                 sections=['2.2','2.3','3','Appendix E.3'],equations=['6-17','71-81'],
                 finding='Joint diagonal FM and off-diagonal self-distillation; regularity-dependent endpoint law bounds, distinct from practical stopgradient optimization.')],
        author_project_locator='https://flow-maps.github.io/',
        failed_locator=dict(url='https://arxiv.org/html/2505.18825v3',result='404 Not Found; no content relied upon'),
        corrected_version_verified_via='https://arxiv.org/abs/2505.18825',
        retrieval='Web tool primary HTML read; no local full-paper snapshot or binary download.',
        not_claimed=['Exhaustive novelty search','Paper theorem certified for current masked triangular full-nine model','Motion quality improvement']))
    save('verdict.json',dict(status='COMPLETE_THEORETICAL_ANCHOR_ACCEPTED_CURRENT_CORRECTION_NOT_ADMITTED',
        internal_consistency_alone='INSUFFICIENT: arbitrary smooth invertible T_t gives consistent X_st=T_t o inverse(T_s), with unrestricted endpoint law.',
        full_data_anchored_map_objectives='VALID endpoint constraints under the stated function-class, coupling, support and regularity assumptions; no pre-trained teacher required in direct variants.',
        fixed_current_field_distillation='Matches current field solution; no new physical correction target.',
        current_model_intervention='NOT_ADMITTED: finite optimization benefit and physical-lag correction link unestablished.',
        correction_to_overstrong_inference='Do not call the complete data-anchored method mere self-imitation or demand new statistical labels for an optimization benefit.',
        formal_derivations=['Semigroup-only wrong-endpoint witness','Diagonal conditional-variance decomposition','Direct inverse-composition objective remains anchored at original bridge I_t; partial derivative is not total composite derivative'],
        time_distinction='s,t are flow times; k,lag are motion-frame variables; adding flow times does not add motion support.',
        old_runtime_and_quality_limits='UNCHANGED',new_arrays_models_gradients_physical_Q_remote_budget=0))
    save('next_short_window_joint_law_identification.json',dict(
        status='READY_ONE_SYMBOLIC_IDENTIFICATION_VERDICT_NO_EXPERIMENT',
        question='Do exact original 34-frame conditional laws and a sampler retaining 20 motion frames determine the 60-frame joint law?',
        required_cases=[
            'Prove sufficiency with correctly specified conditional Markov order <=20, exact initial committed law and exact 10-frame conditional transition kernels.',
            'Without that assumption, construct or rule out stationary processes with identical all consecutive 34-frame marginals but differing long-lag SO(3) amplitude.',
            'Separate known lags30..33 from lags34..59; no blanket claim that all frozen long bin is outside training support.',
            'Separate a single-window population objective from information recoverable from the full source recordings or cross-window joint observations.',
            'Counterexample is a formal necessity witness, not an actual-data fit or main-cause result.'
        ],
        dedup_initial='No equivalent 34-marginal/20-history Markov result located; the old selective-repulsion feature nonidentifiability differs. Verify targeted context only if needed.',
        scope='One complete paper-and-pencil sufficiency/counterexample/assumption verdict from existing support definitions; no method search or 34-vs60/mask intervention.',
        arrays_models_numerical_research_physical_Q_remote_new_budget=0))
    with (OUT/'C010_CURRENT.before.md').open('xb') as f:f.write(before)
    marker=('**当前后续状态：** COMPLETE_FLOW_MAP_OPERATOR_REVIEW_THEORETICAL_ANCHOR_ACCEPTED_CURRENT_CORRECTION_NOT_ADMITTED. '
        'Read records/2026-11-09-c010-results-discussion-draft-v24.md and logs/c010_flow_map_operator_review_JSON_20261109_v2/final_state.json,verdict.json,primary_source_evidence.json,next_short_window_joint_law_identification.json. '
        'Exactly2 original definitions2406.07507v2/2505.18825v2 checked;failed guessedv3 404 preserved as locator failure,officialv2 succeeded. '
        'Semigroup-only permitswrongendpoint;full data-anchored directFMM/LSD does constrain endpoint under ideal assumptions,not merelyselfimitation and not dependent on a pre-trainedteacher. '
        'Distinguish flowtimes from motionlags;original bridge conditionalvariance and inversecomposition anchoring differ from old illegal visited-state labeltransport. '
        'No current finiteoptimization/physicallag/quality benefit established;no runner/interface/fixture/training/distillation admission,oldclosedroutes remainclosed. '
        'Only next ONE_SHORT_WINDOW_JOINT_LAW_IDENTIFICATION: prove sufficient conditionalMarkov<=20/exact initial+10frame kernels or counterexample identical all34marginals/different60longlag SO3;separatelags30..33 and34..59,source-recordinginformation and windowobjective. '
        'One symbolic verdict only,not actualmotion/maincause evidence,no34vs60/mask/longwindowroute or method-namechain. '
        'Thisunit0arrays/models/gradients/numericalresearch/physical/Q/remote/newbudget;all prior entries consumed,doNOTpoll/rerun. '
        'v23H_LT_contexttrue/same3of5heterogeneity and receiver-dependent frontendinteraction unchanged;all6REGRESSION_STOP/17340costs30cores/fullnineIAT755each remain. '
        'NaturalnessNOT_MEASURED/coordinationNOT_ESTABLISHED/originalneuralRNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiB limits/continuous180sNOT_CERTIFIED preserved. '
        'Maincause andqualifiedjointrecipe unresolved;oldSTOP/claims/rawfiles/SHA kept,no default/Git/serveractions.')
    text,n=re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*',marker,before.decode('utf-8-sig'),flags=re.M)
    assert n==1
    old='[结果与讨论v23](records/2026-11-09-c010-results-discussion-draft-v23.md)为当前整合稿；'
    new='[结果与讨论v24](records/2026-11-09-c010-results-discussion-draft-v24.md)为当前整合稿；[v23](records/2026-11-09-c010-results-discussion-draft-v23.md)保留；'
    assert text.count(old)==1
    text=text.replace(old,new)
    after=text.replace('\r\n','\n').replace('\r','\n').replace('\n','\r\n').encode('utf-8')
    assert CURRENT.read_bytes()==before,'Current changed before publication.'
    CURRENT.write_bytes(after)
    assert CURRENT.read_bytes()==after
    refs=[ROOT/'logs/c010_flow_map_operator_review_JSON_20261109_v1/STOP.json', ROOT/'logs/c010_flow_map_operator_review_JSON_20261109_v1/finalizer_failed_v1.py', PRIOR/'final_state.json',PRIOR/'next_flow_map_operator_identification_review.json',
          ROOT/'paper-workbench/records/2026-11-08-c010-visited-state-target-validity.md',
          ROOT/'paper-workbench/records/2026-09-25-v5-ode-full40-endpoint-drift.md',
          ROOT/'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v19.md',
          ROOT/'paper-workbench/records/2026-11-09-c010-longer-training-support-source-feasibility.md',
          ROOT/'paper-workbench/records/2026-11-09-c010-information-aperture-design-verdict.md',
          ROOT/'paper-workbench/records/2026-10-25-c010-selective-repulsion-propriety-boundary.md']
    save('final_state.json',dict(status='COMPLETE_FLOW_MAP_OPERATOR_IDENTIFICATION_REVIEW',
        verdict=read(OUT/'verdict.json')['status'],report=bind(REPORT),
        current_before=dict(bytes=len(before),sha256=expected),current_backup=bind(OUT/'C010_CURRENT.before.md'),
        current_after=bind(CURRENT),existing_read_context=[bind(p) for p in refs],
        next=bind(OUT/'next_short_window_joint_law_identification.json'),
        validation='Report local links exist; C010 sole marker CAS+CRLF readback; no research execution.',
        actual_research_calls=0,analysis_native_exit='NOT_APPLICABLE_NO_NUMERICAL_RESEARCH',
        historical_failures_claims_unknowns_not_modified=True))
    save('delivery_manifest.json',dict(files=[bind(p) for p in sorted(OUT.iterdir()) if p.is_file()]+[bind(REPORT),bind(CURRENT),bind(Path(__file__))]))
    for b in read(OUT/'delivery_manifest.json')['files']:assert bind(Path(b['path']))==b
    assert sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<1024*1024
    print(json.dumps(dict(status='COMPLETE_PRIMARY_SOURCE_REVIEW_HANDOFF',current_sha256=bind(CURRENT)['sha256'],research_calls=0)))

if __name__=='__main__':main()
