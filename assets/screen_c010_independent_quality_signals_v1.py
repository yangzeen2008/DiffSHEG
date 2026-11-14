"""Exact necessary-condition screen; no models, motions, labels, or imports thereof.

SGP tests the published equation under explicit denominator interpretations,
not any unavailable implementation or the behavior of a video classifier.
"""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_independent_quality_signal_screen_CPU_20261102'


def binding(p):
    raw = p.read_bytes()
    return dict(path=str(p), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    assert not OUT.exists(), 'Do not overwrite an existing screen'
    files = [Path(__file__), ROOT/'utils/c010_arm_opened_bank_adapter.py',
             ROOT/'utils/c010_es_bound_inputs.py', ROOT/'datasets/beat.py',
             ROOT/'trainers/ddpm_beat_trainer.py',
             ROOT/'paper-workbench/records/2026-11-02-c010-position-protection-tradeoff.md',
             ROOT/'paper-workbench/records/2026-10-25-c010-e095-development-input-recovery.md',
             ROOT/'paper-workbench/records/2026-10-25-c010-selective-repulsion-propriety-boundary.md',
             ROOT/'paper-workbench/records/2026-10-24-c010-current-research-decision.md']
    inputs = [binding(p) for p in files]
    OUT.mkdir()
    def save(name, obj):
        with (OUT/name).open('x', encoding='utf8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
    sources = [
        dict(id='motioncritic_paper', url='https://arxiv.org/pdf/2407.02272v2',
             sections=['4.1', 'B.3', 'B.5', 'C.1'], consulted='2026-11-02'),
        dict(id='motioncritic_official_release', url='https://github.com/ou524u/MotionCritic',
             sections=['Quick Demo', 'Dataset & Pretrained Model'], consulted='2026-11-02'),
        dict(id='holistic_gesture_benchmark', url='https://arxiv.org/html/2610.11669v1',
             sections=['3.1.5 equation 13', '4.6', '6'], consulted='2026-11-02')]
    save('plan_v1.json', dict(status='EXTERNAL_SIGNAL_NECESSARY_CONDITION_SCREEN',
        local_inputs=inputs, primary_sources=sources,
        scope='Local source roles plus literal published score equations; no data/interface/model test',
        question='Can these sources independently decide whether to anchor position or suppress motion?',
        denominator_interpretations=['all reference semantic events', 'exclude none and uncertain'],
        cases=['all semantic', 'all beat', 'all none', 'all uncertain', 'half beat half none'],
        no_source_code_bug_claim=True, new_labels=0, new_motions=0, model_calls=0,
        downloaded_weights=0, updates=0, queued_actions=[]))
    sequences = {'all_semantic':['iconic']*4, 'all_beat':['beat']*4,
                 'all_none':['none']*4, 'all_uncertain':['uncertain']*4,
                 'half_beat_half_none':['beat']*2+['none']*2}
    rows=[]
    for name, seq in sequences.items():
        n=len(seq); beat=seq.count('beat')
        literal=1-Fraction(beat,n)
        kept=[c for c in seq if c not in ('none','uncertain')]
        alternate=None if not kept else 1-Fraction(kept.count('beat'),len(kept))
        rows.append(dict(case=name, reference_events=n, predicted_types=seq,
            literal_all_reference_events_score=str(literal),
            exclude_none_uncertain_score=None if alternate is None else str(alternate),
            exclude_none_uncertain_coverage=str(Fraction(len(kept),n))))
    r={r['case']:r for r in rows}
    assert r['all_none']['literal_all_reference_events_score']==r['all_semantic']['literal_all_reference_events_score']=='1'
    assert r['all_uncertain']['literal_all_reference_events_score']=='1'
    assert r['all_beat']['literal_all_reference_events_score']=='0'
    assert r['half_beat_half_none']['literal_all_reference_events_score']=='1/2'
    assert r['all_none']['exclude_none_uncertain_score'] is None
    assert r['all_none']['exclude_none_uncertain_coverage']=='0'
    assert r['all_uncertain']['exclude_none_uncertain_score'] is None
    assert all(binding(Path(b['path']))==b for b in inputs)
    result=dict(status='NO_STANDALONE_REFERENCE_TRUST_SIGNAL_ADMITTED',
        exact_rational_cases=rows,
        results=dict(
            motioncritic='Published independent perceptual prior; retain for possible auxiliary observation only',
            conditional_limitation='C(x) has no speech/scene input: same motion across different speech has same score; cannot certify required gesture amplitude or correct wrist target',
            transfer='BEAT upper-body/fingers/face and fixed-root records differ from released SMPL body+root example; not measured here, not a claim transfer is impossible',
            SGP='Literal equation can tie none/uncertain with semantic output; alternate exclusion needs missing coverage handling',
            composites='Paper-specific fitted perceptual composites are not a supplied universal inference teacher; not fit locally',
            local_sem='Motion-level supervision weight, not a runtime audio-only spatial observation'),
        boundary='Algebraic output-class counterexample only; no claim static video will actually be classified none/uncertain, or that a released implementation has this bug',
        recommendation='No R trust gate, critic reward optimization, metric replacement, adapter construction or candidate selection. A conditional signal must first pass frozen anti-collapse and perturbation controls.',
        actual_model_transfer='NOT_EVALUATED', actual_motion_quality='NOT_EVALUATED',
        new_labels=0, new_motions=0, model_calls=0, downloaded_weights=0, updates=0, queued_actions=[])
    save('result_v1.json',result)
    print(json.dumps(dict(status=result['status'],exact_rational_cases=rows,new_labels=0,model_calls=0,updates=0),ensure_ascii=False))


if __name__=='__main__':
    main()
