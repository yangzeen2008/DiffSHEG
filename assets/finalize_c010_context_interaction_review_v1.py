"""One-shot scalar-review handoff; no model or remote imports."""
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_time_lag_context_interaction_JSON_20261109_v1'
OLD = ROOT / 'logs/c010_current_time_lag_profile_CPU_20261109_v1'
CURRENT = ROOT / 'paper-workbench/C010_CURRENT.md'
REPORT = ROOT / 'paper-workbench/records/2026-11-09-c010-results-discussion-draft-v23.md'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def binding(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=sha(data))

def read(path):
    return json.loads(path.read_text('utf-8'))

def save(name, obj):
    with (OUT / name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def main():
    assert not (OUT / 'final_state.json').exists(), 'handoff already consumed'
    before = CURRENT.read_bytes()
    expected = read(OLD / 'publication_lossless_v1/final_state.json')['current_after']['sha256']
    assert sha(before) == expected, 'current changed; no overwrite'
    inputs = read(OUT / 'input_bindings.json')
    manifest = read(OUT / 'analysis_manifest.json')
    verified = []
    for b in manifest['files'] + inputs['inputs'] + [inputs['source']]:
        now = binding(Path(b['path']))
        assert now == b, (b, now)
        verified.append(now)
    result = read(OUT / 'result.json')
    for name, count in result['counts'].items():
        with gzip.open(OUT / name, 'rt', encoding='utf-8', newline='') as f:
            assert sum(1 for _ in csv.DictReader(f)) == count
    assert result['H_LT_context'] is True
    assert result['all_source_patterns_hR'] == result['all_source_patterns_hA'] == 3
    assert result['max_interaction_identity_absolute_residual'] <= 1e-12
    assert not (OUT / 'STOP.json').exists()
    for link in re.findall(r'\]\(([^)]+)\)', REPORT.read_text('utf-8')):
        if '://' not in link:
            assert (REPORT.parent / link.split('#')[0]).resolve().exists(), link
    next_unit = dict(
        status='READY_ONE_BOUNDED_PRIMARY_SOURCE_OPERATOR_IDENTIFICATION_REVIEW',
        question='Can two-flow-time map supervision add identifiable generated-endpoint correction beyond single-bridge supervision, rather than only internal consistency?',
        method_family='Flow Map Matching', primary_source_limit=2,
        primary_definitions_verified=False,
        preregistered_decision_checks=[
            'Deduplicate existing primary-source conclusions first; no method-name search chain.',
            'Distinguish flow/integration times from physical motion frame time.',
            'Locate data/boundary anchoring and any teacher/field correctness premise.',
            'Test whether an incorrect endpoint marginal can satisfy proposed consistency constraints.',
            'Distinguish optimization geometry from additional statistical information.',
            'Require a justified connection to measured physical lag deficits and a difference from closed CFM/consistency/reflow conclusions.',
            'Complete an accept/reject verdict; insufficient endpoint correction means no runner or training admission.'
        ],
        allowed='Original primary papers and formal derivation only; no execution or budget admission.',
        new_arrays_models_gradients_physical_Q_remote_budget=0,
        limits='At most two necessary original definitions; no new experiment, component split, masks, metrics, defaults, Git or server action.'
    )
    save('next_flow_map_operator_identification_review.json', next_unit)
    with (OUT / 'C010_CURRENT.before.md').open('xb') as f:
        f.write(before)
    marker = ('**当前后续状态：** COMPLETE_EXISTING_SCALAR_TIME_LAG_CONTEXT_INTERACTION_READY_ONE_PRIMARY_SOURCE_OPERATOR_REVIEW. '
        'Read records/2026-11-09-c010-results-discussion-draft-v23.md and logs/c010_time_lag_context_interaction_JSON_20261109_v1/final_state.json,result.json,next_flow_map_operator_identification_review.json. '
        'Existing scalar review native0,0.7810000000026776s;no new measurement/arrays/models/gradients/physical/Q/remote/budget. '
        'H_LT_context=true at hA as well as hR;left/full60 short P_R+.0006291689114474034/P_A+.0007363879111045701,long P_R-.015426198741613897/P_A-.014689819593300105rad2. '
        'Same3/5source patterns;00000longpositive/02000shortnegative retained,not population confirmation. '
        'Front long F_R-.0005205085350695413/F_A+.00021587061324425047 receiver-dependent;not pureG responsibility or uniform audio correction. '
        'All10cases8groups3supports9360case/4680source/936panel/336source-panel bins/560case bins retained;algebra residual max2.0816681711721685e-17 is scalar consistency,not quality. '
        'All analysis/Run/Observe/measure/archive entries consumed;do not poll/restart/rerun. Prior native1 publicationSTOP/raw6files/archiveSHA/optionalPNGSTOP remain intact,no rerender queue. '
        'Only next ONE_FLOW_MAP_OPERATOR_IDENTIFICATION_REVIEW: deduplicate,at most2 necessary original primary definitions,distinguish flow times/motion lags,data anchoring/teacher premises,and wrong-endpoint counterexample;accept/reject endpoint correction beyond internal consistency and distinguish closed routes. '
        'No paper definition verified yet;no method-name chain/runner/training/newbudget admitted. '
        'Original all6REGRESSION_STOP/17340costs30cores/H_P_DEFICIT_ONLY=false and fullnineIAT755each unchanged. '
        'Naturalness NOT_MEASURED,coordination NOT_ESTABLISHED,originalneural RNGflagsUNKNOWN/oldIO11UNKNOWN/oldobserverUNKNOWN/32MiB limits/continuous180s NOT_CERTIFIED preserved. '
        'Maincause andqualifiedjointrecipe unresolved;no defaultchanges/Git/serveractions.')
    text = before.decode('utf-8-sig')
    text, n = re.subn(r'^\*\*当前后续状态：\*\*[^\r\n]*', marker, text, flags=re.M)
    assert n == 1
    old_footer = '[结果与讨论v22](records/2026-11-09-c010-results-discussion-draft-v22.md)为当前独立整合稿；'
    new_footer = '[结果与讨论v23](records/2026-11-09-c010-results-discussion-draft-v23.md)为当前整合稿；[v22](records/2026-11-09-c010-results-discussion-draft-v22.md)保留；'
    assert text.count(old_footer) == 1
    text = text.replace(old_footer, new_footer)
    after = text.replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\r\n').encode('utf-8')
    assert CURRENT.read_bytes() == before, 'current changed before publication'
    CURRENT.write_bytes(after)
    assert CURRENT.read_bytes() == after
    save('final_state.json', dict(
        status='COMPLETE_EXISTING_SCALAR_CONTEXT_INTERACTION_READY_PRIMARY_SOURCE_OPERATOR_REVIEW',
        analysis_native_exit=0, analysis_seconds=result['analysis_seconds'],
        H_LT_context=True, same_source_pattern_hR_hA='3/5 same sources; exploratory two finite contexts',
        counts=result['counts'], scalar_algebra_max_residual=result['max_interaction_identity_absolute_residual'],
        quality_status='UNCHANGED_ALL6_REGRESSION_STOP_17340COSTS_30CORES',
        claims_not_established=['pureG responsibility','population confirmation','unique main cause','qualified joint recipe'],
        unknowns_preserved=['naturalness NOT_MEASURED','coordination NOT_ESTABLISHED','original neural RNG/flags UNKNOWN','old IO11 details UNKNOWN','old observer identity UNKNOWN','32MiB runtime limits','continuous 180s admission NOT_CERTIFIED'],
        no_new_arrays_models_gradients_physical_Q_remote_budget=True,
        source_and_input_bindings_verified=verified,
        current_before=dict(path=str(CURRENT), bytes=len(before), sha256=sha(before)),
        current_backup=binding(OUT / 'C010_CURRENT.before.md'), current_after=binding(CURRENT),
        report=binding(REPORT), next=binding(OUT / 'next_flow_map_operator_identification_review.json'),
        old_failures_not_rewritten=True, all_previous_entries_consumed=True
    ))
    protected = [OLD/'final_state.json', OLD/'analysis_publication_STOP.json',
                 OLD/'optional_figure_publication_STOP.json', OLD/'publication_lossless_v1/complete_original_scalar_tables.tar.xz']
    save('final_delivery_manifest.json', dict(
        files=[binding(p) for p in sorted(OUT.iterdir()) if p.is_file()] + [binding(REPORT),binding(CURRENT),binding(Path(__file__))],
        preserved_prior_artifacts=[binding(p) for p in protected], validation='All analysis bindings and compressed row counts checked; new report local links valid; C010 CAS and CRLF readback verified.'
    ))
    for b in read(OUT / 'final_delivery_manifest.json')['files']:
        assert binding(Path(b['path'])) == b
    size = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    assert size < 4*1024*1024-65536
    print(json.dumps(dict(status='COMPLETE_CONTEXT_INTERACTION_HANDOFF', bytes=size,
                         current_sha256=sha(after), next_unit=next_unit['status'])))

if __name__ == '__main__':
    main()
