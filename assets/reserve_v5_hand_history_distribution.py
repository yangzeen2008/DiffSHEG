"""E144 metadata-only source-clip reservation, excluding prior diagnostic protocols."""
import hashlib
import json
from reserve_v5_brow_information_split import BASE, CACHE, LOG, ROOT, digest, read, source_mapping, strings
from reserve_v5_continuity_target_split import KNOWN_TRAIN_ANCHORS

OUT = BASE/'hand_history_distribution_v1'
SALT = 'E144-hand-history-distribution-v1'


def main():
    assert not OUT.exists(), 'Do not overwrite a frozen selection'
    rows = source_mapping(); names = {row['clip'] for row in rows}
    excluded = set(); provenance = []
    protocols = sorted(BASE.glob('**/protocol.json'))
    for path in protocols:
        matches = names.intersection(strings(read(path)))
        if matches:
            excluded.update(matches)
            provenance.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': digest(path), 'clips': sorted(matches)})
    required = {'brow_information_split_v1', 'continuity_target_split_v1', 'causal_brow_state_screen_v1', 'brow_state_reconstruct_v1'}
    assert required <= {p['path'].split('/')[-2] for p in provenance}
    anchors = {}
    for index in sorted(set(KNOWN_TRAIN_ANCHORS) | {16000, 18000, 24000, 34000}):
        matches = [row for row in rows if row['start'] <= index < row['start']+row['count']]
        assert len(matches) == 1
        anchors[str(index)] = matches[0]['clip']; excluded.add(matches[0]['clip'])
    selected = []; available = {}
    for speaker in range(4):
        candidates = [r for r in rows if r['speaker']==speaker and r['count']>=80 and r['clip'] not in excluded]
        candidates.sort(key=lambda r: hashlib.sha256((SALT+'|'+r['clip']).encode()).hexdigest())
        available[str(speaker)] = len(candidates); assert len(candidates)>=2
        for rank, row in enumerate(candidates[:2]):
            start = row['start']+10
            selected.append({**row, 'split': 'reserved_check' if rank==0 else 'characterize', 'window_indices': list(range(start,start+16))})
    assert len({r['clip'] for r in selected})==8
    assert not {r['clip'] for r in selected} & excluded
    protocol = {'experiment': 'E-144', 'stage': 'METADATA_ONLY_SELECTION_FROZEN',
        'selection': {'salt': SALT, 'order': 'SHA256(salt|clip) within speaker; first reserved, second characterization', 'minimum_windows': 80, 'chain': '16 consecutive windows starting source_start+10; first has no history'},
        'selected_clips': selected, 'excluded_prior_clips': sorted(excluded),
        'provenance': {'protocol_files_scanned': len(protocols), 'protocols_with_train_clips': provenance,
            'known_train_anchor_to_clip': anchors, 'available_per_speaker': available,
            'metadata_hashes': {p.relative_to(ROOT).as_posix(): digest(p) for p in (LOG, CACHE/'temporal_alignment_manifest.json', ROOT/'assets/reserve_v5_brow_information_split.py', ROOT/'assets/reserve_v5_continuity_target_split.py', ROOT/'assets/reserve_v5_hand_history_distribution.py')}},
        'scope': 'Only characterization clips may be loaded in E144. Four reserved train clips remain unread for a later frozen candidate; no model/candidate admission is implied.',
        'limits': 'Excludes explicitly named prior protocol clips plus listed train anchors, including prior reserved clips. Original FM trained on all train data; these are fresh diagnostic sources, not unseen-model data or independent population validation. No labels/audio/checkpoint/output loaded during selection.'}
    OUT.mkdir()
    (OUT/'selection.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print(json.dumps({'excluded':len(excluded),'available':available,'selected':selected},indent=2))


if __name__=='__main__':
    main()
