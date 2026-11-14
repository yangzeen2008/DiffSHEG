"""Metadata/source-only role audit, not another cache recovery or scorer.

Read only existing config, archived source, receipts and NPZ NPY headers.
No array values, LMDB keys, models, metrics, embedding fitting or training.
"""
from pathlib import Path
import ast
import hashlib
import json
import struct
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'
RECOVERY=ROOT/'logs/c010_e095_input_recovery_20261024'
OUT=ROOT/'logs/c010_condition_evidence_roles_20261025'


def read(path):return json.loads(Path(path).read_text('utf8'))


def binding(path):
    path=Path(path);raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def headers(path):
    """Header descriptors only, not NumPy import/load or array-value reads."""
    result={}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            assert info.filename.endswith('.npy') and '/' not in info.filename
            with archive.open(info) as stream:
                assert stream.read(6)==b'\x93NUMPY'
                version=tuple(stream.read(2));assert version in ((1,0),(2,0),(3,0))
                length_size=2 if version==(1,0) else 4
                length=struct.unpack('<H' if length_size==2 else '<I',stream.read(length_size))[0]
                assert length<=16384
                text=stream.read(length).decode('utf8' if version==(3,0) else 'latin1')
                header=ast.literal_eval(text)
                assert type(header['descr']) is str and 'O' not in header['descr']
                result[info.filename[:-4]]=dict(shape=list(header['shape']),dtype=header['descr'],
                    fortran_order=header['fortran_order'],zip_member_uncompressed_bytes=info.file_size,zip_CRC32=info.CRC)
    return result


def excerpts(text,needles,context=2):
    lines=text.splitlines();found=[]
    for needle in needles:
        matches=[i for i,line in enumerate(lines) if needle in line]
        assert matches,needle
        # First occurrence is a source locator, not whole-program dataflow proof.
        i=matches[0];lo=max(0,i-context);hi=min(len(lines),i+context+1)
        found.append(dict(needle=needle,line=i+1,start_line=lo+1,end_line=hi,
                          text='\n'.join(lines[lo:hi])))
    return found


def main():
    began=time.monotonic();OUT.mkdir(exist_ok=False)
    records=['2026-10-25-c010-e095-development-input-recovery.md',
             '2026-10-25-c010-e095-fixed-risk-discrimination-result.md',
             '2026-10-24-c010-reference-retrieval-baseline.md',
             '2026-10-24-c010-frozen-audio-assignment.md',
             '2026-10-25-c010-selective-repulsion-propriety-boundary.md']
    files=[Path(__file__),OLD/'config.json',OLD/'protocol.json',OLD/'source_snapshot.zip',
        RECOVERY/'current_handoff_and_result_v1.json',ROOT/'datasets/beat.py',ROOT/'models/transformer.py',
        ROOT/'trainers/ddpm_beat_trainer.py',ROOT/'utils/c010_arm_opened_bank_adapter.py']
    files += [ROOT/'paper-workbench/records'/name for name in records]
    archives=[RECOVERY/'generation_features_v1.npz',RECOVERY/'loss_labels_v1.npz',
        ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3/generation/1_wayne_0_16_16.npz']
    # Archives below are described using file identity and member header/CRC.
    # Do not read all payload bytes just to re-certify a completed recovery.
    identities=[dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in archives]
    plan=dict(status='FROZEN_CONDITION_EVIDENCE_ROLE_AUDIT',input_bindings=[binding(p) for p in files],
        header_only_archives=identities,
        scope='Existing recovered E095 dev100 and one existing current four-window generation package; metadata and code only',
        questions=['What sem actually denotes and where it is consumed',
                   'What E9 conditioning flags enable, rather than optional field names alone',
                   'Whether an existing candidate-dependent condition compatibility scorer is already validated'],
        exclusions=['No LMDB/raw annotation recovery','No array-value loading','No HuBERT/model calls',
                    'No retrieval/distance/time-alignment search','No existing assignment rescore','No new scorer or training gate'],
        provenance_limit='Archive header/CRC and file identity are current metadata, not newly verified whole-NPZ SHA or historical missing-field identity',
        model_calls=0,AD_calls=0,optimizer_updates=0,seconds=30)
    save('frozen_plan_v1.json',plan)
    config=read(OLD/'config.json');protocol=read(OLD/'protocol.json')
    recovery=read(RECOVERY/'current_handoff_and_result_v1.json')
    assert recovery['status']=='PASS_OPENED_E095_DEV100_INPUT_RECOVERY'
    with zipfile.ZipFile(OLD/'source_snapshot.zip') as source:
        archived={name:source.read(name) for name in ('datasets/beat.py','trainers/ddpm_beat_trainer.py','models/transformer.py')}
    for name,raw in archived.items():assert hashlib.sha256(raw).hexdigest()==protocol['source_hashes'][name],name
    dataset=archived['datasets/beat.py'].decode('utf8')
    trainer=archived['trainers/ddpm_beat_trainer.py'].decode('utf8')
    transformer=archived['models/transformer.py'].decode('utf8')
    evidence=dict(dataset=excerpts(dataset,['names=["name", "start_time", "end_time", "duration", "score", "keywords"]',
        "sem_all['start_time'],sem_all['end_time'], sem_all['score']",'sem = torch.from_numpy(sem.copy()).float()']),
        trainer=excerpts(trainer,['self.in_sem.unsqueeze(2)',"add_cond['text']",'add_cond["pretrain_aud_feat"]']),
        transformer=excerpts(transformer,["if 'pretrain_aud_feat' in add_cond.keys():",'if self.opt.addTextCond:']))
    h={str(path.relative_to(ROOT)):headers(path) for path in archives}
    gen=h[str(archives[0].relative_to(ROOT))];lab=h[str(archives[1].relative_to(ROOT))]
    current=h[str(archives[2].relative_to(ROOT))]
    assert set(gen)=={'indices','aud_feat','pretrain_aud_feat','id'}
    assert lab['sem']['shape']==[100,34] and lab['sem']['dtype']=='<f4'
    assert gen['pretrain_aud_feat']['shape']==[100,34,1024]
    assert current['pretrain_aud_feat']['shape']==[4,1,34,1024]
    assert 'sem' not in gen and 'sem' not in current and 'word' not in gen and 'word' not in current
    flags={key:config.get(key) for key in ('addHubert','expAddHubert','addTextCond','addEmoCond','word_rep','emo_rep','sem_rep','style_dim')}
    assert flags['addHubert'] is True and flags['addTextCond'] is False and flags['addEmoCond'] is False and flags['sem_rep']=='sem'
    role_rows=[
        dict(field='pretrain_aud_feat/HuBERT',current_role='audio-derived generation condition',available=True,
             candidate_motion_argument=False,interpretation='May carry useful condition information; embedding alone is not a calibrated score S(C,X)'),
        dict(field='audio_emb/aud_feat',current_role='Mel generation condition',available=True,
             candidate_motion_argument=False,interpretation='No label of which proposed motion difference is valid'),
        dict(field='person_id/id',current_role='speaker/style condition',available=True,
             candidate_motion_argument=False,interpretation='Same speaker does not imply same audio/history condition'),
        dict(field='sem',current_role='motion-level annotation score sampled onto frames, used as1+sem in paired reconstruction',
             available_in_recovered_loss_labels=True,available_in_generation_package=False,
             candidate_motion_argument=False,interpretation='Importance weight of recorded target intervals; not motion category/text embedding or compatibility score for arbitrary generated motion'),
        dict(field='word,emo',current_role='Optional dataset fields/branches',exported_in_examined_condition_packages=False,
             E9_text_condition_enabled=False,E9_emotion_condition_enabled=False,
             interpretation='word_rep/emo_rep names alone do not enable conditioning; this audit does not claim raw records lack these fields'),
        dict(field='raw sem name/keywords',current_role='Annotation columns named by cache builder',
             exported_as_sem_content=False,raw_annotation_files_opened=False,
             interpretation='Only numeric score is selected for sem. Raw columns may warrant a separate source/utility assessment; not recovered, fitted or promoted here'),
        dict(field='target and existing physical metrics',current_role='paired observed motion labels and automatic physical diagnostics',
             candidate_motion_argument=True,inference_without_target=False,
             interpretation='Can score specified pose/jerk/amplitude costs; not a validated judge of all legitimate conditional action modes')]
    logic=dict(required_object='A score/constraint S(C,X) that is sensitive to the proposed motion and has evidence of condition compatibility',
        insufficient_shortcut='h(C) or annotation_weight(t) alone does not change when X is replaced; no classification of competing candidates follows from field availability',
        paired_reconstruction_distinction='A weighted loss L(X,Y;sem) does depend on X, but compares to the recorded Y; it is not automatically S(C,X) available without Y',
        existing_negative_controls=dict(audio_retrieval='Closed after199 regressing coordinates; do not rerun or change distance',
            fixed_assignment='Body: original association rank1/16 and5.85% lower mean pose error; expression rank14/16 and13.68% higher RMSE. Descriptive, not an independent semantic-validity test.',
            conclusion='Some body-condition association evidence remains; no stable joint body-face semantic judge is established'),
        no_automatic_activation='Do not move sem into generation, enable text/emotion flags, export new raw labels or create a learned critic from this audit',
        not_a_new_quality_gate=True)
    for item in plan['input_bindings']:assert binding(item['path'])==item
    for item in identities:
        p=Path(item['path']);assert p.stat().st_size==item['bytes'] and p.stat().st_mtime_ns==item['mtime_ns']
    assert time.monotonic()-began<30
    assert not any(n.split('.')[0] in ('numpy','torch','models','trainers','datasets','transformers','lmdb') for n in sys.modules)
    result=dict(status='CONDITION_FIELDS_AVAILABLE_NO_VALIDATED_CANDIDATE_COMPATIBILITY_JUDGE',
        actual_E9_flags=flags,NPZ_header_schemas=h,archived_source_evidence=evidence,capability_rows=role_rows,
        interpretation=logic,
        recovery_remains_complete=True,historical_full_missing_fields_byte_identity_certified=recovery['historical_full_missing_fields_byte_identity_certified'],
        missing_information='A specified candidate-sensitive compatibility criterion and validated use of the available condition/annotation information, not missing HuBERT arrays',
        scope_not_whole_repo_absence_proof=True,NPZ_array_values_loaded=0,LMDB_keys_read=0,raw_sem_annotation_files_read=0,
        new_model_calls=0,new_sampling=0,new_scores=0,new_AD_calls=0,optimizer_updates=0,
        new_scorer_implemented=False,new_training_recipe_selected=False,old_quality_gates_unchanged=True,
        proposed_next_requirement='Specify one candidate-sensitive compatibility score, separate inference-visible C from target-side annotations, and state a fixed source-correspondence negative-control design before any model verification. No new runner/test interface work.',
        queued_actions=[],wall_seconds=time.monotonic()-began)
    save('capability_result_v1.json',result)
    print(json.dumps({key:result[key] for key in ('status','actual_E9_flags','recovery_remains_complete','historical_full_missing_fields_byte_identity_certified','NPZ_array_values_loaded','new_model_calls','new_training_recipe_selected','wall_seconds')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
