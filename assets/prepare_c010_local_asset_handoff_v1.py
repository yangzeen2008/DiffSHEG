"""Inventory the selected local inputs; never open research payloads or run actors."""
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP = Path('F:/DiffSHEG_server_backup_20261103')
REMOTE = '/root/autodl-tmp/DiffSHEG/'
OUT = ROOT / 'logs/c010_local_asset_handoff_CPU_20261106'


def metadata(path):
    path = Path(path)
    assert path.suffix == '.json' and path.stat().st_size <= 1 << 20
    return json.loads(path.read_text(encoding='utf-8-sig'))


def small_binding(path):
    path = Path(path)
    assert path.suffix in ('.json', '.py', '.md') and path.stat().st_size <= 1 << 20
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    assert not OUT.exists(), 'One inventory, no automatic rerun or overwrite'
    plan_path = ROOT/'logs/c010_owned_runtime_R1_R2_CPU_20261103/disabled_owned_runtime_plan_v2.json'
    plan = metadata(plan_path)
    assert all(plan[k] is False for k in ('execution_enabled', 'training_authorized', 'execution_ready', 'stage_bridge_enabled'))
    spec = plan['backend_spec']
    cfg = metadata(spec['original_config']['path'])
    risk = metadata(spec['fixed_risk_definition']['path'])
    registry = metadata(spec['source_registry']['path'])
    before = small_binding(plan_path)
    # This is the existing backup catalogue, not checkpoint/cache content.
    with gzip.open(BACKUP/'metadata/hashed_source_inventory.json.gz', 'rt', encoding='utf-8') as stream:
        catalogue = json.load(stream)
    files = {r['path']: r for r in catalogue['files'] if r['path'].startswith(REMOTE)}
    del catalogue
    issues = []
    rows = []

    def inventory(role, path, expected=None):
        path = Path(path)
        assert path.is_relative_to(ROOT) and 'sealed' not in str(path).lower()
        exists = path.is_file()
        row = dict(role=role, local_path=str(path), exists=exists,
                   bytes=path.stat().st_size if exists else None,
                   expected_binding=expected, payload_content_opened=False)
        if not exists or (expected and row['bytes'] != expected['bytes']):
            issues.append(dict(role=role, path=str(path), reason='MISSING_OR_SIZE_MISMATCH'))
        remote = REMOTE + path.relative_to(ROOT).as_posix()
        source = files.get(remote)
        row['backup_catalogue_same_relative_path'] = None if source is None else dict(
            remote_path=remote, bytes=source['size'], sha256=source['sha256'],
            snapshot_path=str(BACKUP/'snapshot'/remote.lstrip('/')),
            local_size_matches_source=row['bytes'] == source['size'])
        if expected and source:
            row['backup_catalogue_matches_expected_SHA'] = source['sha256'] == expected['sha256']
            if not row['backup_catalogue_matches_expected_SHA']:
                issues.append(dict(role=role, path=str(path), reason='BACKUP_IDENTITY_DIFFERS_FROM_BOUND_INPUT'))
        if path.suffix in ('.json', '.py') and exists:
            row['current_small_metadata_binding'] = small_binding(path)
            if expected and row['current_small_metadata_binding'] != expected:
                issues.append(dict(role=role, path=str(path), reason='SMALL_METADATA_BINDING_MISMATCH'))
        rows.append(row)
        return row

    for key in ('parent', 'source_archive', 'original_protocol', 'original_config',
                'generation_features', 'loss_labels', 'source_registry'):
        inventory(key, spec[key]['path'], spec[key])
    for key, value in risk['input_bindings'].items():
        if value['path'] not in [r['local_path'] for r in rows]:
            inventory('fixed_risk.'+key, value['path'], value)
    for i, source in enumerate(registry['sources']):
        inventory('source_binding.'+str(i), source['source_binding']['path'], source['source_binding'])
        inventory('raw_BVH_not_read.'+str(i), source['bvh_header']['path'])

    cache = Path(spec['cache_root'])
    cache_rows = []
    for split, count in (('train', 38468), ('val', 4609)):
        for manifest in spec['cache_manifests']:
            if Path(manifest['path']).is_relative_to(cache/split):
                inventory('cache_manifest.'+split, manifest['path'], manifest)
        inventory('motion_LMDB.'+split, cache/split/'bvh_rot_cache_len34_stride10/data.mdb')
        folder = cache/split/'aud_feat_cache/hubert_large_ls960_ft'
        names = {}
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.endswith('.npy'):
                    names[entry.name] = entry.stat().st_size
        expected_names = {f'{i:05d}.npy' for i in range(count)}
        missing, extra = sorted(expected_names - names.keys()), sorted(names.keys() - expected_names)
        source_missing, size_mismatches = [], []
        for name in sorted(expected_names & names.keys()):
            remote = REMOTE + (folder/name).relative_to(ROOT).as_posix()
            source = files.get(remote)
            if source is None:
                source_missing.append(name)
            elif source['size'] != names[name]:
                size_mismatches.append(name)
        cache_rows.append(dict(split=split, expected_count=count, actual_count=len(names),
            missing=missing, extra=extra, source_catalogue_missing=source_missing,
            source_size_mismatches=size_mismatches, content_hashes_recomputed=False,
            semantic_field_validation='REUSE_PRIOR_RECOVERY_AND_V4; NO_LMDB_OPEN_THIS_RUN'))
        if missing or extra or size_mismatches:
            issues.append(dict(role='hubert.'+split, reason='FILE_COVERAGE_OR_SOURCE_SIZE_MISMATCH'))
    # The archived dataset and trainer resolve these paths using ROOT as cwd.
    stats = ['axis_angle_mean.npy', 'axis_angle_std.npy', 'axis_angle_stats_manifest.json',
             'bvh_rot/bvh_mean.npy', 'bvh_rot/bvh_std.npy',
             'facial52/json_mean.npy', 'facial52/json_std.npy']
    for rel in stats:
        inventory('training_statistics', cache/'train'/rel)
    inventory('v4_restoration_receipt', ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/final_handoff_v1.json')
    assert small_binding(plan_path) == before
    result = dict(schema='c010_local_asset_handoff_v1',
        status='LOCAL_PATH_MAPPING_COMPLETE_NO_EXECUTION' if not issues else 'LOCAL_PATH_MAPPING_HAS_GAPS',
        workspace=str(ROOT), backup_root=str(BACKUP), working_directory_required=str(ROOT),
        disabled_plan_binding=before, selected_assets=rows, cache_file_coverage=cache_rows,
        parent_model_and_Adam_same_checkpoint=True,
        actual_parent_and_Adam_restoration='REUSE_V4_REAL_ZERO_UPDATE_ACCEPTANCE; NOT_REPEATED',
        cached_audio_features_used=True, hubert_weight_download_required=False,
        Linux_environment_not_executed_or_installed=True,
        payload_identity_boundary='Existing declared hashes and backup catalogue; local payloads stat only, not rehashed or loaded',
        backup_counterpart_absence='Workspace-generated experiment metadata may have no server counterpart; no automatic substitution',
        path_rewrites=[], copies=[], backup_writes=[], issues=issues,
        training_authorized=False, execution_enabled=False, execution_ready=False,
        automatic_retry=False, automatic_resume=False, queue=[],
        hardware_queries=0, model_calls=0, research_payload_reads=0, optimizer_updates=0, new_quality_scores=0)
    OUT.mkdir()
    with (OUT/'local_asset_map_v1.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=True)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], selected_assets=len(rows),
        cache_file_coverage=cache_rows, issues=issues, output=str(OUT/'local_asset_map_v1.json'))))


if __name__ == '__main__':
    main()
