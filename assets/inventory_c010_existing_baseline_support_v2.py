# -*- coding: utf-8 -*-
"""Metadata-only inventory of named, already exposed E9/v5-A development cohorts."""
from pathlib import Path
import hashlib,json,sys,time
import psutil

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_existing_baseline_support_retry1_20261021';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-21-c010-existing-baseline-support.md'
START=time.monotonic()


def read(p):
    path=ROOT/p;assert path.suffix in ('.json','.log','.md','.py') and path.stat().st_size<8<<20
    return json.loads(path.read_text('utf8'))


def bind(p):
    path=ROOT/p;assert path.suffix in ('.json','.log','.md','.py') and path.stat().st_size<8<<20
    return dict(path=p,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def stat_artifact(p):
    # Inventory only: no archive payload, array header or checkpoint is opened.
    path=ROOT/p;s=path.stat()
    return dict(path=p,bytes=s.st_size,mtime_ns=s.st_mtime_ns,device=s.st_dev,inode=s.st_ino)


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def budget():
    assert time.monotonic()-START<60 and not (OUT/'STOP.json').exists()
    assert psutil.Process().memory_info().rss<128<<20


def main():
    assert not OUT.exists()
    paths=['assets/inventory_c010_existing_baseline_support_v2.py',
      'logs/c010_remaining_sources_audio_20261021/all_eight_source_audio_manifest_v1.json',
      'logs/c010_existing_pairing_readiness_retry1_20261021/CPU_plan_v1.json',
      'logs/e173_six_source_cpu_summary_20261011/six_source_cpu_final_receipt_v1.json',
      'bvh_output/official_diffsheg/e9_six_source_cpu_summary_v1/protocol.json',
      'bvh_output/root_motion_validation/principal_v5_temporalA/jobs.json',
      'bvh_output/root_motion_validation/principal_v5_temporalA/comparison_contract.json',
      'logs/local_v5_validate_v5A_e4_sequential_20260924.log',
      'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val/temporal_alignment_manifest.json',
      'logs/e251_self_history_quality_20261013/protocol_v1.json']
    inputs=[bind(p) for p in paths];current=read(paths[1]);old=read(paths[2]);completed=read(paths[3]);summary=read(paths[4])
    check(completed['protocol']);assert completed['protocol']['path']==paths[4]
    for name in ('e169_ready','e169_runtime_completion','expanded_data_card'):
        b=summary['inputs'][name];check(b);inputs.append(b)
    ready=read(summary['inputs']['e169_ready']['path']);runtime=read(summary['inputs']['e169_runtime_completion']['path']);card=read(summary['inputs']['expanded_data_card']['path'])
    historical_path='bvh_output/official_diffsheg/shared_speaker_replication_v1/protocol.json'
    hb=card['source_bindings'][historical_path];check(hb);inputs.append(hb);historical=read(historical_path)
    assert card['support']['fps']==15 and card['support']['generated_commit_frames_per_clip']==180
    assert ready['spec']['solver']=='rk4' and ready['spec']['seeds']==[144123,244123] and ready['spec']['batch_size']==2
    assert runtime['completed'] is True and runtime['state_unchanged'] is True and runtime['replay_accepted'] is True
    assert ready['spec']['sealed_holdout_read'] is False
    sources=current['sources'];current_names={s['clip'] for s in sources}
    assert len(sources)==len(current_names)==8
    val=read(paths[8]);assert val['split']=='val'
    val_names={s['clip'] for s in val['clips']}
    later=read(paths[9]);assert later['sealed_outputs_read'] is False
    old_names={s['clip'] for s in card['clips']};later_names=set(later['clips'])
    intersections=dict(E9_six_source=sorted(current_names&old_names),E9_later_four_source=sorted(current_names&later_names),v5A_val_catalog=sorted(current_names&val_names))
    assert intersections['E9_six_source']==['4_lawrence_0_108_108']
    assert not intersections['E9_later_four_source'] and not intersections['v5A_val_catalog']
    rows=[]
    for s in sources:
        b=s['alignment_binding'];check(b);inputs.append(b);a=read(b['path']);frames=a['committed_source_frames']
        assert len(frames)==2 and frames[1]-frames[0]==60
        match=next((c for c in card['clips'] if c['clip']==s['clip']),None)
        overlap=None
        if match:
            lo=max(frames[0],match['source_start_frame15']);hi=min(frames[1],match['source_start_frame15']+match['common_frames']);overlap=[lo,hi] if hi>lo else None
        rows.append(dict(source_index=s['source_index'],clip=s['clip'],current_frame15_range=frames,
             current_record_indices=s['record_indices'],E9_six_source_match=bool(match),overlap_frame15=overlap,
             E9_later_four_source_match=s['clip'] in later_names,v5A_val_catalog_match=s['clip'] in val_names))
    choice=next(x for x in rows if x['E9_six_source_match']);assert choice['source_index']==6 and choice['overlap_frame15']==[100,160]
    source=next(c for c in historical['sources'] if c['clip']==choice['clip']);assert source['window_indices'][:4]==choice['current_record_indices']
    position=ready['spec']['clips'].index(choice['clip']);assert position==1
    assert card['identity']['coordinate_schema']=='principal141+facial51'
    source_root=Path(summary['inputs']['e169_runtime_completion']['path']).parent
    archive_b=runtime['inventory']['normalized_outputs.npz'];archive_path=(source_root/'normalized_outputs.npz').as_posix();archive_stat=stat_artifact(archive_path)
    assert archive_stat['bytes']==archive_b['bytes']
    old_input=next(g['input_bank'] for g in card['groups'] if g['group']=='E149');assert stat_artifact(old_input['path'])['bytes']==old_input['bytes']
    archive_bound=dict(path=archive_path,bytes=archive_b['bytes'],sha256=archive_b['sha256'])
    raw_bvh=next(p for p in source['sha256'] if p.endswith('.bvh'));current_motion=old['audio_inventory'][6]['assets']['motion_path']
    assert current_motion['path'].replace('\\','/').lstrip('./')==raw_bvh.replace('\\','/').lstrip('./')
    geometry_plan_path='logs/c010_all_pair_layout_audit_retry1_20261021/integration_plan_v1.json'
    geometry_plan=read(geometry_plan_path);inputs.append(bind(geometry_plan_path))
    normalized_motion=current_motion['path'].replace('\\','/').lstrip('./')
    bound_motion=next(b for b in geometry_plan['input_bindings'] if b['path'].replace('\\','/').lstrip('./')==normalized_motion)
    assert bound_motion['sha256']==source['sha256'][raw_bvh]
    current_config=read('logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json')['configuration']
    config_path='checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/local_config.json';cfg=read(config_path);inputs+=[bind(config_path),bind('logs/e579_matched_recipe_pilot_protocol_20261020/pilot_x0_definition_v1.json')]
    assert current_config['axis_angle_stats_id']==cfg['axis_angle_stats_id'] and current_config['axis_angle_convention']==cfg['axis_angle_convention']
    OUT.mkdir();budget()
    save('inventory_v1.json',dict(status='METADATA_ONLY_ONE_DIRECT_E9_SOURCE_OVERLAP',input_bindings=inputs,current_sources=rows,
        intersections=intersections,scope='Named published E9 six-source and later four-source cohorts, plus current v5-A val catalog supporting published100-window validation. Not exhaustive historical checkpoint-output search.',
        selected_source=choice,selection_rule='Unique exact source and physical interval intersection, chosen before reading arrays or quality values.',
        old_output_archive_metadata_binding=archive_bound,old_archive_stat=archive_stat,old_output_payload_read=False,old_archive_raw_SHA_verified_this_run=False,
        source_BVH_path_and_historical_SHA_metadata_match=True,first_four_cache_record_indices_match=True,
        statistics_ID_matches=True,statistics_arrays_bitwise_compared_this_run=False,
        nominal_seeds_same=[144123,244123],actual_noise_draws_matched=False,
        RNG_boundary='E169 batch2 position1 versus current batch8 position6; identical nominal seeds do not establish matched random tensors or numerical kernels.',
        v5A_limit='Published validation job uses val cache, whose current52-clip metadata catalog has no current8 train clips. No claim about all other historical v5-A outputs.',
        model_loads=0,prediction_arrays_loaded=0,checkpoint_reads=0,new_model_calls=0,new_updates=0,render_calls=0,sealed_holdout_outputs_read=False,
        elapsed_seconds=time.monotonic()-START,RSS_bytes=psutil.Process().memory_info().rss))
    save('selected_existing_E9_comparison_plan_v1.json',dict(status='FROZEN_CPU_EXISTING_OUTPUT_COMPARISON_ONLY',
        selection_binding=bind(NS+'/inventory_v1.json'),source_index=6,clip=choice['clip'],physical_frames15=[100,160],frames=60,fps=15,
        old_archive_binding=archive_bound,old_input_bank_binding=old_input,old_output_key='step_50',old_output_expected_shape=[2,2,16,34,192],
        old_seed_axis_order=[144123,244123],old_source_batch_position=1,old_window_indices=[0,1,2,3],
        commit_slices=[[0,30],[20,30],[20,30],[20,30]],current_source_batch_position=6,
        current_capture_bindings=old['captures'],current_stats_binding=old['stats_binding'],current_generation_bank_binding=read('logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json')['banks']['monitor_generation'],
        comparison='Existing two E9 outputs vs same-source reference and current three recipes/two seeds, descriptive only.',
        required_preconditions=['Full SHA of selected public NPZ files must match before loading; allow_pickle=False.',
          'Verify same141 axis-angle channels and same51 face order, statistics values, first four Mel/HuBERT/speaker windows.',
          'Verify physical GT rotations within0.001degree identity tolerance and face within1e-6; these are identity tolerances, not quality gates.',
          'Stop and record any input disagreement before interpreting motion metrics.'],
        planned_metrics=['Identical fixed-root original-skeleton head and hand step/reversal/acceleration descriptors.',
                         'Local and global SO(3) angle steps; same60-frame support and seams as current analysis.'],
        causal_training_effect_claim_allowed=False,quality_threshold_or_pass_not_predeclared=True,
        GPU=False,new_generation=False,training=False,weights_loading=False,human_ratings=False,character_rendering=False,sealed_outputs=False,
        CPU_seconds=120,RSS_limit_bytes=512<<20))
    assert not any(k in sys.modules for k in ('numpy','torch','models','trainers'))
    for b in inputs:check(b)
    print(json.dumps(dict(status='METADATA_ONLY_ONE_DIRECT_E9_SOURCE_OVERLAP',selected=choice,old_archive=archive_path,arrays_loaded=0,seconds=time.monotonic()-START)))


if __name__=='__main__':main()
