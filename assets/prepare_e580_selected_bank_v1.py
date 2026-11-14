"""Freeze the416-record allowlist and actual STOP/deadline CPU lifecycle."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e580_selected_bank_v1 as p
from assets.build_e580_selected_bank_executor_v1 import build
SOURCE='assets/prepare_e580_selected_bank_v1.py'
PREV='logs/e579_matched_recipe_pilot_protocol_20261020'
CACHE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'


def main():
    p.c.framework_free();scope_path=PREV+'/next_CPU_minimal_selected_bank_and_paired_driver_scope_v1.json';scope=p.read(scope_path)
    for b in scope['input_bindings']:p.check(b)
    protocol=p.read(PREV+'/one_matched_existing_condition_recipe_pilot_protocol_v1.json')
    for b in protocol['input_bindings']:p.check(b)
    selection=protocol['data_binding'];data=p.read(selection['path']);indices=sorted(i for r in data['source_selection'] for i in r['window_indices'])
    p.c.require(len(indices)==len(set(indices))==416 and not data['reserved_or_check_clip_overlap'],'Original416-record selection')
    inventory=p.read(data['cache_inventory_binding']['path']);rows={r['path']:r for r in inventory['files']}
    raw=[];stats=[]
    for item,key in zip(data['statistics_expected_metadata'],('aa_mean','aa_std','face_mean','face_std')):
        b=dict(path=item['path'],bytes=item['bytes'],sha256=item['expected_sha256']);p.check(b);raw.append(b);stats.append(dict(key=key,binding=b))
    for index in indices:
        rel='train/aud_feat_cache/hubert_large_ls960_ft/{:05}.npy'.format(index);old=rows[rel]
        # The actual scoped worker checks these selected content hashes while exporting.
        raw.append(dict(path='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/'+rel,bytes=old['bytes'],sha256=old['sha256']))
    p.c.require((ROOT/p.SOURCE).read_text('utf8')==build(),'Exact original CPU lifecycle')
    sources=[SOURCE,p.SOURCE,'assets/build_e580_selected_bank_executor_v1.py','assets/worker_e580_selected_bank_body_v1.py',
        'datasets/beat.py','utils/audio_conditioning.py','assets/worker_platform_cache_e390_v1.py']
    for source in sources:compile((ROOT/source).read_text('utf8'),source,'exec')
    env=p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    platform=p.bind('logs/e433_saved_output_proxy_preparation_20261019/platform_metadata_v1.json')
    (ROOT/p.PREP).mkdir(exist_ok=False);p.test_guard('STOP',p.read(env['path']));p.test_guard('DEADLINE',p.read(env['path']))
    inputs=[p.bind(scope_path)]+scope['input_bindings']+protocol['input_bindings']+[selection,env,platform]+[p.bind(x) for x in sources]
    plan=p.save(ROOT/p.PREP,'selected_bank_export_plan_v1.json',dict(status='READY_ONE_CPU_SELECTED_BANK_EXPORT',input_bindings=inputs,
        selection_binding=selection,pilot_definition_binding=protocol['variant_bindings'][0],
        raw_npy_bindings=raw,statistic_files=stats,hubert_directory=CACHE+'/aud_feat_cache/hubert_large_ls960_ft',lmdb_directory=CACHE+'/bvh_rot_cache_len34_stride10',
        environment_binding=env,platform_binding=platform,owner_seconds=120,worker_seconds=90,worker_RSS_bytes=2<<30,
        new_model_calls=0,new_GPU_calls=0,optimizer_updates=0))
    p.save(ROOT/p.PREP,'ready_selected_bank_export_scope_v1.json',dict(plan_binding=plan,input_bindings=[plan]+inputs,maximum_attempts=1))
    print(json.dumps(dict(status='PASS_E580_EXPORT_PREFLIGHT',selected_records=416,statistics_content_hashes=4,actual_guards_closed=2,new_model_calls=0)))


if __name__=='__main__':main()
