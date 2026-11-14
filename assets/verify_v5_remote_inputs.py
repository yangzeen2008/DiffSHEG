"""Read-only hash audit of the E140 staged code, parent and existing full cache."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    started = time.perf_counter()
    source = json.loads((ROOT/'remote_bundle_manifest.json').read_text())
    source.update(json.loads((ROOT/'remote_overlay_manifest.json').read_text()))
    for relative, expected in source.items():
        assert digest(ROOT/relative) == expected, relative
    parent=ROOT/'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
    assert digest(parent)=='7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
    inventory_path=ROOT/'bvh_output/root_motion_validation/local_v5_probe/full_cache_inventory.json'
    inventory=json.loads(inventory_path.read_text())
    cache=ROOT/'data/BEAT/beat_cache'/inventory['cache']
    def check(row):
        path=cache/row['path']
        assert path.stat().st_size==row['bytes'], row['path']
        assert digest(path)==row['sha256'], row['path']
        return row['bytes']
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        sizes=list(pool.map(check,inventory['files']))
    result={'status':'PASS_HASH_VERIFIED', 'source_files':len(source),
        'cache_files':len(sizes), 'cache_bytes':sum(sizes),
        'cache_inventory_sha256':digest(inventory_path),'parent_sha256':digest(parent),
        'seconds':time.perf_counter()-started,'model_calls':0,'optimizer_updates':0,
        'sealed_outputs_read':False,'cache_mutated':False}
    (ROOT/'remote_input_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
