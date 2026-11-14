"""Only affected actual Windows metadata scan; no fake process suite rerun."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets.c010_antithetic_full_owner_controls_v1 import FamilyQuota


def rejected(fn):
    try:fn()
    except RuntimeError:return
    raise AssertionError('Expected hardlink STOP')


def main():
    out=ROOT/'logs/c010_antithetic_full_owner_metadata_delta_CPU_20261107_v1'
    out.mkdir(exist_ok=False)
    for name,raw in [('TRAIN_I/control.txt',b'I'),('TRAIN_AT/control.txt',b'AT'),('evaluation/control.txt',b'EVAL')]:
        p=out/name;p.parent.mkdir();p.write_bytes(raw)
    q=FamilyQuota(out);assert q.scan()==7
    rows=q._inventory()
    assert len(rows)==3 and all(row['inode']>0 and row['nlink']==1 for row in rows)
    source=out/'tiny_publication.txt.partial';target=out/'tiny_publication.txt'
    source.write_bytes(b'CPU control text, no scientific data');os.link(source,target)
    assert source.lstat().st_nlink==2
    assert q.scan()==7+2*source.stat().st_size
    wrong=out/'nonpublication_alias.txt';os.link(source,wrong)
    assert source.lstat().st_nlink==3
    rejected(q.scan);assert q.stopped
    rejected(q.scan)
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    result=dict(status='PASS_AFFECTED_ACTUAL_METADATA_SCAN_AND_LINK_DELTA_ONLY',new_control_groups=1,
        original_first_seven_owner_controls_rerun=False,actual_Path_lstat_fields_verified=True,
        both_training_and_evaluation_bytes_counted=True,exact_temporary_publication_pair_counted_twice=True,
        third_hardlink_STOP_is_terminal=True,files_are_tiny_control_text_only=True,
        native_overshoot_prevented_or_disk_reserved=False,processes_launched=0,model_calls=0,updates=0,
        generation=0,quality_scores=0,Torch_imported=False,NumPy_imported=False,GPU_queries=0)
    with (out/'result_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
