"""Original five-metric readback plus predeclared strict14-coordinate amplitude guard."""
from pathlib import Path
import numpy as np
from utils.c010_es_owned_process import require,file_binding,bounded_json
from utils.c010_range_finite_readback_v1 import run as core_readback,read
from utils.c010_native_arm_amplitude_v1 import measure,classify,combine


def run(p,root):
    root=Path(root);core=core_readback(p,root)
    # core_readback already requires all three complete own-history captures,
    # source states, exact baseline, raw noise and protected values before GT.
    motions={};bindings=[]
    for point in p['points']:
        m=read(root/point/'capture_manifest_v1.json');b=m['arrays_binding']
        require(file_binding(b['path'])==b,'Same complete captures for additional native guard')
        with np.load(b['path'],allow_pickle=False) as z:motions[point]=z['candidate_committed'].copy()
        bindings.append(b)
    b=p['target_archive_binding'];require(file_binding(b['path'])==b,'Same archived TRAIN target/statistics')
    with np.load(b['path'],allow_pickle=False) as z:target=z['target'].copy();mean=z['mean'].copy();std=z['std'].copy()
    rows=measure(motions,target,mean,std);native=classify(rows);joint=combine(core,native)
    bounded_json(root/'native_amplitude_readback_v1.json',dict(status='ALL14_NATIVE_ARM_AMPLITUDE_READINGS_COMPLETE',rows=rows,native_decision=native,
        original_legacy_amplitude_function_reused=True,extra_cached_TRAIN_target_archive_parses=1,
        new_model_calls=0,AD=0,committed_updates=0,original_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        source_bindings=[file_binding(__file__),b]+bindings))
    bounded_json(root/'combined_readback_v1.json',dict(**joint,source_bindings=[file_binding(root/'CPU_readback_v1.json'),file_binding(root/'native_amplitude_readback_v1.json')],
        projected_direction_binding=p['projected_direction_binding'],finite_radius=1/1024,coefficient_or_radius_search=False))
    return joint
