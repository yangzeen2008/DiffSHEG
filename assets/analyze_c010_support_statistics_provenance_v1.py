"""Statistic lineage and scalar nonidentifiability only; no array loads."""
import ast
import datetime
from fractions import Fraction as F
import hashlib
import io
import json
from pathlib import Path
import time
import traceback
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_support_statistics_provenance_CPU_20261108_v1'
PREV=ROOT/'logs/c010_terminal_rule_reference_CPU_20261108_v1'
START=time.perf_counter()

def binding(p):
    b=p.read_bytes();return dict(path=str(p.relative_to(ROOT)),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def encode(v):
    if isinstance(v,F):return dict(exact=str(v),approximate=float(v))
    if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [encode(x) for x in v]
    return v
def write(name,v):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:json.dump(encode(v),f,ensure_ascii=False,indent=2);f.write('\n')
def select(text,names):
    tree=ast.parse(text)
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    return [dict(name=n.name,line=n.lineno,end_line=n.end_lineno,source=ast.get_source_segment(text,n),
        ast_sha256=hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()) for n in nodes]

def main():
    OUT.mkdir(exist_ok=False)
    final=json.loads((PREV/'final_state.json').read_text(encoding='utf-8'))
    qp=PREV/'next_support_statistics_question.json'
    qb=next(b for b in final['files'] if b['path'].replace('\\','/')==str(qp.relative_to(ROOT)).replace('\\','/'))
    assert binding(qp)==qb
    dp=ROOT/'logs/c010_antithetic_full_pair_execution_CPU_20261107_v1/definition_v1.json'
    spec=json.loads(dp.read_text(encoding='utf-8'))['training_definition']['backend_spec']
    raw_bound={}
    for name in ('original_config','original_protocol','source_archive'):
        b=spec[name];raw=Path(b['path']).read_bytes()
        assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256'];raw_bound[name]=raw
    protocol=json.loads(raw_bound['original_protocol'])
    archive_evidence=[]
    with zipfile.ZipFile(io.BytesIO(raw_bound['source_archive'])) as z:
        producer_in_archive='preprocess_beat.py' in z.namelist()
        assert not producer_in_archive
        for member,names in {
            'datasets/beat.py':('_configure_motion_statistics','normalize_pose'),
            'utils/rotation_contract.py':('axis_angle_stats_identity','write_axis_angle_stats_manifest','validate_axis_angle_stats'),
        }.items():
            raw=z.read(member);assert hashlib.sha256(raw).hexdigest()==protocol['source_hashes'][member]
            archive_evidence.append(dict(member=member,sha256=hashlib.sha256(raw).hexdigest(),functions=select(raw.decode('utf-8'),names)))
        raw=z.read('utils/cache_versions.py');assert hashlib.sha256(raw).hexdigest()==protocol['source_hashes']['utils/cache_versions.py']
        floor=next(n.value.value for n in ast.parse(raw.decode()).body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='MOTION_STD_FLOOR' for t in n.targets))
        assert floor==.01
    producer=ROOT/'preprocess_beat.py';text=producer.read_text(encoding='utf-8');tree=ast.parse(text)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='welford_finalize')
    replacement=next(n for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) for t in n.targets))
    predicate=replacement.targets[0].slice
    assert ast.unparse(predicate)=='std < 1e-05' and replacement.value.value==1.0
    threshold=F(str(predicate.comparators[0].value));unit=F(str(replacement.value.value))
    compute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compute_stats')
    saves=[n for n in ast.walk(compute) if isinstance(n,ast.Call) and ast.unparse(n.func)=='np.save']
    saved_arguments=[ast.unparse(n.args[1]) for n in saves]
    assert set(saved_arguments)=={'bvh_mean','bvh_std','face_mean','face_std','aa_mean','aa_std'}
    assert 'preprocess_beat.py' not in protocol['source_hashes']
    # Same count=2 and mean=0; M2=sample variance, with feasible symmetric scalar rows.
    witnesses=[]
    for label,s in [('zero',F(0)),('tiny_positive',F(1,10**6)),('true_unit',F(1))]:
        saved=unit if s<threshold else s
        assert saved==1
        witnesses.append(dict(case=label,count=2,mean=0,M2=s*s,raw_sample_std=s,saved_std=saved,
            feasible_scalar_rows='(-s/sqrt(2), +s/sqrt(2)); all zero when s=0'))
    manifest_path=ROOT/'logs/c010_lan_offline_delivery_20261107_v1/normalization_sidecar_manifest.json'
    migration=json.loads(manifest_path.read_text(encoding='utf-8'))
    assert len(migration['files'])==8 and migration['total_bytes']==420971
    metadata=[]
    for name in ('axis_angle_stats_manifest.json','temporal_alignment_manifest.json'):
        b=next(b for b in migration['files'] if b['path'].endswith('/'+name));p=ROOT/b['path'];raw=p.read_bytes()
        assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
        v=json.loads(raw)
        metadata.append(dict(path=b['path'],bytes=b['bytes'],sha256=b['sha256'],top_level_keys=list(v)))
        if name=='axis_angle_stats_manifest.json':
            assert set(v)=={'axis_angle_convention','files'}
            assert set(v['files'])=={'axis_angle_mean.npy','axis_angle_std.npy'}
    write('source_provenance.json',dict(consumer_frozen_sources=archive_evidence,consumer_floor=floor,
        current_producer=binding(producer),current_producer_functions=select(text,('welford_update','welford_finalize','compute_stats')),
        producer_in_frozen_archive=False,producer_in_original_protocol=False,
        lineage_limit='Current producer code is a mechanism witness, not a certified historical generator of the exact E9 sidecars.',
        persisted_current_producer_values=saved_arguments,metadata=metadata,original_sidecar_metadata=migration))
    result=dict(status='COMPLETE_SMALL_STATISTICS_RAW_VARIANCE_UNIDENTIFIED_NO_REMOTE_READBACK',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        current_producer_map='sqrt(M2/max(count-1,1)); any std < 1e-5 replaced by 1; mean/std converted to float32; only mean/std saved',
        scalar_collisions=witnesses,consumer_floor=F(1,100),
        two_distinct_processing_steps='Producer replacement to 1 differs from consumer maximum(std, .01); the latter cannot recover erased values.',
        identity_limit='Existing axis manifest authenticates convention and two saved file hashes only, not raw M2/count, replacement mask or the producer version.',
        actual_raw_zero_count='UNKNOWN',actual_tiny_positive_count='UNKNOWN',actual_unit_replacement_indices='UNKNOWN',
        empirical_or_population_rank='NOT_ESTABLISHED',
        decision='No remote numeric read: the candidate missing raw zero/tiny/replacement evidence is not supplied by the small identity files. Do not repeat unit-axis counts or scan the cache.',
        decision_limit='Nonunit saved values could describe some scales, but cannot certify conditional full rank or reconstruct ambiguous unit entries; no such new numerical claim is made.',
        remote_readback_launched=False,remote_cpu_budget_consumed_seconds=0,unused_remote_ceiling_closed=True,
        model_calls=0,array_reads=0,random_draws=0,VJP=0,updates=0,remote_roles=0,quality_measurements_added=0,
        input_bindings=[binding(qp),binding(dp),binding(manifest_path),binding(producer)]+
            [binding(Path(spec[k]['path'])) for k in ('original_config','original_protocol','source_archive')]+
            [binding(ROOT/x['path']) for x in metadata],
        source_binding=binding(Path(__file__)),scalar_elapsed_seconds=time.perf_counter()-START)
    write('result.json',result)
    print(json.dumps(dict(status=result['status'],scalar_collision_cases=len(witnesses),producer_bound_to_E9=False,
        remote_readback=False,array_reads=0,elapsed=result['scalar_elapsed_seconds'])))

if __name__=='__main__':
    try:main()
    except BaseException:
        if OUT.exists():
            with (OUT/'STOP.txt').open('x',encoding='utf-8') as f:f.write(traceback.format_exc())
        raise
