"""Prepare two parameter-block intervention bundles; no execution entry point.

CPU snapshot deserialization only. Mixed components are not trained endpoints.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import file_binding,bounded_json,require
TRAIN=ROOT/'logs/c010_W32_plus512_pinned_real_20261025T175845Z'
QUALITY=ROOT/'logs/c010_W544_quality_real_20261025T181929Z'
OUT=ROOT/'logs/c010_W32_W544_branch_intervention_20261026'
NAMES=('V_DC','V_AC');SHAPES=((24,65),(24,64))
VARIANTS={'DC544_AC32':{'V_DC':544,'V_AC':32},'DC32_AC544':{'V_DC':32,'V_AC':544}}
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def verify(bindings):
    for b in bindings:require(file_binding(b['path'])==b,'Bound source unchanged')
def array_hash(a):
    header=json.dumps(dict(shape=list(a.shape),dtype=a.dtype.str),sort_keys=True).encode('ascii')
    return hashlib.sha256(header+a.tobytes()).hexdigest()
def tree_hash(arrays):
    return hashlib.sha256(json.dumps({k:array_hash(v) for k,v in sorted(arrays.items())},sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def prepare():
    start=time.monotonic()
    h=read(TRAIN/'final_handoff_v1.json');q=read(QUALITY/'enabled_protocol_v1.json');qh=read(QUALITY/'final_handoff_v1.json')
    require(h['status']=='W32_PLUS512_OPERATION_COMPLETE_NOT_QUALITY' and h['actual_updates']==512 and h['published_snapshots']==513,'Complete same-lineage continuation')
    require(qh['status']=='W544_FIXED16_ZERO_UPDATE_QUALITY_COMPLETE' and qh['decision']=='NO_W544_MATCHED_JOINT_SUPPORT_STOP','Original closed full16 quality')
    w=read(TRAIN/'actual_run/worker_result_v1.json');rows={a:next(x for x in w['snapshots'] if x['absolute_step']==a) for a in (32,544)}
    docs=[ROOT/'paper-workbench/records'/name for name in (
        '2026-10-24-c010-CPU-isometry-feasibility.md','2026-10-25-c010-physical-amplitude-coordinate-design.md',
        '2026-10-25-c010-noncommutative-amplitude-decoder.md','2026-10-25-c010-amplitude-target-source-eligibility.md',
        '2026-10-25-c010-c32-whitened-executor-implementation.md','2026-10-26-c010-W544-amplitude-origin.md')]
    bindings=[file_binding(x) for x in (__file__,TRAIN/'final_handoff_v1.json',TRAIN/'actual_run/completion_v2.json',TRAIN/'actual_run/CPU_readback_v2.json',
        TRAIN/'actual_run/worker_result_v1.json',QUALITY/'enabled_protocol_v1.json',QUALITY/'final_handoff_v1.json',
        QUALITY/'actual_run/capture_index_v1.json',QUALITY/'actual_run/paired_metrics_v1.json',
        ROOT/'logs/c010_W544_amplitude_origin_20261026/final_handoff_v1.json',ROOT/'utils/c010_whitened_arm_executor_v3.py')]
    bindings += [row['binding'] for row in rows.values()]+[file_binding(x) for x in docs]
    verify(bindings);OUT.mkdir(exist_ok=False)
    limits=dict(owner_seconds=10860,worker_seconds=10740,watchdog_seconds=10800,CPU_scoring_seconds=120,
        worker_RSS_bytes=8<<30,GPU_allocated_bytes=3<<30,GPU_reserved_bytes=4<<30,minimum_available_host_bytes=12<<30,
        minimum_free_GPU_bytes=6<<30,minimum_free_output_disk_bytes=1<<30,output_bytes=256<<20,log_bytes=32<<20)
    plan=dict(schema='c010_W32_W544_branch_intervention_plan_v1',execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,
        source_bindings=bindings,source_snapshot_rows={str(k):v for k,v in rows.items()},source_lineage=q['endpoint']['lineage'],
        variants=VARIANTS,cases=q['cases'],historical_W32_cases=q['historical_cases'],historical_W544_capture_index_binding=file_binding(QUALITY/'actual_run/capture_index_v1.json'),
        historical_W32_metrics_binding=q['saved_W32_metrics_binding'],historical_W544_metrics_binding=file_binding(QUALITY/'actual_run/paired_metrics_v1.json'),
        distinction='Parameter-block intervention at complete own-rollout endpoint; not old instantaneous field projections, derivative directions, output scaling or GT-driven amplitude repair.',
        hypotheses=['Which block change causes amplitude contraction under own-history generation?','Can one block change retain useful jerk correction without the other block cost?','Is a nonlinear/history-mediated block interaction substantial?'],
        factor_corners={'00':'saved own W32: DC32 AC32','10':'diagnostic DC544 AC32','01':'diagnostic DC32 AC544','11':'saved own W544: DC544 AC544'},
        interaction='For each fixed scalar M, report M11-M10-M01+M00 plus both conditional block effects. No additive-branch causal assumption.',
        causal_scope='Effect of replacing these complete learned parameter blocks at two fixed checkpoints under same noise/support. Not effect of training only one block, direct DC pose attribution, or global architecture causality.',
        parameter_initialization='Exact source bytes copied per named block, no coefficient fitting/interpolation/zeroing, fresh optimizer or moments.',
        history_policy='Independent E9 reference plus each variant own generated history. No borrowed W32/W544 hidden or committed history.',
        identity_policy='Dedicated component-intervention schema. DC source_absolute_step and AC source_absolute_step stored separately; no global trained step32/544 alias or completion spoof.',
        generation_cases=32,logical_fields=51200,AD=0,updates=0,optimizer_instances=0,
        graph_caps=dict(captures=1088,warmup_block_forwards=3264,graph_replay_requests=870400),case_worker_seconds=330,limits=limits,
        budget_basis='32 cases * existing330s cap +120s CPU scoring +60s coordination; not fastest-case extrapolation. Native watchdog/owner caps extend only for cleanup.',
        evaluation='Original16 identity/noise/support, protected168 channels and E9 raw parity; full original joint gate against E9 and W32. Report full/local signed amplitude contraction, physical interior jerk and pose/world/finger costs.',
        label_policy='Generate and exit all32 cases before any new label access. One shared CPU scorer may load each of16 already-opened labels once and measure both hybrids. No sealed holdout or new source/seed selection.',
        decision_rules=[
            'If AC544-only preserves useful jerk reduction and all original amplitude/local costs versus W32, it supports retaining AC change for this diagnostic support; it does not admit training or promotion.',
            'If the full original joint gate fails, preserve STOP even if a hybrid is better than W544. Necessary5% correction norm and original5% quality improvements stay unchanged.',
            'If both hybrids fail or interaction is substantial, do not declare DC the cause or freeze it automatically; no step/LR/weight sweep follows.',
            'Even a passing fixed hybrid is not evidence that AC-only or DC-only training would follow the same path. Such a training claim requires a later separate actual learning intervention.'],
        execution_not_implemented=True,actual_model_calls=0,new_AD=0,new_updates=0,label_payload_reads=0,
        no_automatic_retry=True,no_automatic_training=True,default_promotion=False,queued_actions=[])
    bounded_json(OUT/'disabled_plan_v1.json',plan)
    import numpy as np
    import psutil
    import torch
    # No component/optimizer/model imports. Serialized source moments are discarded.
    source={};lineage=None
    for a,row in rows.items():
        value=torch.load(row['binding']['path'],map_location='cpu',weights_only=True)
        require(value['schema']=='c010_W32_extension_Adam_snapshot_v1' and value['absolute_step']==a and value['relative_step']==a-32
            and value['origin']=='prospective_learning' and value['scheme']=='fresh_symmetric_whitened'
            and value['source_endpoint_binding']==row['source_endpoint_binding'] and value['lineage']==plan['source_lineage'],'Exact complete own-source snapshot')
        arrays={}
        for name,shape in zip(NAMES,SHAPES):
            v=value['new_parameters'][name];require(v.dtype==torch.float32 and v.device.type=='cpu' and tuple(v.shape)==shape and torch.isfinite(v).all(),'Finite CPU source block')
            arrays[name]=v.detach().contiguous().numpy().copy()
        require(tree_hash(arrays)==row['new_parameter_sha256'],'Source parameter state matches full training receipt');source[a]=arrays
        del value
    require(all(not np.array_equal(source[32][n],source[544][n]) for n in NAMES),'Both learned blocks changed; no vacuous intervention')
    artifacts=[]
    for variant,origins in VARIANTS.items():
        arrays={name:source[absolute][name].copy() for name,absolute in origins.items()};path=OUT/(variant+'.npz')
        with path.open('xb') as stream:np.savez_compressed(stream,**arrays)
        artifact=dict(schema='c010_diagnostic_parameter_block_intervention_v1',origin='diagnostic_component_substitution_not_training',variant=variant,
            trained_endpoint=False,parameter_count=3096,arrays_binding=file_binding(path),parameter_sha256=tree_hash(arrays),source_lineage=plan['source_lineage'],
            components={name:dict(source_absolute_step=a,source_snapshot_binding=rows[a]['binding'],source_array_sha256=array_hash(source[a][name])) for name,a in origins.items()},
            contains_optimizer=False,contains_global_training_step=False,AD=0,updates=0,quality_evaluated=False,default_promotion=False)
        bounded_json(OUT/(variant+'_manifest_v1.json'),artifact);artifacts.append(dict(variant=variant,manifest_binding=file_binding(OUT/(variant+'_manifest_v1.json')),arrays_binding=artifact['arrays_binding']))
    verify(bindings)
    require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU-only snapshot extraction')
    elapsed=time.monotonic()-start;rss=psutil.Process().memory_info().rss;require(elapsed<60 and rss<2<<30 and sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<32<<20,'Small preparation budget')
    bounded_json(OUT/'materialization_receipt_v1.json',dict(schema='c010_branch_intervention_materialization_v1',status='TWO_EXACT_DIAGNOSTIC_BLOCK_MIXES_PREPARED_NO_MODEL_EXECUTION',
        plan_binding=file_binding(OUT/'disabled_plan_v1.json'),artifacts=artifacts,
        source_block_sha256={str(a):{name:array_hash(x) for name,x in arrays.items()} for a,arrays in source.items()},
        source_parameter_sha256={str(a):tree_hash(arrays) for a,arrays in source.items()},
        DC_parameter_displacement_L2=float(np.linalg.norm(source[544]['V_DC'].astype(np.float64)-source[32]['V_DC'].astype(np.float64))),
        AC_parameter_displacement_L2=float(np.linalg.norm(source[544]['V_AC'].astype(np.float64)-source[32]['V_AC'].astype(np.float64))),
        CPU_seconds=elapsed,sampled_RSS_bytes=rss,diagnostic_parameter_bundles=2,actual_model_calls=0,AD=0,optimizer_instances=0,updates=0,label_payload_reads=0,queued_actions=[]))
    print('TWO_EXACT_DIAGNOSTIC_BLOCK_MIXES_PREPARED_NO_MODEL_EXECUTION')


def audit():
    import numpy as np
    p=read(OUT/'disabled_plan_v1.json');r=read(OUT/'materialization_receipt_v1.json');verify(p['source_bindings']+[r['plan_binding']])
    require(all(p[k] is False for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')) and p['execution_not_implemented'] and p['queued_actions']==[],'Disabled preparation only')
    count=0
    for row in r['artifacts']:
        verify([row['manifest_binding'],row['arrays_binding']]);m=read(row['manifest_binding']['path'])
        require(m['schema']=='c010_diagnostic_parameter_block_intervention_v1' and m['trained_endpoint'] is False
            and m['contains_optimizer'] is m['contains_global_training_step'] is False and 'absolute_step' not in m,'Not a mixed Adam/trained endpoint')
        with np.load(row['arrays_binding']['path'],allow_pickle=False) as z:
            require(set(z.files)==set(NAMES),'Only the two parameter arrays, no hidden optimizer/counter')
            arrays={name:z[name].copy() for name in NAMES}
            for name,shape in zip(NAMES,SHAPES):
                c=m['components'][name];expected=p['variants'][row['variant']][name]
                require(c['source_absolute_step']==expected and c['source_snapshot_binding']==p['source_snapshot_rows'][str(expected)]['binding']
                    and array_hash(arrays[name])==c['source_array_sha256']==r['source_block_sha256'][str(expected)][name]
                    and arrays[name].shape==shape and arrays[name].dtype==np.float32,'Exact named mixed block source/dtype/shape');count+=1
            require(tree_hash(arrays)==m['parameter_sha256'] and all(m['parameter_sha256']!=v for v in r['source_parameter_sha256'].values()),'Two genuine source-specific component interventions')
    require(count==4 and 'torch' not in sys.modules,'Array-only independent block readback')
    defaults={}
    for path in (ROOT/'logs/c010_W32_pinned_resource_adapter_v6_20261026/disabled_protocol_v6.json',ROOT/'logs/c010_W544_quality_runtime_20261026/disabled_protocol_v1.json'):
        x=read(path);require(all(x[k] is False for k in ('execution_enabled','execution_ready','training_authorized','parameter_updates_permitted')),'Existing defaults remain closed');defaults[str(path)]=file_binding(path)
    bounded_json(OUT/'final_handoff_v1.json',dict(schema='c010_branch_intervention_preparation_handoff_v1',status='NEW_PARAMETER_BLOCK_INTERVENTION_PREPARED_NOT_RUN',
        block_source_readback_checks=count,diagnostic_parameter_bundles=2,actual_model_calls=0,AD=0,optimizer_instances=0,updates=0,label_payload_reads=0,
        effect_on_amplitude_or_jerk_evaluated=False,execution_implemented=False,training_authorized=False,queued_actions=[],disabled_defaults=defaults,
        bindings=[file_binding(OUT/'disabled_plan_v1.json'),file_binding(OUT/'materialization_receipt_v1.json')]+[b for row in r['artifacts'] for b in (row['manifest_binding'],row['arrays_binding'])],
        next_step='Implement a dedicated component-intervention raw identity/restore/scoring route, then one separately scoped fixed32 zero-update generation. Never run these as W544/W32 trained endpoints or restart learning.'))
    print('NEW_PARAMETER_BLOCK_INTERVENTION_PREPARED_NOT_RUN; four exact source-block readbacks')


if __name__=='__main__':
    parser=argparse.ArgumentParser();g=parser.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--audit',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    else:audit()
