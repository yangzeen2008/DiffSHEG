"""Fixed original ES readout on existing E9/C32/E32 two-seed captures."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

RUN=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
OUT=ROOT/'logs/c010_E32_saved_development_ES_CPU_20261026'


def read(p):
    p=Path(p);require(p.stat().st_size<8<<20,'Bounded metadata');return json.loads(p.read_text('utf8'))


def freeze():
    require(not OUT.exists(),'New fixed all-source readout, no sweep')
    q=read(RUN/'enabled_quality_protocol_v2.json');learning=read(RUN/'enabled_learning_protocol_v2.json')
    cases=read(RUN/'quality_actual/capture_index_v1.json')['cases'];controls=read(q['C32_index_binding']['path'])['cases']
    require(read(RUN/'quality_actual/completion_v1.json')['resources_closed'],'Original completed16')
    require(controls==q['C32_cases'] and len(cases)==len(controls)==16,'Both full fixed16 families')
    train={r['clip'] for r in learning['data']['train']};dev=[r['clip'] for r in q['data']['development']]
    require(len(dev)==len(set(dev))==8 and not train.intersection(dev),'Four update clips distinct from eight development clips')
    groups=[];bindings=[]
    for row in q['data']['development']:
        own=sorted([r for r in cases if r['identity']['clip']==row['clip']],key=lambda x:x['identity']['seed'])
        con=sorted([r for r in controls if r['identity']['clip']==row['clip']],key=lambda x:x['identity']['seed'])
        require([r['identity']['seed'] for r in own]==[1234,4321] and [r['identity'] for r in own]==[r['identity'] for r in con],'Exact same two seeds and source conditions')
        labels=[b for b in row['label_bindings_copied_from_manifest'] if b['identity']==own[0]['identity']]
        require(len(labels)==1,'One exposed parsed label per source')
        groups.append(dict(identity={k:v for k,v in own[0]['identity'].items() if k!='seed'},E32=own,C32=con,label_binding=labels[0]))
        bindings += [r[k] for r in own+con for k in ('arrays_binding','component_manifest_binding')]+labels
    paths=[Path(__file__),RUN/'enabled_quality_protocol_v2.json',RUN/'enabled_learning_protocol_v2.json',RUN/'quality_actual/capture_index_v1.json',
        RUN/'quality_actual/completion_v1.json',RUN/'quality_actual/paired_metrics_v1.json',
        ROOT/'utils/c010_conditional_energy_score.py',ROOT/'utils/c010_conditional_endpoint_pair.py',ROOT/'datasets/rotation_converter.py',
        ROOT/'datasets/beat_bvh_layout.py',ROOT/'utils/c010_es_control_evaluation.py',ROOT/'utils/c010_es_bound_inputs.py']
    bindings += [file_binding(p) for p in paths]+list(q['stats'].values())+[q['C32_index_binding'],q['C32_metrics_binding']]
    bindings=list({b['path']:b for b in bindings}.values())
    for b in bindings:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Frozen saved input')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(schema='c010_saved_development_ES_readout_v1',groups=groups,inputs=bindings,stats=q['stats'],
        train_clips=sorted(train),development_clips=dev,pair_seeds=[1234,4321],variants=['E9','C32','E32'],
        score='Original matrix-distance ES: (d1_target+d2_target-d1_d2)/2; exact original sqrt(2*60*8) scale, no new kernel/weight.',
        aggregation='Eight clip readouts equally weighted; one draw pair and one paired target per clip. Four shared speakers; no independent validation.',
        CPU_seconds=180,RSS_bytes=2<<30,output_bytes=16<<20,expected_parsed_label_reads=8,real_model_calls=0,new_sampling=0,AD=0,updates=0,
        comparison_resolution=1e-6,geometry_FP64_atol=1e-10,geometry_FP32_atol=2e-6,
        previous_reference_history_candidate_STOP_retained=True,quality_gate_unchanged=True,queued_actions=[]))
    print('ALL8_SAVED_PAIR_ES_FROZEN_BEFORE_LABELS')


def analyze():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    import numpy as np
    import torch
    import psutil
    from scipy.spatial.transform import Rotation
    from utils.c010_conditional_energy_score import conditional_energy_score,ConditionalPairDeclaration,ARM_ORDER,EMBEDDING_SCALE
    from utils.c010_conditional_endpoint_pair import physical_arm_rotations,_physical_helpers
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_es_control_evaluation import _core
    p=read(OUT/'frozen_plan_v1.json');q=read(RUN/'enabled_quality_protocol_v2.json')
    torch.set_num_threads(1);torch.set_grad_enabled(False);peak=0
    def check():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss);require(time.monotonic()-start<p['CPU_seconds'] and peak<p['RSS_bytes'],'Fixed CPU bounds')
    def unchanged():
        for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'Retained source')
    unchanged();reader=BoundInputs(q,check_budget=check,read_receipt=lambda r:None)
    es_metrics=read(RUN/'quality_actual/paired_metrics_v1.json')['cases'];cs_metrics=read(q['C32_metrics_binding']['path'])['cases']
    old_maps={name:{(r['clip'],r['seed']):r for r in rows} for name,rows in [('E32',es_metrics),('C32',cs_metrics)]}
    indices,_=_physical_helpers();rows=[];geometry_errors=[];label_count=0
    for group in p['groups']:
        check();draws={name:[] for name in p['variants']};manifests={name:[] for name in ('C32','E32')}
        for ordinal in range(2):
            for name in ('E32','C32'):
                case=group[name][ordinal];manifest=read(case['component_manifest_binding']['path']);manifests[name].append(manifest)
                require(manifest['status']=='COMPLETE_ZERO_UPDATE_CAPTURE' and manifest['optimizer_updates']==manifest['backward_calls']==0,'Archived complete immutable capture')
                with np.load(case['arrays_binding']['path'],allow_pickle=False) as z:
                    value=z['candidate_committed'].copy();reference=z['reference_committed'].copy()
                require(value.shape==reference.shape==(1,60,192),'Original unique60 trajectory shape')
                if name=='E32':draws['E9'].append(reference)
                else:require(reference.dtype==draws['E9'][ordinal].dtype and reference.tobytes()==draws['E9'][ordinal].tobytes(),'Same actual E9 reference bytes across families')
                draws[name].append(value)
                metric=old_maps[name][group['identity']['clip'],case['identity']['seed']]
                require(metric['candidate']['conditions_sha256']==manifest['conditions_sha256'] and metric['candidate']['noise_sha256']==manifest['noise_sha256'],'Old conditions/noise score linkage')
        a,b=manifests['E32'];require(a['conditions_sha256']==b['conditions_sha256'] and a['noise_sha256']!=b['noise_sha256'],'Same condition, two distinct archived noise draws')
        require(all(manifests['C32'][i]['conditions_sha256']==manifests['E32'][i]['conditions_sha256'] and manifests['C32'][i]['noise_sha256']==manifests['E32'][i]['noise_sha256'] for i in (0,1)),'Matched cross-family pairs')
        clip=group['identity']['clip'];target_hashes={old_maps[n][clip,s]['candidate']['target_sha256'] for n in ('C32','E32') for s in p['pair_seeds']}
        require(len(target_hashes)==1,'Original same target across both seeds/families')
        label=reader.development_label(group['E32'][0]['identity']);label_count+=1
        require(label_count==reader.payload_reads,'Count each parsed label once')
        stats=label['statistics'];mean=np.asarray(stats['aa_mean'],dtype=np.float64);std=np.maximum(np.asarray(stats['aa_std'],dtype=np.float64),.01)
        require(np.array_equal(mean,np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)) and
                np.array_equal(std,np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)),'Same original AA statistics')
        target=np.asarray(label['target'],dtype=np.float64)[None]
        def scipy_rotation(x):
            aa=(x[...,:141].astype(np.float64)*std+mean).reshape(1,60,47,3)[:,:,indices,:]
            return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(1,60,8,3,3)
        observed=scipy_rotation(target)
        result={}
        for name in p['variants']:
            declaration=ConditionalPairDeclaration((clip,)*3,('saved_seed_1234','saved_seed_4321'))
            by_dtype={}
            for dtype,key in [(torch.float64,'FP64'),(torch.float32,'FP32')]:
                tensors=[physical_arm_rotations(torch.as_tensor(x,dtype=dtype),stats['aa_mean'],stats['aa_std']) for x in (*draws[name],target)]
                terms=conditional_energy_score(*tensors,declaration=declaration,differentiable=False)
                by_dtype[key]={field:float(getattr(terms,field)) for field in ('score','attraction','repulsion','distance_x1_target','distance_x2_target','distance_x1_x2')}
            rotations=[scipy_rotation(x) for x in draws[name]]
            def distance(x,y):return math.sqrt(math.fsum(float(v*v) for v in ((x-y)/EMBEDDING_SCALE).ravel()))
            d1,d2,d12=distance(rotations[0],observed),distance(rotations[1],observed),distance(rotations[0],rotations[1])
            independent=dict(score=math.fsum([d1,d2,-d12])/2,attraction=math.fsum([d1,d2])/2,repulsion=d12/2,
                distance_x1_target=d1,distance_x2_target=d2,distance_x1_x2=d12)
            for key in independent:
                error=abs(independent[key]-by_dtype['FP64'][key]);geometry_errors.append(error);require(error<p['geometry_FP64_atol'],'Independent SciPy FP64 geometry')
                require(abs(independent[key]-by_dtype['FP32'][key])<p['geometry_FP32_atol'],'Same-formula FP32 readout parity')
            result[name]=dict(**by_dtype,SciPy_FP64=independent)
        quality={}
        for name in ('C32','E32'):
            source_rows={(clip,s):old_maps[name][clip,s] for s in p['pair_seeds']}
            core=_core(source_rows,[clip],{clip:p['pair_seeds']})
            quality[name]=dict(core=core,all_five_pass=all(x['passed'] for x in core),all_five_no_worse=all(x['no_worse'] for x in core))
        rows.append(dict(identity=group['identity'],one_pair_seeds=p['pair_seeds'],values=result,old_quality=quality))
    require(reader.payload_reads==8 and not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'Eight old labels; no real models/CUDA')
    summary={}
    for name in p['variants']:
        summary[name]={k:math.fsum(r['values'][name]['FP64'][k] for r in rows)/8 for k in ('score','attraction','repulsion')}
    comparisons={}
    for name,base in [('C32','E9'),('E32','E9'),('E32','C32')]:
        deltas=[]
        for row in rows:
            a,b=row['values'][base],row['values'][name]
            d={k:math.fsum([b['FP64'][k],-a['FP64'][k]]) for k in ('score','attraction','repulsion')}
            d32=b['FP32']['score']-a['FP32']['score']
            deltas.append(dict(clip=row['identity']['clip'],delta=d,FP32_score_delta=d32,
                score_direction_agrees_FP32=(d['score']<0)==(d32<0),old_five_quality_pass=row['old_quality'][name]['all_five_pass']))
        mean={k:math.fsum(x['delta'][k] for x in deltas)/8 for k in ('score','attraction','repulsion')}
        comparisons[name+'_vs_'+base]=dict(mean_delta=mean,relative_mean_score_delta=mean['score']/summary[base]['score'],clips=deltas,
            score_decreases=sum(x['delta']['score']<0 for x in deltas),score_decreases_over_fixed_resolution=sum(x['delta']['score']<-p['comparison_resolution'] for x in deltas),
            score_decrease_and_original_quality_fails=sum(x['delta']['score']<0 and not x['old_five_quality_pass'] for x in deltas))
    unchanged();check()
    result=dict(status='SAVED_E9_C32_E32_DEVELOPMENT_ES_READOUT_COMPLETE_NOT_CONVERGENCE',rows=rows,mean_scores=summary,comparisons=comparisons,
        unique_clips=8,shared_speakers=4,pairs_per_clip=1,parsed_label_reads=8,geometry_scalar_checks=len(geometry_errors),maximum_FP64_geometry_error=max(geometry_errors),
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak,real_model_calls=0,new_sampling=0,AD=0,updates=0,
        independent_confirmation=False,quality_gate_unchanged=True,queued_actions=[],
        limitation='Fixed repeatedly exposed two-draw development readout, not converged population risk or independent generalization. Same steps are not same compute. Original physical quality STOP remains.')
    bounded_json(OUT/'result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','comparisons')},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze',action='store_true');mode.add_argument('--analyze',action='store_true');a=parser.parse_args()
    if a.freeze:freeze()
    else:analyze()
