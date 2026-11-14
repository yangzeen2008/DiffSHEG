"""Single frozen right-inverse direction and FP32 packet; CPU only."""
import math
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import point_hash
PARENT=ROOT/'logs/c010_full13_compatibility_CPU_20261026'
OUT=ROOT/'logs/c010_fixed13_direction_CPU_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started=time.monotonic();plan=read(PARENT/'disabled_next13_direction_design_v1.json');h=read(PARENT/'final_handoff_v1.json')
    require(plan['epsilon']==1/1024 and h['exact13_Gram_positive_definite'] and h['directions_created']==0,'One frozen13-row construction after existence proof')
    bindings=[file_binding(__file__),file_binding(PARENT/'disabled_next13_direction_design_v1.json'),file_binding(PARENT/'final_handoff_v1.json'),file_binding(ROOT/'utils/c010_range_finite_readback_v1.py'),file_binding(ROOT/'utils/c010_es_owned_process.py')]
    for key in ('inventory_binding','exact13_geometry_binding','frozen_original_baseline_parameter_bytes_binding','saved_baselines_manifest_binding'):
        b=plan[key];require(file_binding(b['path'])==b,'Bound original construction input');bindings.append(b)
    for b in h['source_bindings']:require(file_binding(b['path'])==b,'Existing exact13 proof unchanged')
    inventory=read(plan['inventory_binding']['path']);rows=inventory['rows'];geometry=read(plan['exact13_geometry_binding']['path'])
    require(len(rows)==13 and [r['name'] for r in rows]==geometry['row_order'] and geometry['full13_positive_definite'],'Fixed13 ordered same-point rows')
    for row in rows:
        require(file_binding(row['binding']['path'])==row['binding'],'Existing normal immutable');bindings.append(row['binding'])
    bindings=list({b['path']:b for b in bindings}.values());OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_construction_rule_v1.json',dict(inputs=bindings,row_order=geometry['row_order'],
        criterion='N=G/row_L2;lambda=solve(N*N.T,ones13);raw=-N.T*lambda;d=raw/L2(raw). Use saved exact Gram,one unit normalization. No regularization,active-set optimization or coefficient/radius scan.',
        epsilon=1/1024,point_formula='FP32(FP64(original_W544)+epsilon*d)',
        failure_policy='Any solve residual,negative-sign,FP32 rounding or original-byte check failure stops; no direction or radius retry.',
        CPU_seconds=180,output_bytes=8<<20,AD=0,model_calls=0,updates=0,training_authorized=False,queued_actions=[]))
    vectors=[];cache={}
    for row in rows:
        path=row['binding']['path']
        if path not in cache:
            with np.load(path,allow_pickle=False) as z:cache[path]={k:z[k].copy() for k in z.files}
        blocks=[cache[path][k] for k in row['keys']]
        require([x.shape for x in blocks]==[(24,65),(24,64)] and all(np.isfinite(x).all() for x in blocks),'Complete finite3096 normals')
        vectors.append(np.concatenate([x.astype(np.float64).ravel() for x in blocks]))
    g=np.stack(vectors);gram=np.array([[float(__import__('fractions').Fraction(x)) for x in row] for row in geometry['full13_Gram_exact']])
    norms=np.sqrt(np.diag(gram));n=g/norms[:,None];normalized=gram/(norms[:,None]*norms[None,:])
    multipliers=np.linalg.solve(normalized,np.ones(13));raw=-n.T@multipliers;length=float(np.linalg.norm(raw));direction=raw/length
    residual=float(np.max(np.abs(normalized@multipliers-1)));unit_norm=float(np.linalg.norm(direction))
    slopes=[math.fsum(float(a)*float(b) for a,b in zip(vector,direction)) for vector in vectors]
    require(residual<1e-8 and abs(unit_norm-1)<1e-12 and all(x<0 for x in slopes),'Right-inverse residual,unit norm and all13 physical signs')
    direction_file=OUT/'fixed13_unit_direction_v1.npz'
    with direction_file.open('xb') as f:np.savez_compressed(f,DC=direction[:1560].reshape(24,65),AC=direction[1560:].reshape(24,64))
    bounded_json(OUT/'direction_CPU_v1.json',dict(status='SINGLE_FIXED13_RIGHT_INVERSE_DIRECTION_ALL13_DESCEND',
        formula='Prior11-row right-inverse rule applied once to measured13 rows; not optimized finite quality.',
        row_order=geometry['row_order'],gradient_norms=norms.tolist(),normalized_Gram_condition=float(np.linalg.cond(normalized)),
        right_inverse_multipliers=multipliers.tolist(),multipliers_are_not_training_loss_weights=True,
        solve_max_residual=residual,raw_norm=length,unit_norm=unit_norm,physical_unit_slopes=slopes,
        normalized_unit_slopes=[x/y for x,y in zip(slopes,norms)],
        direction_binding=file_binding(direction_file),new_parameter_points_created=0,new_model_calls=0,new_AD=0))
    with np.load(plan['frozen_original_baseline_parameter_bytes_binding']['path'],allow_pickle=False) as z:theta=[z['baseline_'+k].copy() for k in ('DC','AC')]
    manifest=read(plan['saved_baselines_manifest_binding']['path']);require(point_hash(theta)==manifest['expected_original_parameter_hash'],'Original W544 bytes retained')
    dblocks=[direction[:1560].reshape(24,65),direction[1560:].reshape(24,64)]
    plus=[(a.astype(np.float64)+1/1024*d).astype(np.float32) for a,d in zip(theta,dblocks)]
    delta=np.concatenate([(q.astype(np.float64)-a.astype(np.float64)).ravel() for a,q in zip(theta,plus)])
    rounding=float(np.linalg.norm(delta-direction/1024)/(1/1024));require(rounding<math.sqrt(np.finfo(np.float32).eps),'Original prescribed FP32 rounding gate')
    predictions=[]
    for row,vector in zip(rows,vectors):
        value=math.fsum(float(a)*float(b) for a,b in zip(vector,delta));require(value<0,'All13 actual rounded-displacement predictions strictly negative')
        item=dict(name=row['name'],identity=row['source_identity'],predicted_plus_change=value)
        if 'amplitude_error' in row['name']:
            item.update(kind='native_amplitude',side=row.get('side','right_arm' if 'right40' in row['name'] else 'left_arm'),span=row.get('span',[40,50]))
        else:item.update(kind='core',metric=row['name'].split('_',1)[1])
        predictions.append(item)
    packet=OUT/'fixed13_parameter_points_v1.npz';payload={name+'_'+k:value for name,blocks in [('baseline',theta),('plus',plus),('direction',dblocks)] for k,value in zip(('DC','AC'),blocks)}
    with packet.open('xb') as f:np.savez_compressed(f,**payload)
    with np.load(packet,allow_pickle=False) as z:require(set(z.files)==set(payload) and all(np.array_equal(z[k],value) for k,value in payload.items()),'Published one packet exact readback')
    for b in bindings:require(file_binding(b['path'])==b,'Original construction inputs preserved')
    require(time.monotonic()-started<180 and 'torch' not in sys.modules,'CPU-only bounded preparation')
    result=dict(status='FIXED13_PACKET_ALL13_NEGATIVE_NOT_INFERENCE',row_count=13,direction_binding=file_binding(direction_file),
        direction_CPU_binding=file_binding(OUT/'direction_CPU_v1.json'),point_package_binding=file_binding(packet),
        expected_original_parameter_hash=point_hash(theta),candidate_parameter_hash=point_hash(plus),epsilon=1/1024,
        predicted_plus_changes=predictions,relative_FP32_rounding_error_L2=rounding,
        directions_constructed=1,temporary_CPU_nonbaseline_parameter_points=1,original_parameter_files_unchanged=True,
        CPU_seconds=time.monotonic()-started,new_model_calls=0,new_sampling=0,new_AD=0,new_parameter_VJPs=0,new_target_archive_parses=0,new_label_payload_reads=0,committed_updates=0,
        remaining63_original_coordinates_protected_by_derivatives=False,actual_finite_quality='NOT_EVALUATED',training_admitted=False,
        source_bindings=bindings+[file_binding(OUT/'frozen_construction_rule_v1.json')],queued_actions=[])
    bounded_json(OUT/'CPU_preparation_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','CPU_seconds','relative_FP32_rounding_error_L2','candidate_parameter_hash')}))
    print(json.dumps(predictions,ensure_ascii=False))


if __name__=='__main__':main()
