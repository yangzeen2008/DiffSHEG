"""One preregistered common-direction CPU design from ten existing vectors."""
from fractions import Fraction as F
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from utils.c010_range_finite_readback_v1 import read
from utils.c010_common_direction_CPU_v1 import solve

OUT=ROOT/'logs/c010_common_direction_design_20261026'
SHARED=ROOT/'logs/c010_shared_range_real_20261025T235923Z'
FIVE=ROOT/'logs/c010_forearm_range_parameter_v5_real_20261025T212115Z/actual_run'
RIGHT=ROOT/'logs/c010_right_block_parameter_real_20261025T223048Z/actual_run'
LEFT=ROOT/'logs/c010_left_block_parameter_real_20261025T230228Z/actual_run'
CPU=ROOT/'logs/c010_common_direction_solver_CPU_20261026/CPU_result_v1.json'


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=False);bindings=[]
    cpu=read(CPU);require(cpu['status']=='NEW_COMMON_DIRECTION_SOLVER_CPU4_PASS' and cpu['check_count']==4,'Only new solver fixtures passed')
    for b in cpu['source_bindings']:require(file_binding(b['path'])==b,'Frozen solver proof')
    bounded_json(OUT/'frozen_selection_rule_v1.json',dict(status='COMMON_DIRECTION_CRITERION_FIXED_BEFORE_TEN_VECTOR_SOLVE',
        inputs='Four exact same-point range rows plus six existing Wayne cost rows; no new derivative or target.',
        row_order=['Wayne_range','Scott_range','Solomon_range','Lawrence_range','Wayne_jerk_left','Wayne_jerk_right','Wayne_jerk_right_hand','Wayne_arm_pose','Wayne_right40_50_amplitude_error','Wayne_left40_50_amplitude_error'],
        criterion='maximize min_i(-unit(g_i).dot(d)) for ||d||<=1 via min||p||^2/2 subject to Np<=-1, then normalize once.',
        raw_constraint_margin=1,normalized_numeric_KKT_tolerance=1e-9,
        exact_saved_Gram_PD_required=True,do_not_regularize_or_drop_rows=True,
        failure_policy='No certificate means unknown; do not change rows, tolerance or criterion to chase a candidate.',
        empirical_coefficient_or_radius_scan=False,loss_weights_and_quality_gates_unchanged=True,
        save_unit_direction_only_if_all10_strictly_descend=True,create_parameter_points=False,
        other3_source_quality_derivatives='UNKNOWN_NOT_SUBSTITUTED_BY_WAYNE',
        model_calls=0,AD=0,new_parameter_VJPs=0,training_authorized=False,queued_actions=[]))
    h=read(SHARED/'final_handoff_v1.json');p=read(SHARED/'enabled_protocol_v1.json');old_geometry=read(SHARED/'actual_run/four_range_geometry_v1.json')
    require(h['resources_closed'] and h['committed_updates']==0 and h['saved_exact_Gram_positive_definite'],'Admitted same-point four-range evidence')
    for b in h['source_bindings']:require(file_binding(b['path'])==b,'Shared-range inputs intact')
    bindings += [file_binding(SHARED/n) for n in ('final_handoff_v1.json','enabled_protocol_v1.json','actual_run/four_range_geometry_v1.json')]
    rows=[];vectors=[]
    def add(name,identity,b,keys):
        require(file_binding(b['path'])==b and b['bytes']<1<<20,'Complete small saved derivative binding')
        with np.load(b['path'],allow_pickle=False) as z:blocks=[z[k].copy() for k in keys]
        require([v.shape for v in blocks]==[(24,65),(24,64)] and all(np.isfinite(v).all() for v in blocks),'Canonical3096 finite coordinates')
        vectors.append(np.concatenate([v.astype(np.float64).ravel() for v in blocks]));bindings.append(b)
        rows.append(dict(name=name,source_identity=identity,parameter_point=p['expected_original_parameter_hash'],binding=b,keys=list(keys),coordinates=3096))
    names=['Wayne_range','Scott_range','Solomon_range','Lawrence_range']
    for i,b in enumerate(old_geometry['gradient_bindings']):
        add(names[i],p['source_order'][i],b,('range_DC','range_AC') if i==0 else ('DC','AC'))
    w=read(FIVE/'worker_result_v1.json');require(w['all_states_unchanged'] and w['restored_parameter_hash']==p['expected_original_parameter_hash'],'Same W544 Wayne costs')
    for name in ('jerk_left','jerk_right','jerk_right_hand','arm_pose'):
        add('Wayne_'+name,p['source_order'][0],w['derivatives_binding'],(name+'_DC',name+'_AC'))
    for side,parent in [('right',RIGHT),('left',LEFT)]:
        w=read(parent/'worker_result_v1.json');gen=read(parent/'generation_receipt_v1.json')
        require(w['all_states_unchanged'] and gen['source_parameter_hash']==p['expected_original_parameter_hash'] and gen['identity']==p['source_order'][0],'Same-point/source native cost')
        add('Wayne_'+side+'40_50_amplitude_error',p['source_order'][0],w['gradient_binding'],('DC','AC'))
        bindings += [file_binding(parent/'worker_result_v1.json'),file_binding(parent/'generation_receipt_v1.json')]
    rule=read(OUT/'frozen_selection_rule_v1.json');require([r['name'] for r in rows]==rule['row_order'],'All ten rows, no selection')
    g=np.stack(vectors);exact=[[F(0) for _ in rows] for _ in rows]
    for i in range(4):
        for j in range(4):exact[i][j]=F(old_geometry['Gram_exact'][i][j])
    rational=[[F.from_float(float(v)) for v in vector] for vector in g]
    for i in range(4,10):
        for j in range(i+1):exact[i][j]=exact[j][i]=sum((a*b for a,b in zip(rational[i],rational[j])),F(0))
    work=[r[:] for r in exact];pivots=[];pd=True
    for k in range(10):
        pivot=work[k][k];pivots.append(pivot)
        if pivot<=0:pd=False;break
        for i in range(k+1,10):
            for j in range(k+1,10):work[i][j]-=work[i][k]*work[k][j]/pivot
    bounded_json(OUT/'ten_vector_inventory_and_Gram_v1.json',dict(status='TEN_SAVED_COMPATIBLE_GRADIENTS_AND_EXACT_GRAM_COMPLETE',rows=rows,
        reused_four_range_Gram_entries=16,new_unique_exact_products=45,Gram_exact=[[str(x) for x in r] for r in exact],
        exact_LDL_pivots=[str(x) for x in pivots],saved_Gram_positive_definite=pd,
        exact_proof_scope='Only saved binary coordinates; not true-network derivative error certification or finite quality.',new_model_calls=0,new_AD=0))
    direction=None;selection=dict(status='UNKNOWN_NO_EXACT_PD_CERTIFICATE')
    if pd:direction,selection=solve(g)
    direction_binding=None
    if direction is not None:
        path=OUT/'common_unit_direction_v1.npz'
        with path.open('xb') as f:np.savez_compressed(f,DC=direction[:24*65].reshape(24,65),AC=direction[24*65:].reshape(24,64))
        direction_binding=file_binding(path)
    bounded_json(OUT/'selection_result_v1.json',dict(status='COMMON_TEN_ROW_DIRECTION_CPU_SUPPORTED_NOT_FINITE_QUALITY' if direction is not None else 'COMMON_TEN_ROW_DIRECTION_UNKNOWN_NO_CANDIDATE',
        selection=selection,direction_binding=direction_binding,source_order=p['source_order'],
        slopes=[dict(name=row['name'],source_identity=row['source_identity'],physical_unit_slope=float(vector@direction),normalized_unit_slope=float(vector@direction)/float(np.linalg.norm(vector))) for row,vector in zip(rows,g)] if direction is not None else [],
        shared_raw_range_mean_unit_slope=float(np.mean(g[:4]@direction)) if direction is not None else None,
        other3_source_jerk_pose_native14_derivatives='UNKNOWN',finite_quality_evaluated=False,new_parameter_points=0,
        new_model_calls=0,new_AD=0,new_parameter_VJPs=0,new_label_payload_reads=0,committed_updates=0,training_admitted=False,default_promotion=False))
    require(time.monotonic()-start<60 and 'torch' not in sys.modules,'Small CPU-only design within60seconds')
    bindings += cpu['source_bindings']+[file_binding(CPU),file_binding(__file__),file_binding(OUT/'frozen_selection_rule_v1.json')]
    bounded_json(OUT/'CPU_handoff_v1.json',dict(status='TEN_VECTOR_CPU_DESIGN_COMPLETE',CPU_seconds=time.monotonic()-start,
        compatible_vectors=10,direction_saved=direction_binding is not None,direction_binding=direction_binding,
        new_model_calls=0,new_GPU_calls=0,new_AD=0,new_parameter_VJPs=0,new_label_payload_reads=0,committed_updates=0,new_parameter_points=0,
        training_admitted=False,default_promotion=False,queued_actions=[],source_bindings=list({b['path']:b for b in bindings}.values()),
        output_bindings=[file_binding(OUT/n) for n in ('ten_vector_inventory_and_Gram_v1.json','selection_result_v1.json')]))
    print(dict(status='TEN_VECTOR_CPU_DESIGN_COMPLETE',direction_saved=direction_binding is not None,selection=selection['status'],CPU_seconds=time.monotonic()-start))


if __name__=='__main__':main()
