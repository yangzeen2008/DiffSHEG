"""Final preservation, supplementary matrix check and local-link manifest."""
from pathlib import Path
import hashlib,json,re,runpy,sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_CPU_isometry_feasibility_20261024'


def read(p): return json.loads(Path(p).read_text('utf8'))
def bind(p):
    p=Path(p);raw=p.read_bytes()
    return dict(path=p.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def save(n,v):
    with (OUT/n).open('x',encoding='utf8') as f: json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def rms(a): return float(np.sqrt(np.mean(np.asarray(a)**2)))


def main():
    result=read(OUT/'result_v1.json');summary=read(OUT/'summary_v1.json')
    for b in result['input_bindings']: assert bind(ROOT/b['path'])==b,b['path']
    supplementary=read(OUT/'supplementary_activity_scores_v1.json')
    primary=read(OUT/'independent_readback_v1.json')
    plan=read(OUT/'supplementary_activity_scoring_plan_v1.json')
    for b in plan['input_bindings']+[plan['script_binding']]: assert bind(ROOT/b['path'])==b
    helper=runpy.run_path(str(ROOT/'assets/localize_c010_reported_motion_v1.py'),run_name='CPU_matrix_FK')
    scorer=runpy.run_path(str(ROOT/'assets/audit_c010_boundary_repair_feasibility_v1.py'),run_name='CPU_matrix_distances')
    error_rotation=error_hand=0.
    with np.load(OUT/'candidate_arrays_v1.npz',allow_pickle=False) as arrays:
        for row in supplementary['rows']:
            si=int(row['key'].split('_')[0][1:]);seed=int(row['key'].split('_')[1]);clip='Lawrence6' if si==3 else 'Lawrence108'
            source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
            names=[source['nodes'][i]['name'] for i in source['joint_nodes']]
            arms=[names.index(n) for n in ('LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand')]
            for kind,key in (('raw',f's{si}_{seed}_raw'),('candidate',row['key'])):
                aa=arrays[key];r=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
                i,j=np.triu_indices(60,1)
                for name,ids in (('all47',list(range(47))),('arms8',arms)):
                    value=rms(scorer['angle'](r[i][:,ids],r[j][:,ids]))
                    error_rotation=max(error_rotation,abs(value-row['global_pairwise_rotation_amplitude'][name][kind]))
                _,_,pos=helper['fk'](aa,source);nodes={n['name']:i for i,n in enumerate(source['nodes'])};p=pos[:,[nodes['LeftHand'],nodes['RightHand']]]
                for block in row['hand_excursion_by_block']:
                    s,e=block['start_frame0'],block['end_frame0_exclusive'];i,j=np.triu_indices(e-s,1)
                    values=np.linalg.norm(p[s+i]-p[s+j],axis=-1)*100
                    error_hand=max(error_hand,abs(rms(values)-block[kind]['pairwise_RMS_cm']),abs(float(values.max())-block[kind]['max_pairwise_cm']))
    assert error_rotation<1e-9 and error_hand<1e-9
    record=ROOT/'paper-workbench/records/2026-10-24-c010-CPU-isometry-feasibility.md'
    links=re.findall(r'\]\(([^)]+)\)',record.read_text('utf8'))
    for link in links: assert (record.parent/link).resolve().is_file(),link
    assert record.name in (record.parent/'README.md').read_text('utf8')
    assert not any(k in sys.modules for k in ('torch','bpy','models','trainers'))
    assert len(result['candidates'])==len(supplementary['rows'])==16
    next_design=dict(status='NEXT_DESIGN_ONLY_NOT_EXECUTED',new_candidates=0,new_model_calls=0,new_updates=0,
        evidence='Constant block offsets separate boundary bias from interior dynamics but7of8 isolated exits worsen and all4 combined global pairwise arm activities contract.',
        next_question='Can a time-varying free-region correction with an explicitly fixed return tail reduce entry/exit derivative peaks while bounding per-joint pose and preserving both local and global activity?',
        requirements=['Use the same four tracks and original histories, no GT construction or new model call.',
            'Specify correction support, fixed exit/tail, pose radius and two-sided activity metrics before new candidate metrics.',
            'Do not use only first-frame activity or only angular block amplitude; include full-clip unique-pair SO3 and physical hand excursion.',
            'Report every entry and exit peak, combined and isolated effects, untouched support and interior jitter separately.',
            'Any direction/linearized feasibility result requires finite SO3-array verification; no naturalness or closed-loop claim from CPU arrays.',
            'No training, default changes, renderer, new materials, source replacement or manuscript changes.'])
    save('next_CPU_design_v1.json',next_design)
    artifact_paths=sorted(OUT.glob('*'))+[record]+[ROOT/'assets'/n for n in (
        'audit_c010_CPU_isometry_feasibility_v1.py','verify_c010_CPU_isometry_feasibility_v1.py',
        'summarize_c010_CPU_isometry_feasibility_v1.py','deliver_c010_CPU_isometry_feasibility_v1.py')]
    artifact_bindings=[bind(p) for p in artifact_paths if p.is_file()]
    save('current_handoff_and_result_v1.json',dict(status='CPU_ISOMETRY_FEASIBILITY_COMPLETE_REVIEWED_NOT_DEPLOYED',
        protected_bindings_unchanged=len(result['input_bindings']),new_model_calls=0,new_updates=0,GPU_calls=0,new_render_calls=0,
        weights_loaded=False,default_changed=False,manuscript_edited=False,quality_accepted=False,background_work_started=False,
        primary_readback=primary['status'],supplementary_readback_max_error=dict(rotation_deg=error_rotation,hand_cm=error_hand),
        next_CPU_design_only=True,bindings=artifact_bindings,
        summary='All12 isolated entries improve with exact block rotational amplitudes;7of8 exits worsen. Four combined seam jerk reductions6.91-13.56percent with nearly unchanged interior and global pairwise arm activity contraction1.70-2.94percent. Late angular-increment change not explained by constant bias or uniform scaling alone; no causal solver failure attribution.'))
    save('delivery_verification_v1.json',dict(status='DELIVERY_VERIFIED',protected_bindings_unchanged=len(result['input_bindings']),
        record_links_valid=len(links),record_indexed=True,supplementary_rows_checked=16,
        supplementary_max_rotation_error_deg=error_rotation,supplementary_max_hand_excursion_error_cm=error_hand,
        plot_visually_inspected=True,workbench_check='Only existing missing致谢 and30open tasks; no new record-link issue.',
        new_model_calls=0,new_updates=0,default_changed=False,manuscript_edited=False,
        handoff_binding=bind(OUT/'current_handoff_and_result_v1.json')))
    print(json.dumps(read(OUT/'delivery_verification_v1.json'),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
