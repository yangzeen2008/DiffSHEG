"""Saved-capture task-space feasibility, not an IK or repair candidate.

Reads R/A outputs, two normalization arrays, and bound BVH hierarchy headers
only. Reports hand-pose changes and geometric Jacobian ranks. No GT, full
rescore, model/parameter AD, optimizer, nullspace directions or repaired poses.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
RUN=ROOT/'logs/c010_frozen_field_quality_repair_single_20261026T222047Z'
OUT=ROOT/'logs/c010_reference_hand_pose_geometry_CPU_20261027'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def bind(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive new saved-capture geometry scope'
    import numpy as np
    import psutil
    from scipy.spatial.transform import Rotation
    from utils.c010_arm_opened_bank_adapter import layout,skeleton
    started=time.monotonic();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,psutil.Process().memory_info().rss)
        assert time.monotonic()-started<120 and peak<512<<20,'CPU120s / RSS512MiB'
    generation=read(RUN/'actual_run/generation_result_v1.json')
    old_handoff=read(RUN/'final_handoff_v1.json')
    assert old_handoff['actual_fields']==38400 and old_handoff['actual_updates']==0 and old_handoff['resources_closed']
    assert len(generation['cases'])==16 and generation['label_payload_reads']==0
    ce=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z/enabled_protocol_v1.json'
    stats=read(ce)['stats']
    manifest_path=ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3/scoring/manifest_v1.json'
    manifest=read(manifest_path);channels,names=layout()
    inputs=[bind(__file__),bind(RUN/'actual_run/generation_result_v1.json'),bind(RUN/'final_handoff_v1.json'),
            bind(ce),bind(manifest_path)]+list(stats.values())
    inputs += [bind(ROOT/p) for p in ['utils/c010_arm_opened_bank_adapter.py','utils/c010_arm_screen_metrics.py',
                                    'assets/localize_c010_reported_motion_v1.py','datasets/beat_bvh_layout.py']]
    inputs += [c['arrays_binding'] for c in generation['cases']]
    sources={};headers=[]
    for case in generation['cases']:
        clip=case['identity']['clip']
        if clip in sources:continue
        declared=next(row['bvh_header'] for row in manifest['sources'] if row['clip']==clip)
        source,receipt=skeleton((ROOT/declared['path']).resolve(),channels,names)
        assert receipt==declared,'Same original scoring hierarchy, no motion rows'
        sources[clip]=source;headers.append(receipt)
    assert len(sources)==8
    for b in inputs:budget();assert bind(b['path'])==b,b['path']
    OUT.mkdir()
    save('plan_v1.json',dict(status='REFERENCE_HAND_POSE_GEOMETRY_SAVED_OUTPUTS_ONLY',input_bindings=inputs,
        hierarchy_headers=headers,cases=[c['identity'] for c in generation['cases']],tracks=['reference','composite'],
        array_members=['reference_committed','composite_committed'],
        question='Does a hard reference wrist SE3 constraint leave local arm freedom, and how far is actual A hand pose from R?',
        task_jacobian='[point velocity / fixed shoulder-to-wrist bone-length sum; spatial angular velocity], 6x12 per side',
        tangent_basis='right local joint increments in the same C-converted basis as diagnostic FK',
        rank_relative_tolerance=1e-9,rank_is_numerical_not_quality=True,
        derivative_readback=dict(case_indices=list(range(0,16,2)),track='reference',frame=0,
                                 sides=['left','right'],columns_per_side=12,central_epsilon=1e-6,absolute_tolerance=1e-7),
        no_candidate_or_nullspace_vector_export=True,no_GT_or_motion_row_reads=True,
        no_old_score_or_gate_change=True,CPU_seconds=120,RSS_bytes=512<<20,output_bytes=16<<20,
        new_models=0,new_fields=0,model_AD=0,updates=0,label_payloads=0,queued_actions=[]))
    tree=ast.parse((ROOT/'assets/localize_c010_reported_motion_v1.py').read_text(encoding='utf8'))
    keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fk'
          or isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='C' for v in n.targets)]
    assert len(keep)==2
    ns=dict(np=np,Rotation=Rotation)
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep,type_ignores=[])),'<saved_diagnostic_FK>','exec'),ns)
    fk,C=ns['fk'],ns['C'];rows=[];spectra={};checks=[];structural=[]
    def arm(source,side):
        ids=[names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
        nodes=[source['joint_nodes'][j] for j in ids]
        assert all(source['nodes'][nodes[k]]['parent']==nodes[k-1] for k in range(1,4))
        length=sum(np.linalg.norm(source['nodes'][n]['offset']) for n in nodes[1:])/100
        assert length>0
        fingers=[source['joint_nodes'][j] for j,n in enumerate(names) if n.startswith(side+'Hand') and n!=side+'Hand']
        assert len(fingers)==18
        for node in fingers:
            ancestor=node
            while ancestor>=0 and ancestor!=nodes[-1]:ancestor=source['nodes'][ancestor]['parent']
            assert ancestor==nodes[-1]
        return ids,nodes,length
    def jacobian(world,positions,nodes,length):
        result=np.zeros((len(world),6,12))
        for j,node in enumerate(nodes):
            axes=world[:,node]
            delta=positions[:,nodes[-1]]-positions[:,node]
            result[:,:3,3*j:3*j+3]=np.cross(axes.transpose(0,2,1),delta[:,None]).transpose(0,2,1)/length
            result[:,3:,3*j:3*j+3]=axes
        return result
    for i,case in enumerate(generation['cases']):
        budget();identity=case['identity'];source=sources[identity['clip']]
        if i%2==0:
            structural.append(dict(clip=identity['clip'],sides={side:dict(arm_joint_names=[names[j] for j in arm(source,side)[0]],
                length_m=arm(source,side)[2],finger_descendants=18) for side in ('L','R')}))
        captures={};jacs={};aa_bank={}
        with np.load(case['arrays_binding']['path'],allow_pickle=False) as z:
            for track in ('reference','composite'):
                x=z[track+'_committed'][0];assert x.shape==(60,192) and x.dtype==np.float32
                mean=np.load(stats['aa_mean']['path'],allow_pickle=False).astype(np.float64)
                std=np.maximum(np.load(stats['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
                aa=(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
                local,world,pos=fk(aa,source);captures[track]=(local,world,pos);aa_bank[track]=aa
                for side in ('L','R'):
                    ids,nodes,length=arm(source,side);J=jacobian(world,pos,nodes,length);jacs[track,side]=J
                    s=np.linalg.svd(J,compute_uv=False);sp=np.linalg.svd(J[:,:3,:9],compute_uv=False)
                    rank=(s>s[:,:1]*1e-9).sum(axis=1);prank=(sp>sp[:,:1]*1e-9).sum(axis=1)
                    spectra[f'case{i}_{track}_{side}_pose']=s;spectra[f'case{i}_{track}_{side}_position']=sp
                    rows.append(dict(identity=identity,track=track,side=side,pose_rank=rank.tolist(),
                                     arm_tangent_nullity=(12-rank).tolist(),position_rank=prank.tolist(),
                                     sigma_min_min=float(s[:,-1].min()),sigma_ratio_min=float((s[:,-1]/s[:,0]).min())))
        wr,pr=captures['reference'][1:];wa,pa=captures['composite'][1:]
        for side in ('L','R'):
            ids,nodes,length=arm(source,side);hand=nodes[-1]
            position=np.linalg.norm(pa[:,hand]-pr[:,hand],axis=-1)*100
            angle=Rotation.from_matrix(wr[:,hand].transpose(0,2,1)@wa[:,hand]).magnitude()
            rows.append(dict(identity=identity,track='A_vs_R_hand_pose',side=side,
                             position_displacement_RMS_cm=float(np.sqrt(np.mean(position**2))),
                             orientation_displacement_RMS_degrees=float(np.rad2deg(np.sqrt(np.mean(angle**2)))),
                             orientation_displacement_max_degrees=float(np.rad2deg(angle.max())),
                             orientation_only_wrist_compensation_if_upstream_A_unchanged_RMS_degrees=float(np.rad2deg(np.sqrt(np.mean(angle**2))))))
            if i%2==0:
                base=aa_bank['reference'][0:1]
                for j,joint in enumerate(ids):
                    rot=Rotation.from_rotvec(base[0,joint])
                    for k in range(3):
                        direction=C.T[:,k]*1e-6
                        plus=base.copy();minus=base.copy()
                        plus[0,joint]=(rot*Rotation.from_rotvec(direction)).as_rotvec()
                        minus[0,joint]=(rot*Rotation.from_rotvec(-direction)).as_rotvec()
                        _,wp,pp=fk(plus,source);_,wm,pm=fk(minus,source)
                        numeric=np.r_[(pp[0,hand]-pm[0,hand])/(2e-6*length),
                                      Rotation.from_matrix(wp[0,hand]@wm[0,hand].T).as_rotvec()/(2e-6)]
                        error=float(np.max(np.abs(numeric-jacs['reference',side][0,:,3*j+k])))
                        assert error<1e-7,'New task-Jacobian central-difference readback'
                        checks.append(dict(case=i,side=side,joint=names[joint],axis=k,max_absolute_error=error))
        budget()
    from collections import Counter
    rank_rows=[r for r in rows if r['track'] in ('reference','composite')]
    pose_rows=[r for r in rows if r['track']=='A_vs_R_hand_pose']
    summary={}
    for track in ('reference','composite'):
        for side in ('L','R'):
            selected=[r for r in rank_rows if (r['track'],r['side'])==(track,side)]
            summary[track+'_'+side]=dict(frames=960,rank_counts=dict(Counter(n for r in selected for n in r['pose_rank'])),
                nullity_counts=dict(Counter(n for r in selected for n in r['arm_tangent_nullity'])),
                position_rank_counts=dict(Counter(n for r in selected for n in r['position_rank'])),
                minimum_sigma_ratio=min(r['sigma_ratio_min'] for r in selected))
    for side in ('L','R'):
        selected=[r for r in pose_rows if r['side']==side]
        summary['A_vs_R_'+side]={key:dict(min=min(r[key] for r in selected),mean=float(np.mean([r[key] for r in selected])),
                                        max=max(r[key] for r in selected)) for key in ('position_displacement_RMS_cm','orientation_displacement_RMS_degrees')}
    np.savez_compressed(OUT/'jacobian_singular_values_v1.npz',**spectra)
    for b in inputs:budget();assert bind(b['path'])==b
    for receipt in headers:
        _,again=skeleton((ROOT/receipt['path']).resolve(),channels,names);assert again==receipt
    result=dict(status='SAVED_REFERENCE_HAND_POSE_TANGENT_GEOMETRY_COMPLETE_NOT_A_REPAIR',summary=summary,
                structural=structural,rows=rows,derivative_readback=checks,
                derivative_columns=len(checks),derivative_FK_evaluations=2*len(checks),
                max_derivative_readback_error=max(x['max_absolute_error'] for x in checks),
                singular_values_binding=bind(OUT/'jacobian_singular_values_v1.npz'),
                input_bindings_unchanged=True,BVH_motion_rows_read=0,
                CPU_seconds=time.monotonic()-started,peak_RSS_bytes=peak,
                new_models=0,new_fields=0,model_AD=0,updates=0,label_payloads=0,
                repaired_pose_candidates=0,nullspace_vector_exports=0,old_score_recomputations=0,
                quality='NOT_EVALUATED',queued_actions=[])
    assert len(checks)==192
    save('result_v1.json',result)
    print(json.dumps(dict(status=result['status'],summary=summary,readback_columns=len(checks),
                         readback_error=result['max_derivative_readback_error'],CPU_seconds=result['CPU_seconds'],
                         models=0,updates=0,labels=0),ensure_ascii=False))


if __name__=='__main__':main()
