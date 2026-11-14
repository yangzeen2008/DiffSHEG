"""CPU reconstruction of the last RK4 update before known-history hard copy."""
from pathlib import Path
import ast,hashlib,json,runpy
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_actual_ODE_trace_20261022'


def read(p):return json.loads(Path(p).read_text('utf-8'))


def main():
    # Supplementary CPU-only question, frozen before inspecting any stage metrics.
    plan=read(OUT/'execution_plan_v1.json');report=read(OUT/'runtime/worker_report_v1.json')
    assert read(OUT/'runtime/supervisor_receipt.json')['completed']
    m=runpy.run_path(str(ROOT/'assets/analyze_c010_matched_history_diagnostic_v6.py'),run_name='frozen_math')
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf-8-sig'))
    assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets))
    names=ast.literal_eval(assignment.value);arms=[names.index(n) for n in m['ARMS']]
    rows=[]
    for group in plan['groups']:
        si=group['source_index'];clip='Lawrence6' if si==3 else 'Lawrence108'
        source=read(ROOT/f'logs/c010_E9_{clip}_two_anchor_20261021/anchor_E1/render_plan_v1.json')['source']
        with np.load(ROOT/group['bank'],allow_pickle=False) as bank:
            mean,std=bank['aa_mean'].astype(float),bank['aa_std'].astype(float)
            target=bank['target'][group['batch_index'],:4,:,:141].astype(float)
        for row in [r for r in report['replays'] if r['source_index']==si]:
            with np.load(ROOT/row['trace_binding']['path'],allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
            wi=row['window_index'];prefix=20 if wi else 0
            v=t['v_stages'][-1];dt=float(t['solver_grid'][-1])-float(t['solver_grid'][-2])
            pre=t['x_k1'][-1]+np.float32(dt/6)*(v[0]+2*v[1]+2*v[2]+v[3])
            assert np.max(np.abs(pre[~t['known_mask']]-t['final'][~t['known_mask']]))<2e-5
            before=(pre[:,:141].astype(float)*std+mean).reshape(34,47,3)
            final=(t['final'][:,:141].astype(float)*std+mean).reshape(34,47,3)
            gt=(target[wi]*std+mean).reshape(34,47,3)
            a=m['metrics'](before,gt,source,arms,prefix=prefix);b=m['metrics'](final,gt,source,arms,prefix=prefix)
            if wi:
                change=np.rad2deg((Rotation.from_rotvec(before[:20].reshape(-1,3)).inv()*Rotation.from_rotvec(final[:20].reshape(-1,3))).magnitude()).reshape(20,47)
                correction=float(np.sqrt(np.mean(change[:,arms]**2)))
                ratios={k:b[k]/a[k] for k in ('seam_hand_acceleration_RMS','seam_hand_jerk_RMS','interior_hand_acceleration_RMS','interior_hand_jerk_RMS')}
            else:correction=0.;ratios={}
            rows.append(dict(source_index=si,seed=row['seed'],window_index=wi,
                reconstructed_pre_clamp_metrics=a,final_metrics=b,known20_arm_correction_RMS_deg=correction,
                final_over_reconstructed_pre_clamp=ratios))
    conditional=[r for r in rows if r['window_index']]
    result=dict(status='LAST_HARD_COPY_GEOMETRIC_READBACK_COMPLETE',rows=rows,
        conditional_ratio_ranges={k:[min(r['final_over_reconstructed_pre_clamp'][k] for r in conditional),max(r['final_over_reconstructed_pre_clamp'][k] for r in conditional)] for k in conditional[0]['final_over_reconstructed_pre_clamp']},
        known20_arm_correction_RMS_range_deg=[min(r['known20_arm_correction_RMS_deg'] for r in conditional),max(r['known20_arm_correction_RMS_deg'] for r in conditional)],
        caveat='Pre-hard-copy state is reconstructed with the frozen RK4 expression from recorded inputs/fields; it was not separately captured as a production tensor. Free updates are checked against bitwise-replayed final outputs. This is last-operation geometry, not a new generated trajectory or causal training diagnosis.',new_model_calls=0,new_updates=0)
    with (OUT/'last_clamp_readback_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
