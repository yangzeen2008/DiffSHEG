"""New saved-scalar support decomposition; no arrays, labels or model calls."""
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    src=ROOT/'logs/c010_E32_cancelled_AC_value_CPU_20261026';out=ROOT/'logs/c010_E32_AC_tradeoff_localization_CPU_20261026'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    paths=[src/n for n in ['frozen_plan_v1.json','virtual_metric_evaluations_v1.json','local_value_result_v1.json','independent_readback_v1.json']]
    paths += [Path(__file__),ROOT/'utils/rollout_objectives.py']
    bindings=[file_binding(p) for p in paths];out.mkdir(exist_ok=False)
    bounded_json(out/'frozen_plan_v1.json',dict(inputs=bindings,seams=[30,40,50],frames=60,jerk_order=3,
        method='Full jerk energy is48/57 interior plus9/57 seam; use saved two-scale finite differences.',
        no_new_points=True,no_model_calls=True,no_label_reads=True,no_quality_gate_changes=True))
    p=read(src/'frozen_plan_v1.json');m=read(src/'virtual_metric_evaluations_v1.json')['metrics'];r=read(src/'local_value_result_v1.json');h=p['points'][1]
    endpoints=range(3,60);ns=sum(any(t-3<s<=t for s in [30,40,50]) for t in endpoints);ni=57-ns
    require((ni,ns)==(48,9),'Original jerk support sizes')
    checks=[];rows=[]
    for side in ['left_arm','right_arm']:
        def value(name,region,kind):
            row=m[name]
            return row['self_motion']['gesture_jerk/'+region+'/'+side]['prediction_energy'] if kind=='own' else row['native173']['component_mse/gesture_jerk/'+region+'/'+side]
        for name in m:
            for kind in ['own','GT_error']:
                full=value(name,'full',kind);expected=math.fsum([ni/57*value(name,'interior',kind),ns/57*value(name,'seam',kind)])
                require(abs(full-expected)<1e-7+1e-11*abs(full),'Original full/interior/seam energy identity');checks.append(abs(full-expected))
        def slope(region,kind,half=True):
            return (value('plus_half' if half else 'plus_h',region,kind)-value('minus_half' if half else 'minus_h',region,kind))/(h if half else 2*h)
        si,ss,sf=[slope(k,'own') for k in ['interior','seam','full']]
        interior=ni/57*si;seam=ns/57*ss
        require(abs(sf-math.fsum([interior,seam]))<p['FD_atol']+p['FD_rtol']*max(abs(sf),1),'Directional support identity')
        error=slope('interior','GT_error');anchor_RMS=math.sqrt(value('anchor','full','own'))
        rows.append(dict(arm=side,full_own_energy_slope=sf,interior_energy_contribution=interior,seam_energy_contribution=seam,
            full_RMS_slope_from_energy=sf/(2*anchor_RMS),interior_RMS_slope_contribution=interior/(2*anchor_RMS),
            seam_RMS_slope_contribution=seam/(2*anchor_RMS),seam_cost_over_absolute_interior_gain=seam/abs(interior),
            interior_own_energy_slope=si,interior_GT_jerk_error_energy_slope=error,
            interior_GT_correlation_slope=(si-error)/2,
            interpretation='Correlation uses saved paired-GT error scalars; the paired target is not the unique valid motion.'))
    increases=[x for x in r['costs'] if x['sign']=='increase']
    classes=dict(explicit_seam=[],explicit_interior=[],local_native_amplitude=[],other=[])
    for x in increases:
        k=x['metric'];bucket='explicit_seam' if '/seam/' in k else 'explicit_interior' if '/interior/' in k else 'local_native_amplitude' if k.startswith('native173/amplitude_absolute_error/block/') else 'other'
        classes[bucket].append(x)
    require(sum(map(len,classes.values()))==74,'Exhaustive disjoint cost partition')
    result=dict(status='SAVED_E32_TRADEOFF_SUPPORT_DECOMPOSITION_COMPLETE',arms=rows,regression_counts={k:len(v) for k,v in classes.items()},
        regressions=classes,energy_identity_checks=len(checks),maximum_energy_identity_error=max(checks),
        supported='Seams reverse whole-motion jerk benefit, but explicit interior and local-amplitude conflicts remain; a seam-only explanation is insufficient for this direction.',
        not_proven='No new boundary-preserving motion was tested here; counts do not prove every seam repair leaves other costs unchanged.',
        model_calls=0,new_sampling=0,AD=0,updates=0,label_payload_reads=0,new_virtual_points=0,queued_actions=[])
    for b in bindings:require(file_binding(b['path'])==b,'Saved scalar sources retained')
    bounded_json(out/'result_v1.json',result)
    print(json.dumps({k:result[k] for k in ['status','arms','regression_counts']},ensure_ascii=False))


if __name__=='__main__':main()
