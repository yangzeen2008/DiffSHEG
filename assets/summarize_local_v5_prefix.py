"""Summarize completed paired diagnostics, retaining per-case signs and directionality."""
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'bvh_output/root_motion_validation/principal_v5_temporalA/targeted_prefix_diagnostic'


def main():
    target=OUT/'paired_summary.json'
    if target.exists():raise FileExistsError(target)
    assert json.loads((OUT/'status.json').read_text())['stage']=='COMPLETE'
    report=json.loads((OUT/'report.json').read_text())
    baseline=report['aggregate']['rolling']
    fields=('rotation_geodesic_mse_rad2','mouth_jaw_mse','upper_face_mse','arm_interior_jerk_rms_deg_per_frame3')
    rows={(r['seed'],r['cache_index'],r['mode']):r['metrics'] for r in report['rows']}
    result={'scope':report['scope'],'history_protocol':report['history_protocol'],'interventions':{},
        'directionality_check':{},'per_window':{}}
    for mode in ('gt_gesture','gt_expression','gt_both'):
        values=report['aggregate'][mode]
        result['interventions'][mode]={}
        for field in fields:
            pairs=[(r['metrics'][field],rows[(r['seed'],r['cache_index'],'rolling')][field])
                for r in report['rows'] if r['mode']==mode]
            result['interventions'][mode][field]={'relative_change_pct':100*(values[field]/max(baseline[field],1e-12)-1),
                'improved_pairs':sum(a<b-1e-10 for a,b in pairs),'equal_pairs':sum(abs(a-b)<=1e-10 for a,b in pairs),
                'total_pairs':len(pairs)}
    with np.load(OUT/'outputs.npz',allow_pickle=False) as arrays:
        for a,b in (('rolling','gt_gesture'),('gt_expression','gt_both')):
            result['directionality_check'][a+'_vs_'+b+'_expression_max_abs_diff']=max(float(np.max(np.abs(
                arrays[f'{seed}__{a}'][:,20:30,141:]-arrays[f'{seed}__{b}'][:,20:30,141:]))) for seed in report['seeds'])
    for case in report['selection']:
        index=case['cache_index'];result['per_window'][str(index)]={}
        for mode in ('rolling','gt_gesture','gt_expression','gt_both'):
            result['per_window'][str(index)][mode]={field:float(np.mean([rows[(seed,index,mode)][field]
                for seed in report['seeds']])) for field in fields}
    target.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
