"""Describe completed, independently read-back scores; no new physical scoring."""
import collections
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
RUN=ROOT/'logs/c010_frozen_field_quality_repair_single_20261026T222047Z'


def read(path):return json.loads(Path(path).read_text('utf8'))


def main():
    root=RUN/'actual_run';audit=read(RUN/'independent_readback_v1.json')
    require(audit['status']=='INDEPENDENT_JSON_POOLING_AND_COMPLETE_COST_READBACK_PASS','Completed independent scalar/cost readback')
    q=read(root/'quality_result_v1.json');bindings=[file_binding(Path(__file__)),file_binding(RUN/'independent_readback_v1.json'),file_binding(root/'quality_result_v1.json')]
    result={}
    for name in ('native_vs_E9','composite_vs_E9','composite_vs_native'):
        s=q['comparisons'][name];b=s['complete_detail_binding'];require(file_binding(b['path'])==b,'Original full costs');bindings.append(b)
        detail=read(b['path'])
        result[name]=dict(core=[dict(metric=v['metric'],baseline=v['baseline'],candidate=v['candidate'],
            relative_change_percent=(v['candidate']/v['baseline']-1)*100,original_gate_pass=v['passed']) for v in s['core']],
            original_gate=s['gate'],regression_count=s['regression_count'],cost_coordinates=s['cost_coordinates'],
            regressions_by_profile=dict(collections.Counter(r['metric'].split('/')[0] for r in detail['regressions'])))
        if name=='composite_vs_E9':
            position={}
            for side in ('LeftHand','RightHand'):
                rows=[r for r in detail['all_cost_differences'] if r['metric']=='world_hand_errors/position_RMS_error_cm/full/'+side]
                require(len(rows)==16,'Every original case in position readout')
                largest=max(rows,key=lambda r:r['delta'])
                position[side]=dict(worse_cases=sum(r['delta']>0 for r in rows),total_cases=16,
                    largest_absolute_delta_case=largest,selection='descriptive maximum cm increase of this pre-existing full-position metric; no candidate tuning')
            result[name]['full_world_hand_position']=position
    equal=[]
    for b in q['metric_files']:
        require(file_binding(b['path'])==b,'Bound per-case profile');bindings.append(b)
        m=read(b['path']);r,a=m['tracks']['reference'],m['tracks']['composite']
        names=[k for k in r['native173'] if any('/'+g in k for g in ('left_fingers','right_fingers','face','mouth_jaw','other_face'))]
        require(all(r['native173'][k]==a['native173'][k] for k in names),'Selected protected local profiles identical')
        equal.append(dict(identity=m['identity'],equal_fields=len(names)))
    for b in bindings:require(file_binding(b['path'])==b,'All original score inputs preserved')
    bounded_json(RUN/'explanatory_score_summary_v1.json',dict(status='SAVED_SCORE_DESCRIPTION_NOT_NEW_MEASUREMENT',comparisons=result,
        protected_local_profile_equal_cases=equal,coordinate_counts_not_independent_samples=True,
        no_new_physical_score=True,new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        original_quality_gates_unchanged=True,no_gain_or_new_direction_selected=True,queued_actions=[],bindings=bindings))
    print(json.dumps(dict(status='COMPLETE',protected_profile_equal_cases=len(equal),
        composite_gate=result['composite_vs_E9']['original_gate'],regressions=result['composite_vs_E9']['regressions_by_profile']),indent=2))


if __name__=='__main__':main()
