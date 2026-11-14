"""Correct the descriptive margin to the original baseline-based convention.

Existing risks, reductions and numerical quality gates are unchanged.
"""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_C7_matched_risk_transfer_CPU_20261107_v1'
OUT=ROOT/'logs/c010_C7_matched_risk_transfer_CPU_20261107_v2'


def bind(p):
    raw=p.read_bytes()
    return dict(path=str(p.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def main():
    assert not OUT.exists()
    p=OLD/'result_v1.json';source=json.loads(p.read_text(encoding='utf-8'))
    prior=json.loads((OLD/'completion_v1.json').read_text(encoding='utf-8'))
    assert bind(p) in prior['output_bindings']
    inputs=prior['input_bindings']+[bind(p),bind(OLD/'completion_v1.json'),
        bind(ROOT/'assets/c010_auxiliary_bundle_fixed_risk_v1.py')]
    assert all(bind(Path(b['path']))==b for b in inputs)
    definition=json.loads(Path(source['definition_binding']['path']).read_text(encoding='utf-8'))
    rel=definition['grid']['risk_direction_relative_resolution']
    absolute=definition['grid']['risk_direction_absolute_resolution']
    result=copy.deepcopy(source);changes=0;directions=0
    lists=['rows','aggregate_CFM_and_nine','Lawrence_all_ten',
        'aggregate_weighted_exceptions_to_A_C7_B_order']
    for name in lists:
        for row in result[name]:
            values=row['values']
            pairs=[(row['change_from_E9'][t],values['E9'],values[t]) for t in ('A','C7','B')]
            pairs += [(row['C7_vs_A'],values['A'],values['C7']),
                      (row['C7_vs_B'],values['B'],values['C7'])]
            for pair,a,b in pairs:
                epsilon=absolute+rel*abs(a)
                direction='lower' if b<a-epsilon else 'higher' if b>a+epsilon else 'within_original_numeric_resolution'
                changes+=pair['resolution_margin']!=epsilon;directions+=pair['direction']!=direction
                pair['resolution_margin']=epsilon;pair['direction']=direction
    assert directions==0,'Any direction change needs a new interpretation'
    # Remove only the corrected envelope fields to prove all other values match.
    def strip(obj):
        if isinstance(obj,dict):return {k:strip(v) for k,v in obj.items() if k!='resolution_margin'}
        if isinstance(obj,list):return [strip(v) for v in obj]
        return obj
    assert strip(result)==strip(source)
    result['resolution_correction']=dict(original_formula='absolute + relative * abs(baseline)',
        v1_formula='absolute + relative * max(abs(baseline),abs(candidate))',
        changed_margin_fields=changes,changed_direction_fields=0,
        original_risks_reductions_and_quality_gates_unchanged=True,v1_preserved=True)
    OUT.mkdir()
    target=OUT/'result_v2.json'
    with target.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    assert all(bind(Path(b['path']))==b for b in inputs)
    with (OUT/'completion_v2.json').open('x',encoding='utf-8',newline='\n') as f:
        json.dump(dict(status='COMPLETE_SAVED_RISK_INTERPRETATION_ORIGINAL_MARGIN_V2',
            input_bindings=inputs,inputs_unchanged=True,source_binding=bind(Path(__file__)),
            output_bindings=[bind(target)],CSV_values_and_directions_unchanged=str(OLD/'all330_common_definition_risks_v1.csv'),
            model_calls=0,VJPs=0,updates=0,new_generation=0,new_measurements=0,new_risk_or_quality_scores=0,
            queue=[]),f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status='CORRECTED_BASELINE_MARGIN_ONLY',changed_margin_fields=changes,
        changed_directions=directions,scalar_values_unchanged=True,old_outputs_preserved=True,model_calls=0)))


if __name__=='__main__':main()
