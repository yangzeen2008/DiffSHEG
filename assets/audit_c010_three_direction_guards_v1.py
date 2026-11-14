"""Independent original-JSON failure sets, coverage unions and scalar magnitudes."""
from collections import Counter
from pathlib import Path
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
OUT=ROOT/'logs/c010_three_direction_guard_review_CPU_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started=time.monotonic();result=read(OUT/'CPU_result_v1.json');inputs=read(OUT/'frozen_inputs_v1.json')
    for b in inputs['inputs']+result['source_bindings']:require(file_binding(b['path'])==b,'Immutable three-direction evidence')
    spec=read(ROOT/'logs/c010_fixed13_finite_real_20261026T041633Z/disabled_next_joint_guard_review_CPU_v1.json')
    packets=[read(b['path']) for b in spec['readback_bindings']];reported=read(OUT/'full76_three_direction_rows_v1.json')
    table={r['key']:r for r in reported['rows']};observed=read(OUT/'observed_guard_coverage_v1.json');failsets=[];checks=0
    def check(ok,message):
        nonlocal checks
        checks+=1;require(ok,message)
    for stage,p in enumerate(packets):
        failed=set();seen=set()
        for source in p['source_results']:
            name=source['identity']['clip'].split('_')[1].capitalize()
            for metric,base in source['metrics']['baseline'].items():
                key=name+'_'+metric;change=source['metrics']['plus'][metric]-base;tau=1e-8+1e-7*abs(base)
                bad=not(change < -tau) if metric=='range' else change>tau
                check(key in table and table[key]['identity']==source['identity'],'Original source/metric identity')
                check(table[key]['cells'][stage]['failed']==bad,'Independent original core gate')
                check(math.isclose(table[key]['cells'][stage]['change'],change,rel_tol=1e-12,abs_tol=1e-13),'Core effect magnitude')
                seen.add(key)
                if bad:failed.add(key)
            for row in source['native_rows']:
                key=name+'_'+row['group']+f"_amplitude_error_{row['start']}_{row['stop']}"
                base=row['absolute_GT_errors_radians']['baseline'];plus=row['absolute_GT_errors_radians']['plus'];change=plus-base;bad=plus>base
                check(key in table and table[key]['span']==[row['start'],row['stop']] and table[key]['side']==row['group'],'Original native coordinate support')
                check(table[key]['tau']==0 and table[key]['cells'][stage]['failed']==bad,'Independent zero-tolerance native gate')
                check(math.isclose(table[key]['cells'][stage]['change'],change,rel_tol=1e-12,abs_tol=1e-13),'Native effect magnitude')
                if base:check(math.isclose(table[key]['cells'][stage]['relative_baseline_percent'],100*change/base,rel_tol=1e-11,abs_tol=1e-12),'Relative original-error magnitude')
                seen.add(key)
                if bad:failed.add(key)
        check(len(seen)==76 and seen==set(table),'All76 original coordinates in each stage')
        failsets.append(failed)
    union=set.union(*failsets);intersection=set.intersection(*failsets)
    check(union==set(observed['ever_failed_keys']) and intersection==set(observed['persistent_failed_keys']),'Independent set union and intersection')
    patterns=Counter(''.join('1' if key in ss else '0' for ss in failsets) for key in table)
    check(dict(patterns)==result['pattern_counts'],'Independent complete failure patterns')
    known=set(observed['known13_keys']);inventory=read(spec['known13_inventory_binding']['path']);expected=[]
    for row in inventory['rows']:
        if 'objective_key' in row:expected.append(row['objective_key'])
        elif '40_50_amplitude_error' in row['name']:
            who=row['name'].split('_',1)[0];side='right_arm' if '_right40' in row['name'] else 'left_arm';expected.append(who+'_'+side+'_amplitude_error_40_50')
        else:expected.append(row['name'])
    check(known==set(expected) and len(known)==13,'Bound known13 registry mapped to original rows')
    check(union|known==set(observed['observed_guard_keys']) and union-known==set(observed['unmeasured_observed_guard_keys']),'Observed guard envelope exact')
    check(set(table)-(union|known)==set(observed['never_failed_but_unmeasured_keys']),'Never-failed unknowns remain unprotected')
    for k,size in enumerate((10,11,13)):check(not failsets[k]&set(expected[:size]),'All stage-protected coordinates pass actual outputs')
    for item in observed['by_source']:
        group={k for k in table if k.startswith(item['source']+'_')}
        check(item['unmeasured_inside_envelope']==len((union-known)&group),'Per-source missing envelope size')
    require('numpy' not in sys.modules and 'torch' not in sys.modules and time.monotonic()-started<180,'Bounded JSON-only audit')
    audit=dict(status='THREE_DIRECTION_ORIGINAL76_SETS_COVERAGE_AND_MAGNITUDES_PASS',checks=checks,CPU_seconds=time.monotonic()-started,
        failure_counts=[len(x) for x in failsets],ever_failed=len(union),persistent_failed=len(intersection),observed_guard=len(union|known),unmeasured_observed_guard=len(union-known),
        decision_scope='Checks evidence and arithmetic,not proof that the engineering shelving decision is the only possible choice.',
        new_model_calls=0,new_sampling=0,AD=0,updates=0,target_or_label_payload_reads=0,normal_arrays_parsed=0,
        source_binding=file_binding(__file__),result_binding=file_binding(OUT/'CPU_result_v1.json'),queued_actions=[])
    bounded_json(OUT/'independent_readback_v1.json',audit);print(json.dumps(audit))


if __name__=='__main__':main()
