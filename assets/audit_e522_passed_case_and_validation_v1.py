"""Independent rational guard review and stdlib NPZ input readback."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,hashlib,json,math,struct,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e522_passed_case_and_validation_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def npz(path):
    result={}
    with zipfile.ZipFile(ROOT/path) as z:
        for name in z.namelist():
            raw=z.read(name);p.c.require(raw[:8]==b'\x93NUMPY\x01\x00','Original NPY1 input format')
            size=struct.unpack('<H',raw[8:10])[0];meta=ast.literal_eval(raw[10:10+size].decode('latin1'))
            formats={'<f8':'d','<f4':'f','<i4':'i'}
            p.c.require(meta['descr'] in formats and not meta['fortran_order'],'Original C-order input types')
            data=memoryview(raw[10+size:]).cast(formats[meta['descr']])
            p.c.require(len(data)==math.prod(meta['shape']) and all(math.isfinite(x) for x in data),'All input values finite and complete')
            result[name[:-4]]=(meta,data)
    return result


def main():
    p.c.framework_free();began=time.monotonic();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for k in ('metric_binding','physical_binding','validation_design_binding'):p.verify(result[k])
    metrics=p.read(result['metric_binding']['path']);side_result=p.read(result['physical_binding']['path'])
    design=p.read(result['validation_design_binding']['path']);actual=p.read(plan['actual_details_binding']['path'])
    actual_plan=p.read(p.PRIOR+'/execution_plan_v1.json');old=p.read(actual_plan['E515_details_binding']['path'])
    model=p.read(plan['model_binding']['path']);caps={r['metric']:r['original_native_cap'] for r in model['native173_original_direct_guards']}
    count_worse=count_resolved=count_kept=0
    for row in metrics['rows']:
        key=row['metric'];new=F(actual['native']['profiles']['fixed_candidate'][key]);prev=F(old['native']['profiles']['fixed_candidate'][key]);cap=F(caps[key])
        p.c.require(F(row['E521_value'])==new and F(row['E515_value'])==prev and F(row['original_cap'])==cap
            and F(row['E521_exact_cap_headroom'])==cap-new>=0 and F(row['exact_change_from_E515'])==new-prev
            and row['worsened_from_E515']==(new>prev) and row['resolved_E515_failure']==(prev>cap>=new)
            and row['retained_E515_pass']==(prev<=cap and new<=cap),'All173 exact old/new decisions and regressions')
        count_worse+=new>prev;count_resolved+=prev>cap>=new;count_kept+=prev<=cap and new<=cap
    p.c.require(len(metrics['rows'])==len({r['metric'] for r in metrics['rows']})==173
        and (count_worse,count_resolved,count_kept)==(121,4,169),'Every metric preserved once; no selective summary')
    digest=hashlib.sha256();slacks={};minima=[]
    for i,(row,value) in enumerate(zip(model['primitive_rows'],actual['all5985_actual_values'])):
        p.c.require(value['index']==i and value['key']==row['key'],'All primitive identities')
        v=F(value['value']);bounds=[F(Decimal(row['upper_exact']))-v,v-F(Decimal(row['lower_exact']))]
        for offset,s in enumerate(bounds):
            side=2*i+offset;p.c.require(s>0,'Every actual original side strictly positive in stored exact values')
            digest.update(('{}|{}\n'.format(side,s)).encode('ascii'));slacks[side]=s
    p.c.require(len(slacks)==11970 and digest.hexdigest()==side_result['all11970_exact_slack_sha256']
        and side_result['positive_slack_sides']==11970 and side_result['zero_slack_sides']==0,'Full exact original-side readback hash')
    four=side_result['four_E515_failed_sides']
    p.c.require([r['original_side_index'] for r in four]==[19,25,228,262]
        and all(F(r['E515_exact_slack'])<0<F(r['E521_exact_slack'])==slacks[r['original_side_index']] for r in four),
        'Four previously failed physical sides now actually positive')
    overshoot=[r['original_side_index'] for r in four if r['observed_new_adverse_error_exceeds_fixed_reserve']]
    p.c.require(overshoot==[19] and all(F(r['exact_new_adverse_prediction_error'])>F(r['fixed_empirical_reserve'])
        for r in four if r['original_side_index'] in overshoot),'Observed reserve is not a certified bound, even in passing case')
    card=p.read(p.CARD);p.verify(card['bank_binding']);bank=npz(card['bank_binding']['path']);tuning=npz(plan['current_bank_binding']['path'])
    tree=ast.parse((ROOT/p.CORE).read_text('utf8'));spec=ast.literal_eval(next(n.value for n in tree.body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BANK_SPEC' for t in n.targets)))
    code={'float32':'<f4','float64':'<f8','int32':'<i4'}
    p.c.require(set(bank)==set(spec) and len(bank)==16,'Exactly sixteen original open-val input fields')
    for name,(dtype,shape) in spec.items():p.c.require(bank[name][0]['descr']==code[dtype] and tuple(bank[name][0]['shape'])==shape,'Independent bank shape/type: '+name)
    for name in ('aa_mean','aa_std','face_mean','face_std'):
        p.c.require(bank[name][0]==tuning[name][0] and bank[name][1].tobytes()==tuning[name][1].tobytes(),'Statistics byte-identical to tuning bank: '+name)
    target=bank['target'][1];joined=bank['target_joined'][1];audio=bank['audio'][1];speakers=bank['speaker'][1]
    for source in range(4):
        offset=source*16*34*192;parts=[target[offset:offset+34*192].tobytes()]
        p.c.require(all(x==source for x in speakers[source*16:(source+1)*16]),'Original zero-based speaker values')
        for w in range(1,16):
            left=offset+(w-1)*34*192;right=offset+w*34*192
            p.c.require(target[left+10*192:left+34*192].tobytes()==target[right:right+24*192].tobytes(),'All60 original target overlaps')
            parts.append(target[right+24*192:right+34*192].tobytes())
            shift=((100+10*w)*16000)//15-((100+10*(w-1))*16000)//15
            al=(source*16+w-1)*36266;ar=al+36266
            p.c.require(audio[al+shift:al+36266].tobytes()==audio[ar:ar+36266-shift].tobytes(),'All60 physical sample-aligned audio overlaps')
        p.c.require(b''.join(parts)==joined[source*184*192:(source+1)*184*192].tobytes(),'All four184-frame joined targets')
    p.c.require(len(design['cases'])==8 and design['independent_clip_count']==4 and design['rollouts_for_full_plan']==24
        and design['bank_binding']==card['bank_binding'] and not design['current_Scott_absolute_caps_transfer_allowed']
        and not design['GPU_execution_ready'] and not design['runtime_implementation_ready']
        and not design['remaining_cases_auto_authorized'] and not design['historical_branch_outputs_read']
        and not design['sealed_outputs_read'],'Eight frozen development cases, no independent-test or runtime-ready claim')
    for i,clip in enumerate(card['clips']):
        for j,seed in enumerate((144123,244123)):
            case=design['cases'][2*i+j]
            p.c.require(case['clip_id']==clip['clip'] and case['seed']==seed and case['source_index']==i
                and case['speaker_bank_value']==i and case['val_cache_window_indices']==clip['window_indices'][:4]
                and case['window_indices']==[0,1,2,3] and case['raw_source_score_frames15']==[100,160]
                and case['raw_source_visible_frames15']==[100,164] and not case['GT_prefixes_authorized']
                and set(case['point_order'])=={'unmoved_B1','original_CFM_fixed_point','fixed_E521'},'Predetermined complete case routing')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json');p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original CPU review resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process'];fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    for row in actual_plan['sources']+actual_plan['protected']+actual_plan['small_inputs']:p.c.verify(row)
    for b in plan['input_bindings']:p.verify(b)
    p.save('independent_exact_guards_and_stdlib_val_readback_v1.json',dict(status='PASS_INDEPENDENT_PASSING_CASE_AND_EXPOSED_VAL_INPUTS',
        exact_native_metrics=173,E515_resolved=4,E515_retained=169,E515_numeric_worsenings=121,
        exact_positive_original_sides=11970,actual_slack_sha256=digest.hexdigest(),
        four_resolved_physical_side_indices=[19,25,228,262],fixed_reserve_overshoot_in_passed_four=[19],
        empirical_reserve_is_certified_error_bound=False,open_val_bank_SHA256=card['bank_binding']['sha256'],
        independently_decoded_input_fields=16,target_overlap_pairs=60,audio_overlap_pairs=60,joined_targets_frames_per_source=184,
        current_tuning_statistics_bitwise_equal=True,frozen_development_cases=8,distinct_source_clips=4,
        val_prior_exposure_disclosed=True,new_independent_test_claim=False,GPU_execution_ready=False,
        CFM_large_map_full_SHA_reverified=False,original_CPU_exit_fact=fact,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_output_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0,
        CPU_review_seconds=time.monotonic()-began))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E522',original_positive_sides=11970,exposed_val_cases=8,
        reserve_overshoot_despite_pass=[19],original_CPU_exit_fact=fact)))


if __name__=='__main__':main()
