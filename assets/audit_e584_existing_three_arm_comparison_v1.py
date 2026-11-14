"""Integrate three existing matched arms; descriptive source/seed sensitivity only."""
from pathlib import Path
import ast
import hashlib
import json
import math
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
NS='logs/e584_existing_three_arm_comparison_20261021'
SELF='assets/audit_e584_existing_three_arm_comparison_v1.py'
R580='logs/e580_matched_recipe_pilot_retry1_20261020'
R583='logs/e583_zero_expression_single_arm_20261021'
START=time.monotonic()


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def read(path):return json.loads((ROOT/path).read_text(encoding='utf8'))


def bind(path):
    require(time.monotonic()-START<60,'60-second CPU audit cap')
    raw=(ROOT/path).read_bytes()
    require(len(raw)<2<<20,'Only small JSON/source inputs')
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def check(b):require(bind(b['path'])==b,'Frozen input '+b['path'])


def mean(values):
    values=list(values);require(bool(values),'Nonempty mean');return math.fsum(values)/len(values)


def main():
    folder=ROOT/NS;folder.mkdir(exist_ok=False)
    h580=read('logs/e580_matched_pilot_bank_and_driver_20261020/current_handoff_and_result_v4.json')
    h583=read('logs/e583_zero_expression_pipeline_20261021/current_handoff_and_result_v1.json')
    score_bindings=[h580['score_binding'],h583['score_binding']]
    for b in score_bindings:check(b)
    s580,s583=[read(b['path']) for b in score_bindings]
    require(s580['status']==s583['status']=='PILOT_NOT_PROMISING','Preserve both fixed negative screens')
    unique={};binding_by_key={}
    for score in (s580,s583):
        require(score['cases']==64,'Complete original screen')
        for b in score['case_bindings']:
            check(b);row=read(b['path']);key=(row['recipe'],row['step'],row['seed'],row['source_index'])
            require(len(row['native173'])==173 and len(row['physical5985'])==5985,'Complete native scores')
            if key in unique:require(binding_by_key[key]==b and unique[key]==row,'Exact original velocity reuse')
            unique[key]=row;binding_by_key[key]=b
    seeds=[144123,244123];recipes=['zero','velocity','x0']
    expected={(a,t,s,i) for a in recipes for t in (0,240) for s in seeds for i in range(8)}
    require(set(unique)==expected and len(unique)==96,'Three complete arms, no exclusions')
    rows=list(unique.values());clips={}
    for i in range(8):
        names={r['clip'] for r in rows if r['source_index']==i};require(len(names)==1,'Stable clip identity');clips[i]=names.pop()
    # Directly check transitive matching rather than inferring it from outcome similarity.
    pairkeys=('step','indices','input_hash','rng_before','rng_after','noise_time_prefix_hash')
    triples=[]
    for j in range(241):
        paths=([R580+'/step_001_v1.json',R580+'/step_002_v1.json',R583+'/step_001_v1.json'] if j==0 else
               [R580+'/step_{:03d}_v1.json'.format(j+2),R580+'/step_{:03d}_v1.json'.format(j+242),R583+'/step_{:03d}_v1.json'.format(j+1)])
        values=[read(path) for path in paths]
        require([v['recipe'] for v in values]==['x0','velocity','zero'],'Exact arm identities')
        require(all(v['smoke']==(j==0) for v in values),'One discarded smoke per arm')
        require(all(all(v[k]==values[0][k] for k in pairkeys) for v in values),'All241 direct three-way draw matches')
        triples.append([bind(path) for path in paths])
    gpu580=read(R580+'/GPU_result_v1.json');gpu583=read(R583+'/GPU_result_v1.json')
    require(gpu580['common_initial_hash']==gpu583['common_initial_hash'],'Identical full initial tensor state')
    # The exact trained closure has no expression-recipe handling outside the network route.
    sys.path.insert(0,str(ROOT))
    from assets.e580_paired_recipe_methods_v1 import method_unit
    from assets.e582_expression_input_ablation_v1 import method_unit as route_unit
    trainer_ast,names=method_unit();compile(route_unit(),'declared_zero_route','exec')
    require('fm_expression_condition' not in ast.unparse(trainer_ast),'No extra flag behavior in the real trained closure')
    require('fm_expression_condition' not in (ROOT/'models/flow_matching.py').read_text('utf8'),'No extra flag behavior in the sampler')
    check(read('logs/e582_expression_route_CPU_20261021/CPU_plan_v1.json')['source_bindings'][2])
    wiring=read('logs/e582_expression_route_CPU_20261021/CPU_result_v1.json')
    require(wiring['zero_route_recipe_independent'] and wiring['full_state_hash_before']==gpu580['common_initial_hash'],'Prior real zero route formula-independence check')

    fields={'pose':'pose_RMS_radians','face':'face_RMSE_coefficients'}
    def averages(recipe,step=240,indices=None,seed=None):
        indexes=list(range(8)) if indices is None else list(indices)
        result={}
        for metric,field in fields.items():
            result[metric]=mean(mean(r[field] for r in rows if r['recipe']==recipe and r['step']==step and r['source_index']==i and (seed is None or r['seed']==seed)) for i in indexes)
        return result
    arms={a:{str(t):averages(a,t) for t in (0,240)} for a in recipes}
    for a in recipes:
        frozen=s580 if a in ('x0','velocity') else s583
        for step in (0,240):
            original=next(x for x in frozen['source_equal_weight_summaries'] if (x['recipe'],x['step'])==(a,step))
            require(all(arms[a][str(step)][metric]==original[metric] for metric in fields),'Exact original aggregates')
    pairs={}
    for a,b in (('velocity','zero'),('x0','zero'),('x0','velocity')):
        pair=a+'_over_'+b
        global_ratios={metric:arms[a]['240'][metric]/arms[b]['240'][metric] for metric in fields}
        source_rows=[]
        for i in range(8):
            aa,bb=averages(a,indices=[i]),averages(b,indices=[i])
            individual=[]
            for seed in seeds:
                av,bv=averages(a,indices=[i],seed=seed),averages(b,indices=[i],seed=seed)
                individual.append(dict(seed=seed,ratios={m:av[m]/bv[m] for m in fields}))
            source_rows.append(dict(source_index=i,clip=clips[i],ratios={m:aa[m]/bb[m] for m in fields},generation_seed_pairs=individual))
        seed_summaries=[]
        for seed in seeds:
            aa,bb=averages(a,seed=seed),averages(b,seed=seed)
            seed_summaries.append(dict(seed=seed,ratios={m:aa[m]/bb[m] for m in fields}))
        leave_one_source=[]
        for i in range(8):
            indexes=[j for j in range(8) if j!=i];aa,bb=averages(a,indices=indexes),averages(b,indices=indexes)
            leave_one_source.append(dict(omitted_clip=clips[i],retained_source_count=7,ratios={m:aa[m]/bb[m] for m in fields}))
        speaker_rows=[];leave_one_speaker=[]
        for speaker in ('1','2','3','4'):
            same=[i for i in range(8) if clips[i].split('_')[0]==speaker]
            other=[i for i in range(8) if i not in same]
            require(len(same)==2 and len(other)==6,'Four speakers, two sources each')
            aa,bb=averages(a,indices=same),averages(b,indices=same)
            speaker_rows.append(dict(speaker=speaker,source_indices=same,ratios={m:aa[m]/bb[m] for m in fields}))
            aa,bb=averages(a,indices=other),averages(b,indices=other)
            leave_one_speaker.append(dict(omitted_speaker=speaker,retained_source_count=6,ratios={m:aa[m]/bb[m] for m in fields}))
        consistency={}
        for m in fields:
            signs=[sum(z['ratios'][m]<1 for z in r['generation_seed_pairs']) for r in source_rows]
            consistency[m]=dict(source_mean_better=sum(r['ratios'][m]<1 for r in source_rows),source_mean_worse=sum(r['ratios'][m]>1 for r in source_rows),
                better_both_generation_seeds=signs.count(2),worse_both_generation_seeds=signs.count(0),mixed_generation_seed_signs=signs.count(1),
                leave_one_source_ratio_min=min(r['ratios'][m] for r in leave_one_source),leave_one_source_ratio_max=max(r['ratios'][m] for r in leave_one_source),
                leave_one_speaker_ratio_min=min(r['ratios'][m] for r in leave_one_speaker),leave_one_speaker_ratio_max=max(r['ratios'][m] for r in leave_one_speaker))
        pairs[pair]=dict(numerator=a,denominator=b,global_ratios=global_ratios,sourcewise=source_rows,generation_seed_summaries=seed_summaries,
            speakerwise=speaker_rows,leave_one_source_out=leave_one_source,leave_one_speaker_out=leave_one_speaker,consistency=consistency,
            inferential_role='Descriptive sensitivity only. Omissions never redefine the full result, select sources, retune gates or provide a CI/p-value.')
    require(not any(n in sys.modules for n in ('torch','numpy','scipy','models','trainers')),'Framework-free audit, no model/array loading')
    facts=dict(status='PASS_EXISTING_THREE_ARM_DESCRIPTIVE_INTEGRATION',original_E580_status=s580['status'],original_E583_status=s583['status'],
        original_score_bindings=score_bindings,case_bindings=list(binding_by_key.values()),three_way_update_receipt_bindings=triples,
        common_initial_tensor_hash=gpu580['common_initial_hash'],matched_real_updates_per_arm=240,discarded_smoke_updates_per_arm=1,
        case_count=96,training_initialization_seeds=1,generation_seeds=seeds,exposed_source_clips=8,speakers=4,
        all_arms=arms,pairwise=pairs,zero_control_scope='All51 direct expression-to-gesture inputs, including known-prefix information; each modality retains its own prefix and audio.',
        x0_over_zero_role='Post-result descriptive whole-route contrast assembled from existing runs; not an E583 preregistered new test or a formula-only effect.',
        no_population_inference=True,no_source_exclusion_in_primary_result=True,new_GPU_calls=0,new_updates=0,new_generation=0,
        next_action='Do not extend these short pilots or promote zero as default. Retain source-dependent effects and both negative prespecified screens; no new training queued.',
        source_bindings=[bind(x) for x in (SELF,'models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py','assets/e582_expression_input_ablation_v1.py')],
        CPU_seconds=time.monotonic()-START)
    with (folder/'three_arm_descriptive_comparison_v1.json').open('x',encoding='utf8') as stream:json.dump(facts,stream,sort_keys=True,ensure_ascii=False,allow_nan=False)
    print(json.dumps(dict(status=facts['status'],cases=96,seconds=facts['CPU_seconds'],pairs={k:dict(ratios=v['global_ratios'],consistency=v['consistency'],seed_summaries=v['generation_seed_summaries']) for k,v in pairs.items()}),ensure_ascii=False))


if __name__=='__main__':main()
