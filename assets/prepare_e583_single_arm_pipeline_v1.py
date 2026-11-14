"""Derive real single-arm workers from frozen E580 methods and freeze new inputs."""
from pathlib import Path
import ast
import copy
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.e583_pipeline_contract_v1 import p
SELF='assets/prepare_e583_single_arm_pipeline_v1.py'
GPU='assets/e583_single_arm_gpu_worker_v1.py'
CPU='assets/e583_single_arm_score_worker_v1.py'
OWNER='assets/run_e583_single_arm_v1.py'


def replace(text,old,new,n=1):
    p.require(text.count(old)==n,'Exact reviewed replacement '+old[:90])
    return text.replace(old,new)


def main():
    p.c.framework_free();folder=ROOT/p.NS;folder.mkdir(exist_ok=False)
    prior=previous_plan=p.read('logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json')
    protocol_binding=p.bind('logs/e582_expression_route_CPU_20261021/single_new_arm_no_expression_protocol_v1.json')
    protocol=p.read(protocol_binding['path'])
    original_run='logs/e580_matched_recipe_pilot_retry1_20261020'
    original_gpu_binding=p.bind(original_run+'/GPU_result_v1.json');original_gpu=p.read(original_gpu_binding['path'])
    smoke=p.bind(original_run+'/step_002_v1.json')
    updates=[p.bind(original_run+'/step_{:03d}_v1.json'.format(i)) for i in range(243,483)]
    original_source_bindings={b['path']:b for b in prior['source_bindings']+prior['input_bindings']}
    source_inputs=['assets/e580_paired_recipe_gpu_worker_v2.py','assets/e580_paired_recipe_score_worker_v3.py']
    gpu=(ROOT/source_inputs[0]).read_text('utf8')
    gpu=replace(gpu,'from assets import run_e580_matched_recipe_pilot_v3 as current','from assets import e583_pipeline_contract_v1 as current')
    gpu=gpu.replace('E580_PILOT_NONCE','E583_PILOT_NONCE')
    gpu=replace(gpu,'from models.transformer import UniDiffuser','from assets.e582_expression_input_ablation_v1 import load_experimental_class\n    UniDiffuser=load_experimental_class()')
    gpu=replace(gpu,'time.monotonic()-began < 1500','time.monotonic()-began < 900')
    gpu=gpu.replace("'GPU phase1500 seconds'","'GPU phase900 seconds'")
    gpu=replace(gpu,"> 240*10**9","> 300*10**9")
    gpu=gpu.replace('7000','3500').replace('482','241').replace('3 << 30','2 << 30')
    gpu=replace(gpu,"('common_initial_model_v1.pt', 'x0_final_model_v1.pt', 'velocity_final_model_v1.pt')","('zero_final_model_v1.pt',)")
    gpu=replace(gpu,'initial_hash = tensor_hash(initial.items())',"initial_hash = tensor_hash(initial.items())\n    p.require(initial_hash==plan['reference']['common_initial_tensor_hash'],'Exact original full model-state initialization')")
    gpu=replace(gpu,"initial_binding = save_state('common_initial_model_v1.pt', initial)","initial_binding = plan['reference']['common_initial_state_binding']")
    gpu=replace(gpu,'opt.fm_expression_condition = recipe',"opt.fm_expression_condition = 'velocity'\n        model.experimental_expression_route = 'zero'")
    old="""        if opt.fm_expression_condition == 'x0': first_pair_records[key] = dict(record)
        else: p.require(record == first_pair_records[key], 'Exact paired inputs/RNG/target/time/prefix')"""
    new="""        binding = plan['reference_smoke_binding'] if is_smoke else plan['reference_update_bindings'][step]
        p.check(binding, budget)
        reference=p.read(binding['path'])
        pairkeys=('step','indices','input_hash','rng_before','rng_after','noise_time_prefix_hash')
        p.require(reference['recipe']=='velocity' and reference['smoke']==is_smoke and all(record[k]==reference[k] for k in pairkeys),
            'Original velocity input/RNG/target/time/prefix exact before optimizer update')"""
    gpu=replace(gpu,old,new)
    gpu=replace(gpu,"record.update(recipe=opt.fm_expression_condition", "record.update(recipe='zero'")
    gpu=replace(gpu,"probes.append(dict(recipe=opt.fm_expression_condition", "probes.append(dict(recipe='zero'")
    gpu=replace(gpu,"format(opt.fm_expression_condition, step, gen_seed)","format('zero', step, gen_seed)")
    gpu=replace(gpu,"evaluations.append(dict(recipe=opt.fm_expression_condition","evaluations.append(dict(recipe='zero'")
    gpu=replace(gpu,"for recipe in ('x0', 'velocity'):","for recipe in ('zero',):",n=2)
    gpu=replace(gpu,'dict(forwards=6886, updates=241, smoke_updates=2, pilot_updates=480)','dict(forwards=3443, updates=241, smoke_updates=1, pilot_updates=240)')
    gpu=replace(gpu,'len(evaluations) == 8 and len(probes) == 4 and len(step_rows) == 241','len(evaluations) == 4 and len(probes) == 2 and len(step_rows) == 241')
    gpu=replace(gpu,'common_initial_hash=initial_hash, common_initial_state=initial_binding, smokes=smokes, probes=probes, evaluations=evaluations,',
        "common_initial_hash=initial_hash, common_initial_state=initial_binding, smokes=smokes, probes=probes+[row for row in plan['reference_GPU_probes'] if row['recipe']=='velocity'], evaluations=evaluations,")
    # GPU imports/scoring stay strictly split: labels are not added to GPU allowbanks.
    cpu=(ROOT/source_inputs[1]).read_text('utf8')
    cpu=replace(cpu,'from assets import run_e580_matched_recipe_pilot_v3 as current','from assets import e583_pipeline_contract_v1 as current')
    cpu=replace(cpu,"'/CPU_continuation_token_v1.json'","'/run_consumed_v1.json'")
    cpu=cpu.replace('E580_PILOT_NONCE','E583_PILOT_NONCE')
    cpu=replace(cpu,'dict(forwards=6886, updates=482, smoke_updates=2, pilot_updates=480)','dict(forwards=3443, updates=241, smoke_updates=1, pilot_updates=240)')
    cpu=replace(cpu,"for recipe in ('x0','velocity') for step", "for recipe in ('zero',) for step")
    cpu=replace(cpu,"len(gpu['evaluations']) == 8","len(gpu['evaluations']) == 4")
    cpu=replace(cpu,"folder/'CPU_review_continuation_v1'","folder/'CPU_scores_v1'")
    cpu=replace(cpu,'time.monotonic()-began < 480','time.monotonic()-began < 180')
    cpu=cpu.replace('CPU continuation480-second/RSS cap','CPU180-second/RSS cap')
    cpu=replace(cpu,"> 60*10**9","> 120*10**9")
    cpu=cpu.replace('3<<30','2<<30')
    start=cpu.index('    # Independent readback of every actual real update')
    end=cpu.index('    for capture in sorted',start)
    cpu=cpu[:start]+"""    # Verify the exact original draw receipts again, independently of the GPU worker.
    pairkeys=('step','indices','input_hash','rng_before','rng_after','noise_time_prefix_hash')
    steps=[p.read(p.RUN+'/step_{:03d}_v1.json'.format(i)) for i in range(1,242)]
    references=[plan['reference_smoke_binding']]+plan['reference_update_bindings']
    for actual,binding in zip(steps,references):
        p.check(binding,budget);reference=p.read(binding['path'])
        p.require(actual['recipe']=='zero' and reference['recipe']=='velocity' and actual['smoke']==reference['smoke']
            and all(actual[k]==reference[k] for k in pairkeys),'All241 exact reference draws')
    case_bindings=list(plan['reference']['all_32_score_bindings'])
    records=[]
    for binding in case_bindings:
        p.check(binding,budget);row=p.read(binding['path'])
        p.require(row['recipe']=='velocity' and len(row['native173'])==173 and len(row['physical5985'])==5985,'Full unchanged reference record')
        records.append(row)
"""+cpu[end:]
    cpu=cpu.replace("('x0','velocity')","('velocity','zero')")
    cpu=replace(cpu,"denom = final['velocity'][key]","denom = final['zero'][key]")
    cpu=replace(cpu,"final['x0'][key]/denom","final['velocity'][key]/denom")
    cpu=replace(cpu,"a,b = final['x0']['activity'][group],final['velocity']['activity'][group]","a,b = final['velocity']['activity'][group],final['zero']['activity'][group]")
    cpu=cpu.replace('all173_x0_minus_velocity','all173_enabled_minus_zero')
    cpu=replace(cpu,'cases=64, native_metrics_per_case=173','comparison_orientation=\'enabled_velocity_over_zero_input\', new_cases=32, reused_reference_cases=32, cases=64, native_metrics_per_case=173')
    for path,source in ((GPU,gpu),(CPU,cpu)):
        compile(source,path,'exec')
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as stream:stream.write(source)
    inputs=[p.bind(path) for path in source_inputs]
    # Retain all original formula/layout/primitive dependencies and add new execution sources.
    added=[p.bind(path) for path in (SELF,GPU,CPU,OWNER,'assets/e583_pipeline_contract_v1.py','assets/e582_expression_input_ablation_v1.py')]
    plan=copy.deepcopy(prior)
    plan.update(entry_source=OWNER,default_entry='CPU validation only',source_bindings=prior['source_bindings']+added,
        input_bindings=prior['input_bindings']+added,protocol_binding=protocol_binding,
        reference=protocol['reference'],reference_smoke_binding=smoke,reference_update_bindings=updates,
        reference_GPU_probes=original_gpu['probes'],reference_GPU_result_binding=original_gpu_binding,
        expected_forwards=3443,hard_forward_cap=3500,total_owner_seconds=1200,GPU_phase_seconds=900,CPU_score_seconds=180,
        cleanup_reserve_seconds=120,export_limit_bytes=2<<30,
        automatic_retry=False,automatic_followup=False,actual_prior_attempt_updates=0,
        reference_reuse_requires_exact_draws=True,training_ready=False)
    p.save(folder,'launch_plan_v1.json',plan)
    p.save(folder,'worker_derivation_v1.json',dict(status='COMPILED_REAL_WORKER_DERIVATION',deriver_binding=p.bind(SELF),
        original_worker_bindings=inputs,new_worker_bindings=[p.bind(GPU),p.bind(CPU)],new_source_bindings=added,
        model='Full production UniDiffuser with declared isolated51-input ablation',synthetic_training_callbacks=False,
        old_training_and_64_scoring_unchanged=True,new_GPU_calls=0,new_updates=0))
    print(json.dumps(dict(status='COMPILED_E583_SINGLE_NEW_ARM_PIPELINE',plan=p.bind(p.PLAN)),ensure_ascii=False))


if __name__=='__main__':main()
