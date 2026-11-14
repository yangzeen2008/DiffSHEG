"""One CPU preparation: real banks, exact source closure, prospective score plan, actual owner guards."""
from pathlib import Path
import ast, builtins, dis, json, os, sys, time, types, uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v1 as p
from assets.e580_paired_recipe_methods_v1 import method_unit

PREV = 'logs/e579_matched_recipe_pilot_protocol_20261020'
SELF = 'assets/prepare_e580_paired_recipe_driver_v1.py'
NEW = [SELF, p.SELF, 'assets/e580_paired_recipe_methods_v1.py',
    'assets/e580_paired_recipe_gpu_worker_v1.py', 'assets/e580_paired_recipe_score_worker_v1.py']


def main():
    p.c.framework_free(); out = ROOT/p.NS
    protocol = p.read(PREV+'/one_matched_existing_condition_recipe_pilot_protocol_v1.json')
    scope = p.read(PREV+'/next_CPU_minimal_selected_bank_and_paired_driver_scope_v1.json')
    for binding in scope['input_bindings']+protocol['input_bindings']: p.check(binding)
    manifest_path = p.NS+'/selected_bank_export_manifest_v1.json'
    manifest = p.read(manifest_path); outcome_path = p.NS+'/actual_bank_export_outcome_v1.json'; outcome = p.read(outcome_path)
    p.require(manifest['status'] == 'PASS_E580_REAL_SELECTED_CACHE_EXPORT' and manifest['all_real_dataset_method_parity']
        and manifest['all_time_overlap_exact'] and manifest['LMDB_environment_closed'] and not manifest['models_loaded']
        and not manifest['CUDA_initialized'] and manifest['optimizer_updates'] == 0, 'Actual export and unchanged production dataset parity')
    p.require(not outcome['errors'] and outcome['resources_closed'], 'Owned bank exporter already closed')
    for binding in manifest['bank_bindings'].values(): p.check(binding)
    # Preserve only metric topology; never import the old case-specific physical bounds.
    origin_path = 'logs/e430_complete_affine23_20261018/primitive_affine_contract23_v1.json'
    origin = p.read(origin_path)
    topology = dict(primitive_rows=[{key: row[key] for key in ('family','key','lineage')} for row in origin['primitive_rows']],
        original_topology_binding=p.bind(origin_path), old_acceptance_bounds_present=False)
    topology_path = p.NS+'/physical_value_topology_only_v1.json'
    if (ROOT/topology_path).exists():
        p.require(p.read(topology_path) == topology, 'Previously published immutable value topology')
        topology_binding = p.bind(topology_path)
    else:
        topology_binding = p.save(out,'physical_value_topology_only_v1.json',topology)
    unit, names = method_unit(); bytecode = compile(unit,'trainers/ddpm_beat_trainer.py','exec')
    code_objects = [bytecode]; globals_used = set()
    while code_objects:
        code = code_objects.pop()
        globals_used.update(instruction.argval for instruction in dis.get_instructions(code) if instruction.opname in ('LOAD_GLOBAL','LOAD_NAME'))
        code_objects.extend(value for value in code.co_consts if isinstance(value,types.CodeType))
    allowed = set(dir(builtins)) | {'__name__','torch','np','math','os','json','OrderedDict','F','rot_cvt','clip_grad_norm_','dist','staticmethod','pjoin'}
    for source in ('utils/prefix_conditioning.py','utils/temporal_training.py','utils/training_safety.py'):
        tree = ast.parse((ROOT/source).read_text('utf8'))
        allowed.update(node.name for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)))
        for node in tree.body:
            if isinstance(node,(ast.Assign,ast.AnnAssign)):
                targets = node.targets if isinstance(node,ast.Assign) else [node.target]
                allowed.update(target.id for target in targets if isinstance(target,ast.Name))
    # Class bodies refer to their own __module__/__qualname__ plus exact methods.
    p.require(not globals_used - allowed - set(names), 'Static exact trainer global closure: '+str(sorted(globals_used-allowed-set(names))))
    for source in NEW: compile((ROOT/source).read_text('utf8'),source,'exec')
    sources = set(NEW)
    for package in ('models','utils','datasets'):
        sources.update(path.relative_to(ROOT).as_posix() for path in (ROOT/package).rglob('*.py') if '__pycache__' not in path.parts)
    sources.update(('trainers/ddpm_beat_trainer.py','assets/experimental_rollout_pair_quality_v1.py',
        'assets/saved_output_proxy_e433_v1.py','assets/worker_platform_cache_e390_v1.py',
        'assets/audit_e273_single_real_field_precision_v1.py','assets/execute_e580_selected_bank_v1.py',
        'assets/probe_e250_cold_sampling_cost_v2.py','assets/finalize_e431_screen23_v1.py'))
    sources.update(path.relative_to(ROOT).as_posix() for path in (ROOT/'assets').glob('development_sampling*.py'))
    source_bindings = [p.bind(source) for source in sorted(sources)]
    env_binding = p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    platform_binding = p.bind('logs/e433_saved_output_proxy_preparation_20261019/platform_metadata_v1.json')
    plan = dict(status='CPU_PREPARED_RUNTIME_NOT_EXERCISED_TRAINING_NOT_AUTHORIZED', banks=manifest['bank_bindings'],bank_schema=manifest['bank_shapes'],
        exact_trainer_methods=names, source_bindings=source_bindings, variant_bindings=protocol['variant_bindings'],
        selection_binding=protocol['data_binding'], schedule_binding=protocol['schedule_binding'],
        environment_binding=env_binding, platform_binding=platform_binding, primitive_topology_binding=topology_binding,
        owner_seconds=1800, GPU_phase_seconds=1500, CPU_score_seconds=180, cleanup_reserve_seconds=60,
        expected_forwards=6886, hard_forward_cap=7000, optimizer_update_cap=482, export_limit_bytes=3<<30,
        numerical_resolution_floor=1e-12, independent_metric_absolute_tolerance=1e-8, independent_metric_relative_tolerance=1e-7,
        numerical_resolution_note='Zero or <=1e-12 activity/ratio denominator -> unresolved; no epsilon division. Numerical convention frozen before outputs, no change to scientific margins.',
        common_administrative_overrides=dict(mean_pose_path='own absent bank_only_statistics path; real FlowMatching.set_axis_angle_stats from selected bank',
            save_root='own new run namespace',model_dir='own new run namespace',meta_dir='own new run namespace',device='cuda:0',is_train=True,mode='train',resume=False),
        input_bindings=source_bindings+protocol['variant_bindings']+[protocol[key] for key in ('data_binding','schedule_binding','pairing_binding','evaluation_binding','resources_binding')]
            +[p.bind(manifest_path),p.bind(outcome_path),p.bind(PREV+'/next_CPU_minimal_selected_bank_and_paired_driver_scope_v1.json'),env_binding,platform_binding,topology_binding],
        new_GPU_calls=0,model_loaded=False,optimizer_updates=0,automatic_retry=False,automatic_followup=False,
        default_entry='CPU validation only', runtime_tested=False,training_authorization_present=False)
    plan_binding = p.save(out,'paired_pilot_launch_plan_v1.json',plan)
    validation = p.validate(); p.save(out,'CPU_driver_source_bank_schedule_validation_v1.json',validation)
    env = p.read(env_binding['path']); guards = []
    for mode in ('STOP','DEADLINE'):
        folder = out/('paired_owner_'+mode+'_guard'); folder.mkdir(exist_ok=False)
        start = time.monotonic_ns()-(1799*10**9 if mode == 'DEADLINE' else 0)
        token = dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+1800*10**9,executor_binding=p.bind(p.SELF))
        p.save(folder,'token_v1.json',token)
        result = p.owned(folder,'CPU',token,env,mode)
        p.require(not result['errors'] and result['resources_closed'],'Actual original 1800s guard closed '+mode)
        fact = p.read((folder/'guard_result_v1.json').relative_to(ROOT).as_posix())
        p.require(fact['status'] == 'PASS_ACTUAL_1800S_OWNER_GUARD', 'Worker detected real STOP/deadline')
        proc = result['owned_cleanup']['popen_close']['original_process']
        from assets.audit_e273_single_real_field_precision_v1 import not_live
        exit_fact = not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
        guards.append(dict(mode=mode,result=fact,original_process_exit_verified=exit_fact))
    action_card = dict(status='READY_FOR_EXPLICIT_TRAINING_REQUEST_WITH_RUNTIME_GATES', launch_plan_binding=plan_binding,
        action_name='START_ONE_E580_MATCHED_RECIPE_TRAINING_PILOT', current_authorization='CPU_PREPARATION_ONLY', actual_updates=0,
        research_question=protocol['research_question'], training='24 exposed fit sources384 windows; both existing recipes240 updates each, plus2 discarded smoke updates',
        monitor='8 disjoint exposed development sources; 2 seeds; steps0/240; all64 cases',
        limits='One1800-second owner,482 total updates,6886 expected/7000 hard forwards,3GiB exports,8GiB host RSS,6GiB allocated/8GiB reserved GPU',
        runtime_admission='10GiB free host RAM and9GiB free on frozen GPU UUID; actual imports/construction/smokes still untested; fail closed, no automatic retry',
        command='.venv/Scripts/python.exe -B -X utf8 assets/run_e580_matched_recipe_pilot_v1.py --execute-with-human-training-authorization <human_action_receipt.json>',
        receipt_fields=dict(action='START_ONE_E580_MATCHED_RECIPE_TRAINING_PILOT',human_requested_training=True,maximum_attempts=1,launch_plan_binding=plan_binding),
        receipt_created_now=False,no_manuscript=True,no_default_promotion=True)
    p.save(out,'one_concrete_training_action_card_v1.json',action_card)
    p.save(out,'CPU_preparation_completion_v1.json',dict(status='PASS_E580_REAL_BANK_AND_PAIRED_DRIVER_CPU_PREPARATION',
        selected_raw_records=416,bank_bytes=sum(b['bytes'] for b in manifest['bank_bindings'].values()),actual_dataset_parity=True,
        actual_owner_guards=guards,all_guards_closed=True,new_model_calls=0,new_GPU_calls=0,optimizer_updates=0,
        actual_model_runtime_tested=False,training_started=False,CPU_validation=validation['status'],launch_plan_binding=plan_binding))
    p.c.framework_free()
    print(json.dumps(dict(status='PASS_E580_REAL_BANK_AND_PAIRED_DRIVER_CPU_PREPARATION',records=416,actual_guards_closed=2,
        model_loaded=False,new_GPU_calls=0,optimizer_updates=0),ensure_ascii=False))


if __name__ == '__main__': main()
