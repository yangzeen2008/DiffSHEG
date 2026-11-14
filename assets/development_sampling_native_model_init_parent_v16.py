"""One source-bound E200 native model-initialization actor; default has no I/O."""
from pathlib import Path
import copy
import hashlib
import json
import math
import os
import stat
import sys
import time
import types

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / 'logs/e228_native_executor_candidate_20261012'
BOOTSTRAP = 'assets/development_sampling_native_model_init_bootstrap_v16.py'
NATIVE_ACTIVATION_ENABLED = False


def _require_candidate_activation():
    if NATIVE_ACTIVATION_ENABLED is not True:
        raise RuntimeError('E228 source-prepared candidate; native/model activation is disabled')


def bootstrap():
    _require_candidate_activation()
    # Keep this initial routine identical to the parent raw bootstrap.
    def read(path, maximum):
        for member in (path, *path.parents):
            info = member.lstat()
            if member.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('Plain bootstrap input')
        def identity(info):
            return dict(device=info.st_dev, inode=info.st_ino, size=info.st_size,
                        mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= maximum:
            raise ValueError('Bounded bootstrap input')
        with path.open('rb') as stream:
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError('Bootstrap original open inode')
            raw = stream.read(before.st_size+1)
            if identity(os.fstat(stream.fileno())) != identity(before):
                raise ValueError('Bootstrap original handle changed')
        if identity(path.lstat()) != identity(before) or len(raw) != before.st_size:
            raise ValueError('Bootstrap original path changed')
        return raw, identity(before)
    raw, unused = read(OUT / 'protocol_v1.json', 2 << 20)
    def pairs(rows):
        value = {}
        for key, item in rows:
            if key in value:
                raise ValueError('Duplicate bootstrap key')
            value[key] = item
        return value
    protocol = json.loads(raw.decode('utf8'), object_pairs_hook=pairs,
        parse_constant=lambda text: (_ for _ in ()).throw(ValueError('Nonfinite bootstrap metadata')))
    json.dumps(protocol, allow_nan=False)
    selected = [row for row in protocol['sources'] if row['binding']['path'] == BOOTSTRAP]
    if len(selected) != 1:
        raise ValueError('One bound bootstrap source')
    raw, original = read(ROOT / BOOTSTRAP, 1 << 20)
    row = selected[0]
    if original != row['identity'] or len(raw) != row['binding']['bytes'] or hashlib.sha256(raw).hexdigest() != row['binding']['sha256']:
        raise ValueError('Bound raw bootstrap source')
    name = 'assets.development_sampling_native_model_init_bootstrap_v16'
    if name in sys.modules:
        raise ValueError('Canonical bootstrap already loaded')
    module = types.ModuleType(name)
    module.__package__ = 'assets'
    module.__cached__ = None
    sys.modules[name] = module
    module.__file__ = str(ROOT / BOOTSTRAP)
    exec(compile(raw, module.__file__, 'exec', dont_inherit=True), module.__dict__)
    after_raw, after_identity = read(ROOT / BOOTSTRAP, 1 << 20)
    if after_raw != raw or after_identity != original:
        raise ValueError('Original raw bootstrap changed during execution')
    return (module, *module.load())


def _require(value,message):
    if not value: raise ValueError(message)


_GUARD_STAGE_IDS = ('worker_check_total','worker_qpc_before','worker_identity','owner_process_observer',
    'worker_process_observer','in_job','singleton_total','singleton_budget','singleton_member_query',
    'singleton_wait','query_flags','worker_RSS','worker_export','worker_qpc_after','worker_STOP',
    'parent_check_total','outer_watchdog_check_total','parent_cleanup_total','outer_cleanup_total')


def _validate_guard_timing_receipt(value,*,required_stage='worker_check_total'):
    """Known metadata for one caller; inclusive parent/child times are not added."""
    keys={'schema','diagnostic_healthy','first_diagnostic_failure','diagnostic_failure_count',
        'diagnostic_recording_failure_count','observation_attempts','unclassified_attempts',
        'stage_ids','stage_stats','raw_window','raw_timing','raw_rows_retained','raw_rows_dropped',
        'raw_window_is_complete_API_ledger','raw_window_order','returned_facts_retained',
        'native_handles_retained','same_stage_complete_elapsed_sum_only','inclusive_parent_child_intervals',
        'parent_child_sums_are_additive','concurrent_observations_supported','execution_deadline_authority',
        'original_QPC_samples_added','entry_samples_added','physical_release_certified'}
    _require(type(value) is dict and set(value)==keys,'Closed guard timing receipt')
    _require(value['schema']=='development_sampling_guard_timing_v1'
        and type(required_stage) is str and required_stage in _GUARD_STAGE_IDS
        and type(value['stage_ids']) is list and value['stage_ids']==list(_GUARD_STAGE_IDS),
        'Exact guard timing schema and nineteen stage IDs')
    _require(value['diagnostic_healthy'] is True and value['first_diagnostic_failure'] is None,
        'Known healthy guard timing; no first diagnostic failure')
    for name in ('diagnostic_failure_count','diagnostic_recording_failure_count','unclassified_attempts',
            'original_QPC_samples_added','entry_samples_added'):
        _require(type(value[name]) is int and value[name]==0,'No diagnostic failure or extra authoritative sample')
    for name,expected in (('raw_window_is_complete_API_ledger',False),('returned_facts_retained',False),
            ('native_handles_retained',False),('same_stage_complete_elapsed_sum_only',True),
            ('inclusive_parent_child_intervals',True),('parent_child_sums_are_additive',False),
            ('concurrent_observations_supported',False),('execution_deadline_authority',False),
            ('physical_release_certified',False)):
        _require(value[name] is expected,'Exact non-authoritative guard timing flag: '+name)
    _require(type(value['observation_attempts']) is int and value['observation_attempts']>0
        and type(value['raw_window']) is int and value['raw_window']==64
        and value['raw_window_order']=='OBSERVATION_COMPLETION_ORDER','Observed bounded timing scope')
    stats=value['stage_stats'];_require(type(stats) is dict and set(stats)==set(_GUARD_STAGE_IDS),'Exact stage counter map')
    for stage,s in stats.items():
        _require(type(s) is dict and set(s)=={'attempts','returned','completed','unknown','complete_elapsed_sum_ns'}
            and all(type(n) is int and n>=0 for n in s.values()),'Typed nonboolean guard counters')
        _require(s['unknown']==0 and s['attempts']==s['returned']==s['completed'],'Every attempted guard interval is known')
    _require(stats[required_stage]['attempts']>0
        and sum(s['attempts'] for s in stats.values())==value['observation_attempts'],
        'Caller stage observed; empty healthy metadata cannot complete')
    rows=value['raw_timing'];count=min(64,value['observation_attempts'])
    _require(type(rows) is list and len(rows)==count and type(value['raw_rows_retained']) is int
        and value['raw_rows_retained']==count and type(value['raw_rows_dropped']) is int
        and value['raw_rows_dropped']==value['observation_attempts']-count,'Bounded window counters agree')
    row_keys={'span_id','stage_id','parent_span_id','operation_attempted','operation_returned','failure_type',
        'diagnostic_start_ns','diagnostic_end_ns','elapsed_ns','elapsed_ns_known','complete',
        'diagnostic_healthy','recording_known'}
    identifiers=set();row_counts={stage:0 for stage in _GUARD_STAGE_IDS}
    retained_sums={stage:0 for stage in _GUARD_STAGE_IDS}
    for row in rows:
        _require(type(row) is dict and set(row)==row_keys,'Closed guard interval row')
        identifier=row['span_id'];stage=row['stage_id']
        _require(type(identifier) is int and 0<identifier<=value['observation_attempts'] and identifier not in identifiers
            and type(stage) is str and stage in stats and (row['parent_span_id'] is None or
            type(row['parent_span_id']) is str and row['parent_span_id'] in stats),'Valid unique completion-order interval IDs')
        identifiers.add(identifier);row_counts[stage]+=1
        _require(all(row[name] is True for name in ('operation_attempted','operation_returned','elapsed_ns_known',
            'complete','diagnostic_healthy','recording_known')) and row['failure_type'] is None,'Every retained interval completed')
        start,end,elapsed=(row[name] for name in ('diagnostic_start_ns','diagnostic_end_ns','elapsed_ns'))
        _require(all(type(n) is int and n>=0 for n in (start,end,elapsed)) and end>=start and elapsed==end-start,
            'Known typed interval endpoints')
        retained_sums[stage]+=elapsed
    _require(all(row_counts[stage]<=stats[stage]['completed'] for stage in stats),'Retained rows fit cumulative per-stage counters')
    _require(all(stats[stage]['complete_elapsed_sum_ns']>=retained_sums[stage]
        and (row_counts[stage]!=stats[stage]['completed'] or stats[stage]['complete_elapsed_sum_ns']==retained_sums[stage])
        for stage in stats),'Retained same-stage elapsed agrees with cumulative elapsed; parent/child sums remain separate')
    return dict(status='KNOWN_GUARD_TIMING_METADATA_ONLY',required_stage=required_stage,actual_authority=False,
        physical_release_certified=False,inclusive_parent_child_intervals=True,parent_child_sums_are_additive=False)


def _validate_worker_model_init_completion(value):
    """Pure saved-fact consistency; never issues or upgrades any capability."""
    _require(type(value) is dict and value['schema']=='e200_native_model_init_worker_v1'
        and value['status']=='PASS_NATIVE_MODEL_INIT_WORKER' and value['errors']==[], 'Complete actual init worker facts')
    _require(value['execution_outcome']=='MODEL_INITIALIZED_AND_OWNED_CLEANUP_RETURNED'
        and value['scientific_completion'] is False and value['quality']=='NOT_EVALUATED'
        and value['input_bank_arrays_decoded'] is True and value['scientific_outputs_decoded'] is False
        and value['sealed_holdout_read'] is False and value['training_authorized'] is False
        and value['training_admission']=='NO_GO' and value['full_gradient_scientific_completions']=='0/2'
        and all(value[k] is False for k in ('full_job_authority','reference_authority','scientific_journal_authority','original_owner_extended'))
        and all(type(value[k]) is int and value[k]==0 for k in ('field_calls','optimizer_updates','automatic_retries')),
        'Only zero-forward initialization and owned cleanup, no scientific or full-job authority')
    n,c,m,b=value['native_entry'],value['capability'],value['monitor'],value['backend']
    _validate_guard_timing_receipt(n['guard_timing'])
    failures=value['worker_failure_ledger']
    _require(type(failures) is dict and failures['first_operation_failure'] is None
        and failures['has_operation_failure'] is False and failures['recording_complete'] is True
        and failures['operation_failure_facts']==[] and failures['ledger_secondary_failure_facts']==[],
        'Worker first-cause and cleanup recording completed without secondary or unknown facts')
    _require(type(n) is dict and n['schema']=='e200_native_worker_observation_v1' and n['context']==value['context']
        and n['registered'] is True and n['closed'] is True and n['failure'] is None
        and n['registration_attempts']==1 and type(n['registration_attempts']) is int
        and n['temporary_close_failure'] is None and n['terminal_raw_rechecked'] is True
        and n['source_runtime_full_sha_at_registration'] is True and n['stop_observation'] is None,
        'Original native worker lifetime and raw custody completed without a failure')
    _require(n['phase_failures'] == [],'Original phase observation failures remain fatal facts')
    singleton=n['singleton_barrier_last']
    _require(type(n['singleton_barrier_calls']) is int and n['singleton_barrier_calls']>0
        and type(singleton) is dict and singleton['status']=='OBSERVED_SINGLETON_METADATA_ONLY'
        and singleton['root_pid']==value['context']['worker']['pid']
        and singleton['current_members']==[singleton['root_pid']]
        and all(singleton[key] is False for key in ('actual_authority','execution_authorized','model_authority',
            'reference_authority','scientific_completion','lifetime_renewed')),
        'Actual worker boundaries observe original singleton without admitting helpers or renewed rights')
    _require(n['request_capture']['value']==value['context']
        and value['context']['source_bindings']==value['source_bindings']
        and value['context']['source_snapshot']==value['source_snapshot'], 'Same original request and source closure')
    q=value['query_close']
    _require(q==n['query_close'] and type(q['original_handle']) is int
        and q['original_handle']==value['context']['query_handle'] and q['original_handle']>0
        and q['before_query_checked'] is True and q['close_attempted'] is True and q['closed'] is True
        and q['after_query_invalid_handle'] is True and type(q['after_query_last_error']) is int
        and q['after_query_last_error']==6 and q['secondary_failures']==[], 'Original QUERY close and invalid-handle six')
    calls=q['api_calls']
    _require(type(calls) is list and len(calls)==3
        and [row['api'] for row in calls]==['GetHandleInformation','CloseHandle','GetHandleInformation']
        and all(row['arguments']==dict(handle=q['original_handle']) and row['status']=='RETURNED' for row in calls)
        and all(type(row['return_value']) is int and type(row['last_error']) is int for row in calls)
        and calls[0]['return_value']!=0 and type(calls[0]['values']['flags']) is int and calls[0]['values']['flags']==0
        and calls[1]['return_value']!=0 and calls[2]['return_value']==0 and calls[2]['last_error']==6,
        'Original three-stage QUERY API ledger')
    _require(c['status']=='CLOSED' and c['target_verified'] is True and c['entry_consumed'] is True
        and type(c['entry_consumptions']) is int and c['entry_consumptions']==1
        and type(c['target_attempts']) is int and c['target_attempts']==1
        and c['lifetime_renewed'] is False and c['field_calls_authorized']==0
        and c['full_job_authority'] is c['reference_authority'] is c['scientific_journal_authority'] is False,
        'One actual init entry and target attempt retired without renewal')
    _require(c['device_observation']['status']=='CURRENT_NVML_TARGET_OBSERVED'
        and c['device_observation']['nvml_shutdown_returned'] is True
        and c['device_observation']['process_launches']==0
        and c['material_custody']['complete_material_count']==16
        and c['material_custody']['real_checkpoint_bytes_current_verified'] is True,
        'Current original NVML identity and sixteen raw materials')
    _require(m['fixture_only'] is False and m['forward_attempts']==m['before_forward_calls']==0
        and type(m['forward_attempts']) is type(m['before_forward_calls']) is int
        and m['primary_failure'] is None and m['secondary_failures']==[] and m['cuda_observed'] is True
        and m['cleanup_started'] is m['cleanup_finished'] is m['hook_refs_detached'] is True
        and m['original_model_weak_alive'] is False and m['normal_lifetime_renewed'] is False,
        'Actual zero-forward Monitor and original detached hook/model cleanup')
    _require(b['monitor']==m and b['status']=='MODEL_INIT_OWNED_CLEANUP_RETURNED'
        and b['actual_model_initialized'] is True and b['initialization_attempts']==1
        and type(b['close_attempts']) is int and b['close_attempts']==1 and b['close_failure'] is None
        and b['sampling_authorized'] is False and b['training_authorized'] is False
        and b['scientific_completion'] is False, 'One readonly actual backend initialization and one owned cleanup')
    i=b['initialization'];p=i['parameters']
    _require(i['encoder_state_hash_current_verified'] is True
        and i['encoder_state_hash_observed']==i['encoder_state_hash_expected']=='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
        and i['torch_grad_enabled'] is False and p['all_parameters_requires_grad_false'] is True
        and p['all_parameter_grad_none'] is True and p['all_modules_eval'] is True
        and p['parameter_tensors']>0 and p['parameter_elements']>0 and p['parameter_devices']==['cuda:0']
        and i['original_model_hook_registered'] is True and i['material_before_current_verified'] is True
        and i['material_after_current_verified'] is True, 'Original current encoder and eval/no-grad parameters')
    s=b['source_session']
    _require(s['status']=='ADMITTED_SOURCE_IMPORTED' and s['fixture_only'] is False and s['failure'] is None
        and s['bound_source_count']==9 and s['executable_leaf_count']==6
        and s['initializers_executed'] is False and s['package_paths_empty'] is True,
        'Original nine raw source bindings, empty shells, no package initializer execution')
    declared={row['binding']['path']:row for row in value['source_snapshot']}
    _require(len(s['source_rows'])==9 and all(row==declared[row['binding']['path']] for row in s['source_rows']),
        'Inference loader uses exactly the original frozen source inodes and bytes')
    cleanup=value['cleanup_owner']
    _require(cleanup==b['cleanup'] and cleanup['close_attempts']==1 and type(cleanup['close_attempts']) is int
        and cleanup['operation_returned'] is True and cleanup['owned_refs_released'] is True
        and cleanup['monitor_hook_roots_detached'] is True and cleanup['original_model_weak_alive'] is False
        and cleanup['local_cleanup_failure_count']==0 and all(row['returned'] is True for row in cleanup['stages']),
        'Original owned CleanupOwner released its roots with no local failures')
    bc=value['bank_card']
    _require(bc['bank_before']==bc['bank_after'] and bc['card_before']==bc['card_after']
        and bc['array_audit_current_verified'] is True and bc['input_bank_arrays_decoded'] is True
        and bc['scientific_outputs_decoded'] is False,'Original development bank/card inode and physical audit')
    return dict(status='MODEL_INIT_SAVED_FACTS_CONSISTENT',actual_authority=False,
        model_init_native_verified=True,scientific_completion=False,field_calls=0,
        full_job_authority=False,reference_authority=False,quality='NOT_EVALUATED')


def _validate_debug_completion(parent):
    """Rejoin current saved native events to the held original lifetime."""
    from assets import development_sampling_native_process_roles_v2 as roles
    from assets import development_sampling_native_model_init_bootstrap_v16 as boot
    value=parent['debug_observation'];ctx=parent['context'];binding=parent['original_close_binding']
    _require(type(value) is dict and value['status']=='PASS_ORIGINAL_NATIVE_EVENT_FACTS_ONLY'
        and value['complete'] is True and value['first_failure'] is None and value['errors']==[]
        and value['pending_event'] is None and value['root_create_held'] is True
        and value['root_create_continued'] is True and value['root_binding']==binding
        and value['descriptor']==ctx['descriptor'] and value['owner_pid']==ctx['owner']['pid']
        and type(value['owner_thread']) is int and value['owner_thread']>0
        and value['owner_thread']==value['creating_os_thread']
        and value['original_deadline_tick']==parent['original_diagnostic_deadline_tick'],
        'Current complete debug pump joins the same original owner, held worker and deadline')
    _require(parent['debug_launch_policy']==boot.DEBUG_LAUNCH_POLICY
        and all(value[key] is False for key in ('actual_authority','execution_authorized','model_authority',
            'reference_authority','scientific_completion','custody_or_capability_issued','original_job_created',
            'original_job_closed','original_popen_closed','original_owner_extended','original_runtime_flags_changed')),
        'Borrowed live debug observation never creates model or reference authority')
    metadata=value['role_receipt'];profile=metadata['profile']
    _require(profile['root_pid']==binding['pid'] and profile['root_birth']==binding['native_create_time_100ns']
        and profile['root_parent_pid']==ctx['owner']['pid']
        and profile['root_executable']==ctx['worker']['executable']
        and profile['job_handle']==value['job_handle']==value['borrowed_original_job_handle'],
        'Current role metadata joins exact native root birth, image, parent and original Job')
    events=value['events']
    _require(type(events) is list and type(value['event_count']) is int
        and len(events)==value['event_count'] and 2<=len(events)<=9000
        and type(value['normal_event_count']) is int and value['normal_event_count']==len(events)
        and type(value['cleanup_event_count']) is int and value['cleanup_event_count']==0,
        'Complete normal event sequence with original cleanup reserve unused on success')
    replay=roles.NativeRoleLedger(copy.deepcopy(profile))
    for sequence,event in enumerate(events,1):
        _require(type(event['sequence']) is int and event['sequence']==sequence,
            'Current ordered native event sequence')
        before=copy.deepcopy(event)
        before.pop('continue_calls',None)
        if before['code']==5:
            before.pop('owned_query_close',None);before.pop('os_debug_handle_close_source',None)
        before['continue_attempts']=0;before['continued']=False
        replay.observe_before_continue(before);replay.observe_after_continue(event)
    replayed=replay.require_complete()
    _require(replayed==metadata==value['role_metadata']==value['normal_completion']['role_metadata']
        and metadata['complete'] is True and metadata['first_failure'] is None
        and metadata['live_processes']==[] and metadata['pending_event'] is None,
        'Every original native CREATE and EXIT has one validated Continue and checked owned-query close')
    root=metadata['process_roles'][0];exit_value=value['normal_completion']['original_held_exit']
    _require(root['role']=='ROOT' and root['exit_code']==0 and root['pid']==binding['pid']
        and root['birth']==binding['native_create_time_100ns']
        and exit_value['original_close_binding']==binding and exit_value['signaled'] is True
        and exit_value['native_exit_code']==0 and exit_value['native_create_time_100ns']==root['birth']
        and value['cleanup_drained'] is True and value['job_stop']['returned'] is True
        and parent['cleanup']['debug_drain']['original_job_empty'] is True,
        'Current ROOT EXIT joins original held Popen zero exit and physical debug cleanup')
    return dict(status='CURRENT_NATIVE_DEBUG_EVENTS_SAVED_FACTS_CONSISTENT',events=len(events),
        process_roles=len(metadata['process_roles']),actual_authority=False,model_authority=False,
        scientific_completion=False)


def validate_model_init_completion(parent):
    """Pure original parent/worker saved-fact join, with no native or model work."""
    _require(type(parent) is dict and parent['schema']=='e200_native_model_init_parent_v1'
        and parent['status']=='PASS_NATIVE_MODEL_INIT_PARENT' and parent['errors']==[], 'Complete original model-init parent')
    _require(parent['scientific_completion'] is False and parent['scientific_outputs_decoded'] is False
        and parent['quality']=='NOT_EVALUATED' and parent['training_authorized'] is False
        and parent['training_admission']=='NO_GO' and parent['full_gradient_scientific_completions']=='0/2'
        and parent['execution_outcome']=='MODEL_INITIALIZED_AND_OWNED_CLEANUP_RETURNED'
        and all(parent[k] is False for k in ('full_job_authority','reference_authority','scientific_journal_authority',
            'default_execution_changed','original_owner_extended'))
        and all(type(parent[k]) is int and parent[k]==0 for k in ('field_calls','optimizer_updates','automatic_retries')),
        'No sampling, training, reference, scientific completion or lifetime extension')
    _require(parent['first_operation_failure'] is None
        and parent['parent_failure_ledger']['has_operation_failure'] is False
        and parent['ledger_secondary_failure_facts']==[],'No independent operation or ledger failure')
    _require_parent_cleanup_guard_complete(parent['parent_cleanup_guard'])
    _validate_guard_timing_receipt(parent['guard_timing'],required_stage='parent_check_total')
    ctx=parent['context']; worker=parent['worker_done_capture']['value']
    facts=_validate_worker_model_init_completion(worker)
    debug_facts=_validate_debug_completion(parent)
    _require(ctx==worker['context']==parent['request_publication']['final_capture']['value']
        and ctx['descriptor']==parent['descriptor'] and ctx['source_bindings']==parent['source_bindings']
        and ctx['source_snapshot']==parent['source_snapshot'] and parent['worker_ready_capture']['value']['context']==ctx
        and parent['worker_ready_capture']['value']['ready'] is True, 'Same original parent, direct worker, QUERY, sources and request')
    d=parent['descriptor'];binding=parent['original_close_binding']; cleanup=parent['cleanup'];close=cleanup['popen_close']
    _require(type(binding['pid']) is int and binding['pid']==ctx['worker']['pid']
        and binding['native_create_time_100ns']==ctx['worker']['native_create_time_100ns']
        and close['original_process']==dict(pid=binding['pid'],returncode=0,popen_object_id=binding['popen_object_id'],
            handle_object_id=binding['handle_object_id'],handle_value=binding['handle_value'],
            native_create_time_100ns=binding['native_create_time_100ns']), 'Original held Popen/Handle/birth close binding')
    _require(cleanup['job_empty'] is True and cleanup['job_close']['closed'] is True
        and cleanup['job_close']['close_handle_checked'] is True and cleanup['failure_facts']==[]
        and type(cleanup['fallback_process_kill_attempts']) is int and cleanup['fallback_process_kill_attempts']==0
        and type(cleanup['cleanup_wait_horizon_seconds']) is int and cleanup['cleanup_wait_horizon_seconds']==2
        and all(type(cleanup[k]) is float and math.isfinite(cleanup[k]) for k in ('cleanup_wait_start','cleanup_wait_deadline'))
        and cleanup['cleanup_wait_deadline']==cleanup['cleanup_wait_start']+2,
        'Original Job empty and checked close under the same two-second cleanup horizon')
    _require(close['status']=='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED' and close['physical_handle_closed'] is True
        and close['python_handle_closed_after'] is True and close['primary_failure'] is None and close['secondary_failures']==[],
        'Complete original Popen physical close with no secondary failure')
    stages=['GetHandleInformation.before','GetProcessId.before','GetProcessTimes.before','WaitForSingleObject.before',
        'GetExitCodeProcess.before','CPython.Handle.Close','Handle.closed.after','GetHandleInformation.after']
    calls=close['calls']
    _require(type(calls) is list and len(calls)==8 and [r['stage'] for r in calls]==stages
        and all(r['status']=='RETURNED' for r in calls) and calls[-1]['return_value']==0 and calls[-1]['last_error']==6,
        'Saved complete eight-stage original Popen close ledger')
    _require(calls[0]['return_value']==1 and type(calls[0]['values']['flags']) is int and calls[0]['values']['flags']==0
        and calls[1]['return_value']==binding['pid'] and calls[2]['return_value']==1
        and calls[2]['values']['create_time_100ns']==binding['native_create_time_100ns']
        and calls[3]['return_value']==0 and calls[4]['return_value']==1 and calls[4]['values']['exit_code']==0
        and calls[5]['return_value'] is None and calls[6]['return_value'] is True,
        'Original PID/birth/wait/exit/public Handle.closed observed before invalid-handle six')
    _require(parent['original_diagnostic_deadline_tick']==d['owner_start_tick']+240*d['frequency_hz']
        and parent['final_original_sample']['tick']<parent['original_diagnostic_deadline_tick']
        and all(parent['final_original_sample'][k]==d[k] for k in ('backend','host_id','boot_id','frequency_hz'))
        and parent['peak_tree_rss_bytes']<=4<<30 and parent['stop_observation'] is None,
        'Original inclusive 240-second/no-STOP/four-GiB diagnostic budget')
    return dict(status='NATIVE_MODEL_INIT_SAVED_FACTS_CONSISTENT',actual_authority=False,
        model_init_native_verified=True,scientific_completion=False,field_calls=0,
        full_job_authority=False,reference_authority=False,worker_review=facts,debug_review=debug_facts)


def _cleanup_original(process,job,binding,closer,remember,debug_pump=None,clock=None,descriptor=None):
    """One shared two-second physical cleanup horizon, independent of admission."""
    start=time.monotonic(); deadline=start+2
    facts=dict(stop_attempted=False,wait_attempted=False,job_empty=False,popen_close=None,job_close=None,
        cleanup_wait_horizon_seconds=2,cleanup_wait_start=start,cleanup_wait_deadline=deadline,
        cleanup_wait_clock='monotonic_wait_only_never_execution_authority',failure_facts=[],fallback_process_kill_attempts=0)
    def attempt(stage,operation):
        try: return operation()
        except BaseException as error:
            facts['failure_facts'].append(dict(stage=stage,type=type(error).__name__,message=str(error)))
            remember(stage,error)
            if stage=='popen_physical_close': facts['popen_close']=getattr(error,'popen_close_observation',None)
            return None
    if debug_pump is not None:
        from assets import development_sampling_qpc_contract_v1 as qpc
        def capture_cleanup_descriptor():
            sample=clock.sample(); qpc.require_domain(descriptor,sample)
            return dict(schema=qpc.CLEANUP_SCHEMA,descriptor=copy.deepcopy(descriptor),
                stop_tick=sample['tick'],cleanup_deadline_tick=sample['tick']+2*sample['frequency_hz'],cleanup_grace_seconds=2)
        cleanup_descriptor=attempt('original_cleanup_clock',capture_cleanup_descriptor)
        facts['cleanup_descriptor']=cleanup_descriptor
        facts['stop_attempted']=True
        if cleanup_descriptor is not None:
            attempt('original_debug_cleanup_begin',lambda:debug_pump.begin_cleanup(cleanup_descriptor,wait_deadline=deadline))
        if job is not None and debug_pump.job_stop is None:
            attempt('original_job_stop_after_cleanup_clock_failure',job.hard_stop)
        # EXIT cannot finish until the creating debugger thread Continues it.
        # This precedes Popen.wait and never uses normal model admission.
        facts['debug_drain']=attempt('original_debug_cleanup_drain',debug_pump.drain_cleanup)
        facts['debug_original_exit']=attempt('original_debug_pi_exit',lambda:debug_pump.observe_original_exit(cleanup=True))
        if facts['debug_drain'] is None:
            facts['debug_abandoned_query_closes']=attempt('original_debug_failed_drain_owned_queries',
                debug_pump.close_owned_queries_after_failed_drain)
    elif job is not None:
        facts['stop_attempted']=True; attempt('original_job_hard_stop',job.hard_stop)
    if process is not None:
        facts['wait_attempted']=True
        attempt('original_popen_wait',lambda:process.wait(timeout=max(0.,deadline-time.monotonic())))
        if attempt('original_popen_poll',process.poll) is None:
            facts['fallback_process_kill_attempts']+=1
            attempt('original_popen_kill',process.kill)
            if debug_pump is not None and not debug_pump.cleanup_drained:
                attempt('original_debug_cleanup_after_fallback',debug_pump.drain_cleanup)
            attempt('original_popen_wait_after_fallback',lambda:process.wait(timeout=max(0.,deadline-time.monotonic())))
        def close():
            if binding is not None:
                from assets import development_sampling_native_custody_v4 as native
                _require(native.original_worker_close_binding(job,process)==binding,'Same original Popen and Handle before close')
            return closer.close_original_popen_handle(process)
        facts['popen_close']=attempt('popen_physical_close',close) or facts['popen_close']
    if job is not None:
        def empty():
            from assets import development_sampling_native_custody_v4 as native
            while True:
                if not native.cleanup_member_ids(job): return True
                remaining=deadline-time.monotonic();_require(remaining>0,'Original shared cleanup horizon exhausted')
                time.sleep(min(.01,remaining))
        facts['job_empty']=attempt('original_job_empty_query',empty) is True
        facts['job_close']=attempt('original_job_checked_close',job.close)
    return facts


def _parent_failure_fact(stage, error):
    try:
        message = str(error)[:1024]
    except BaseException:
        message = '<exception message unavailable>'
    return dict(stage=stage, type=type(error).__name__, message=message)


def _parent_json_facts(value, depth=0):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if depth < 24 and type(value) in (list, tuple) and len(value) <= 20000:
        return [_parent_json_facts(item, depth+1) for item in value]
    if depth < 24 and type(value) is dict and len(value) <= 20000 and all(type(k) is str for k in value):
        return {k:_parent_json_facts(item, depth+1) for k,item in value.items()}
    return dict(fact_unknown=True, unsupported_fact_type=type(value).__name__)


class ParentFailureLedger:
    """Preserve original error identity separately from a fallible error ledger."""
    def __init__(self, original_remember):
        _require(callable(original_remember), 'Explicit original remember callback')
        self._remember = original_remember
        self.first_error = None
        self.first_failure = None
        self.operation_failure_facts = []
        self.ledger_secondary_failure_facts = []
        self._seen = []

    def _note(self, stage, error):
        if self.first_error is None:
            self.first_error = error
            self.first_failure = _parent_failure_fact(stage,error)
        if not any(error is prior for prior in self._seen):
            self._seen.append(error)
            fact=_parent_failure_fact(stage,error)
            for name in ('parent_guard_partial','parent_cleanup_guard_partial'):
                if hasattr(error,name):fact[name]=_parent_json_facts(getattr(error,name))
            self.operation_failure_facts.append(fact)

    def record(self, stage, error):
        self._note(stage,error)
        try:
            self._remember(stage,error)
        except BaseException as ledger_error:
            self.ledger_secondary_failure_facts.append(
                _parent_failure_fact('parent_failure_ledger:'+stage,ledger_error))

    def cleanup_remember(self, stage, error):
        self._note(stage,error)
        # The shield owns this callback failure; keep its exact accounting.
        return self._remember(stage,error)

    def receipt(self):
        return dict(first_operation_failure=_parent_json_facts(self.first_failure),
            operation_failure_facts=_parent_json_facts(self.operation_failure_facts),
            ledger_secondary_failure_facts=_parent_json_facts(self.ledger_secondary_failure_facts),
            has_operation_failure=self.first_error is not None)


def _guarded_parent_cleanup(original_cleanup,process,job,binding,closer,remember,
        debug_pump=None,clock=None,descriptor=None,*,shield_module,attempt,collector):
    """One shield/token/original invocation; retain returned facts before veto."""
    state=dict(cleanup=None,cleanup_returned=False,wrapper_invocations=0,
        original_invocations=0,attempt_consumed=False,cleanup_partial=None,
        diagnostic_spans=None,secondary_failure_facts=[],physical_release_certified=False)
    primary=original_error=None
    def original_once(*args,**kwargs):
        nonlocal original_error
        _require(state['original_invocations']==0,'Original canonical cleanup once')
        state['original_invocations']+=1
        try:return original_cleanup(*args,**kwargs)
        except BaseException as error:
            original_error=error
            raise
    def cleanup_once():
        _require(state['wrapper_invocations']==0,'One wrapper and one original token')
        state['wrapper_invocations']+=1
        state['cleanup']=shield_module.cleanup_with_guarded_ledger(original_once,
            process,job,binding,closer,remember,debug_pump=debug_pump,
            clock=clock,descriptor=descriptor,attempt=attempt)
        state['cleanup_returned']=True
        return state['cleanup']
    try:
        collector.observe('parent_cleanup_total',None,cleanup_once,
            lambda value:_require(type(value) is dict,'Original returned cleanup dictionary'),critical=True)
    except BaseException as error:
        primary=error
        state['cleanup_partial']=getattr(error,'cleanup_ledger_shield_partial',None)
    if state['wrapper_invocations']==0 and not attempt.consumed:
        # A foreign pre-operation adapter failure cannot prevent cleanup. It
        # has not entered the wrapper or original function: this is no retry.
        if primary is None:primary=ValueError('Cleanup timing adapter skipped original invocation')
        try:cleanup_once()
        except BaseException as error:
            state['cleanup_partial']=getattr(error,'cleanup_ledger_shield_partial',None)
            if primary is not None:
                state['secondary_failure_facts'].append(_parent_failure_fact('preoperation_cleanup_adapter_failure',primary))
            primary=error
    if original_error is not None and primary is not original_error:
        if primary is not None:
            state['secondary_failure_facts'].append(_parent_failure_fact('cleanup_adapter_replaced_original_failure',primary))
        primary=original_error
        state['cleanup_partial']=getattr(original_error,'cleanup_ledger_shield_partial',None)
    state['attempt_consumed']=attempt.consumed
    try:state['diagnostic_spans']=collector.receipt()
    except BaseException as error:
        if primary is None:primary=error
        else:state['secondary_failure_facts'].append(_parent_failure_fact('cleanup_timing_capture',error))
    saved=_parent_json_facts(state)
    if primary is not None:
        try:primary.parent_cleanup_guard_partial=saved
        except BaseException:pass
        raise primary
    return saved


def _require_parent_cleanup_guard_complete(value):
    _require(type(value) is dict and value['cleanup_returned'] is True
        and value['cleanup_partial'] is None and value['secondary_failure_facts']==[]
        and value['attempt_consumed'] is True,'Returned cleanup with no partial or adapter failure')
    _require(type(value['wrapper_invocations']) is type(value['original_invocations']) is int
        and value['wrapper_invocations']==value['original_invocations']==1,'One shield and canonical original cleanup')
    c=value['cleanup'];l=c['ledger_shield']
    _require(l['original_invocation_attempted'] is True and l['original_cleanup_returned'] is True
        and l['ledger_callback_failure_facts']==[] and l['first_observed_cleanup_failure'] is None
        and l['ledger_callback_attempts']==l['ledger_callback_returned']==0,
        'No shield operation or ledger failure on completion')
    t=value['diagnostic_spans']
    _require(type(t) is dict and t['diagnostic_complete'] is True
        and t['diagnostic_failures']==[] and t['diagnostic_failure_count']==0
        and t['dropped_critical_rows']==t['recording_failure_count']==0
        and t['recorded_rows']==1 and len(t['rows'])==1,'Complete cleanup diagnostic, unknown endpoints refuse completion')
    row=t['rows'][0]
    _require(row['stage_id']=='parent_cleanup_total' and row['critical'] is True
        and row['operation_returned'] is True and row['validation_passed'] is True
        and row['elapsed_ns_known'] is True and row['complete'] is True,
        'Actual original cleanup span returned before known endpoint validation')
    return dict(status='PARENT_CLEANUP_WIRING_FACTS_CONSISTENT',actual_authority=False)


def _refresh_parent_failure_fields(value,ledger,guard):
    facts=ledger.receipt()
    c=None if guard is None else guard.get('cleanup')
    shield_facts=None if type(c) is not dict else c.get('ledger_shield')
    value.update(first_operation_failure=facts['first_operation_failure'],
        parent_failure_ledger=facts,
        ledger_secondary_failure_facts=facts['ledger_secondary_failure_facts']+
            ([] if type(shield_facts) is not dict else _parent_json_facts(shield_facts['ledger_callback_failure_facts'])),
        parent_cleanup_guard=guard,cleanup_partial=None if guard is None else guard.get('cleanup_partial'),
        cleanup_returned=False if guard is None else guard.get('cleanup_returned') is True,
        diagnostic_spans=None if guard is None else guard.get('diagnostic_spans'),
        candidate_only=True,activation_pending=True,full_model_protocol_issued=False)
    return value


def _observe_parent_guard_check(original_check,guard_timing,*,stage='parent_check_total'):
    """Save the original observation before the diagnostic health veto."""
    _require(stage in ('parent_check_total','outer_watchdog_check_total'),'Fixed owner guard timing stage')
    observation=dict(operation_attempts=0,operation_returned=False,operation_facts=None,
        diagnostic_timing=None,adapter_failure_facts=[])
    original_error=adapter_error=None
    def observed():
        nonlocal original_error
        _require(observation['operation_attempts']==0,'Original owner guard once')
        observation['operation_attempts']+=1
        try:value=original_check()
        except BaseException as error:
            original_error=error
            raise
        observation.update(operation_returned=True,operation_facts=value)
        return value
    try:
        adapted=guard_timing.observe(stage,None,observed)
    except BaseException as error:adapter_error=error
    if observation['operation_attempts']==0:
        if adapter_error is None:adapter_error=ValueError('Guard timing adapter skipped original observation')
        try:observed()
        except BaseException:pass
    if original_error is not None:
        if adapter_error is not None and adapter_error is not original_error:
            observation['adapter_failure_facts'].append(_parent_failure_fact('guard_timing_adapter',adapter_error))
        try:original_error.parent_guard_partial=_parent_json_facts(observation)
        except BaseException:pass
        raise original_error
    try:
        if adapter_error is not None:raise adapter_error
        _require(observation['operation_returned'] is True and adapted is observation['operation_facts'],
            'Guard timing adapter cannot skip or replace original facts')
        observation['diagnostic_timing']=guard_timing.receipt()
        _require(observation['diagnostic_timing']['diagnostic_healthy'] is True,
            'Diagnostic timing unknown after original owner guard; no renewed admission')
        return observation['operation_facts']
    except BaseException as error:
        try:error.parent_guard_partial=_parent_json_facts(observation)
        except BaseException:pass
        raise


def run():
    _require_candidate_activation()
    boot,support,protocol,finder=bootstrap()
    from assets import development_sampling_qpc_contract_v1 as qpc
    from assets import development_sampling_cpu_runtime_v1 as runtime
    from assets import development_sampling_native_custody_v4 as native
    from assets import development_sampling_popen_close_v1 as closer
    from assets import development_sampling_model_init_debug_pump_v3 as debug
    from assets import development_sampling_owned_stop_v2 as owned_stop
    import subprocess
    import uuid
    from assets import development_sampling_cleanup_ledger_shield_v1 as shield_module
    from assets import development_sampling_diagnostic_spans_v1 as span_module
    from assets import development_sampling_guard_timing_v1 as guard_timing_module
    cleanup_attempt=shield_module.CleanupAttempt()
    cleanup_collector=span_module.SpanCollector(time.perf_counter_ns)
    guard_timing=guard_timing_module.GuardTiming(time.perf_counter_ns)
    require=support.require;clock_module=clock=first=None
    original_deadline=last=None;critical=[];errors=[];error_objects=[]
    descriptor=job=process=binding=context=ready=request_publication=worker_done_capture=None
    job_construction_error=stop_issuance_observation=None
    cleanup=end=runtime_receipt=None;peak=0;stop_observation=None;process_parent_query_receipts=[];debug_pump=None
    def remember(stage,error):
        if any(error is prior for prior in error_objects): return
        error_objects.append(error);fact=support.failure(stage,error)
        for name in ('atomic_publication_observation','original_active_observation','popen_close_observation',
                     'process_basic_information_receipt','process_observer_parent_receipt','native_observer_close_failure',
                     'owned_stop_publication','owned_stop_intent_observation'):
            if hasattr(error,name):fact[name]=getattr(error,name)
        errors.append(fact)
    ledger=ParentFailureLedger(remember)
    guard=None;debug_observation=None
    def sample(stage=None):
        nonlocal last
        value=clock.sample();require(value['tick']>=last and all(value[k]==first[k]
            for k in ('backend','host_id','boot_id','frequency_hz')),'Original parent QPC domain and nonregression');last=value['tick']
        if descriptor is not None:qpc.require_domain(descriptor,value)
        if stage is not None:
            require(len(critical)<64,'Bounded original clock observations')
            critical.append(dict(stage=stage,sample=value,receipt=native._clock_receipt(clock,value)))
        return value
    def _check_unobserved():
        nonlocal peak,stop_observation,stop_issuance_observation
        value=sample();require(value['tick']<original_deadline and (descriptor is None or value['tick']<descriptor['owner_deadline_tick']),
            'Original inclusive 240-second initialization and owner budgets')
        if job is not None:
            if debug_pump is not None and process is not None:
                debug_pump.guard_members()
            else:
                require(native._member_ids(native._job(job)['api'],job.handle)==[], 'Original Job empty before worker creation')
            members=job.members()
            rss=sum(row['rss_bytes'] for row in members.values());peak=max(peak,rss)
            require(rss<=4<<30,'Original observed four-GiB Job tree limit')
        require(boot.export_bytes()+support.SEAL_RESERVE<=boot.CAPS['raw_export_bytes'],'Original aggregate export cap')
        if context is not None and request_publication is not None:
            issued=owned_stop.issue_if_requested(job,process,context,namespace=boot.NAMESPACE)
            if issued is not None:stop_issuance_observation=issued
        try:(OUT/'STOP.json').lstat()
        except FileNotFoundError:pass
        else:
            require(context is not None,'STOP cannot precede original owner context')
            stop_observation=boot.capture_metadata('STOP.json');v=stop_observation['value']
            require(type(v) is dict and set(v)=={'schema','owner_nonce','owner_pid','owner_native_create_time_100ns','stop'}
                and v['schema']==boot.STOP_SCHEMA and v['owner_nonce']==descriptor['owner_nonce']
                and type(v['owner_pid']) is int and v['owner_pid']==context['owner']['pid']
                and type(v['owner_native_create_time_100ns']) is int
                and v['owner_native_create_time_100ns']==context['owner']['native_create_time_100ns']
                and v['stop'] is True,'Original typed owner STOP')
            stop_observation['observed_sample']=value;raise RuntimeError('OWNED_STOP')
        return value
    def _check():
        return _observe_parent_guard_check(_check_unobserved,guard_timing)
    check=_check
    def raw_recheck():
        for row in protocol['sources']:check();boot.read_source(row)
        require(runtime.recheck_runtime(protocol['runtime_snapshot']),'Original eight-file runtime raw SHA')
        check()
    try:
        clock_module=qpc.clock_module();clock=clock_module.NativeQPC();first=clock.sample()
        original_deadline=first['tick']+240*first['frequency_hz'];last=first['tick']
        sample('original_owner_start');raw_recheck()
        profile=runtime.validate_isolated_worker(protocol['runtime_profile'])
        psutil,runtime_receipt=runtime.load_psutil(profile,protocol['runtime_snapshot'])
        parent_command=[profile['base_executable'],'-I','-S','-B',str(ROOT/boot.PARENT),'--native-model-init-parent']
        require(psutil.Process(os.getpid()).cmdline()==parent_command,'Exact direct native model-init parent argv')
        descriptor=clock_module.make_descriptor(first,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),
            owner_create_time=float(psutil.Process(os.getpid()).create_time()),wall_seconds=900)
        original_deadline=min(original_deadline,descriptor['owner_deadline_tick'])
        try:
            job=native.create_native_job(descriptor,check=check)
        except BaseException as error:
            job_construction_error=error
            raise
        command=[profile['base_executable'],'-I','-S','-B',str(ROOT/boot.WORKER),'--native-model-init-worker']
        env={k:os.environ[k] for k in ('SYSTEMROOT','WINDIR','TEMP','TMP') if k in os.environ}
        env.update(E200_NATIVE_MODEL_INIT_ONLY='1',CUDA_VISIBLE_DEVICES='')
        env.update(protocol['closed_shell_environment'])
        require(protocol['debug_launch_policy']==boot.DEBUG_LAUNCH_POLICY,'Original separate debug launch policy')
        debug_pump=debug.prepare(job,descriptor,original_deadline,profile['base_executable'],
            subprocess.list2cmdline(command),protocol['debug_system_directory'])
        with (OUT/'worker_stdout_v1.txt').open('xb',buffering=0) as stdout,(OUT/'worker_stderr_v1.txt').open('xb',buffering=0) as stderr:
            check();process,duplicate,binding=debug_pump.launch_original(command,cwd=str(ROOT),env=env,stdout=stdout,stderr=stderr)
            debug_pump.hold_root_create();sample('original_worker_create_paused')
            record=native._job(job)
            from assets import development_sampling_process_observer_v2 as observer
            owner_result,owner_query=observer.observe_process_with_receipt(psutil,record['api'],os.getpid())
            owner,owner_argv,unused=owner_result
            process_parent_query_receipts.append(dict(role='OWNER',pid=os.getpid(),returned=True,query=owner_query))
            worker_result,worker_query=observer.observe_process_with_receipt(psutil,record['api'],process.pid,handle=binding['handle_value'])
            worker,worker_argv,unused=worker_result
            process_parent_query_receipts.append(dict(role='WORKER',pid=process.pid,returned=True,query=worker_query))
            require(owner_argv==parent_command and worker_argv==command
                and worker['native_create_time_100ns']==binding['native_create_time_100ns'],'Original direct actor births/images/argv')
            context=dict(schema=boot.CONTEXT_SCHEMA,descriptor=descriptor,owner=owner,worker=worker,command=command,
                job_name=job.name,query_handle=duplicate,source_bindings=[row['binding'] for row in protocol['sources']],
                source_snapshot=protocol['sources'],runtime_profile=profile,runtime_snapshot=protocol['runtime_snapshot'],caps=boot.CAPS)
            boot.validate_context(context,protocol)
            request_publication=boot.publish_atomic('request_v1.json',context);sample('original_request_published')
            debug_pump.continue_root_create();sample('original_worker_resumed')
            while not debug_pump.lifecycle_exit_continued:
                check()
                if ready is None:
                    try:(OUT/'worker_ready_v1.json').lstat()
                    except FileNotFoundError:pass
                    else:
                        ready=boot.capture_metadata('worker_ready_v1.json')
                        require(ready['value']['schema']==boot.READY_SCHEMA and ready['value']['ready'] is True
                            and ready['value']['context']==context,'Exact original current worker readiness')
                time.sleep(.01)
            debug_pump.require_complete()
            process.wait(timeout=max(0.0,(original_deadline-sample()['tick'])/first['frequency_hz']))
            require(process.returncode==0,'Original model-init worker exited normally with zero')
            stopped=check();sample('original_worker_stopped')
            raw,raw_identity=boot.read_raw(OUT/'worker_done_v1.json',2<<20)
            worker_done_capture=dict(value=boot.strict_json(raw),identity=raw_identity,
                binding=dict(path=boot.NAMESPACE+'/worker_done_v1.json',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
            _validate_worker_model_init_completion(worker_done_capture['value'])
            require(worker_done_capture['value']['context']==context,'Worker terminal context joins original held owner, worker, sources and QUERY')
            if ready is None:ready=boot.capture_metadata('worker_ready_v1.json')
            require(ready['value']['context']==context and ready['value']['ready'] is True,'Original readiness required before model init')
            raw_recheck();sample('original_model_init_terminal_verified')
    except BaseException as error:ledger.record('parent_model_init_execution',error)
    finally:
        if job is None and job_construction_error is not None and native.native_job_construction_failed(job_construction_error):
            try:job=native.recover_failed_native_job(job_construction_error)
            except BaseException as error:ledger.record('parent_failed_native_job_cleanup_recovery',error)
        if debug_pump is not None:
            try:
                if process is None:process=debug_pump.original_process
                if binding is None:binding=debug_pump.original_binding
            except BaseException as error:ledger.record('parent_original_cleanup_reference_recovery',error)
        try:
            guard=_guarded_parent_cleanup(_cleanup_original,process,job,binding,closer,
                ledger.cleanup_remember,debug_pump,clock,descriptor,shield_module=shield_module,
                attempt=cleanup_attempt,collector=cleanup_collector)
            cleanup=guard['cleanup']
        except BaseException as error:
            guard=getattr(error,'parent_cleanup_guard_partial',None)
            if type(guard) is dict:cleanup=guard.get('cleanup')
            ledger.record('parent_physical_cleanup',error)
    if clock is not None and first is not None:
        try:
            end=sample('original_cleanup_finished');require(end['tick']<original_deadline,'Original initialization deadline includes cleanup observations')
        except BaseException as error:ledger.record('parent_final_clock',error)
    if debug_pump is not None:
        try:debug_observation=debug_pump.receipt()
        except BaseException as error:ledger.record('parent_debug_terminal_receipt',error)
    try:_require_parent_cleanup_guard_complete(guard)
    except BaseException as error:ledger.record('parent_cleanup_guard_validation',error)
    guard_timing_receipt=None
    try:
        guard_timing_receipt=guard_timing.receipt()
        require(guard_timing_receipt['diagnostic_healthy'] is True,'No unknown parent guard timing on completion')
    except BaseException as error:ledger.record('parent_guard_timing_capture',error)
    receipt=dict(schema='e200_native_model_init_parent_v1',status='FAIL_NATIVE_MODEL_INIT_PARENT',errors=errors,
        guard_timing=guard_timing_receipt,
        debug_observation=debug_observation,
        debug_launch_policy=protocol['debug_launch_policy'],
        descriptor=descriptor,context=context,original_close_binding=binding,cleanup=cleanup,
        worker_ready_capture=ready,worker_done_capture=worker_done_capture,request_publication=request_publication,
        stop_issuance_observation=stop_issuance_observation,native_job_constructor_failed=job_construction_error is not None,
        stop_observation=stop_observation,original_diagnostic_deadline_tick=original_deadline,
        original_clock_traces=critical,final_original_sample=end,base_runtime_load_receipt=runtime_receipt,
        process_parent_query_receipts=process_parent_query_receipts,export_observation_policy=boot.EXPORT_OBSERVATION_POLICY,
        source_bindings=[row['binding'] for row in protocol['sources']],source_snapshot=protocol['sources'],
        original_caps=protocol['caps'],diagnostic_caps=protocol['diagnostic_caps'],peak_tree_rss_bytes=peak,
        elapsed_seconds=None if end is None or first is None else (end['tick']-first['tick'])/first['frequency_hz'],
        execution_outcome='MODEL_INIT_DIAGNOSTIC_FAILED',
        scientific_completion=False,scientific_outputs_decoded=False,quality='NOT_EVALUATED',field_calls=0,
        optimizer_updates=0,training_authorized=False,training_admission='NO_GO',full_gradient_scientific_completions='0/2',
        full_job_authority=False,reference_authority=False,scientific_journal_authority=False,
        default_execution_changed=False,automatic_retries=0,original_owner_extended=False)
    _refresh_parent_failure_fields(receipt,ledger,guard)
    if not errors and not ledger.receipt()['has_operation_failure'] and receipt['ledger_secondary_failure_facts']==[]:
        try:
            require(cleanup['job_empty'] is True and cleanup['job_close']['closed'] is True
                and cleanup['job_close']['close_handle_checked'] is True and cleanup['failure_facts']==[]
                and cleanup['fallback_process_kill_attempts']==0,'Original Job empty/checked close with no cleanup errors or fallback')
            closer.validate_close_observation(cleanup['popen_close'])
            require(cleanup['popen_close']['physical_handle_closed'] is True
                and cleanup['popen_close']['original_process']['returncode']==0,'Original held Popen physical close after normal zero exit')
            receipt['status']='PASS_NATIVE_MODEL_INIT_PARENT'
            receipt['execution_outcome']='MODEL_INITIALIZED_AND_OWNED_CLEANUP_RETURNED'
            receipt['completion_review']=validate_model_init_completion(receipt)
        except BaseException as error:
            receipt['status']='FAIL_NATIVE_MODEL_INIT_PARENT';receipt['execution_outcome']='MODEL_INIT_DIAGNOSTIC_FAILED'
            ledger.record('parent_terminal_cleanup_validation',error)
    _refresh_parent_failure_fields(receipt,ledger,guard)
    try:support.publish(OUT/'parent_receipt_v1.json',_parent_json_facts(receipt))
    except BaseException as error:
        publication_primary=error
        ledger.record('parent_receipt_publication',error)
        receipt['status']='FAIL_NATIVE_MODEL_INIT_PARENT';receipt['execution_outcome']='MODEL_INIT_DIAGNOSTIC_FAILED'
        _refresh_parent_failure_fields(receipt,ledger,guard)
        try:support.publish(OUT/'parent_publication_failure_v1.json',_parent_json_facts(receipt))
        except BaseException as secondary:ledger.record('parent_failure_evidence_publication',secondary)
        _refresh_parent_failure_fields(receipt,ledger,guard)
        try:publication_primary.parent_runtime_partial=_parent_json_facts(receipt)
        except BaseException:pass
        raise publication_primary
    return 0 if receipt['status']=='PASS_NATIVE_MODEL_INIT_PARENT' else 2


def describe():
    return dict(status='DESCRIBE_ONLY_NO_IO',native_calls=0,process_launches=0,model_calls=0,
        actual_authority=False,gpu_capability_issued=False,scientific_completion=False,
        candidate_only=True,activation_pending=True,full_model_protocol_issued=False,
        native_activation_enabled=NATIVE_ACTIVATION_ENABLED)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--native-model-init-parent']:raise SystemExit(run())
    if args not in ([],['--describe']):raise SystemExit(2)
    print(json.dumps(describe(),sort_keys=True))

