"""Current E9 carry plus original complete evaluation mathematical bodies.

Dormant building blocks only. A current owned evaluation role must supply IO,
phase clocks, endpoints and all30 barrier. No model or process starts on import.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import types

from assets.c010_antithetic_learning_backend_v1 import require
from assets.c010_matched_exposure_training_v1 import clone

NEW_TRACKS = ('A_nine', 'B_four')
SEMANTICS = dict(E9='carried_current_E9', A_nine='Expose88_full_nine_independent_I',
                 B_four='Expose99_full_nine_independent_I')
COUNTS = dict(carried_generation_root_calls=8000, new_generation_root_calls=16000,
              carried_risk_root_calls=256, new_risk_root_calls=512,
              complete_comparable_evaluation_root_calls=24768,
              carried_metric_producers=10, new_metric_producers=20, new_JSON_consumers=1)


def method_node(module, class_name, method_name):
    tree = ast.parse(Path(module.__file__).read_text('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name))


def compile_node(node, namespace, label):
    ns = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), label, 'exec'), ns)
    return ns[node.name]


def _copy_binding(backend, binding, relative):
    from utils.c010_auxiliary_bundle_real_backend_v1 import read_bound, file_hash
    backend._check()
    source = read_bound(binding); raw = source.read_bytes()
    require(len(raw) == binding['bytes'] <= 1 << 20
            and hashlib.sha256(raw).hexdigest() == binding['sha256'], 'Exact bounded current E9 opaque source')
    target = backend.out/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as stream:
        stream.write(raw)
    result = dict(path=str(target), bytes=target.stat().st_size, sha256=file_hash(target))
    require(result['bytes'] == binding['bytes'] and result['sha256'] == binding['sha256'], 'E9 disk copy exact bytes')
    backend.context.io.seal_file(target)
    return result


def install_current_E9(backend, material):
    """No array decoding, model construction, noise draws or new metrics."""
    require(not hasattr(backend, 'carried_E9'), 'E9 carry installed exactly once')
    require(backend.model_calls == backend.generation_model_calls == backend.training_model_calls == 0,
            'Carry before new neural work')
    baseline = material['baseline']
    require(baseline['carried_generation_root_calls'] == 8000 and baseline['carried_risk_root_calls'] == 256
            and baseline['carried_risk_rows'] == 3712 and baseline['new_risk_forwards'] == 0,
            'Exact completed baseline numerical scope')
    require(len(baseline['captures']) == len(baseline['jobs']) == len(baseline['metrics']) == 10,
            'All ten current E9 capture/bundle/metric lineages')
    receipts, captures, jobs, metrics = [], {}, [], []
    for original in baseline['captures']:
        require(original['track'] == 'E9' and original['frames'] == 60 and original['label_payload_reads'] == 0
                and original['mode'] == 'cold_self_history' and original['status'] == 'GENERATION_COMPLETE',
                'Unchanged original baseline generation policy')
        case, name = original['case_id'], original['case_id'] + '_E9'
        row = copy.deepcopy(original)
        row['file'] = _copy_binding(backend, original['file'], 'captures/' + name + '.npz')
        row['carried_current_task'] = True
        receipts.append(row); captures[case, 'E9'] = row['file']
        backend._save_json('captures/' + name + '.json', row)
    backend.carried_E9 = dict(receipts=receipts, captures=captures, jobs=jobs, metrics=metrics,
        baseline=copy.deepcopy(baseline), scoring_inputs_installed=False)
    # Comparison counters are cumulative; current-worker new calls are reported separately.
    backend.model_calls = backend.generation_model_calls = 8000
    backend.carried_generation_root_calls = 8000


def install_current_E9_score_inputs(backend):
    require(backend.context.io.generation_unlocked is True
            and not backend.carried_E9['scoring_inputs_installed'], 'New all30 barrier before any carried target bundle')
    baseline = backend.carried_E9['baseline']
    by_job = {j['case_id']: j for j in baseline['jobs']}
    by_metric = {m['case_id']: m for m in baseline['metrics']}
    jobs, metrics = [], []
    for original in baseline['captures']:
        case, name = original['case_id'], original['case_id'] + '_E9'
        source = by_job[case]
        job = dict(case_id=case, track='E9',
            bundle=_copy_binding(backend, source['bundle'], 'scoring_inputs/' + name + '.npz'),
            metadata=_copy_binding(backend, source['metadata'], 'scoring_inputs/' + name + '.json'))
        metric = _copy_binding(backend, by_metric[case]['binding'], 'metrics/' + name + '.json')
        packet = json.loads(Path(metric['path']).read_text('utf-8'))
        require(packet['status'] == 'OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'
                and packet['input_bundle_sha256'] == job['bundle']['sha256']
                and packet['metadata_sha256'] == job['metadata']['sha256'], 'Same E9 metric input math lineage')
        jobs.append(job); metrics.append(metric)
    backend.carried_E9.update(jobs=jobs,metrics=metrics,scoring_inputs_installed=True)


def generation_method():
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    node = method_node(B, 'RealBackend', '_generate'); original = copy.deepcopy(node)
    changed = []
    for item in ast.walk(node):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Tuple):
            if [n.id for n in item.targets[0].elts if isinstance(n, ast.Name)] == ['receipts', 'captures']:
                require(ast.dump(item.value) == ast.dump(ast.parse('([], {})', mode='eval').body), 'Only original empty receipt initialization')
                item.value = ast.parse('(copy.deepcopy(self.carried_E9["receipts"]), copy.deepcopy(self.carried_E9["captures"]))', mode='eval').body
                changed.append(item)
    require(len(changed) == 1, 'One carried-receipt seam')
    masked = copy.deepcopy(node)
    for item in ast.walk(masked):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Tuple):
            if [n.id for n in item.targets[0].elts if isinstance(n, ast.Name)] == ['receipts', 'captures']:
                item.value = ast.parse('([], {})', mode='eval').body
    require(ast.dump(original) == ast.dump(masked), 'Original RK4/sampler/features/noise/history/commit numeric body unchanged')
    facade = types.SimpleNamespace(**vars(C)); facade.TRACKS = NEW_TRACKS
    # The facade's original check_generation_barrier retains its original 3-track globals.
    return compile_node(node, dict(vars(B), C=facade), '<matched-exposure-original-generation-with-carried-E9>')


def scoring_bundle_method():
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    node = method_node(B, 'RealBackend', '_scoring_bundles'); original = copy.deepcopy(node)
    changed = []
    for item in ast.walk(node):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and item.targets[0].id == 'jobs':
            require(isinstance(item.value, ast.List) and not item.value.elts, 'Original empty jobs initialization')
            item.value = ast.parse('copy.deepcopy(self.carried_E9["jobs"])', mode='eval').body; changed.append(item)
    require(len(changed) == 1, 'Only ten authenticated carried scoring bundles')
    masked = copy.deepcopy(node)
    for item in ast.walk(masked):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and item.targets[0].id == 'jobs':
            item.value = ast.List(elts=[], ctx=ast.Load())
    require(ast.dump(original) == ast.dump(masked), 'Original label assemble/prediction/statistics numeric body unchanged')
    facade = types.SimpleNamespace(**vars(C)); facade.TRACKS = NEW_TRACKS
    return compile_node(node, dict(vars(B), C=facade), '<matched-exposure-original-bundles-with-carried-E9>')


def risk_type():
    from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
    from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_risk_type
    from assets.c010_antithetic_pair_real_ports_v1 import relabel_full_nine_risk
    Parent = evaluation_risk_type()
    class CarriedRiskWriter(R.RiskWriter):
        def __init__(self, backend):
            super().__init__(backend)
            baseline = backend.carried_E9['baseline']
            rows = []
            from utils.c010_auxiliary_bundle_real_backend_v1 import read_bound
            for binding in baseline['risk_parts']:
                require(binding['bytes'] <= 1 << 20, 'Bounded carried risk scalar shard')
                rows.extend(json.loads(read_bound(binding).read_text('utf-8')))
            require(len(rows) == 3712 and all(r['track'] == 'E9' for r in rows)
                    and R.C.digest(rows) == baseline['risk_rows_digest'], 'All unchanged current E9 scalar rows')
            for row in rows:
                self.append(row)
    def summarize(rows, grid):
        summary = relabel_full_nine_risk(R.summarize_rows(rows, grid))
        summary['paired_learning_semantics'] = dict(A_nine=SEMANTICS['A_nine'], B_four=SEMANTICS['B_four'],
            selected_four_total='AUXILIARY_REPORT_ONLY_NOT_EXPOSE99_OBJECTIVE')
        return summary
    CarriedRiskWriter.complete = clone(R.RiskWriter.complete, summarize_rows=summarize)
    # The original loss/FK/grid body is already compiled by the established evaluation adapter.
    node = method_node(R, 'FixedRiskAdapter', 'run')
    # Reuse that adapter's complete method code, changing only its writer and initial model-state list.
    # Its three evaluation-only counter assertions have already been independently admitted.
    # Extract original run AST, apply exactly the established admission/count transformer.
    from assets.c010_saved_endpoint_evaluation_backend_v1 import RiskCountAdmission, evaluation_risk_guard
    node.body[0] = ast.parse('evaluation_risk_guard(self)').body[0]
    transform = RiskCountAdmission(); node = transform.visit(node)
    require(transform.changes == [('training_model_calls',3010),('model_calls',27010),('model_calls',27778)], 'Established risk evaluation counter seams')
    base = copy.deepcopy(node); edits = 0
    for item in ast.walk(node):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and item.targets[0].id == 'states':
            require(isinstance(item.value, ast.List) and not item.value.elts, 'Original risk empty model states')
            item.value = ast.parse('[copy.deepcopy(b.carried_E9["baseline"]["E9_model_state"])]', mode='eval').body; edits += 1
    require(edits == 1, 'One carried model-state witness, no E9 model execution')
    masked = copy.deepcopy(node)
    for item in ast.walk(masked):
        if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name) and item.targets[0].id == 'states':
            item.value = ast.List(elts=[], ctx=ast.Load())
    require(ast.dump(base) == ast.dump(masked), 'Every original fixed-risk numerical operation unchanged')
    additions=0
    for block in ast.walk(node):
        if isinstance(block,ast.Try):
            for index,statement in enumerate(block.body):
                if isinstance(statement,ast.Return) and isinstance(statement.value,ast.Call) and ast.unparse(statement.value.func)=='writer.complete':
                    block.body.insert(index,ast.parse('receipt.update(carried_risk_root_calls=256,new_risk_root_calls=self.calls-256,carried_risk_rows=3712,new_risk_rows=len(writer.rows)-3712,complete_comparable_root_calls=self.calls)').body[0])
                    additions+=1
                    break
    require(additions==1,'One explicit new/carried risk receipt metadata insertion')
    run = compile_node(node, dict(vars(R), evaluation_risk_guard=evaluation_risk_guard, RiskWriter=CarriedRiskWriter), '<matched-exposure-original-risk-with-carried-E9>')
    class Adapter(Parent):
        def __init__(self, backend, definition, endpoints, receipts):
            super().__init__(backend,definition,endpoints,receipts)
            require(backend.carried_E9['baseline']['E9_model_state']['root_calls'] == 256, 'Authenticated previous E9 risk calls')
            self.calls = 256
        def _models(self):
            backend = self.backend
            require(self.endpoints == backend.saved_endpoints and set(self.endpoints) == set(NEW_TRACKS), 'Only two current endpoints')
            models = []
            for track, slot, scientific in [('A_nine','I','Expose88'),('B_four','AT','Expose99')]:
                e = self.endpoints[track]
                require(e['arm'] == track and e['source_arm'] == slot and e['scientific_arm'] == scientific
                        and e['additional_updates'] == e['fixed_update_endpoint'] == 30
                        and e['epoch'] == 10 and e['total_it'] == 3070
                        and e['estimator'] == 'independent_double_noise_I'
                        and Path(e['path']).resolve() == Path(backend.context.protocol['saved_endpoints'][track]['path']).resolve(),
                        'Exact independent fixed update0030 endpoint provenance')
                models.append(dict(track=track,binding={k:e[k] for k in ('path','bytes','sha256')},
                                   model_sha256=e['model_sha256'],epoch=10,total_it=3070))
            return models
    Adapter.run = run
    return Adapter


def score_method():
    from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_score_method
    original = evaluation_score_method()
    # Preserve the full original30 results/JSON decision; skip only already-certified E9 producer dispatch.
    def dispatch(backend, context, role, *, job=None):
        if role == 'physical_scorer' and job['track'] == 'E9':
            require(job in backend.carried_E9['jobs'], 'Only the exact carried E9 job can skip a producer')
            return None
        return context.spawn_role(role, job=job) if job is not None else context.spawn_role(role)
    # evaluation_score_method uses self.context.spawn_role after its transport clone.
    # Supply a narrow proxy only while this original method executes.
    def invoke(backend, jobs):
        context = backend.context
        class Proxy:
            def __getattr__(self, name): return getattr(context, name)
            def spawn_role(self, role, *, job=None): return dispatch(backend,context,role,job=job)
        backend.context = Proxy()
        try:
            return original(backend,jobs)
        finally:
            backend.context = context
    return invoke


def evaluation_stage(services, endpoints, family, material):
    """Dormant complete numeric body; new process/IO/CPU contracts are required."""
    from assets.c010_saved_endpoint_evaluation_backend_v1 import EvaluationBackend
    from assets.c010_antithetic_full_pair_once_lan_v4 import platform_cold_type, restoration_observer, flags
    services.authorize('EVALUATE')
    mapping = {'A_nine': 'I', 'B_four': 'AT'}
    slots = {track: dict(copy.deepcopy(endpoints[slot]), arm=track, source_arm=slot) for track, slot in mapping.items()}
    context, spec = services.new_evaluation_context(saved_endpoints=slots, family=family)
    PrivateCold = platform_cold_type(services.helper_bindings)
    generate, bundles, risk, score = generation_method(), scoring_bundle_method(), risk_type(), score_method()
    class Current(EvaluationBackend):
        _install_archive = PrivateCold._install_archive
        def _check(self): services.check(self)
        def _phase(self, name, seconds=None): services.evaluation_phase(name)
        def _save_json(self, relative, value): services.evaluation_json(relative,value)
        def _event(self, name, **fields): services.event(name,**fields)
        def _generate(self, selected):
            install_current_E9(self,material)
            receipts, captures = generate(self,selected)
            for row in receipts:
                self.context.io.seal_file(row['file']['path'])
            # Same original barrier checks 30 actual current files and common conditions/noise.
            self.context.io.unlock_generation_inputs(receipts)
            self.current_generation_unlock = self.context.io.current_unlock
            require(self.generation_model_calls - self.carried_generation_root_calls == 16000,
                    'Exactly new16000 generation hooks plus carried8000, never baseline resampling')
            return receipts,captures
        def _scoring_bundles(self, receipts, captures):
            from assets.c010_owned_runtime_control_v5 import checked, read_json
            install_current_E9_score_inputs(self)
            definition=read_json(checked(self.spec['fixed_risk_definition']))
            self.fixed_risk_result=risk(self,definition,self.saved_endpoints,receipts).run()
            jobs=bundles(self,receipts,captures)
            for job in jobs:
                self.context.io.seal_file(job['bundle']['path'])
            require(len(jobs)==30,'Original30 score inputs including ten byte-identical carried bundles')
            return jobs
        def _score_cpu(self,jobs): return score(self,jobs)
    backend=Current(spec,context);context.backend=backend
    restoration_observer(backend)
    import torch
    before=flags(torch)
    decision=backend.run_evaluation()
    require(backend.owner_restoration_checks>0 and backend.owner_rng_equal(backend._rng(),backend.owner_first_rng_state),
            'Actual current evaluation terminal RNG witness')
    require(flags(torch)==before,'Actual current evaluation terminal flags witness')
    require(len(context.role_completed)==21 and len(context.cpu_exit_receipts)==21
            and all(r['exits']['all_recorded_owned_identities_exited'] for r in context.cpu_exit_receipts),
            'Only twenty new physical scorers plus one original JSON consumer, naturally exited')
    require(backend.model_calls==24768 and backend.generation_model_calls==24000
            and backend.training_model_calls==backend.update_attempts==backend.completed_updates==0,
            'Complete comparable accounting, no hidden learning')
    return dict(status='COMPLETE_MATCHED_EXPOSURE_NUMERICAL_EVALUATION_NOT_QUALITY_ADMISSION',family=family,
        worker=services.current_worker_identity,counts=copy.deepcopy(COUNTS),semantic_slots=SEMANTICS,
        actual_new_evaluation_root_calls=16512,carried_evaluation_root_calls=8256,
        new_risk_rows=7424,carried_risk_rows=3712,complete_risk_rows=11136,
        optimizer_constructions=0,VJPs=0,updates=0,checkpoint_writes=0,
        generation_barrier=backend.current_generation_unlock,original_decision=decision,
        RNG_restored=True,runtime_flags_restored=True,CPU_exit_receipts=context.cpu_exit_receipts,
        old_neural_final_RNG_flags='UNKNOWN_PRESERVED',default_promotion=False,quality_rules_changed=False)
