"""Dormant current-family evaluation context; original numerical bodies unchanged.

No activation issuer, model import or process launch on import. The full owner
and shared-family quota are separate, still-required admission work.
"""
import ast
import copy
import os
from pathlib import Path
import time
import types

from assets import c010_saved_endpoint_evaluation_runtime_v1 as R
from assets import c010_owned_training_io_v1 as O
from assets.c010_antithetic_full_training_services_v1 import FULL_LIMITS
from assets.c010_antithetic_pair_flow_v1 import GenerationBarrier, SLOTS, digest
from assets.c010_antithetic_probe_identity_v2 import BoundIdentity
from utils import c010_auxiliary_bundle_prepare_v1 as C

require = R.require
ROLES = ('worker','physical_scorer','decision_consumer')
EVAL_BUDGET = dict(total_seconds=4200,generation_seconds=2400,score_seconds=900,
    host_rss_bytes=16<<30,cuda_allocated_bytes=10<<30,cuda_reserved_bytes=11<<30)


def protocol_from_definition(definition,*,family,family_root,endpoints,saved_endpoints_binding,
        training_closure_binding,owner_started,worker_active_started,nonce,formal_start_authorized=False):
    """Contract data only. No grant/identity/claim or start is issued here."""
    root=Path(family_root).resolve()/'evaluation'
    spec=copy.deepcopy(definition['backend_spec_template'])
    spec.update(training_authorized=False,evaluation_authorized=True,output=str(root),owner_budget=copy.deepcopy(EVAL_BUDGET))
    slots={slot:dict(copy.deepcopy(endpoints[arm]),arm=slot,source_arm=arm) for slot,arm in SLOTS.items()}
    return dict(schema='c010_full_pair_evaluation_scope_v1',formal_start_authorized=formal_start_authorized,
        training_authorized=False,evaluation_authorized=True,family=family,family_root=str(Path(family_root).resolve()),
        root=str(root),nonce=nonce,limits=copy.deepcopy(FULL_LIMITS),owner_started=owner_started,
        worker_active_started=worker_active_started,
        worker_active_deadline=min(worker_active_started+4200,owner_started+10800-300),
        backend_spec=spec,io_manifest_template=copy.deepcopy(definition['io_manifest_template']),
        current_code_bindings=copy.deepcopy(definition['current_code_bindings']),
        helper_bindings=copy.deepcopy(definition['helper_bindings']),current_endpoints=copy.deepcopy(endpoints),
        saved_endpoints=slots,saved_endpoints_binding=copy.deepcopy(saved_endpoints_binding),
        training_closure_binding=copy.deepcopy(training_closure_binding),
        stage_bridge_enabled=True,risk_source=copy.deepcopy(definition['risk_source']),
        evaluation_backend_budget=copy.deepcopy(EVAL_BUDGET),
        historical_training_counts=dict(training_model_calls=6020,optimizer_updates=1510),
        default_promotion=False,quality_rules_changed=False)


def clone(function, **changes):
    result=types.FunctionType(function.__code__,dict(function.__globals__,**changes),
        function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=copy.copy(function.__kwdefaults__)
    return result


def closed_gate(protocol, permit):
    require(protocol['schema']=='c010_full_pair_evaluation_scope_v1'
        and protocol['formal_start_authorized'] is True and protocol['evaluation_authorized'] is True
        and protocol['training_authorized'] is False and protocol['limits']==FULL_LIMITS,
        'Independent current full evaluation only; separate formal start required')
    require(permit['schema']=='c010_full_pair_evaluation_permit_v1'
        and permit['protocol_sha256']==digest(protocol) and permit['single_attempt'] is True
        and permit['family']==protocol['family'], 'Exact current family evaluation permit')
    require(protocol['worker_active_deadline']==min(protocol['worker_active_started']+4200,
        protocol['owner_started']+10800-300), 'No extra time from old 4380 phase sum')
    family=Path(protocol['family_root']).resolve()
    require(Path(protocol['root']).resolve()==family/'evaluation'
        and family.parent==R.ROOT/'logs', 'Isolated current evaluation subtree')


def current_manifest(protocol, writer_pid):
    """Metadata-only derivation; never opens an endpoint or evaluation payload."""
    root=Path(protocol['root']).resolve()
    spec=protocol['backend_spec']
    require(spec['training_authorized'] is False and spec['evaluation_authorized'] is True
        and spec['owner_budget']==EVAL_BUDGET, 'Exact original evaluation-only budget projection')
    manifest=copy.deepcopy(protocol['io_manifest_template'])
    manifest.update(execution_enabled=True,training_authorized=False,output_root=str(root),
        family_root=protocol['family_root'],family=protocol['family'],writer_pid=writer_pid,
        protocol_sha256=digest(protocol),current_endpoints=copy.deepcopy(protocol['current_endpoints']))
    manifest['read_only_trees']=[]
    endpoints=protocol['current_endpoints']
    require(set(endpoints)=={'E9','I','AT'} and endpoints['E9']==spec['parent'], 'Exact current three endpoints')
    for arm in ('I','AT'):
        row=endpoints[arm]
        require(row['source_arm']==arm and row['family']==protocol['family']
            and row['epoch']==14 and row['additional_updates']==755
            and Path(row['path']).name=='e014.tar'
            and Path(row['path']).resolve().is_relative_to(Path(protocol['family_root']).resolve())
            and not Path(row['path']).resolve().is_relative_to(root), 'Read-only current completed training endpoint')
    allowed={os.path.normcase(str(Path(row['path']).resolve())) for row in endpoints.values()}
    files=[row for row in manifest['read_only_files']
        if Path(row['path']).suffix.lower() not in ('.tar','.pt','.pth','.ckpt','.rng')
        or os.path.normcase(str(Path(row['path']).resolve())) in allowed]
    for row in endpoints.values():
        files.append(dict({k:row[k] for k in ('path','bytes','sha256')},readers=['worker']))
    for key in ('saved_endpoints_binding','training_closure_binding'):
        files.append(dict(protocol[key],readers=list(ROLES)))
    files.extend(copy.deepcopy(protocol['current_code_bindings']))
    manifest['read_only_files']=list({str(Path(row['path']).resolve()):row for row in files}.values())
    require(all('sealed' not in row['path'].lower() for row in manifest['read_only_files']), 'No sealed input')
    gated={str(Path(path).resolve()) for path in manifest['generation_gated_files']}
    require(str(Path(spec['loss_labels']['path']).resolve()) in gated, 'Original labels remain generation-gated')
    return manifest


def _subtree_install():
    tree=ast.parse(Path(O.__file__).read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OwnedTrainingIO')
    method=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='install'))
    original=ast.parse("self.root.parent == (ROOT / 'logs').resolve()",mode='eval').body
    replacement=ast.parse("self.root.parent == Path(self.manifest['family_root']).resolve()",mode='eval').body
    class Change(ast.NodeTransformer):
        count=0
        def visit_Compare(self,node):
            if ast.dump(node)==ast.dump(original):
                self.count+=1;return copy.deepcopy(replacement)
            return self.generic_visit(node)
    change=Change();method=change.visit(method)
    require(change.count==1,'Only the isolated evaluation-parent admission seam')
    # The method is compiled outside its original class. Make its one existing
    # zero-argument super explicit; keep the original superclass/install body.
    calls=[n for n in ast.walk(method) if isinstance(n,ast.Call)
        and isinstance(n.func,ast.Name) and n.func.id=='super' and not n.args and not n.keywords]
    require(len(calls)==1,'One original inherited dependency-IO install')
    calls[0].args=[ast.Name(id='OwnedTrainingIO',ctx=ast.Load()),ast.Name(id='self',ctx=ast.Load())]
    ns=dict(vars(O));exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
        '<current-evaluation-isolated-IO-install>','exec'),ns)
    return ns['install']


class EvaluationIO(R.RuntimeIO):
    # Original quotas, output rules, bounded writers and actual identity checks.
    _install_current_parent=_subtree_install()

    def install(self,attestation):
        require(self.root==Path(self.manifest['family_root']).resolve()/'evaluation', 'Isolated IO root')
        return self._install_current_parent(attestation)

    def unlock_generation_inputs(self,receipts):
        barrier=GenerationBarrier(self.manifest['family'],self.manifest['current_endpoints'],
                                  [case['id'] for case in C.cases()])
        mapping={'E9':'E9',**SLOTS}
        for row in receipts:
            track=mapping[row['track']]
            barrier.add(dict(row,track=track,family=self.manifest['family'],
                endpoint_sha256=self.manifest['current_endpoints'][track]['sha256']))
        token=barrier.open_labels()
        require(not self.generation_unlocked,'Single all30 label unlock')
        super().unlock_generation_inputs(receipts)  # Actual capture paths/size/SHA before unlock.
        self.current_unlock=token


def observe_current_tree(child,known,*,enforce=True):
    value=R.observe_tree(child,known,enforce=False)
    if enforce:require(value<=16<<30,'Original full-family tree RSS cap')
    return value


transport=clone(R._spawn_role_transport,observe_tree=observe_current_tree)


def current_score_job(root,job):
    name=job['case_id']+'_'+job['track']
    expected={case['id']+'_'+track for case in C.cases() for track in C.TRACKS}
    require(name in expected,'Only a fixed current scoring case/track')
    for key,suffix in (('bundle','.npz'),('metadata','.json')):
        require(Path(job[key]['path']).resolve()==Path(root).resolve()/'scoring_inputs'/(name+suffix),
            'Exact current scoring input; no cross-case or external packet')
    return name


class EvaluationContext(R.Context):
    def __init__(self,grant,*,identity=None,clock=time.monotonic):
        self.clock=clock;self._clock_module=types.SimpleNamespace(monotonic=clock)
        self.backend=None;self.role_attempts=set();self.role_completed=set();self.role_failed=False
        self._base_init=clone(R.Context.__init__,time=self._clock_module)
        self._base_init(self,copy.deepcopy(grant))
        self.identity=identity or BoundIdentity(dict(owner=grant['owner'],worker=dict(
            pid=grant['attestation']['subject_pid'],create_time=grant['attestation']['subject_create_time'])))

    def authorize(self):
        p,g=self.protocol,self.grant
        closed_gate(p,self.permit)
        a=g['attestation'];observed=self.identity()
        require(g['schema']=='c010_full_pair_evaluation_grant_v1' and self.role in ROLES
            and observed['current']==dict(pid=a['subject_pid'],create_time=a['subject_create_time'])
            and g['owner'] in observed['ancestors']
            and g['owner']==dict(pid=a['owner_pid'],create_time=a['owner_create_time'])
            and a['role']==self.role and a['protocol_sha256']==digest(p)
            and os.environ.get('C010_TRAINING_NONCE')==a['nonce']==p['nonce'], 'Current evaluation subject/owner/role/nonce')
        require(g['root']==p['root'] and g['backend_spec']==p['backend_spec']
            and g['worker_active_started']==p['worker_active_started']
            and g['worker_active_deadline']==p['worker_active_deadline']
            and g['worker_active_deadline']<=g['worker_cleanup_deadline']<=p['owner_started']+10800,
            'Absolute issued evaluation lifecycle')
        require(g['io_manifest']==current_manifest(p,g['io_manifest']['writer_pid']), 'Exact isolated IO manifest')
        require(self.clock()<g['worker_active_deadline'] and not (Path(p['family_root'])/'STOP_REQUESTED').exists(),
            'Current family stop/deadline')

    def install_io(self):
        self.authorize()
        self.io=EvaluationIO(self.root,self.grant['io_manifest'],role=self.role,
            assigned_metric=self.grant.get('assigned_metric'))
        self.io.install(self.grant['attestation'])

    def enter_phase(self,name):
        self.authorize()
        require(self.phase_deadline is None or self.clock()<self.phase_deadline,
            'An expired prior phase cannot be renewed by advancing')
        return clone(R.Context.enter_phase,time=self._clock_module)(self,name)

    def begin_cleanup(self):
        return clone(R.Context.begin_cleanup,time=self._clock_module)(self)

    def check(self,counts=None,*,force=False):
        self.authorize()
        if self.role=='worker':
            backend=self.backend
            self.observe_resources(getattr(backend,'torch',None),getattr(backend,'device',None),force=force)
            if counts is None and backend is not None:counts=backend._counts()
            allocator=self.observed_resources['torch_allocator']
            if allocator['status']=='OBSERVED':
                require(allocator['peak_allocated_bytes']<=10<<30 and allocator['peak_reserved_bytes']<=11<<30,
                    'Current observed allocator caps, including CPU waits')
        return clone(R.Context.check,time=self._clock_module)(self,counts,force=force)

    def spawn_role(self,role,*,job=None):
        self.check(force=True)
        require(self.role=='worker' and self.phase=='CPU_SCORE_ONLY' and not self.role_failed
            and self.io is not None and self.io.generation_unlocked, 'Only current unlocked CPU scoring phase')
        require(role in ('physical_scorer','decision_consumer'), 'No numerical child role')
        expected={case['id']+'_'+track for case in C.cases() for track in C.TRACKS}
        key=current_score_job(self.root,job) if role=='physical_scorer' else 'decision_consumer'
        require((role=='physical_scorer' and key in expected) or (role=='decision_consumer'
            and job is None and self.role_completed==expected), 'Fixed 30 scores before JSON decision')
        require(key not in self.role_attempts,'Single CPU-role attempt; no retry')
        R.checked(self.grant['entry_source'])
        self.role_attempts.add(key);previous=self.child_deadline
        try:
            result=transport(self,role,job=job)
            self.role_completed.add(key)
            return result
        except BaseException:
            self.role_failed=True;raise
        finally:
            self.child_deadline=previous
            if not self.role_failed:self.check(force=True)


class EvaluationServices:
    def initialize(self,*args,**kwargs):raise RuntimeError('FULL_EVALUATION_DISABLED_NO_CURRENT_OWNER')

    def _initialize_owned(self,grant,*,identity=None):
        self.context=EvaluationContext(grant,identity=identity)
        self.context.install_io()
        self.current_worker_identity=dict(pid=grant['attestation']['subject_pid'],
            create_time=grant['attestation']['subject_create_time'])
        self.helper_bindings=copy.deepcopy(self.context.protocol['helper_bindings'])
        return self

    def authorize(self,role):
        require(role=='EVALUATE','Evaluation cannot grant training')
        self.context.authorize()

    def new_evaluation_context(self,*,saved_endpoints,family):
        self.context.authorize();p=self.context.protocol
        require(family==p['family'] and saved_endpoints==p['saved_endpoints'], 'Only current completed immutable e014 pair')
        return self.context,copy.deepcopy(p['backend_spec'])

    def check(self,backend):
        self.context.backend=backend
        self.context.check(backend._counts())
        from utils.c010_auxiliary_bundle_real_backend_v1 import RealBackend
        RealBackend._check(backend)  # Preserve original actual resource/time checks as well as telemetry.

    def evaluation_phase(self,name):
        deadline=self.context.enter_phase(name)
        require(self.context.backend is not None,'Current backend attached before numerical phase')
        self.context.backend.stage_deadline=deadline;self.context.backend.phase=self.context.phase
        self.check(self.context.backend)

    def evaluation_json(self,relative,value):
        self.context.authorize()
        path=self.context.root/relative
        require(path.resolve().is_relative_to(self.context.root),'Current evaluation JSON boundary')
        if path.parent!=self.context.root:path.parent.mkdir(parents=True,exist_ok=True)
        import json
        with self.context.io.open_bounded(path,'x') as stream:stream.write(json.dumps(value,indent=2,allow_nan=False))

    def event(self,name,**fields):
        import json
        self.context.authorize()
        with self.context.io.open_bounded(self.context.root/'events.jsonl','ab') as stream:
            stream.write((json.dumps(dict(event=name,**fields),allow_nan=False)+'\n').encode())

    def read_bound_json(self,name):
        self.context.authorize()
        require(name=='fixed_risk_definition','Only bound current risk metadata')
        return R.read_json(R.checked(self.context.protocol['backend_spec'][name]))

    def require_generation_unlock(self,token):
        self.context.authorize()
        require(self.context.io.generation_unlocked and token==self.context.io.current_unlock,
            'Exact current-family all30 unlock before labels/risk/scores')


def run(*args,**kwargs):raise RuntimeError('FULL_EVALUATION_DISABLED_NO_FORMAL_OWNER_ACTIVATION')


def current_evaluation_port():
    """Attach the backend before its first phase, including waits with no _check yet."""
    from assets import c010_antithetic_pair_real_ports_v1 as ports
    tree=ast.parse(Path(ports.__file__).read_text(encoding='utf-8'))
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluation_stage_body')
    method=copy.deepcopy(original)
    slots=[i for i,n in enumerate(method.body) if isinstance(n,ast.Assign)
        and ast.dump(n.value)==ast.dump(ast.parse('CurrentEvaluation(spec, context)',mode='eval').body)]
    require(len(slots)==1,'One current evaluation instance before numerical run')
    index=slots[0]+1
    method.body.insert(index,ast.parse('context.backend = backend').body[0])
    masked=copy.deepcopy(method);del masked.body[index]
    require(ast.dump(masked)==ast.dump(original),'Evaluation port math/counts/barriers otherwise unchanged')
    ns=dict(vars(ports));exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
        '<current-evaluation-backend-attachment>','exec'),ns)
    return ns['evaluation_stage_body']


def _owned_evaluation_stage(grant,endpoints,family):
    services=EvaluationServices()._initialize_owned(grant)
    return current_evaluation_port()(services,endpoints,family)
