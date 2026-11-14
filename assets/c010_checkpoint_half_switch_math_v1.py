"""Private half-step policy adapter. Import is stdlib-only and never executes research.

The original sampler, physical metrics and five-core/cost formulae are retained.
Only dispatch, four-policy metadata, carry, and pair enumeration are new.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import types

TRACKS = ('EE', 'AA', 'AE', 'EA')
NEW = ('AE', 'EA')
PAIRS = (('AE_vs_EE','EE','AE'), ('EA_vs_EE','EE','EA'),
         ('AE_vs_AA','AA','AE'), ('EA_vs_AA','AA','EA'), ('EA_vs_AE','AE','EA'))


def require(ok, text):
    if not ok:
        raise ValueError(text)


def clone(fn, **changes):
    result = types.FunctionType(fn.__code__, dict(fn.__globals__, **changes),
                                fn.__name__, fn.__defaults__, fn.__closure__)
    result.__kwdefaults__ = copy.copy(fn.__kwdefaults__)
    return result


def compile_method(module, cls, name, replacements, namespace=None):
    """Exact expression seams; reversing them must recover the entire method AST."""
    tree = ast.parse(Path(module.__file__).read_text('utf-8'))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = copy.deepcopy(next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name))
    original = copy.deepcopy(node)
    counts = {old: 0 for old in replacements}
    class Rewrite(ast.NodeTransformer):
        def visit(self, n):
            if isinstance(n, ast.expr):
                key = ast.unparse(n)
                if key in replacements:
                    counts[key] += 1
                    return ast.copy_location(ast.parse(replacements[key], mode='eval').body, n)
            return super().visit(n)
    node = Rewrite().visit(node)
    require(all(value == 1 for value in counts.values()), 'Exact once-only AST seam: '+str(counts))
    reverse = {ast.unparse(ast.parse(value, mode='eval').body): key for key,value in replacements.items()}
    class Reverse(ast.NodeTransformer):
        def visit(self, n):
            if isinstance(n, ast.expr) and ast.unparse(n) in reverse:
                return ast.copy_location(ast.parse(reverse[ast.unparse(n)], mode='eval').body, n)
            return super().visit(n)
    require(ast.dump(Reverse().visit(copy.deepcopy(node))) == ast.dump(original),
            'Outside explicit seams the complete original method is unchanged')
    ns = dict(vars(module), **(namespace or {}))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 '<half-switch-original-'+name+'>', 'exec'), ns)
    return ns[name]


def facade():
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    f = types.SimpleNamespace(**vars(C))
    f.TRACKS = TRACKS
    # Clone the barrier and the deferred label method: their globals otherwise
    # retain the original three-policy panel, even through a module facade.
    source = ast.parse(Path(C.__file__).read_text('utf-8'))
    node = copy.deepcopy(next(n for n in source.body if isinstance(n, ast.FunctionDef)
                             and n.name == 'check_generation_barrier'))
    before = copy.deepcopy(node)
    changes=[]
    for item in ast.walk(node):
        if isinstance(item,ast.Compare) and ast.unparse(item.left)=='len(receipts)':
            require(ast.unparse(item)=='len(receipts) == 30','Original barrier count')
            item.comparators[0]=ast.Constant(40);changes.append('count')
        if isinstance(item,ast.Subscript) and ast.unparse(item)=="indexed['val_chain_%05d_seed_%d' % (start, s), 'E9']":
            item.slice.elts[1]=ast.Constant('EE');changes.append('baseline')
    require(changes==['count','baseline'],'Explicit four-policy barrier metadata seams')
    ns = dict(vars(C), TRACKS=TRACKS)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<original-generation-barrier-four-policy-globals>', 'exec'),ns)
    masked=copy.deepcopy(node)
    for item in ast.walk(masked):
        if isinstance(item,ast.Compare) and ast.unparse(item.left)=='len(receipts)': item.comparators[0]=ast.Constant(30)
        if isinstance(item,ast.Subscript) and ast.unparse(item)=="indexed['val_chain_%05d_seed_%d' % (start, s), 'EE']": item.slice.elts[1]=ast.Constant('E9')
    require(ast.dump(masked)==ast.dump(before),'Original barrier outside count/baseline unchanged')
    f.check_generation_barrier = ns[node.name]
    class Deferred(C.DeferredScoringLabels):
        assemble = clone(C.DeferredScoringLabels.assemble,
                         check_generation_barrier=f.check_generation_barrier)
    f.DeferredScoringLabels = Deferred
    return f


class OuterStepSelector:
    """All four RK stages of one step select the same entire immutable model.

    Exact stage times come from the original tensor grid, including float32
    conversions through t_curr/d_t. Do not replace this with a t-only threshold.
    """
    def __init__(self, first, second, stage_times, observe):
        require(len(stage_times)==200, 'Original50x4 stage times')
        self.models = (first, second)
        self.stage_times = tuple(stage_times)
        self.observe = observe
        self.calls = 0

    def __call__(self, *args, **kwargs):
        require(self.calls < 200, 'No extra field calls')
        require(args and ('timesteps' in kwargs or len(args)>=2), 'Original state/time arguments')
        t = kwargs.get('timesteps', args[1] if len(args)>=2 else None)
        # The production sampler constructs a full (batch,) time tensor.
        actual = t.detach().cpu().tolist() if hasattr(t, 'detach') else t
        if not isinstance(actual, list): actual = [actual]
        require(actual and all(value == self.stage_times[self.calls] for value in actual),
                'Exact original stage time/order')
        step = self.calls//4
        selected = 0 if step < 25 else 1
        self.observe(self.calls, selected)
        self.calls += 1
        return self.models[selected](*args, **kwargs)

    def complete(self):
        require(self.calls==200, 'Complete original50 RK4 steps')


def generation_method():
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    f = facade()
    f.TRACKS = NEW
    # Barrier still closes over all four tracks.
    replacements = {
        '([], {})': '(copy.deepcopy(self.carry_receipts), copy.deepcopy(self.carry_captures))',
        "self.spec['parent'] if track == 'E9' else endpoints[track]": 'self.dispatch_binding(track)',
        "self.protocol['parent_model_sha256'] if track == 'E9' else b['model_sha256']": 'self.dispatch_expected_sha(track)',
        'self.torch.load(str(read_bound(b)), map_location=\'cpu\', mmap=True)': 'self.dispatch_load(track, b)',
        't.encoder': 'self.DISPATCH_PLACEHOLDER',
    }
    # Do not blanket-replace t.encoder: loading, hash and hooks belong to the
    # real first model. Replace only the sample argument expression instead.
    replacements.pop('t.encoder')
    replacements.pop("self.torch.load(str(read_bound(b)), map_location='cpu', mmap=True)")
    # Both endpoint models are loaded once during MODEL_PREP; this assignment
    # creates a state alias only so the original load/hash lines remain literal.
    replacements["self.torch.load(str(read_bound(b)), map_location='cpu', mmap=True)"] = 'self.dispatch_load(track, b)'
    replacements['t.diffusion.sample_with_inpaint(t.encoder, (1, 34, 192), model_kwargs=kwargs, inpaint_dict=condition, progress=False, device=self.device)'] = 'self.dispatch_sample(t, track, condition, kwargs)'
    replacements['t.encoder.register_forward_pre_hook(field_hook)'] = 'self.dispatch_hook(field_hook)'
    replacements['self.generation_model_calls == 24000'] = 'self.generation_model_calls == 32000'
    return compile_method(B, 'RealBackend', '_generate', replacements, dict(C=f))


def bundle_method():
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    f = facade(); f.TRACKS = NEW
    return compile_method(B,'RealBackend','_scoring_bundles',
                          {'[]': 'copy.deepcopy(self.carry_jobs)'},dict(C=f))


def risk_summary(rows, grid):
    """Four policies; exact original cell/stratum/source mean expressions."""
    from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
    node = copy.deepcopy(next(n for n in ast.parse(Path(R.__file__).read_text('utf-8')).body
                             if isinstance(n,ast.FunctionDef) and n.name=='summarize_rows'))
    old = copy.deepcopy(node)
    # Only expected row count and the tuple enumerating requested comparisons.
    edits=[];pair_before=None
    for n in ast.walk(node):
        if isinstance(n,ast.Compare) and ast.unparse(n.left)=='len(rows)':
            require(ast.unparse(n)=='len(rows) == 11136','Original row assertion')
            n.comparators[0]=ast.Constant(14848);edits.append('count')
        if isinstance(n,ast.For) and ast.unparse(n.target)=='(name, baseline, candidate, own)':
            pair_before=copy.deepcopy(n.iter)
            n.iter=ast.parse(repr(tuple((label,base,candidate,'original_nine_total')
                                      for label,base,candidate in PAIRS)),mode='eval').body
            edits.append('pairs')
        if isinstance(n,ast.keyword) and n.arg=='aggregate_scalar_count':
            require(n.value.value==66,'Original three-model scalar metadata')
            n.value=ast.Constant(88);edits.append('scalar_metadata')
    require(sorted(edits)==['count','pairs','scalar_metadata'],'Only risk row count, requested pairs and scalar-count metadata')
    masked=copy.deepcopy(node)
    for n in ast.walk(masked):
        if isinstance(n,ast.Compare) and ast.unparse(n.left)=='len(rows)': n.comparators[0]=ast.Constant(11136)
        if isinstance(n,ast.For) and ast.unparse(n.target)=='(name, baseline, candidate, own)': n.iter=pair_before
        if isinstance(n,ast.keyword) and n.arg=='aggregate_scalar_count':n.value=ast.Constant(66)
    require(ast.dump(masked)==ast.dump(old),'All original risk numerical operations retained')
    ns=dict(vars(R),TRACKS=TRACKS)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<half-switch-original-risk-aggregation>', 'exec'),ns)
    return ns['summarize_rows'](rows,grid)


def selected_risk(base_rows):
    """Reuses scalar values, never calls a model, samples noise or reads arrays."""
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    indexed={}
    for row in base_rows:
        if row['track'] not in ('E9','A_nine'): continue
        key=tuple(row[k] for k in ('split','cache_index','source_axis','stratum','seed','flow_time'))
        require((row['track'],key) not in indexed,'Unique source risk row')
        indexed[row['track'],key]=row
    keys={key for track,key in indexed}
    require(len(keys)==3712 and len(indexed)==7424,'Both complete original measured risk grids')
    output=[]
    for key in sorted(keys):
        require(('E9',key) in indexed and ('A_nine',key) in indexed,'Fully matched original cell key')
        require(key[-1] in (.0625,.1875,.3125,.4375,.5625,.6875,.8125,.9375), 'Exact off-cut support')
        for track in TRACKS:
            origin='E9' if track=='EE' else 'A_nine' if track=='AA' else (
                'A_nine' if (track=='AE') == (key[-1]>.5) else 'E9')
            row=copy.deepcopy(indexed[origin,key]);row['track']=track
            output.append(row)
    require(len(output)==14848,'Four complete policies; selected values not new measurements')
    return output,dict(unique_carried_root_calls=512,new_risk_root_calls=0,
                       derived_logical_slots=512,carried_rows=7424,derived_rows=7424,
                       measured_input_grid_increased=False,selected_rows_digest=C.digest(output))


def risk_identity(completion,endpoints,model_sha):
    require(completion['rows']==11136 and completion['risk_root_calls']==768,
            'Original complete measured risk provenance; old host restoration is separate and not upgraded')
    states={x['track']:x for x in completion['model_states']}
    for label,track in [('E','E9'),('A','A_nine')]:
        row=states[track]
        require(row['before_sha256']==row['after_sha256']==model_sha[label]
                and row['checkpoint_binding']==endpoints[label] and row['root_calls']==256,
                'Exact original full field and all256 fixed risk inputs for '+track)
    return True


def quality_validator():
    from utils import c010_auxiliary_bundle_quality_v1 as Q
    node=copy.deepcopy(next(n for n in ast.parse(Path(Q.__file__).read_text('utf-8')).body
                            if isinstance(n,ast.FunctionDef) and n.name=='_validate'))
    before=copy.deepcopy(node);changed=[]
    for n in ast.walk(node):
        if isinstance(n,ast.Compare) and ast.unparse(n.left)=='len(records)':
            require(ast.unparse(n)=='len(records) == 30','Original three-policy record assertion')
            n.comparators[0]=ast.Constant(40);changed.append(n)
        # The original across-seed baseline lookup names E9; current EE is that
        # exact carried baseline, not a newly measured or relabeled checkpoint.
        if isinstance(n,ast.Subscript) and ast.unparse(n)=="indexed[case['id'], 'E9']":
            n.slice.elts[1]=ast.Constant('EE');changed.append(n)
    require(len(changed)==2,'Only record count and baseline policy label')
    mask=copy.deepcopy(node)
    for n in ast.walk(mask):
        if isinstance(n,ast.Compare) and ast.unparse(n.left)=='len(records)': n.comparators[0]=ast.Constant(30)
        if isinstance(n,ast.Subscript) and ast.unparse(n)=="indexed[case['id'], 'EE']": n.slice.elts[1]=ast.Constant('E9')
    require(ast.dump(mask)==ast.dump(before),'Original metric/target/provenance validation exact')
    ns=dict(vars(Q),C=facade())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),
                 '<half-switch-original-four-policy-validation>','exec'),ns)
    return ns['_validate']


def compare_all(payload):
    """Compile the original full pair loop verbatim; no new gate or score."""
    from utils import c010_auxiliary_bundle_quality_v1 as Q
    tree=ast.parse(Path(Q.__file__).read_text('utf-8'))
    evaluate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    body=next(n for n in evaluate.body if isinstance(n,ast.Try)).body
    loop=copy.deepcopy(next(n for n in body if isinstance(n,ast.For)))
    require(ast.unparse(loop.iter)=='PAIRINGS','Original five-core/full-cost loop')
    indexed,clips,seeds=quality_validator()(payload)
    ns=dict(vars(Q),indexed=indexed,clips=clips,seeds=seeds,comparisons={},PAIRINGS=PAIRS)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[loop],type_ignores=[])),
                 '<original-pair-loop-five-requested-comparisons>', 'exec'),ns)
    result=ns['comparisons']
    require(set(result)=={x[0] for x in PAIRS} and sum(len(x['all_cost_differences']) for x in result.values())==14450,
            'All five complete comparisons')
    return result
