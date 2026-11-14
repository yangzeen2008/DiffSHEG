"""JSON-only C7 join/decision component, not an owned consumer or launcher.

Thirty immutable reference packets plus ten genuinely new C7 packets. Reuses
the original core/cost mathematics; only validation cardinality/track schema
changes in private function namespaces. Never mutates old evaluator globals.
"""
import ast
import copy
from functools import lru_cache
import hashlib
from pathlib import Path
from types import SimpleNamespace

from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_quality_v1 as Q

ROOT=Path(__file__).resolve().parents[1]
REFERENCE_TRACKS=('E9','A_nine','B_four')
NEW_TRACK='C7_group'
TRACKS=REFERENCE_TRACKS+(NEW_TRACK,)
SCHEMA='c010_C7_joined_metric_evidence_v1'
SOURCE_PINS={
    'utils/c010_auxiliary_bundle_prepare_v1.py':'f2c75adbb69e78359b72da035e6bdbb4d02828132ae12b39a110ce73d266a1a3',
    'utils/c010_auxiliary_bundle_quality_v1.py':'8f951d53ab6b3476627f093258118c571e1c2bcc8b848208af7984accade659f',
    'utils/c010_arm_screen_gate.py':'d226d9ce270b9239ec238c245959238e68b67a581f2ef0f136692ce9362d18f2',
    'utils/c010_es_control_evaluation.py':'2378ea8fb06bd62ede5692a4a353794e124b0552200496f1ffa9a43e99816a17',
}


class _Count(ast.NodeTransformer):
    def __init__(self,argument,mask=False):
        self.argument,self.mask,self.changes=argument,mask,0

    def visit_Compare(self,node):
        if ast.unparse(node.left)=='len('+self.argument+')':
            C.require(len(node.ops)==len(node.comparators)==1 and isinstance(node.ops[0],ast.Eq),
                      'Exact original validation count comparison')
            C.require(self.mask or ast.literal_eval(node.comparators[0])==30,'Original count30')
            node.comparators[0]=ast.Constant('COUNT_SLOT' if self.mask else 40)
            self.changes+=1
            return node
        return self.generic_visit(node)


@lru_cache(maxsize=1)
def validation_functions():
    for path,sha in SOURCE_PINS.items():
        C.require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha,'Frozen join source: '+path)
    definitions=[]
    for module,name,argument in ((C,'check_generation_barrier','receipts'),(Q,'_validate','records')):
        tree=ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        before=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        transform=_Count(argument);after=transform.visit(copy.deepcopy(before))
        C.require(transform.changes==1,'Exactly one30-to40 validation count')
        a,b=_Count(argument,True),_Count(argument,True)
        masked_a=a.visit(copy.deepcopy(before));masked_b=b.visit(copy.deepcopy(after))
        C.require(a.changes==b.changes==1 and ast.dump(masked_a,include_attributes=False)==
                  ast.dump(masked_b,include_attributes=False),'All non-count validation AST unchanged')
        definitions.append((module,after))
    namespace=dict(vars(C),TRACKS=TRACKS)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[definitions[0][1]],type_ignores=[])),
                 'C7_generation_validation_count_only','exec'),namespace)
    barrier=namespace['check_generation_barrier']
    facade=SimpleNamespace(**{**vars(C),'TRACKS':TRACKS,'check_generation_barrier':barrier})
    namespace=dict(vars(Q),C=facade,SCHEMA=SCHEMA)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[definitions[1][1]],type_ignores=[])),
                 'C7_metric_validation_count_only','exec'),namespace)
    return barrier,namespace['_validate']


def generation_barrier(reference_receipts,c7_receipts):
    C.require(type(reference_receipts) in (list,tuple) and len(reference_receipts)==30
              and all(r.get('track') in REFERENCE_TRACKS for r in reference_receipts),
              'Exactly30 reference declarations with original identities')
    C.require(type(c7_receipts) in (list,tuple) and len(c7_receipts)==10
              and all(r.get('track')==NEW_TRACK for r in c7_receipts),
              'Exactly10 distinct new C7 declarations, never an old track alias')
    receipts=list(reference_receipts)+list(c7_receipts)
    barrier,_=validation_functions()
    return barrier(receipts)


def assemble_after_generation(origin,reference_receipts,c7_receipts,*,
                              sources_loader,reference_records_loader,c7_records_loader):
    """Deferred JSON reads only after a complete matched40 receipt barrier.

This enforces order within this API, not OS IO isolation or file provenance.
The future owned consumer must bind every input and authenticate C7 lineage.
"""
    generation_barrier(reference_receipts,c7_receipts)
    C.require(origin in ('synthetic_fixture','prospective_capture'),'Explicit evidence origin')
    sources=sources_loader()
    reference=reference_records_loader();new=c7_records_loader()
    C.require(type(reference) is list and len(reference)==30 and
              all(r.get('track') in REFERENCE_TRACKS for r in reference),'Reference packets retain their tracks')
    C.require(type(new) is list and len(new)==10 and all(r.get('track')==NEW_TRACK for r in new),
              'Ten original C7 packets, not relabeled reference values')
    return dict(schema=SCHEMA,origin=origin,structural_protection=Q.STRUCTURE,
        parent_checkpoint_sha256=Q.PARENT_SHA256,motion_cache_id=C.VAL_CACHE_ID,
        precision='float32',rule_bindings=Q.FROZEN_RULES,
        generation_receipts=list(reference_receipts)+list(c7_receipts),
        sources=sources,records=reference+new)


def evaluate(payload):
    """Future supplied-JSON screen only; never generates or measures a motion."""
    result=dict(schema='c010_C7_full_quality_decision_v1',producer_authenticated=False,
        runtime_admission='NOT_EVALUATED',independent_confirmation=False,naturalness='NOT_MEASURED',
        coordination='NOT_ESTABLISHED',default_promotion=False,automatic_training_extension=False,
        evaluator_model_calls=0,evaluator_optimizer_updates=0,motion_measurements_recomputed=False,
        reference_ABC_comparisons_recomputed=False,complete_factorial_interaction_identified=False)
    origin=payload.get('origin') if isinstance(payload,dict) else None
    try:
        _,validate=validation_functions()
        indexed,clips,seeds=validate(payload)
        comparisons={}
        for label,baseline in (('C7_vs_E9','E9'),('C7_vs_A','A_nine'),('C7_vs_B','B_four')):
            rows={(case['source_key'],case['seed']):dict(baseline=indexed[case['id'],baseline],
                candidate=indexed[case['id'],NEW_TRACK]) for case in C.cases()}
            regressions,differences=Q._physical_costs(rows,'baseline','candidate')
            benefits=Q._core(rows,clips,seeds)
            C.require(len(benefits)==5 and len(differences)==2890,'Original full cost/core coverage')
            gate=('REGRESSION_STOP' if regressions else 'DEVELOPMENT_SCREEN_PASS_ONLY'
                  if all(v['passed'] for v in benefits) else 'NO_MEANINGFUL_JOINT_GAIN_STOP')
            comparisons[label]=dict(baseline_track=baseline,candidate_track=NEW_TRACK,
                numerical_gate=gate,benefit_checks=benefits,regressions=regressions,
                all_cost_differences=differences,physical_cost_coordinates_per_case=289)
        qualified=comparisons['C7_vs_E9']['numerical_gate']=='DEVELOPMENT_SCREEN_PASS_ONLY'
        relative=comparisons['C7_vs_A']
        incremental=(qualified and not relative['regressions'] and
            all(v['no_worse'] for v in relative['benefit_checks']) and
            any(v['improves_five_percent'] for v in relative['benefit_checks']))
        result.update(comparisons=comparisons,C7_qualified_this_panel_only=qualified,
            C7_incremental_support_over_A_this_panel_only=incremental,
            source_count=5,seed_cases=10,reused_reference_records=30,new_C7_records=10,
            conditional_contrasts=dict(C7_vs_B='add T with R off',C7_vs_A='remove R with T on'),
            decision='QUALIFIED_NUMERICAL_DEVELOPMENT_SCREEN_ONLY' if qualified else 'NO_QUALIFIED_C7_THIS_PANEL',
            errors=[])
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,AttributeError) as exc:
        result.update(decision='INCOMPLETE_EVIDENCE_STOP',errors=[str(exc)])
    result['status']='SYNTHETIC_DECISION_ONLY' if origin=='synthetic_fixture' else result['decision']
    return result


def run(*args,**kwargs):
    raise RuntimeError('C7_JSON_COMPONENT_ONLY_NO_OWNED_CONSUMER_OR_ACTIVATION')
