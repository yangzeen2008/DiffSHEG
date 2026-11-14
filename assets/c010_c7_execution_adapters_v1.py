"""Private source adaptations for one C7 train/generate/risk/score chain.

No numerical body is invoked at import or while building the adapters. Literal
changes below are track/count/phase/log-field metadata, scoped to named nodes.
Original source modules and registries are never modified.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_auxiliary_bundle_real_backend_v1 as B
from utils import c010_auxiliary_group_c7_v1 as C7
from utils import c010_c7_quality_join_v1 as J
from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
from assets import c010_owned_backend_v5 as V
from assets import c010_c7_training_backend_v1 as T

SOURCE_PINS={B.__file__:'1acf2fa0c871385bbdfa81c04c4309fbd6cbd11ea800ce396f6954bd1db5d788',
    R.__file__:'6640ba77f035a29eda9853b99e3f71139cd09cf74eb1206d1a5306c9ac99a254',
    V.__file__:'24e172a7245cf8aa595fd53d86a29cf16a989080e61da10f5a187aa572a8f405',
    C.__file__:'f2c75adbb69e78359b72da035e6bdbb4d02828132ae12b39a110ce73d266a1a3'}


def node(module,name,cls=None):
    raw=Path(module.__file__).read_bytes()
    B.require(hashlib.sha256(raw).hexdigest()==SOURCE_PINS[module.__file__],'Frozen C7 adapter source')
    body=ast.parse(raw.decode('utf-8')).body
    if cls: body=next(n for n in body if isinstance(n,ast.ClassDef) and n.name==cls).body
    return copy.deepcopy(next(n for n in body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name))


def literal_node(value,changes=None):
    changes=changes or {};audit=[]
    class Literals(ast.NodeTransformer):
        def visit_Constant(self,n):
            if type(n.value) in (str,int) and n.value in changes:
                audit.append(dict(before=n.value,after=changes[n.value]));n.value=changes[n.value]
            return n
    changed=Literals().visit(copy.deepcopy(value))
    return changed,audit


def compile_node(value,namespace,changes=None):
    changed,audit=literal_node(value,changes)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[changed],type_ignores=[])),
                 'C7_scoped_'+value.name,'exec'),namespace)
    return namespace[value.name],dict(node=value.name,literal_changes=audit,
        compiled_body_not_executed=True)


def facade(backend):
    def barrier(receipts): return J.generation_barrier(backend.reference_receipts,receipts)
    namespace=dict(vars(C),check_generation_barrier=barrier)
    deferred,_=compile_node(node(C,'DeferredScoringLabels'),namespace)
    return SimpleNamespace(**{**vars(C),'ARMS':(T.ARM,),'TRACKS':(T.ARM,),
        'SELECTED_TERMS':C7.C7_TERMS,'check_generation_barrier':barrier,'DeferredScoringLabels':deferred})


def risk_guard(adapter):
    b=adapter.backend;b.context.authorize()
    B.require(b.training_model_calls==1505 and b.generation_model_calls==8000 and b.model_calls==9505,
              'Only one trained/generated C7 before fixed risk')
    B.require(b.context.io.generation_unlocked,'C7 labels remain gated until matched40 declarations')
    B.require(adapter.definition==json.loads(B.read_bound(b.spec['fixed_risk_definition']).read_text('utf-8')),
              'Unchanged fixed-risk definition as a numerical declaration')


def risk_models(adapter):
    b=adapter.backend
    B.require(set(adapter.endpoints)=={T.ARM},'Only the new C7 endpoint')
    e=adapter.endpoints[T.ARM]
    B.require(Path(e['path']).resolve()==b.out/T.ARM/'model/e014.tar' and e['arm']==T.ARM
              and e['epoch']==14 and e['additional_updates']==755,'New C7 endpoint provenance')
    return [dict(track=T.ARM,binding={k:e[k] for k in ('path','bytes','sha256')},
                 model_sha256=e['model_sha256'],epoch=14,total_it=4515)]


def risk_type(backend,c):
    ns=dict(vars(R),C=c,TRACKS=(T.ARM,),TOTALS=('original_nine_total','selected_seven_total'),
            FIELDS=C.ORIGINAL_TERMS+('original_nine_total','selected_seven_total'),risk_guard=risk_guard)
    audits=[]
    scalars=node(R,'loss_scalars')
    selected_keywords=[n for n in ast.walk(scalars) if isinstance(n,ast.keyword) and n.arg=='selected_four_total']
    B.require(len(selected_keywords)==1,'One selected-total log field')
    selected_keywords[0].arg='selected_seven_total'
    _,a=compile_node(scalars,ns);a['renamed_selected_total_keywords']=1;audits.append(a)
    summary=node(R,'summarize_rows')
    # Only cross-track comparisons are absent; per-source/stratum math is retained.
    comparisons=[n for n in summary.body if isinstance(n,ast.For)
                 and ast.unparse(n.target)=='(name, baseline, candidate, own)']
    B.require(len(comparisons)==1,'One original A/B comparison loop')
    summary.body.remove(comparisons[0])
    _,a=compile_node(summary,ns,{11136:3712,66:22});a['removed_reference_comparison_loops']=1;audits.append(a)
    _,a=compile_node(node(R,'RiskWriter'),ns,{11136:3712,768:256});audits.append(a)
    risk=node(R,'FixedRiskAdapter')
    run=next(n for n in risk.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    B.require('FIXED_RISK_DISABLED_WITH_FULL_RUN' in ast.unparse(run.body[0]),'Original risk admission slot')
    run.body[0]=ast.parse('risk_guard(self)').body[0]
    adapted_run,changes=literal_node(run,{3010:1505,24000:8000,27010:9505,768:256,27778:9761,
                                         'FIXED_RISK_E9_A_B':'FIXED_RISK_C7'})
    risk.body[risk.body.index(run)]=adapted_run
    cls,a=compile_node(risk,ns)
    a['literal_changes']=changes
    a['replaced_admission_statements']=1;audits.append(a)
    return type('C7FixedRiskAdapter',(cls,),{'_models':risk_models}),audits


def single_restore(restores):
    B.require(len(restores)==1 and restores[0]['arm']==T.ARM and
              all(restores[0][k]==v for k,v in T.REFERENCE_RESTORE_ANCHOR.items()),
              'Single actual C7 restoration matches saved A/B reference')


def consumer_manifest(b):
    return dict(schema='c010_C7_quality_consumer_manifest_v1',origin='prospective_capture',
        parent_checkpoint_sha256=b.spec['parent']['sha256'],motion_cache_id=C.VAL_CACHE_ID,precision='float32',
        reference_handoff_binding=b.context.protocol['reference_handoff_binding'],
        reference_manifest_binding=b.context.protocol['reference_manifest_binding'],
        source_registry_binding=b.spec['source_registry'],endpoints_binding=b._file_binding(b.out/'endpoints.json'),
        generation_binding=b._file_binding(b.out/'generation_complete.json'),
        jobs_binding=b._file_binding(b.out/'scoring_jobs.json'),
        metrics_binding=b._file_binding(b.out/'metric_only_result.json'))


def methods(backend):
    c=facade(backend);audit=[];result={}
    ns=dict(vars(B),C=c)
    result['generate'],a=compile_node(node(B,'_generate','RealBackend'),ns,
        {24000:8000,'GENERATE_ALL30':'GENERATE_C7_ALL10'});audit.append(a)
    result['bundles'],a=compile_node(node(B,'_scoring_bundles','RealBackend'),ns);audit.append(a)
    result['risk_type'],risk_audit=risk_type(backend,c);audit.extend(risk_audit)
    score=node(V,'_score_cpu','OwnedBackend')
    manifest=[n for n in score.body if isinstance(n,ast.Assign) and
              any(isinstance(t,ast.Name) and t.id=='manifest' for t in n.targets)]
    B.require(len(manifest)==1,'One quality manifest declaration')
    manifest[0].value=ast.parse('consumer_manifest(self)',mode='eval').body
    ns=dict(vars(V),C=c,consumer_manifest=consumer_manifest,
            spawn_role=lambda context,role,**kw:context.spawn_role(role,**kw))
    result['score'],a=compile_node(score,ns,{'c010_auxiliary_bundle_full_network_quality_decision_v1':
        'c010_C7_full_quality_decision_v1','A_vs_E9':'C7_vs_E9','B_vs_E9':'C7_vs_B','B_vs_A':'C7_vs_A',
        768:256,11136:3712,27778:9761});a['replaced_manifest_slots']=1;audit.append(a)
    run=node(V,'run_owned','OwnedBackend')
    paired=[n for n in run.body if isinstance(n,ast.Try) for n in n.body if isinstance(n,ast.Expr)
            and isinstance(n.value,ast.Call) and len(n.value.args)>1
            and isinstance(n.value.args[1],ast.Constant) and n.value.args[1].value=='Actual paired restoration mismatch']
    B.require(len(paired)==1,'One original paired restoration assertion')
    paired[0].value=ast.parse('single_restore(restores)',mode='eval').body
    ns=dict(vars(V),C=c,single_restore=single_restore)
    result['run'],a=compile_node(run,ns,{27778:9761,3010:1505,24000:8000,1510:755})
    a['replaced_paired_assertions']=1;audit.append(a)
    return result,audit
