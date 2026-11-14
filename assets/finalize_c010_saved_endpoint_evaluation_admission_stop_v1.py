"""Close the consumed zero-update evaluation admission STOP; never relaunch."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
PREP=ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v1'
OUT=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v1'


def read(path): return json.loads(Path(path).read_text('utf-8'))
def bind(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def main():
    receipt=read(PREP/'supervisor_result_v1.json')
    console=(PREP/'owner_console_v1.txt').read_text('utf-8')
    assert receipt['status']=='STOP_NO_AUTOMATIC_RETRY' and receipt['actual_owner_launches']==1
    assert receipt['owned_exit_observation']['all_recorded_owned_identities_exited']
    assert receipt['cleanup_errors']==[] and receipt['final_observed_event'] is None
    assert 'Admission single GPU reserve' in console and not OUT.exists()
    plan=read(PREP/'active_plan_v1.json')
    for row in plan['runtime_source_bindings']:
        assert bind(row['path'])==row
    # Verify exactly the newly introduced admission/count/transport adaptations.
    from assets import c010_saved_endpoint_evaluation_backend_v1 as E
    from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
    from assets import c010_owned_backend_v5 as V
    tree=ast.parse(Path(R.__file__).read_text('utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FixedRiskAdapter')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    E.evaluation_risk_type(); E.evaluation_score_method()
    # Only the risk's first admission statement and the three counter literals
    # differ: invert the explicitly scoped transformer and compare all nodes.
    import copy
    transformed=copy.deepcopy(method)
    transformed.body[0]=ast.parse('evaluation_risk_guard(self)').body[0]
    mutation=E.RiskCountAdmission();transformed=mutation.visit(transformed)
    transformed.body[0]=copy.deepcopy(method.body[0])
    class Invert(ast.NodeTransformer):
        def visit_Compare(self,node):
            if isinstance(node.left,ast.Attribute) and isinstance(node.left.value,ast.Name) and node.left.value.id=='b':
                inverse={('training_model_calls',0):3010,('model_calls',24000):27010,('model_calls',24768):27778}
                if len(node.comparators)==1 and isinstance(node.comparators[0],ast.Constant):
                    key=(node.left.attr,node.comparators[0].value)
                    if key in inverse: node.comparators[0].value=inverse[key]
            return self.generic_visit(node)
    restored=Invert().visit(transformed)
    assert ast.dump(restored,include_attributes=False)==ast.dump(method,include_attributes=False)
    for name in ('run_owned','run','_restore_parent','_train_arm','_clean_checkpoint'):
        try:
            getattr(E.EvaluationBackend,name)()
        except RuntimeError as exc:
            assert 'FORBIDDEN' in str(exc)
        else:
            raise AssertionError(name+' must remain blocked')
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules)
    value=dict(status='SINGLE_EVALUATION_ATTEMPT_CONSUMED_GPU_ADMISSION_STOP',
        recorded_at_UTC=datetime.now(timezone.utc).isoformat(),
        actual_owner_launches=1,actual_research_worker_launches=0,
        model_calls=0,training_model_calls=0,optimizer_constructions=0,optimizer_updates=0,
        backward_or_VJP=0,checkpoint_loads=0,checkpoint_writes=0,generation_model_calls=0,new_quality_scores=0,
        stop_stage='OWNER_PREFLIGHT_GPU_RESERVE',
        launch_GPU_exact_measurement_not_persisted=True,
        post_exit_separate_command_observation=dict(
            source='nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits',
            stdout='0, NVIDIA GeForce RTX 4070 SUPER, 12282, 2015, 9983',
            GPU_free_MiB=9983,required_GPU_free_MiB=10240,shortfall_MiB=257,
            not_the_launch_instant_sample=True,not_per_process_attribution=True),
        research_output_root_created=False,inner_owner_result_present=False,
        inner_owner_result_absence_reason='Admission stopped before root creation, IO installation or worker bootstrap',
        all_recorded_owned_identities_exited=True,recorded_identity_count=3,
        cleanup_errors=[],elapsed_seconds=receipt['elapsed_seconds'],
        binding_checks_pass=True,risk_numerical_AST_preserved=True,
        forbidden_training_entries_checked=5,CPU_checks_imported_numerical_libraries=False,
        saved_training_endpoints_unchanged=True,old_training_not_repeated=True,
        source_bindings=plan['runtime_source_bindings'],
        supervisor_result_binding=bind(PREP/'supervisor_result_v1.json'),owner_console_binding=bind(PREP/'owner_console_v1.txt'),
        automatic_retry=False,automatic_resume=False,new_attempt_queued=False,
        original_GPU_threshold_unchanged=True,other_applications_unchanged=True,
        remaining_requirement='At least10240MiB free GPU and a new separately scoped evaluation attempt; never reuse consumed claim')
    with (PREP/'activation_consumption_v1.json').open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
    print(json.dumps({k:value[k] for k in ('status','actual_research_worker_launches','optimizer_updates','new_quality_scores',
        'all_recorded_owned_identities_exited')}))


if __name__=='__main__': main()
